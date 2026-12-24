"""Conjuntos de simulaciones pequeñas para estimar la covarianza de P(k).

Cada simulación se ejecuta en un proceso aparte (joblib), se mide su P(k) a
z final y solo se guarda el espectro: 250 simulaciones de 64³ ocupan unos
pocos kB en lugar de gigas de partículas.

Los resultados se guardan en un `.npz` junto con la configuración que los
produjo. Si el fichero existe y la configuración coincide, se reutiliza; si
cambia cualquier parámetro, se recalcula. Es la misma idea que la caché de
DVC, en pequeño.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray

from cosmoweb.measure import measure_power_particles
from cosmoweb.nbody.config import SimulationConfig
from cosmoweb.nbody.simulation import Simulation

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PowerEnsemble:
    """Espectros de un conjunto de simulaciones con los mismos bins de k."""

    k: NDArray[np.float64]
    n_modes: NDArray[np.float64]
    power: NDArray[np.float64]
    seeds: NDArray[np.int64]

    @property
    def mean(self) -> NDArray[np.float64]:
        """P(k) medio del conjunto."""
        return np.asarray(self.power.mean(axis=0))


def k_max(config: SimulationConfig, fraction: float = 0.5) -> float:
    """Mayor k que se guarda: `fraction` de la frecuencia de Nyquist de la red."""
    return fraction * np.pi * config.n_particles / config.box_size


def _measure(config: SimulationConfig, fraction: float) -> tuple[NDArray, ...]:
    if config.backend == "numba":
        import numba

        # Un hilo por proceso: el paralelismo ya lo pone joblib.
        previous = numba.get_num_threads()
        numba.set_num_threads(1)
        try:
            state = Simulation(config).run()
        finally:
            numba.set_num_threads(previous)
    else:
        state = Simulation(config).run()
    spectrum = measure_power_particles(
        state.positions, config.box_size, 2 * config.n_particles
    )
    keep = spectrum.k <= k_max(config, fraction)
    return spectrum.k[keep], spectrum.n_modes[keep], spectrum.power[keep]


def run_power_ensemble(
    base: SimulationConfig,
    seeds: list[int],
    *,
    fixed_amplitude: bool = False,
    invert_phases: bool = False,
    k_fraction: float = 0.5,
    n_jobs: int = -1,
) -> PowerEnsemble:
    """Ejecuta una simulación por semilla y mide su P(k) al final."""
    configs = [
        base.with_updates(
            seed=int(s),
            fixed_amplitude=fixed_amplitude,
            invert_phases=invert_phases,
            snapshot_redshifts=(base.z_final,),
            fft_workers=1,
            output_dir="",
        )
        for s in seeds
    ]
    results = Parallel(n_jobs=n_jobs)(delayed(_measure)(c, k_fraction) for c in configs)
    k, n_modes, _ = results[0]
    power = np.stack([r[2] for r in results])
    return PowerEnsemble(
        k=np.asarray(k),
        n_modes=np.asarray(n_modes, dtype=np.float64),
        power=power,
        seeds=np.asarray(seeds, dtype=np.int64),
    )


def cached_ensemble(
    path: Path,
    base: SimulationConfig,
    seeds: list[int],
    **kwargs: object,
) -> PowerEnsemble:
    """Como `run_power_ensemble`, pero reutiliza `path` si la configuración coincide."""
    signature = json.dumps(
        {"config": base.to_dict(), "seeds": list(seeds), "options": kwargs},
        sort_keys=True,
        default=str,
    )
    if path.exists():
        with np.load(path) as data:
            if str(data["signature"]) == signature:
                logger.info("reutilizando %s", path)
                return PowerEnsemble(
                    k=data["k"],
                    n_modes=data["n_modes"],
                    power=data["power"],
                    seeds=data["seeds"],
                )
        logger.info("%s es de otra configuración: se recalcula", path)
    logger.info("simulando %d cajas para %s", len(seeds), path.name)
    ensemble = run_power_ensemble(base, seeds, **kwargs)  # type: ignore[arg-type]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        k=ensemble.k,
        n_modes=ensemble.n_modes,
        power=ensemble.power,
        seeds=ensemble.seeds,
        signature=np.array(signature),
    )
    return ensemble
