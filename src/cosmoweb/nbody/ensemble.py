r"""Conjunto de simulaciones en un hipercubo latino de $(\Omega_m, \sigma_8)$.

Es el dataset de entrenamiento de los módulos 8 y 9. Cada miembro es una
simulación PM pequeña con su propia cosmología y su propia semilla; se guarda
su campo de densidad final y su $P(k)$, y una tabla `params.csv` resume los
parámetros de todos.

Diseño:

- **Hipercubo latino.** Divide cada parámetro en `n_sims` intervalos iguales
  y pone exactamente un punto en cada uno, así que cubre el espacio de
  parámetros mucho mejor que un muestreo aleatorio con los mismos puntos.
- **Semillas controladas.** El miembro `i` usa la semilla `base_seed + i`:
  cualquier miembro se puede regenerar por separado.
- **Reanudable.** Si un miembro ya existe en disco no se recalcula, así que
  una ejecución interrumpida se puede continuar.
- **Paralelo con joblib.** Cada miembro corre en un proceso; dentro de cada
  uno la FFT y Numba usan un solo hilo para no pelearse por los núcleos.
"""

import csv
import logging
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml
from joblib import Parallel, delayed
from numpy.typing import NDArray

from cosmoweb.measure import measure_power
from cosmoweb.nbody.config import CosmologyConfig, SimulationConfig
from cosmoweb.nbody.mesh import density_contrast
from cosmoweb.nbody.simulation import Simulation
from cosmoweb.provenance import cosmoweb_version, git_commit

logger = logging.getLogger(__name__)

PARAMS_FILE = "params.csv"
PARAMS_COLUMNS = ("index", "omega_m", "sigma8", "seed", "file", "seconds")


@dataclass(frozen=True)
class EnsembleConfig:
    """Parámetros del conjunto de simulaciones.

    Attributes
    ----------
    base : SimulationConfig
        Configuración común; de ella se cambian la cosmología y la semilla.
    n_sims : int
        Número de simulaciones.
    omega_m_range, sigma8_range : tuple of float
        Intervalos del hipercubo (por defecto, los del hipercubo latino de
        Quijote).
    design_seed : int
        Semilla del diseño del hipercubo.
    base_seed : int
        El miembro `i` usa la semilla `base_seed + i`.
    n_jobs : int
        Procesos en paralelo (-1 = todos los núcleos).
    output_dir : str
        Carpeta de salida.
    """

    base: SimulationConfig = field(
        default_factory=lambda: SimulationConfig(n_particles=64, n_steps=10)
    )
    n_sims: int = 200
    omega_m_range: tuple[float, float] = (0.1, 0.5)
    sigma8_range: tuple[float, float] = (0.6, 1.0)
    design_seed: int = 2026
    base_seed: int = 1000
    n_jobs: int = -1
    output_dir: str = "data/ensembles/lh_64"

    def __post_init__(self) -> None:
        if self.n_sims < 1:
            raise ValueError("n_sims debe ser al menos 1")
        for name, (low, high) in (
            ("omega_m_range", self.omega_m_range),
            ("sigma8_range", self.sigma8_range),
        ):
            if not 0.0 < low < high:
                raise ValueError(f"{name} debe cumplir 0 < mínimo < máximo")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnsembleConfig":
        """Construye la configuración y rechaza claves desconocidas."""
        data = dict(data)
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"claves desconocidas: {sorted(unknown)}")
        base = SimulationConfig.from_dict(data.pop("base", None) or {})
        for key in ("omega_m_range", "sigma8_range"):
            if key in data:
                low, high = data[key]
                data[key] = (float(low), float(high))
        return cls(base=base, **data)

    @classmethod
    def from_file(cls, path: str | Path) -> "EnsembleConfig":
        """Lee la configuración de un fichero YAML."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError("el YAML de configuración debe ser un diccionario")
        return cls.from_dict(data)

    def to_yaml(self) -> str:
        """La configuración completa como texto YAML."""
        data = {
            "base": self.base.to_dict(),
            "n_sims": self.n_sims,
            "omega_m_range": list(self.omega_m_range),
            "sigma8_range": list(self.sigma8_range),
            "design_seed": self.design_seed,
            "base_seed": self.base_seed,
            "n_jobs": self.n_jobs,
            "output_dir": self.output_dir,
        }
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def latin_hypercube(
    n: int, ranges: list[tuple[float, float]], seed: int
) -> NDArray[np.float64]:
    """Diseño de hipercubo latino de `n` puntos, forma (n, d).

    Para cada parámetro se divide su rango en `n` intervalos iguales, se pone
    un punto al azar dentro de cada intervalo y se barajan los intervalos de
    forma independiente en cada columna. Así cada columna tiene exactamente
    un punto por intervalo.
    """
    rng = np.random.default_rng(seed)
    d = len(ranges)
    strata = np.stack([rng.permutation(n) for _ in range(d)], axis=1)
    unit = (strata + rng.uniform(size=(n, d))) / n
    low = np.array([r[0] for r in ranges])
    high = np.array([r[1] for r in ranges])
    return low + unit * (high - low)


def member_config(
    cfg: EnsembleConfig, index: int, omega_m: float, sigma8: float
) -> SimulationConfig:
    """Configuración del miembro `index` del conjunto."""
    cosmology = CosmologyConfig(
        omega_m=omega_m,
        omega_b=cfg.base.cosmology.omega_b,
        h=cfg.base.cosmology.h,
        n_s=cfg.base.cosmology.n_s,
        sigma8=sigma8,
    )
    return cfg.base.with_updates(
        cosmology=cosmology,
        seed=cfg.base_seed + index,
        fft_workers=1,
        output_dir=str(Path(cfg.output_dir) / f"sim_{index:04d}"),
        snapshot_redshifts=(cfg.base.z_final,),
    )


def member_filename(index: int) -> str:
    """Nombre del fichero del miembro `index`, por ejemplo `sim_0007.h5`."""
    return f"sim_{index:04d}.h5"


def run_member(sim_config: SimulationConfig, index: int, path: Path) -> float:
    """Ejecuta un miembro y guarda su campo de densidad y su P(k).

    Returns
    -------
    float
        Segundos que tardó.
    """
    start = time.perf_counter()
    if sim_config.backend == "numba":
        import numba

        previous = numba.get_num_threads()
        numba.set_num_threads(1)
        try:
            final = Simulation(sim_config).run()
        finally:
            numba.set_num_threads(previous)
    else:
        final = Simulation(sim_config).run()
    n = sim_config.n_particles
    delta = density_contrast(final.positions, n, sim_config.box_size)
    pk = measure_power(delta, sim_config.box_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("delta", data=delta.astype(np.float32), compression="gzip")
        f.create_dataset("pk_k", data=pk.k)
        f.create_dataset("pk_power", data=pk.power)
        f.create_dataset("pk_n_modes", data=pk.n_modes)
        f.attrs["index"] = index
        f.attrs["omega_m"] = sim_config.cosmology.omega_m
        f.attrs["sigma8"] = sim_config.cosmology.sigma8
        f.attrs["seed"] = sim_config.seed
        f.attrs["redshift"] = final.redshift
        f.attrs["config_yaml"] = sim_config.to_yaml()
        f.attrs["cosmoweb_version"] = cosmoweb_version()
        f.attrs["git_commit"] = git_commit()
    tmp.replace(path)  # escritura atómica: nunca queda un fichero a medias
    return time.perf_counter() - start


def run_ensemble(cfg: EnsembleConfig) -> Path:
    """Ejecuta (o completa) el conjunto y escribe `params.csv`.

    Returns
    -------
    Path
        Ruta de `params.csv`.
    """
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ensemble.yaml").write_text(cfg.to_yaml(), encoding="utf-8")
    design = latin_hypercube(
        cfg.n_sims, [cfg.omega_m_range, cfg.sigma8_range], cfg.design_seed
    )
    jobs = []
    for index, (omega_m, sigma8) in enumerate(design):
        path = out_dir / member_filename(index)
        if path.exists():
            logger.info("Miembro %d ya existe, se salta", index)
            continue
        sim_cfg = member_config(cfg, index, float(omega_m), float(sigma8))
        jobs.append((sim_cfg, index, path))
    logger.info(
        "Conjunto: %d simulaciones, %d por hacer, n_jobs = %d",
        cfg.n_sims,
        len(jobs),
        cfg.n_jobs,
    )
    seconds = Parallel(n_jobs=cfg.n_jobs)(
        delayed(run_member)(sim_cfg, index, path) for sim_cfg, index, path in jobs
    )
    timing = {index: s for (_, index, _), s in zip(jobs, seconds, strict=True)}

    params_path = out_dir / PARAMS_FILE
    with params_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(PARAMS_COLUMNS)
        for index, (omega_m, sigma8) in enumerate(design):
            writer.writerow(
                [
                    index,
                    repr(float(omega_m)),
                    repr(float(sigma8)),
                    cfg.base_seed + index,
                    member_filename(index),
                    f"{timing.get(index, float('nan')):.2f}",
                ]
            )
    return params_path
