"""ETL de las simulaciones propias al data lake.

Tres etapas, cada una con entradas y salidas explícitas y cada una dueña de
sus tablas (ninguna escribe en las tablas de otra, como exige DVC):

1. **register**: lee `config.yaml` y los snapshots de cada simulación y
   escribe las tablas `simulations` y `snapshots`.
2. **halos**: ejecuta Friends-of-Friends en cada snapshot y escribe `halos`.
3. **measure**: mide P(k) de cada snapshot y escribe `power_spectra`.

Los conjuntos de simulaciones (`cosmoweb ensemble`) no guardan partículas:
de ellos se registran las simulaciones (etapa register) y su P(k) ya medido
(etapa measure).

Todas las etapas son idempotentes: cada partición se reescribe entera, así
que repetirlas no duplica filas. Por defecto se saltan las particiones que ya
existen (más rápido); `force=True` las recalcula.
"""

import csv
import hashlib
import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

from cosmoweb.data.lake import Lake
from cosmoweb.halos import find_halos, particle_mass
from cosmoweb.measure import measure_power_particles
from cosmoweb.nbody.config import SimulationConfig
from cosmoweb.nbody.snapshot import load_snapshot
from cosmoweb.provenance import cosmoweb_version

logger = logging.getLogger(__name__)

STAGES = ("register", "halos", "measure")
"""Etapas del ETL, en orden."""

_NOT_PHYSICS = ("output_dir", "fft_workers", "backend")
"""Campos de la configuración que no cambian el resultado físico."""


def simulation_id(config: SimulationConfig) -> str:
    """Identificador estable de una simulación: `cw-` + hash de su configuración.

    Se calcula con los campos que cambian el resultado (no con la carpeta de
    salida ni con el número de hilos), así que la misma simulación tiene el
    mismo identificador en cualquier máquina y cualquier carpeta.
    """
    data = {k: v for k, v in config.to_dict().items() if k not in _NOT_PHYSICS}
    text = yaml.safe_dump(data, sort_keys=True)
    return "cw-" + hashlib.sha256(text.encode()).hexdigest()[:10]


@dataclass
class BuildReport:
    """Qué hizo una etapa: particiones escritas y saltadas."""

    written: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    def merge(self, other: "BuildReport") -> None:
        """Añade lo de otro informe a este."""
        self.written += other.written
        self.skipped += other.skipped


def discover_runs(sims_root: str | Path) -> list[Path]:
    """Carpetas de simulaciones: las que tienen `config.yaml` y snapshots."""
    root = Path(sims_root)
    if not root.exists():
        return []
    return sorted(
        p.parent
        for p in root.glob("*/config.yaml")
        if any(p.parent.glob("snapshot_z*.h5"))
    )


def _snapshots(run_dir: Path) -> list[Path]:
    return sorted(run_dir.glob("snapshot_z*.h5"))


def run_simulation_id(run_dir: Path) -> str:
    """`simulation_id` de la simulación guardada en una carpeta."""
    return simulation_id(SimulationConfig.from_file(run_dir / "config.yaml"))


def register_run(lake: Lake, run_dir: Path) -> str:
    """Escribe la fila de `simulations` y las de `snapshots` de una simulación.

    Returns
    -------
    str
        El `simulation_id`.
    """
    config = SimulationConfig.from_file(run_dir / "config.yaml")
    sim_id = simulation_id(config)
    snaps = [load_snapshot(p) for p in _snapshots(run_dir)]
    commit = snaps[0].git_commit if snaps else None
    version = snaps[0].cosmoweb_version if snaps else cosmoweb_version()
    cosmo = config.cosmology
    lake.write(
        "simulations",
        pd.DataFrame(
            {
                "source": ["cosmoweb"],
                "description": [run_dir.name],
                "omega_m": [cosmo.omega_m],
                "omega_b": [cosmo.omega_b],
                "h": [cosmo.h],
                "n_s": [cosmo.n_s],
                "sigma8": [cosmo.sigma8],
                "seed": [config.seed],
                "n_particles": [config.n_particles],
                "box_size": [config.box_size],
                "code_version": [version],
                "git_commit": [commit],
            }
        ),
        simulation_id=sim_id,
    )
    lake.write(
        "snapshots",
        pd.DataFrame(
            {
                "a": [s.state.a for s in snaps],
                "redshift": [max(s.state.redshift, 0.0) for s in snaps],
                "path": [p.as_posix() for p in _snapshots(run_dir)],
            }
        ),
        simulation_id=sim_id,
    )
    return sim_id


def _halo_frame(
    catalog_positions: np.ndarray,
    box_size: float,
    halo_id: np.ndarray,
    n_particles: np.ndarray,
    mass: np.ndarray,
    velocity: np.ndarray,
) -> pd.DataFrame:
    # Al pasar a float32, una posición como 255,99999 puede redondearse a
    # 256,0, fuera de [0, L): por la periodicidad, eso es 0.
    pos = catalog_positions.astype(np.float32)
    pos[pos >= np.float32(box_size)] = 0.0
    return pd.DataFrame(
        {
            "halo_id": halo_id,
            "n_particles": n_particles.astype(np.int32),
            "mass": mass.astype(np.float32),
            "x": pos[:, 0],
            "y": pos[:, 1],
            "z": pos[:, 2],
            "vx": velocity[:, 0].astype(np.float32),
            "vy": velocity[:, 1].astype(np.float32),
            "vz": velocity[:, 2].astype(np.float32),
        }
    )


def build_halos(
    lake: Lake,
    run_dir: Path,
    *,
    b: float = 0.2,
    min_members: int = 20,
    force: bool = False,
) -> BuildReport:
    """FoF en cada snapshot de una simulación → tabla `halos`."""
    report = BuildReport()
    sim_id = run_simulation_id(run_dir)
    for path in _snapshots(run_dir):
        snap = load_snapshot(path)
        z = max(snap.state.redshift, 0.0)
        label = f"halos {sim_id} z={z:.2f}"
        if not force and lake.has_partition("halos", simulation_id=sim_id, redshift=z):
            report.skipped.append(label)
            continue
        cfg = snap.config
        mass = particle_mass(
            cfg.cosmology.to_cosmology(), cfg.box_size, cfg.n_particles**3
        )
        catalog = find_halos(
            snap.state.positions,
            snap.state.velocities,
            cfg.box_size,
            mass,
            b=b,
            min_members=min_members,
        )
        frame = _halo_frame(
            catalog.position,
            cfg.box_size,
            catalog.halo_id,
            catalog.n_particles,
            catalog.mass,
            catalog.velocity,
        )
        lake.write(
            "halos", frame, box_size=cfg.box_size, simulation_id=sim_id, redshift=z
        )
        logger.info("%s: %d halos", label, len(catalog))
        report.written.append(label)
    return report


def build_power(
    lake: Lake, run_dir: Path, *, mesh_factor: int = 2, force: bool = False
) -> BuildReport:
    """P(k) de cada snapshot de una simulación → tabla `power_spectra`."""
    report = BuildReport()
    sim_id = run_simulation_id(run_dir)
    for path in _snapshots(run_dir):
        snap = load_snapshot(path)
        z = max(snap.state.redshift, 0.0)
        label = f"power_spectra {sim_id} z={z:.2f}"
        if not force and lake.has_partition(
            "power_spectra", simulation_id=sim_id, redshift=z
        ):
            report.skipped.append(label)
            continue
        cfg = snap.config
        spectrum = measure_power_particles(
            snap.state.positions, cfg.box_size, mesh_factor * cfg.n_particles
        )
        # Solo hasta la mitad de la frecuencia de Nyquist de la red de
        # partículas: más allá dominan el aliasing y el ruido.
        keep = spectrum.k <= 0.5 * np.pi * cfg.n_particles / cfg.box_size
        lake.write(
            "power_spectra",
            pd.DataFrame(
                {
                    "k": spectrum.k[keep],
                    "power": spectrum.power[keep],
                    "n_modes": spectrum.n_modes[keep],
                }
            ),
            simulation_id=sim_id,
            redshift=z,
        )
        report.written.append(label)
    return report


def _ensemble_members(ensemble_dir: Path) -> Iterator[Path]:
    with (ensemble_dir / "params.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            path = ensemble_dir / row["file"]
            if path.exists():
                yield path


def _member_id(h5: h5py.File) -> tuple[SimulationConfig, str, float]:
    config = SimulationConfig.from_yaml(str(h5.attrs["config_yaml"]))
    return config, simulation_id(config), max(float(h5.attrs["redshift"]), 0.0)


def register_ensemble(lake: Lake, ensemble_dir: Path) -> BuildReport:
    """Registra los miembros de un conjunto en `simulations` y `snapshots`."""
    report = BuildReport()
    for path in _ensemble_members(ensemble_dir):
        with h5py.File(path, "r") as h5:
            config, sim_id, z = _member_id(h5)
            cosmo = config.cosmology
            lake.write(
                "simulations",
                pd.DataFrame(
                    {
                        "source": ["cosmoweb-ensemble"],
                        "description": [f"{ensemble_dir.name}/{path.name}"],
                        "omega_m": [cosmo.omega_m],
                        "omega_b": [cosmo.omega_b],
                        "h": [cosmo.h],
                        "n_s": [cosmo.n_s],
                        "sigma8": [cosmo.sigma8],
                        "seed": [config.seed],
                        "n_particles": [config.n_particles],
                        "box_size": [config.box_size],
                        "code_version": [str(h5.attrs["cosmoweb_version"])],
                        "git_commit": [str(h5.attrs["git_commit"])],
                    }
                ),
                simulation_id=sim_id,
            )
            lake.write(
                "snapshots",
                pd.DataFrame(
                    {"a": [1 / (1 + z)], "redshift": [z], "path": [path.as_posix()]}
                ),
                simulation_id=sim_id,
            )
        report.written.append(f"simulations {sim_id}")
    return report


def build_ensemble_power(
    lake: Lake, ensemble_dir: Path, *, force: bool = False
) -> BuildReport:
    """Copia a `power_spectra` el P(k) que `cosmoweb ensemble` ya midió."""
    report = BuildReport()
    for path in _ensemble_members(ensemble_dir):
        with h5py.File(path, "r") as h5:
            _, sim_id, z = _member_id(h5)
            label = f"power_spectra {sim_id} z={z:.2f}"
            if not force and lake.has_partition(
                "power_spectra", simulation_id=sim_id, redshift=z
            ):
                report.skipped.append(label)
                continue
            lake.write(
                "power_spectra",
                pd.DataFrame(
                    {
                        "k": h5["pk_k"][...],
                        "power": h5["pk_power"][...],
                        "n_modes": h5["pk_n_modes"][...],
                    }
                ),
                simulation_id=sim_id,
                redshift=z,
            )
        report.written.append(label)
    return report


def build_lake(
    lake_root: str | Path,
    sims_root: str | Path = "data/sims",
    ensembles_root: str | Path | None = "data/ensembles",
    *,
    stages: tuple[str, ...] = STAGES,
    b: float = 0.2,
    min_members: int = 20,
    mesh_factor: int = 2,
    force: bool = False,
) -> BuildReport:
    """Ejecuta las etapas pedidas sobre todas las simulaciones encontradas.

    Parameters
    ----------
    lake_root : str or Path
        Carpeta del lago.
    sims_root : str or Path
        Carpeta con una subcarpeta por simulación (salidas de
        `cosmoweb simulate`).
    ensembles_root : str or Path or None
        Carpeta con conjuntos de `cosmoweb ensemble`; None para ignorarlos.
    stages : tuple of str
        Etapas a ejecutar, de `STAGES`.
    """
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise ValueError(f"etapas desconocidas: {sorted(unknown)}")
    lake = Lake(lake_root)
    report = BuildReport()
    runs = discover_runs(sims_root)
    logger.info("%d simulaciones en %s", len(runs), sims_root)
    ensembles = (
        sorted(p.parent for p in Path(ensembles_root).glob("*/params.csv"))
        if ensembles_root is not None
        else []
    )
    if "register" in stages:
        for run in runs:
            report.written.append(f"simulations {register_run(lake, run)}")
        for ens in ensembles:
            report.merge(register_ensemble(lake, ens))
    for run in runs:
        if "halos" in stages:
            report.merge(
                build_halos(lake, run, b=b, min_members=min_members, force=force)
            )
        if "measure" in stages:
            report.merge(build_power(lake, run, mesh_factor=mesh_factor, force=force))
    if "measure" in stages:
        for ens in ensembles:
            report.merge(build_ensemble_power(lake, ens, force=force))
    return report
