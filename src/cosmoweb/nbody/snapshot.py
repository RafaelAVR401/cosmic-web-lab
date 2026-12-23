"""Snapshots en HDF5 con todos los metadatos necesarios para reproducirlos.

Cada fichero guarda las partículas y, como atributos, la configuración YAML
completa, la cosmología, la semilla, el factor de escala, la versión del
paquete y el commit de git. Con `config_from_snapshot` se recupera la
configuración y se puede repetir la simulación exactamente.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np

from cosmoweb.nbody.config import SimulationConfig
from cosmoweb.nbody.simulation import ParticleState
from cosmoweb.provenance import cosmoweb_version, git_commit


@dataclass(frozen=True)
class Snapshot:
    """Un snapshot leído de disco: estado de las partículas y su configuración."""

    state: ParticleState
    config: SimulationConfig
    cosmoweb_version: str
    git_commit: str


def snapshot_filename(z: float) -> str:
    """Nombre estándar del snapshot a redshift `z`, por ejemplo `snapshot_z0.00.h5`."""
    return f"snapshot_z{z:.2f}.h5"


def save_snapshot(
    state: ParticleState, config: SimulationConfig, path: str | Path
) -> Path:
    """Guarda un estado de la simulación en HDF5.

    Datasets: `positions` (float64, Mpc/h), `velocities` (float32, km/s) y
    `momenta` (float64, unidades H₀ Mpc/h, para poder continuar la
    simulación sin pérdida de precisión).

    Parameters
    ----------
    state : ParticleState
        Estado de las partículas.
    config : SimulationConfig
        Configuración de la simulación que lo produjo.
    path : str or Path
        Fichero de salida. Se crean las carpetas que falten.

    Returns
    -------
    Path
        Ruta del fichero escrito.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("positions", data=state.positions, compression="gzip")
        f.create_dataset("momenta", data=state.momenta, compression="gzip")
        f.create_dataset(
            "velocities", data=state.velocities.astype(np.float32), compression="gzip"
        )
        f.attrs["a"] = state.a
        f.attrs["redshift"] = state.redshift
        f.attrs["n_particles"] = config.n_particles
        f.attrs["n_mesh"] = config.mesh_size
        f.attrs["box_size"] = config.box_size
        f.attrs["seed"] = config.seed
        f.attrs["config_yaml"] = config.to_yaml()
        f.attrs["units_length"] = "Mpc/h"
        f.attrs["units_velocity"] = "km/s"
        f.attrs["units_momentum"] = "H0 Mpc/h (p = a^2 dx/dt)"
        f.attrs["cosmoweb_version"] = cosmoweb_version()
        f.attrs["git_commit"] = git_commit()
        for name, value in asdict(config.cosmology).items():
            f.attrs[f"cosmo_{name}"] = value
    return path


def load_snapshot(path: str | Path) -> Snapshot:
    """Lee un snapshot guardado con `save_snapshot`."""
    with h5py.File(path, "r") as f:
        state = ParticleState(
            positions=np.asarray(f["positions"][...]),
            momenta=np.asarray(f["momenta"][...]),
            a=float(f.attrs["a"]),
        )
        return Snapshot(
            state=state,
            config=SimulationConfig.from_yaml(str(f.attrs["config_yaml"])),
            cosmoweb_version=str(f.attrs["cosmoweb_version"]),
            git_commit=str(f.attrs["git_commit"]),
        )


def config_from_snapshot(path: str | Path) -> SimulationConfig:
    """Configuración con la que se generó un snapshot."""
    with h5py.File(path, "r") as f:
        return SimulationConfig.from_yaml(str(f.attrs["config_yaml"]))


def run_and_save(config: SimulationConfig) -> list[Path]:
    """Ejecuta la simulación y guarda un snapshot en cada redshift pedido.

    También escribe `config.yaml` en la carpeta de salida.

    Returns
    -------
    list of Path
        Rutas de los snapshots escritos, en orden temporal.
    """
    from cosmoweb.nbody.simulation import Simulation

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(config.to_yaml(), encoding="utf-8")
    written: list[Path] = []

    def write(state: ParticleState) -> None:
        written.append(
            save_snapshot(state, config, out_dir / snapshot_filename(state.redshift))
        )

    Simulation(config).run(on_snapshot=write)
    return written
