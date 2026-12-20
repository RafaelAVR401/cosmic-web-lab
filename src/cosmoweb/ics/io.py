"""Lectura y escritura de condiciones iniciales en HDF5."""

import subprocess
from dataclasses import asdict
from importlib.metadata import version as package_version
from pathlib import Path

import h5py
import numpy as np

from cosmoweb.cosmology import Cosmology
from cosmoweb.ics.grid import FourierGrid
from cosmoweb.ics.zeldovich import InitialConditions


def _git_commit() -> str:
    """Hash del commit actual, o "unknown" si no hay repositorio git."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip()


def save_ics(ics: InitialConditions, path: str | Path) -> Path:
    """Guarda las condiciones iniciales en un fichero HDF5.

    Los datasets `positions` y `velocities` guardan las partículas. Los
    atributos guardan todo lo necesario para reproducirlas: cosmología,
    malla, semilla, factor de escala, versión del paquete y commit.

    Parameters
    ----------
    ics : InitialConditions
        Condiciones iniciales.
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
        f.create_dataset("positions", data=ics.positions, compression="gzip")
        f.create_dataset(
            "velocities", data=ics.velocities.astype(np.float32), compression="gzip"
        )
        f.attrs["a"] = ics.a
        f.attrs["n"] = ics.grid.n
        f.attrs["box_size"] = ics.grid.box_size
        f.attrs["seed"] = ics.seed
        f.attrs["units_length"] = "Mpc/h"
        f.attrs["units_velocity"] = "km/s"
        f.attrs["cosmoweb_version"] = package_version("cosmoweb")
        f.attrs["git_commit"] = _git_commit()
        for name, value in asdict(ics.cosmo).items():
            f.attrs[f"cosmo_{name}"] = value
    return path


def load_ics(path: str | Path) -> InitialConditions:
    """Lee condiciones iniciales guardadas con `save_ics`.

    Parameters
    ----------
    path : str or Path
        Fichero HDF5.

    Returns
    -------
    InitialConditions
        Las condiciones iniciales, con su cosmología y malla.
    """
    with h5py.File(path, "r") as f:
        cosmo = Cosmology(
            omega_m=float(f.attrs["cosmo_omega_m"]),
            omega_b=float(f.attrs["cosmo_omega_b"]),
            h=float(f.attrs["cosmo_h"]),
            n_s=float(f.attrs["cosmo_n_s"]),
            sigma8=float(f.attrs["cosmo_sigma8"]),
        )
        grid = FourierGrid(n=int(f.attrs["n"]), box_size=float(f.attrs["box_size"]))
        return InitialConditions(
            positions=np.asarray(f["positions"][...]),
            velocities=np.asarray(f["velocities"][...], dtype=np.float64),
            a=float(f.attrs["a"]),
            grid=grid,
            cosmo=cosmo,
            seed=int(f.attrs["seed"]),
        )
