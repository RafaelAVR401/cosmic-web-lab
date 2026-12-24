"""Cliente de la API web de IllustrisTNG para catálogos de grupos FoF.

La API (https://www.tng-project.org/data/docs/api/) exige registrarse
(gratis) y enviar una clave en la cabecera `api-key`. La clave es un
secreto: se lee de la variable de entorno `TNG_API_KEY` o de un fichero
`.env` que está en `.gitignore`. Nunca se escribe en el código ni en un
fichero de configuración versionado.

Para comparar con nuestras simulaciones de solo materia oscura se usan las
versiones *Dark* (TNG100-1-Dark, TNG300-1-Dark...). El snapshot 99 es z = 0.

Del catálogo de grupos se pide un campo por petición
(`files/groupcat-99/?Group=GroupMass`): la API devuelve un HDF5 pequeño con
ese único array, en vez del catálogo entero.

Unidades del catálogo: `GroupPos` en ckpc/h, `GroupMass` en 10¹⁰ M☉/h,
`GroupVel` en km/s/a (la velocidad peculiar es `GroupVel / a`) y
`GroupLen` en número de partículas.
"""

import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import requests

from cosmoweb.data.lake import Lake
from cosmoweb.data.sources.http import download, make_session
from cosmoweb.data.units import (
    gadget_mass_to_msun,
    group_velocity_to_peculiar,
    kpc_to_mpc,
)

logger = logging.getLogger(__name__)

API_ROOT = "https://www.tng-project.org/api"
ENV_VAR = "TNG_API_KEY"
GROUP_FIELDS = ("GroupLen", "GroupMass", "GroupPos", "GroupVel")

KNOWN_RUNS: dict[str, tuple[float, int]] = {
    "TNG50-1-Dark": (35.0, 2160),
    "TNG100-1-Dark": (75.0, 1820),
    "TNG300-1-Dark": (205.0, 2500),
}
"""Lado de la caja (Mpc/h) y partículas por lado de las versiones *Dark*.

Se usan si los metadatos de la API no traen `boxsize` o `num_dm`."""

PLANCK2015 = {"omega_m": 0.3089, "omega_b": 0.0486, "h": 0.6774, "n_s": 0.9667,
              "sigma8": 0.8159}  # fmt: skip
"""Cosmología de TNG (Planck 2015)."""
_TIMEOUT = (10.0, 120.0)


class MissingAPIKeyError(RuntimeError):
    """No hay clave de la API de TNG configurada."""


def load_api_key(env_file: str | Path = ".env") -> str:
    """Lee la clave de `TNG_API_KEY` o, si no está, de un fichero `.env`.

    El fichero `.env` tiene líneas `NOMBRE=valor`. Se lee a mano (sin
    dependencias) y solo se busca `TNG_API_KEY`.
    """
    key = os.environ.get(ENV_VAR)
    path = Path(env_file)
    if not key and path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.strip().partition("=")
            if sep and name.strip() == ENV_VAR:
                key = value.strip().strip("'\"")
    if not key:
        raise MissingAPIKeyError(
            f"Falta la clave de la API de TNG. Regístrate en tng-project.org y "
            f"guárdala en la variable de entorno {ENV_VAR} o en un fichero .env "
            f"(que no se sube a git) con la línea {ENV_VAR}=tu_clave"
        )
    return key


class TNGClient:
    """Cliente mínimo de la API de TNG.

    Parameters
    ----------
    api_key : str
        Clave personal (ver `load_api_key`).
    session : requests.Session, optional
        Sesión a usar; por defecto, una con reintentos (`make_session`).
    """

    def __init__(self, api_key: str, session: requests.Session | None = None):
        self.session = session or make_session()
        self.session.headers["api-key"] = api_key

    def get(self, url: str, **params: Any) -> Any:
        """GET de un recurso JSON de la API (URL absoluta o relativa a la raíz)."""
        if not url.startswith("http"):
            url = f"{API_ROOT}/{url.strip('/')}/"
        response = self.session.get(url, params=params or None, timeout=_TIMEOUT)
        if response.status_code in (401, 403):
            raise PermissionError(
                f"La API de TNG rechazó la clave ({response.status_code})"
            )
        response.raise_for_status()
        return response.json()

    def simulation(self, name: str) -> dict[str, Any]:
        """Metadatos de una simulación (incluye `boxsize` y la cosmología)."""
        result: dict[str, Any] = self.get(name)
        return result

    def paginate(self, url: str, limit: int = 100, **params: Any) -> Iterator[Any]:
        """Recorre un listado paginado siguiendo el enlace `next`.

        La API devuelve `{"count", "next", "previous", "results"}`. Se pide
        página a página hasta que `next` es nulo.
        """
        page = self.get(url, limit=limit, offset=0, **params)
        while True:
            yield from page["results"]
            if not page.get("next"):
                break
            page = self.get(page["next"])

    def download_group_field(
        self, name: str, snapshot: int, field: str, dest_dir: str | Path
    ) -> Path:
        """Descarga un campo del catálogo de grupos a un HDF5 propio."""
        if field not in GROUP_FIELDS:
            raise ValueError(f"campo no soportado {field!r}; opciones: {GROUP_FIELDS}")
        url = f"{API_ROOT}/{name}/files/groupcat-{snapshot}/"
        dest = Path(dest_dir) / f"{name}_groupcat-{snapshot}_{field}.hdf5"
        download(
            self.session,
            url,
            dest,
            params={"Group": field},
            extra={"simulation": name, "snapshot": snapshot, "field": field},
        )
        return dest


def read_group_field(path: str | Path, field: str) -> np.ndarray:
    """Lee un campo de un HDF5 de la API (`Group/<campo>` o en la raíz)."""
    with h5py.File(path, "r") as f:
        if "Group" in f and field in f["Group"]:
            return np.asarray(f["Group"][field][...])
        return np.asarray(f[field][...])


def halo_frame(
    length: np.ndarray,
    mass: np.ndarray,
    position: np.ndarray,
    velocity: np.ndarray,
    *,
    box_size: float,
    redshift: float,
    min_members: int = 20,
) -> pd.DataFrame:
    """Tabla `halos` a partir de los campos de TNG (convierte unidades).

    Se descartan los grupos con menos de `min_members` partículas, igual que
    en nuestro FoF, para que las funciones de masa sean comparables.
    """
    keep = length >= min_members
    order = np.argsort(-length[keep], kind="stable")
    pos = kpc_to_mpc(position[keep].astype(np.float64))[order]
    pos = np.mod(pos, box_size).astype(np.float32)
    pos[pos >= np.float32(box_size)] = 0.0
    vel = group_velocity_to_peculiar(
        velocity[keep].astype(np.float64), 1.0 / (1.0 + redshift)
    )[order]
    return pd.DataFrame(
        {
            "halo_id": np.arange(order.size, dtype=np.int64),
            "n_particles": length[keep][order].astype(np.int32),
            "mass": gadget_mass_to_msun(mass[keep][order].astype(np.float64)).astype(
                np.float32
            ),
            "x": pos[:, 0],
            "y": pos[:, 1],
            "z": pos[:, 2],
            "vx": vel[:, 0].astype(np.float32),
            "vy": vel[:, 1].astype(np.float32),
            "vz": vel[:, 2].astype(np.float32),
        }
    )


def box_and_particles(meta: dict[str, Any]) -> tuple[float, int]:
    """Lado de la caja en Mpc/h y partículas por lado de una simulación."""
    known = KNOWN_RUNS.get(str(meta.get("name")))
    if "boxsize" in meta:
        box = float(meta["boxsize"]) / 1e3  # la API da ckpc/h
    elif known:
        box = known[0]
    else:
        raise ValueError(f"no se conoce el tamaño de caja de {meta.get('name')}")
    if "num_dm" in meta:
        n_side = round(float(meta["num_dm"]) ** (1 / 3))
    elif known:
        n_side = known[1]
    else:
        raise ValueError(f"no se conoce el número de partículas de {meta.get('name')}")
    return box, n_side


def simulation_row(meta: dict[str, Any]) -> pd.DataFrame:
    """Fila de `simulations` a partir de los metadatos de la API."""
    box, n_side = box_and_particles(meta)
    cosmo = dict(PLANCK2015)
    if "omega_0" in meta:
        cosmo["omega_m"] = float(meta["omega_0"])
    if "hubble" in meta:
        cosmo["h"] = float(meta["hubble"])
    return pd.DataFrame(
        {
            "source": ["tng"],
            "description": [str(meta.get("description", meta.get("name")))[:200]],
            **{k: [v] for k, v in cosmo.items()},
            "seed": [None],
            "n_particles": [n_side],
            "box_size": [box],
            "code_version": ["AREPO"],
            "git_commit": [None],
        }
    )


def ingest_tng(
    lake_root: str | Path,
    *,
    simulation: str = "TNG100-1-Dark",
    snapshot: int = 99,
    redshift: float = 0.0,
    raw_dir: str | Path = "data/raw/tng",
    client: TNGClient | None = None,
) -> str:
    """Descarga el catálogo de grupos de una simulación de TNG y lo carga.

    Returns
    -------
    str
        El `simulation_id` en el lago (`tng-<simulación>`).
    """
    client = client or TNGClient(load_api_key())
    meta = client.simulation(simulation)
    meta.setdefault("name", simulation)
    box, _ = box_and_particles(meta)
    fields = {}
    for name in GROUP_FIELDS:
        path = client.download_group_field(simulation, snapshot, name, raw_dir)
        fields[name] = read_group_field(path, name)
    sim_id = f"tng-{simulation}"
    lake = Lake(lake_root)
    lake.write("simulations", simulation_row(meta), simulation_id=sim_id)
    lake.write(
        "halos",
        halo_frame(
            fields["GroupLen"],
            fields["GroupMass"],
            fields["GroupPos"],
            fields["GroupVel"],
            box_size=box,
            redshift=redshift,
        ),
        box_size=box,
        simulation_id=sim_id,
        redshift=redshift,
    )
    logger.info("%s: catálogo cargado como %s", simulation, sim_id)
    return sim_id
