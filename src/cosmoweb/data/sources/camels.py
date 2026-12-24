r"""Ingesta de mapas 2D de CAMELS (CAMELS Multifield Dataset, CMD).

CMD guarda, por campo físico, un único `.npy` con 15 000 mapas de 256×256
píxeles en float32 (unos 3,7 GB). Descargarlo entero para practicar es
innecesario. Un `.npy` es una cabecera seguida de los datos en orden, así que
el mapa `i` empieza en el byte `cabecera + i·256·256·4`: con una petición
HTTP Range se descargan solo los primeros `n` mapas.

Cada simulación del hipercubo latino (LH) aporta 15 mapas (5 cortes en cada
uno de los 3 ejes), así que el mapa `i` es de la simulación `i // 15`, cuyos
parámetros están en la fila `i // 15` de `params_LH_<suite>.txt`.

Los parámetros son $\Omega_m$, $\sigma_8$ y cuatro de astrofísica
(supernovas y AGN): `A_SN1, A_AGN1, A_SN2, A_AGN2`.
"""

import io
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from numpy.lib import format as npy_format
from numpy.typing import NDArray

from cosmoweb.data.lake import Lake
from cosmoweb.data.sources.http import (
    download,
    fetch_range,
    is_complete,
    write_manifest,
)

logger = logging.getLogger(__name__)

BASE_URL = (
    "https://users.flatironinstitute.org/~fvillaescusa/priv/"
    "DEPnzxoWlaTQ6CjrXqsm0vYi8L7Jy/CMD/2D_maps/data"
)
"""Raíz pública por HTTP de los mapas 2D de CMD (una carpeta por suite)."""

FIELDS = (
    "Mcdm", "Mgas", "Mstar", "Mtot", "Vcdm", "Vgas", "T", "Z", "P", "HI", "ne",
    "B", "MgFe",
)  # fmt: skip
SUITES = ("IllustrisTNG", "SIMBA", "Astrid")
PARAM_NAMES = ("omega_m", "sigma8", "a_sn1", "a_agn1", "a_sn2", "a_agn2")
MAPS_PER_SIMULATION = 15
HEADER_PROBE_BYTES = 1024
"""Bytes que se leen para analizar la cabecera del `.npy` (mide 128 o 256)."""


def maps_url(field: str, suite: str = "IllustrisTNG", z: float = 0.0) -> str:
    """URL del `.npy` con todos los mapas LH de un campo."""
    if field not in FIELDS:
        raise ValueError(f"campo desconocido {field!r}; opciones: {FIELDS}")
    if suite not in SUITES:
        raise ValueError(f"suite desconocida {suite!r}; opciones: {SUITES}")
    return f"{BASE_URL}/{suite}/Maps_{field}_{suite}_LH_z={z:.2f}.npy"


def params_url(suite: str = "IllustrisTNG") -> str:
    """URL del fichero de parámetros del hipercubo latino de una suite."""
    return f"{BASE_URL}/{suite}/params_LH_{suite}.txt"


def parse_params(text: str, suite: str = "IllustrisTNG") -> pd.DataFrame:
    """Tabla `camels_params` a partir del texto de `params_LH_<suite>.txt`.

    El fichero no tiene cabecera: una fila por simulación con 6 números
    separados por espacios.
    """
    values = np.loadtxt(io.StringIO(text), ndmin=2)
    if values.shape[1] != len(PARAM_NAMES):
        raise ValueError(
            f"se esperaban {len(PARAM_NAMES)} columnas y hay {values.shape[1]}"
        )
    frame = pd.DataFrame(values, columns=list(PARAM_NAMES))
    frame.insert(0, "sim_index", np.arange(len(frame), dtype=np.int32))
    frame.insert(0, "suite", suite)
    return frame


@dataclass(frozen=True)
class NpyLayout:
    """Dónde están los datos dentro de un `.npy`."""

    shape: tuple[int, ...]
    dtype: np.dtype
    header_bytes: int

    @property
    def item_bytes(self) -> int:
        """Bytes de un elemento del primer eje (un mapa)."""
        return int(np.prod(self.shape[1:])) * self.dtype.itemsize


def parse_npy_header(head: bytes) -> NpyLayout:
    """Forma, tipo y tamaño de cabecera de un `.npy` a partir de sus primeros bytes."""
    f = io.BytesIO(head)
    major, _ = npy_format.read_magic(f)
    if major == 1:
        shape, fortran, dtype = npy_format.read_array_header_1_0(f)
    else:
        shape, fortran, dtype = npy_format.read_array_header_2_0(f)
    if fortran:
        raise ValueError("el .npy está en orden Fortran: no se puede trocear")
    return NpyLayout(shape=shape, dtype=dtype, header_bytes=f.tell())


def fetch_maps(
    session: requests.Session,
    field: str,
    n_maps: int,
    dest_dir: str | Path,
    *,
    suite: str = "IllustrisTNG",
    z: float = 0.0,
    force: bool = False,
) -> Path:
    """Descarga los primeros `n_maps` mapas de un campo a un `.npy` propio.

    Returns
    -------
    Path
        El `.npy` con forma (n_maps, 256, 256), con su manifiesto al lado.
    """
    url = maps_url(field, suite, z)
    dest = Path(dest_dir) / f"Maps_{field}_{suite}_LH_z={z:.2f}_first{n_maps}.npy"
    if not force and is_complete(dest):
        logger.info("%s ya está descargado: se omite", dest.name)
        return dest
    layout = parse_npy_header(fetch_range(session, url, 0, HEADER_PROBE_BYTES))
    if n_maps < 1 or n_maps > layout.shape[0]:
        raise ValueError(f"n_maps debe estar entre 1 y {layout.shape[0]}")
    data = fetch_range(session, url, layout.header_bytes, n_maps * layout.item_bytes)
    maps = np.frombuffer(data, dtype=layout.dtype).reshape(n_maps, *layout.shape[1:])
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with part.open("wb") as f:
        np.save(f, maps)
    part.replace(dest)
    write_manifest(
        dest,
        url,
        {
            "byte_range": [layout.header_bytes, layout.header_bytes + len(data) - 1],
            "source_shape": list(layout.shape),
            "n_maps": n_maps,
        },
    )
    return dest


def fetch_params(
    session: requests.Session,
    dest_dir: str | Path,
    *,
    suite: str = "IllustrisTNG",
    force: bool = False,
) -> Path:
    """Descarga `params_LH_<suite>.txt` (unos 47 kB)."""
    dest = Path(dest_dir) / f"params_LH_{suite}.txt"
    download(session, params_url(suite), dest, max_bytes=1 << 20, force=force)
    return dest


def maps_table(
    n_maps: int, field: str, suite: str = "IllustrisTNG", z: float = 0.0
) -> pd.DataFrame:
    """Filas de `camels_maps`: a qué simulación pertenece cada mapa."""
    index = np.arange(n_maps, dtype=np.int32)
    return pd.DataFrame(
        {
            "map_index": index,
            "sim_index": index // MAPS_PER_SIMULATION,
            "field": field,
            "suite": suite,
            "redshift": z,
        }
    )


def write_zarr(maps: NDArray[np.float32], store: str | Path, field: str) -> None:
    """Guarda los mapas en un almacén Zarr, un array por campo.

    Zarr guarda el array troceado (*chunks*) y comprimido, y se puede leer
    un mapa sin leer los demás: es el formato natural para entrenar una red
    con lotes de mapas (módulo 7). Un chunk por mapa.
    """
    import zarr

    root = zarr.open_group(str(store), mode="a")
    array = root.create_array(
        field,
        shape=maps.shape,
        chunks=(1, *maps.shape[1:]),
        dtype=maps.dtype,
        overwrite=True,
    )
    array[...] = maps
    array.attrs["description"] = f"Mapas 2D de CAMELS CMD, campo {field}"


def ingest_camels(
    session: requests.Session,
    lake_root: str | Path,
    *,
    field: str = "Mcdm",
    n_maps: int = 150,
    suite: str = "IllustrisTNG",
    z: float = 0.0,
    raw_dir: str | Path = "data/raw/camels",
    zarr_store: str | Path = "data/processed/camels/maps.zarr",
    force: bool = False,
) -> dict[str, Path]:
    """Ingesta completa: descarga (raw) → Zarr (processed) → tablas del lago.

    Returns
    -------
    dict
        Rutas de los ficheros producidos.
    """
    params_file = fetch_params(session, raw_dir, suite=suite, force=force)
    maps_file = fetch_maps(
        session, field, n_maps, raw_dir, suite=suite, z=z, force=force
    )
    maps = np.load(maps_file)
    write_zarr(maps, zarr_store, field)
    lake = Lake(lake_root)
    params = parse_params(params_file.read_text(), suite)
    lake.write("camels_params", params, suite=suite)
    lake.write(
        "camels_maps",
        maps_table(n_maps, field, suite, z),
        suite=suite,
        field=field,
        redshift=z,
    )
    return {"params": params_file, "maps": maps_file, "zarr": Path(zarr_store)}
