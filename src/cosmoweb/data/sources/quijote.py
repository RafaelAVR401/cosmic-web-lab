"""Ingesta de catálogos de halos y espectros de potencias de Quijote.

Quijote no se descarga por HTTP: sus datos están en Globus (una red de
transferencia de ficheros científicos). Por eso este módulo se divide en dos:

1. `transfer_plan` escribe los comandos de la CLI de Globus que traen solo
   los ficheros pedidos (unos pocos MB por simulación). Se ejecutan a mano,
   tras `globus login`.
2. El resto lee esos ficheros ya descargados y los carga en el lago.

Formatos (ver Pylians, `readfof.py`):

- **P(k)**: `Pk/matter/fiducial/<i>/Pk_m_z=<z>.txt`, dos columnas: k en h/Mpc
  y P en (Mpc/h)³.
- **Halos FoF**: `Halos/FoF/fiducial/<i>/groups_<snap>/group_tab_<snap>.<n>`,
  binarios de Gadget. Cabecera de 24 bytes y, después, un array por
  propiedad. Posiciones en kpc/h, masas en 10¹⁰ M☉/h y velocidades que hay
  que multiplicar por (1 + z) para tener velocidades peculiares en km/s.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from cosmoweb.data.lake import Lake
from cosmoweb.data.sources.http import write_manifest
from cosmoweb.data.units import (
    gadget_mass_to_msun,
    group_velocity_to_peculiar,
    kpc_to_mpc,
)

GLOBUS_COLLECTION = "c42757fe-d570-11e9-98e2-0a63aa6b37da"
"""Identificador de la colección de Quijote en Globus."""

BOX_SIZE = 1000.0
"""Lado de la caja de las simulaciones de Quijote, en Mpc/h."""

N_PARTICLES = 512
"""Partículas por lado de la cosmología fiducial."""

FIDUCIAL = {"omega_m": 0.3175, "omega_b": 0.049, "h": 0.6711, "n_s": 0.9624,
            "sigma8": 0.834}  # fmt: skip
"""Cosmología fiducial de Quijote."""

SNAPNUM = {0.0: 4, 0.5: 3, 1.0: 2, 2.0: 1, 3.0: 0}
"""Número de snapshot de cada redshift."""

HEADER = np.dtype(
    [
        ("n_groups", "<i4"),
        ("tot_n_groups", "<i4"),
        ("n_ids", "<i4"),
        ("tot_n_ids", "<u8"),
        ("n_files", "<u4"),
    ]
)
"""Cabecera de un `group_tab` (24 bytes, sin relleno)."""

_BYTES_PER_GROUP = (84, 88)
"""Sin SFR (84 bytes por grupo) o con SFR (88)."""


def simulation_id(realization: int) -> str:
    """Identificador en el lago de una realización fiducial."""
    return f"quijote-fid-{realization}"


def _remote_paths(realization: int, redshifts: tuple[float, ...]) -> list[str]:
    paths = []
    for z in redshifts:
        snap = SNAPNUM[z]
        paths.append(f"Pk/matter/fiducial/{realization}/Pk_m_z={z:g}.txt")
        paths.append(
            f"Halos/FoF/fiducial/{realization}/groups_{snap:03d}/group_tab_{snap:03d}.0"
        )
    return paths


def transfer_plan(
    realizations: range | list[int],
    destination_collection: str,
    destination_dir: str,
    redshifts: tuple[float, ...] = (0.0,),
) -> str:
    """Comandos de Globus para traer los P(k) y halos de unas realizaciones.

    Parameters
    ----------
    realizations : iterable of int
        Realizaciones fiduciales (0 a 14 999).
    destination_collection : str
        Tu colección de Globus (la de Globus Connect Personal en tu equipo).
    destination_dir : str
        Carpeta de destino dentro de esa colección.
    redshifts : tuple of float
        Redshifts (de `SNAPNUM`).

    Returns
    -------
    str
        Un script de shell: un fichero de lote y la orden `globus transfer`.
    """
    unknown = [z for z in redshifts if z not in SNAPNUM]
    if unknown:
        raise ValueError(f"redshifts sin snapshot en Quijote: {unknown}")
    lines = [f"{p} {p}" for i in realizations for p in _remote_paths(i, redshifts)]
    batch = "\n".join(lines)
    return (
        "# 1. Inicia sesión y comprueba las rutas (pueden cambiar):\n"
        "globus login\n"
        f"globus ls {GLOBUS_COLLECTION}:/Halos/FoF/fiducial/0/\n\n"
        "# 2. Lote de ficheros (origen destino):\n"
        "cat > quijote_batch.txt <<'EOF'\n"
        f"{batch}\nEOF\n\n"
        "# 3. Transferencia:\n"
        f"globus transfer {GLOBUS_COLLECTION}:/ "
        f"{destination_collection}:{destination_dir.rstrip('/')}/ "
        "--batch quijote_batch.txt --label cosmoweb-quijote\n"
    )


@dataclass(frozen=True)
class FoFGroups:
    """Grupos FoF de un `group_tab`, en las unidades del fichero."""

    length: NDArray[np.int32]
    mass: NDArray[np.float32]
    position: NDArray[np.float32]
    velocity: NDArray[np.float32]


def read_group_tab(path: str | Path) -> FoFGroups:
    """Lee un fichero `group_tab_<snap>.<n>` de Gadget (formato de Quijote).

    El número de bytes por grupo depende de si el fichero incluye la tasa de
    formación estelar (SFR). Se deduce del tamaño del fichero, y si no cuadra
    con ninguna de las dos opciones, se rechaza.
    """
    raw = Path(path).read_bytes()
    header = np.frombuffer(raw, dtype=HEADER, count=1)[0]
    n = int(header["n_groups"])
    body = len(raw) - HEADER.itemsize
    if n == 0:
        empty = np.empty(0, np.float32)
        return FoFGroups(
            np.empty(0, np.int32), empty, np.empty((0, 3), np.float32),
            np.empty((0, 3), np.float32),
        )  # fmt: skip
    if body not in tuple(b * n for b in _BYTES_PER_GROUP):
        raise ValueError(
            f"{path}: {body} bytes para {n} grupos; se esperaban "
            f"{_BYTES_PER_GROUP[0] * n} o {_BYTES_PER_GROUP[1] * n}"
        )
    offset = HEADER.itemsize

    def take(dtype: str, count: int) -> NDArray[np.generic]:
        nonlocal offset
        array = np.frombuffer(raw, dtype=dtype, count=count, offset=offset)
        offset += array.nbytes
        return array

    length = take("<i4", n)
    take("<i4", n)  # GroupOffset: no se usa
    mass = take("<f4", n)
    position = take("<f4", 3 * n).reshape(n, 3)
    velocity = take("<f4", 3 * n).reshape(n, 3)
    return FoFGroups(
        length.astype(np.int32),
        mass.astype(np.float32),
        position.astype(np.float32),
        velocity.astype(np.float32),
    )


def halo_frame(groups: FoFGroups, redshift: float) -> pd.DataFrame:
    """Tabla `halos` a partir de los grupos de Quijote (convierte unidades)."""
    pos = kpc_to_mpc(groups.position.astype(np.float64))
    pos = np.mod(pos, BOX_SIZE).astype(np.float32)
    pos[pos >= np.float32(BOX_SIZE)] = 0.0
    vel = group_velocity_to_peculiar(
        groups.velocity.astype(np.float64), 1.0 / (1.0 + redshift)
    )
    order = np.argsort(-groups.length, kind="stable")
    return pd.DataFrame(
        {
            "halo_id": np.arange(len(order), dtype=np.int64),
            "n_particles": groups.length[order],
            "mass": gadget_mass_to_msun(groups.mass[order].astype(np.float64)).astype(
                np.float32
            ),
            "x": pos[order, 0],
            "y": pos[order, 1],
            "z": pos[order, 2],
            "vx": vel[order, 0].astype(np.float32),
            "vy": vel[order, 1].astype(np.float32),
            "vz": vel[order, 2].astype(np.float32),
        }
    )


def read_pk(path: str | Path) -> pd.DataFrame:
    """P(k) de Quijote: columnas k (h/Mpc) y P ((Mpc/h)³)."""
    values = np.loadtxt(path, ndmin=2)
    return pd.DataFrame({"k": values[:, 0], "power": values[:, 1], "n_modes": None})


def simulation_row(realization: int) -> pd.DataFrame:
    """Fila de `simulations` de una realización fiducial."""
    return pd.DataFrame(
        {
            "source": ["quijote"],
            "description": [f"Quijote fiducial, realización {realization}"],
            **{k: [v] for k, v in FIDUCIAL.items()},
            "seed": [None],
            "n_particles": [N_PARTICLES],
            "box_size": [BOX_SIZE],
            "code_version": ["Gadget-III"],
            "git_commit": [None],
        }
    )


def ingest_quijote(
    lake_root: str | Path,
    local_root: str | Path,
    realizations: range | list[int],
    redshifts: tuple[float, ...] = (0.0,),
) -> list[str]:
    """Carga en el lago los ficheros de Quijote ya descargados con Globus.

    Parameters
    ----------
    lake_root : str or Path
        Carpeta del lago.
    local_root : str or Path
        Carpeta donde Globus dejó los ficheros (con la misma estructura de
        carpetas que en el servidor).
    realizations, redshifts
        Lo que se quiere cargar.

    Returns
    -------
    list of str
        Particiones escritas.
    """
    root = Path(local_root)
    lake = Lake(lake_root)
    written = []
    for i in realizations:
        sim_id = simulation_id(i)
        lake.write("simulations", simulation_row(i), simulation_id=sim_id)
        for z in redshifts:
            pk_rel, fof_rel = _remote_paths(i, (z,))
            pk_path, fof_path = root / pk_rel, root / fof_rel
            if not pk_path.exists() or not fof_path.exists():
                raise FileNotFoundError(
                    f"faltan ficheros de la realización {i} a z={z}: "
                    f"{pk_path} o {fof_path}. ¿Se completó la transferencia?"
                )
            for path in (pk_path, fof_path):
                write_manifest(
                    path, f"globus://{GLOBUS_COLLECTION}/{path.relative_to(root)}"
                )
            lake.write(
                "halos",
                halo_frame(read_group_tab(fof_path), z),
                box_size=BOX_SIZE,
                simulation_id=sim_id,
                redshift=z,
            )
            lake.write(
                "power_spectra", read_pk(pk_path), simulation_id=sim_id, redshift=z
            )
            written.append(f"{sim_id} z={z:.2f}")
    return written


def write_group_tab(
    path: str | Path,
    length: NDArray[np.int32],
    mass: NDArray[np.float32],
    position: NDArray[np.float32],
    velocity: NDArray[np.float32],
    *,
    with_sfr: bool = False,
) -> None:
    """Escribe un `group_tab` sintético en el formato de Quijote (para tests)."""
    n = len(length)
    header = np.zeros(1, dtype=HEADER)
    header["n_groups"] = n
    header["tot_n_groups"] = n
    header["n_ids"] = int(np.sum(length))
    header["tot_n_ids"] = int(np.sum(length))
    header["n_files"] = 1
    offsets = np.concatenate([[0], np.cumsum(length)[:-1]]).astype("<i4")
    parts = [
        header.tobytes(),
        np.asarray(length, "<i4").tobytes(),
        offsets.tobytes(),
        np.asarray(mass, "<f4").tobytes(),
        np.asarray(position, "<f4").tobytes(),
        np.asarray(velocity, "<f4").tobytes(),
        np.zeros((n, 6), "<i4").tobytes(),  # GroupTLen
        np.zeros((n, 6), "<f4").tobytes(),  # GroupTMass
    ]
    if with_sfr:
        parts.append(np.zeros(n, "<f4").tobytes())
    Path(path).write_bytes(b"".join(parts))
