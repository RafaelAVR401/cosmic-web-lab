"""Esquemas del data lake: tipos, unidades y reglas de validación.

Cada tabla tiene tres descripciones que deben coincidir:

- `ARROW_SCHEMAS`: los tipos con los que se escribe el Parquet. Cada campo
  lleva su unidad en los metadatos (`unit`), así que el fichero se
  autodescribe: quien lo abra con cualquier herramienta ve las unidades.
- `UNITS`: la unidad de cada columna. "1" significa adimensional y "-" que la
  columna es un identificador o un texto sin unidad.
- `dataframe_schema(...)`: las reglas de validación (pandera) que se aplican
  antes de escribir: tipos, nulos, masas positivas, posiciones dentro de la
  caja, etc.

Las columnas de partición (`simulation_id`, `redshift`) no se guardan dentro
de los ficheros: van en la ruta (`halos/simulation_id=.../redshift=0.00/`).
DuckDB las reconstruye al leer con `hive_partitioning`.
"""

from typing import Final

import pandera.pandas as pa
import pyarrow as pa_arrow

SCHEMA_VERSION: Final[str] = "1"

TABLES: Final[tuple[str, ...]] = (
    "simulations",
    "snapshots",
    "halos",
    "power_spectra",
    "camels_params",
    "camels_maps",
)

PARTITIONS: Final[dict[str, tuple[str, ...]]] = {
    "simulations": ("simulation_id",),
    "snapshots": ("simulation_id",),
    "halos": ("simulation_id", "redshift"),
    "power_spectra": ("simulation_id", "redshift"),
    "camels_params": ("suite",),
    "camels_maps": ("suite", "field", "redshift"),
}
"""Columnas de partición de cada tabla, en el orden de las carpetas."""

UNITS: Final[dict[str, dict[str, str]]] = {
    "simulations": {
        "simulation_id": "-",
        "source": "-",
        "description": "-",
        "omega_m": "1",
        "omega_b": "1",
        "h": "1",
        "n_s": "1",
        "sigma8": "1",
        "seed": "-",
        "n_particles": "1",
        "box_size": "Mpc/h",
        "code_version": "-",
        "git_commit": "-",
    },
    "snapshots": {
        "simulation_id": "-",
        "a": "1",
        "redshift": "1",
        "path": "-",
    },
    "halos": {
        "simulation_id": "-",
        "redshift": "1",
        "halo_id": "-",
        "n_particles": "1",
        "mass": "Msun/h",
        "x": "Mpc/h",
        "y": "Mpc/h",
        "z": "Mpc/h",
        "vx": "km/s",
        "vy": "km/s",
        "vz": "km/s",
    },
    "power_spectra": {
        "simulation_id": "-",
        "redshift": "1",
        "k": "h/Mpc",
        "power": "(Mpc/h)^3",
        "n_modes": "1",
    },
    "camels_params": {
        "suite": "-",
        "sim_index": "-",
        "omega_m": "1",
        "sigma8": "1",
        "a_sn1": "1",
        "a_agn1": "1",
        "a_sn2": "1",
        "a_agn2": "1",
    },
    "camels_maps": {
        "map_index": "-",
        "sim_index": "-",
        "field": "-",
        "suite": "-",
        "redshift": "1",
    },
}

_TYPES: Final[dict[str, dict[str, pa_arrow.DataType]]] = {
    "simulations": {
        "simulation_id": pa_arrow.string(),
        "source": pa_arrow.string(),
        "description": pa_arrow.string(),
        "omega_m": pa_arrow.float64(),
        "omega_b": pa_arrow.float64(),
        "h": pa_arrow.float64(),
        "n_s": pa_arrow.float64(),
        "sigma8": pa_arrow.float64(),
        "seed": pa_arrow.int64(),
        "n_particles": pa_arrow.int64(),
        "box_size": pa_arrow.float64(),
        "code_version": pa_arrow.string(),
        "git_commit": pa_arrow.string(),
    },
    "snapshots": {
        "simulation_id": pa_arrow.string(),
        "a": pa_arrow.float64(),
        "redshift": pa_arrow.float64(),
        "path": pa_arrow.string(),
    },
    "halos": {
        "simulation_id": pa_arrow.string(),
        "redshift": pa_arrow.float64(),
        "halo_id": pa_arrow.int64(),
        "n_particles": pa_arrow.int32(),
        "mass": pa_arrow.float32(),
        "x": pa_arrow.float32(),
        "y": pa_arrow.float32(),
        "z": pa_arrow.float32(),
        "vx": pa_arrow.float32(),
        "vy": pa_arrow.float32(),
        "vz": pa_arrow.float32(),
    },
    "power_spectra": {
        "simulation_id": pa_arrow.string(),
        "redshift": pa_arrow.float64(),
        "k": pa_arrow.float64(),
        "power": pa_arrow.float64(),
        "n_modes": pa_arrow.int64(),
    },
    "camels_params": {
        "suite": pa_arrow.string(),
        "sim_index": pa_arrow.int32(),
        "omega_m": pa_arrow.float64(),
        "sigma8": pa_arrow.float64(),
        "a_sn1": pa_arrow.float64(),
        "a_agn1": pa_arrow.float64(),
        "a_sn2": pa_arrow.float64(),
        "a_agn2": pa_arrow.float64(),
    },
    "camels_maps": {
        "map_index": pa_arrow.int32(),
        "sim_index": pa_arrow.int32(),
        "field": pa_arrow.string(),
        "suite": pa_arrow.string(),
        "redshift": pa_arrow.float64(),
    },
}

NULLABLE: Final[dict[str, set[str]]] = {
    "simulations": {"seed", "git_commit", "description"},
    "power_spectra": {"n_modes"},
}
"""Columnas que admiten nulos (por ejemplo, TNG no tiene semilla y los P(k)
de Quijote no traen el número de modos)."""


def arrow_schema(table: str, *, with_partitions: bool = False) -> pa_arrow.Schema:
    """Esquema Arrow de una tabla, con la unidad de cada columna en sus metadatos.

    Parameters
    ----------
    table : str
        Nombre de la tabla.
    with_partitions : bool, optional
        Si es False (lo que se escribe en disco), omite las columnas de
        partición.
    """
    skip = () if with_partitions else PARTITIONS[table]
    fields = [
        pa_arrow.field(
            name,
            dtype,
            nullable=name in NULLABLE.get(table, set()),
            metadata={"unit": UNITS[table][name]},
        )
        for name, dtype in _TYPES[table].items()
        if name not in skip
    ]
    return pa_arrow.schema(
        fields, metadata={"table": table, "schema_version": SCHEMA_VERSION}
    )


def _finite(series):  # type: ignore[no-untyped-def]
    return series.notna() & ~series.isin([float("inf"), float("-inf")])


def dataframe_schema(table: str, box_size: float | None = None) -> pa.DataFrameSchema:
    """Reglas de validación (pandera) de una tabla.

    Parameters
    ----------
    table : str
        Nombre de la tabla.
    box_size : float, optional
        Lado de la caja, para comprobar que las posiciones de los halos están
        en [0, L). Obligatorio para "halos".
    """
    positive = [pa.Check.gt(0)]
    if table == "simulations":
        columns = {
            "simulation_id": pa.Column(str, pa.Check.str_matches(r"^[a-z]+-[\w.-]+$")),
            "source": pa.Column(
                str, pa.Check.isin(["cosmoweb", "cosmoweb-ensemble", "quijote", "tng"])
            ),
            "description": pa.Column(str, nullable=True),
            "omega_m": pa.Column(float, pa.Check.in_range(0.0, 1.0)),
            "omega_b": pa.Column(float, pa.Check.in_range(0.0, 1.0)),
            "h": pa.Column(float, pa.Check.in_range(0.3, 1.2)),
            "n_s": pa.Column(float, pa.Check.in_range(0.5, 1.5)),
            "sigma8": pa.Column(float, positive),
            "seed": pa.Column("Int64", nullable=True),
            "n_particles": pa.Column(int, positive),
            "box_size": pa.Column(float, positive),
            "code_version": pa.Column(str),
            "git_commit": pa.Column(str, nullable=True),
        }
    elif table == "snapshots":
        columns = {
            "simulation_id": pa.Column(str),
            "a": pa.Column(float, pa.Check.in_range(0.0, 1.0, include_min=False)),
            "redshift": pa.Column(float, pa.Check.ge(0)),
            "path": pa.Column(str),
        }
    elif table == "halos":
        if box_size is None:
            raise ValueError("la tabla halos necesita box_size para validar")
        inside = [pa.Check.ge(0), pa.Check.lt(box_size)]
        finite = [pa.Check(_finite, error="valores no finitos")]
        columns = {
            "simulation_id": pa.Column(str),
            "redshift": pa.Column(float, pa.Check.ge(0)),
            "halo_id": pa.Column(int, pa.Check.ge(0), unique=True),
            "n_particles": pa.Column(int, pa.Check.ge(1)),
            "mass": pa.Column(float, positive + finite),
            **{axis: pa.Column(float, inside) for axis in ("x", "y", "z")},
            **{axis: pa.Column(float, finite) for axis in ("vx", "vy", "vz")},
        }
    elif table == "power_spectra":
        columns = {
            "simulation_id": pa.Column(str),
            "redshift": pa.Column(float, pa.Check.ge(0)),
            "k": pa.Column(float, positive),
            "power": pa.Column(float, pa.Check(_finite, error="valores no finitos")),
            "n_modes": pa.Column("Int64", pa.Check.ge(1), nullable=True),
        }
    elif table == "camels_params":
        columns = {
            "suite": pa.Column(str),
            "sim_index": pa.Column(int, pa.Check.ge(0), unique=True),
            **{
                name: pa.Column(float, positive)
                for name in ("omega_m", "sigma8", "a_sn1", "a_agn1", "a_sn2", "a_agn2")
            },
        }
    elif table == "camels_maps":
        columns = {
            "map_index": pa.Column(int, pa.Check.ge(0), unique=True),
            "sim_index": pa.Column(int, pa.Check.ge(0)),
            "field": pa.Column(str),
            "suite": pa.Column(str),
            "redshift": pa.Column(float, pa.Check.ge(0)),
        }
    else:
        raise ValueError(f"tabla desconocida: {table!r}")
    return pa.DataFrameSchema(columns, strict=True, coerce=True, name=table)
