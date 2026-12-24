"""El data lake: tablas Parquet particionadas, validadas y consultables con DuckDB.

Estructura en disco (particionado "hive", el que entienden DuckDB, Spark o
pandas):

```text
data/lake/
├── simulations/simulation_id=cw-1a2b3c4d5e/part-0.parquet
├── snapshots/simulation_id=cw-1a2b3c4d5e/part-0.parquet
├── halos/simulation_id=cw-1a2b3c4d5e/redshift=0.00/part-0.parquet
├── power_spectra/simulation_id=cw-1a2b3c4d5e/redshift=0.00/part-0.parquet
├── camels_params/part-0.parquet
└── camels_maps/part-0.parquet
```

Escribir es idempotente: cada escritura sustituye su partición entera, así
que repetir una etapa del ETL no duplica filas. La escritura es atómica:
primero se escribe en una carpeta temporal y después se renombra.

Leer no carga nada en memoria: `connect()` crea vistas de DuckDB sobre los
ficheros y DuckDB solo lee las columnas y particiones que pide cada consulta.
"""

import shutil
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cosmoweb.data.schemas import (
    PARTITIONS,
    TABLES,
    UNITS,
    arrow_schema,
    dataframe_schema,
)

PART_FILE = "part-0.parquet"


def format_partition_value(name: str, value: object) -> str:
    """Texto de una partición en la ruta: el redshift siempre con 2 decimales."""
    if name == "redshift":
        return f"{float(value):.2f}"  # type: ignore[arg-type]
    return str(value)


class Lake:
    """Un data lake en una carpeta.

    Parameters
    ----------
    root : str or Path
        Carpeta raíz del lago, por ejemplo `data/lake`.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def partition_dir(self, table: str, **values: object) -> Path:
        """Carpeta de una partición, por ejemplo halos/simulation_id=x/redshift=0.00."""
        if table not in TABLES:
            raise ValueError(f"tabla desconocida: {table!r}")
        names = PARTITIONS[table]
        if set(values) != set(names):
            raise ValueError(f"la tabla {table} se particiona por {names}")
        path = self.root / table
        for name in names:
            path = path / f"{name}={format_partition_value(name, values[name])}"
        return path

    def write(
        self,
        table: str,
        frame: pd.DataFrame,
        *,
        box_size: float | None = None,
        **partition: object,
    ) -> Path:
        """Valida y escribe una partición entera, sustituyendo la anterior.

        Parameters
        ----------
        table : str
            Nombre de la tabla.
        frame : DataFrame
            Filas de la partición. Debe incluir las columnas de partición con
            el valor de `partition` (se comprueba) o no incluirlas (se añaden).
        box_size : float, optional
            Lado de la caja, para validar las posiciones de los halos.
        **partition
            Valor de cada columna de partición.

        Returns
        -------
        Path
            Ruta del fichero escrito.
        """
        frame = frame.copy()
        for name, value in partition.items():
            if name in frame and not (frame[name] == value).all():
                raise ValueError(f"la columna {name} no coincide con la partición")
            frame[name] = value
        full = arrow_schema(table, with_partitions=True)
        frame = frame[full.names]
        # Primero se convierte a los tipos de disco (por ejemplo, float32) y
        # se valida después: así se valida lo que de verdad se guarda.
        arrow_table = pa.Table.from_pandas(frame, schema=full, preserve_index=False)
        dataframe_schema(table, box_size=box_size).validate(
            arrow_table.to_pandas(), lazy=True
        )
        on_disk = arrow_table.drop_columns(list(PARTITIONS[table])).cast(
            arrow_schema(table)
        )

        target = self.partition_dir(table, **partition)
        tmp = target.parent / f".tmp-{target.name}-{uuid.uuid4().hex[:8]}"
        tmp.mkdir(parents=True)
        pq.write_table(on_disk, tmp / PART_FILE, compression="zstd")
        if target.exists():
            shutil.rmtree(target)
        tmp.rename(target)
        return target / PART_FILE

    def has_partition(self, table: str, **partition: object) -> bool:
        """True si la partición ya existe."""
        return (self.partition_dir(table, **partition) / PART_FILE).exists()

    def tables(self) -> list[str]:
        """Tablas que tienen al menos un fichero."""
        return [t for t in TABLES if any((self.root / t).rglob("*.parquet"))]

    def connect(self, database: str = ":memory:") -> duckdb.DuckDBPyConnection:
        """Conexión de DuckDB con una vista por tabla.

        Las vistas leen los Parquet directamente (`read_parquet`): no se
        carga nada hasta que una consulta lo pide, y DuckDB solo lee las
        columnas y particiones necesarias.
        """
        con = duckdb.connect(database)
        for table in self.tables():
            pattern = (self.root / table / "**" / "*.parquet").as_posix()
            partitions = PARTITIONS[table]
            if partitions:
                types = {
                    name: "DOUBLE" if name == "redshift" else "VARCHAR"
                    for name in partitions
                }
                types_sql = ", ".join(f"'{k}': '{v}'" for k, v in types.items())
                source = (
                    f"read_parquet('{pattern}', hive_partitioning = true, "
                    f"hive_types = {{{types_sql}}})"
                )
            else:
                source = f"read_parquet('{pattern}')"
            con.execute(f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM {source}")
        return con

    def query(self, sql: str) -> pd.DataFrame:
        """Ejecuta una consulta SQL y devuelve el resultado como DataFrame."""
        with self.connect() as con:
            return con.execute(sql).df()


def check_units(path: str | Path) -> list[str]:
    """Problemas de unidades de un fichero Parquet del lago (lista vacía si ninguno).

    Comprueba que el fichero declara su tabla y que cada columna lleva la
    unidad que dice `UNITS`.
    """
    schema = pq.read_schema(path)
    meta = schema.metadata or {}
    table = meta.get(b"table", b"").decode()
    if table not in UNITS:
        return [f"{path}: no declara una tabla conocida"]
    problems = []
    for field in schema:
        unit = (field.metadata or {}).get(b"unit", b"").decode()
        expected = UNITS[table].get(field.name)
        if expected is None:
            problems.append(f"{path}: columna inesperada {field.name}")
        elif unit != expected:
            problems.append(
                f"{path}: {field.name} declara '{unit}', se esperaba '{expected}'"
            )
    return problems


def validate_lake(root: str | Path) -> list[str]:
    """Valida todo el lago: unidades de cada fichero y contenido de cada tabla.

    Returns
    -------
    list of str
        Problemas encontrados (vacía si todo está bien).
    """
    lake = Lake(root)
    problems: list[str] = []
    for path in sorted(lake.root.rglob("*.parquet")):
        problems += check_units(path)
    if problems:
        return problems
    with lake.connect() as con:
        tables = lake.tables()
        boxes: dict[str, float] = {}
        if "simulations" in tables:
            boxes = dict(
                con.execute(
                    "SELECT simulation_id, box_size FROM simulations"
                ).fetchall()
            )
        for table in tables:
            frame = con.execute(f"SELECT * FROM {table}").df()
            # Las claves (halo_id, map_index...) son únicas dentro de cada
            # partición, no en toda la tabla: se valida partición a partición.
            keys = list(PARTITIONS[table])
            groups: Iterable[tuple[Any, pd.DataFrame]] = (
                frame.groupby(keys) if keys else [((), frame)]
            )
            for key, part in groups:
                sim = str(key[0]) if table == "halos" else None
                box = boxes.get(sim) if sim is not None else None
                if table == "halos" and box is None:
                    problems.append(f"halos de {sim}: la simulación no está registrada")
                    continue
                try:
                    dataframe_schema(table, box_size=box).validate(part, lazy=True)
                except Exception as error:  # noqa: BLE001 - se informa del error
                    where = ", ".join(map(str, key)) if keys else "todas"
                    problems.append(f"{table} ({where}): {error}")
    return problems
