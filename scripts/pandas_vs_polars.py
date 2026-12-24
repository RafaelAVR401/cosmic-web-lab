"""La misma agregación con pandas, polars y DuckDB, para comparar.

Calcula, para cada catálogo de halos del lago (simulación y redshift), el
número de halos y la masa media por bin de log10(M), y comprueba que las tres
herramientas dan el mismo resultado.

- **pandas** carga todo en memoria y agrupa con `groupby`.
- **polars** con `scan_parquet` construye un plan perezoso (*lazy*): no lee
  nada hasta `collect()`, solo lee las columnas necesarias y paraleliza.
- **DuckDB** hace lo mismo desde SQL.

Uso:

    uv run python scripts/pandas_vs_polars.py --lake data/lake
"""

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from cosmoweb.data import Lake

BIN = 0.2


def with_pandas(root: Path) -> pd.DataFrame:
    """Agregación con pandas: lee todos los ficheros y agrupa en memoria."""
    # pyarrow reconoce las carpetas hive y las convierte en columnas.
    frame = pd.read_parquet(
        root / "halos", columns=["simulation_id", "redshift", "mass"]
    )
    frame["simulation_id"] = frame["simulation_id"].astype(str)
    frame["redshift"] = frame["redshift"].astype(float)
    frame["log_m"] = np.floor(np.log10(frame["mass"]) / BIN) * BIN
    return (
        frame.groupby(["simulation_id", "redshift", "log_m"], as_index=False)
        .agg(n=("mass", "size"), mass_mean=("mass", "mean"))
        .sort_values(["simulation_id", "redshift", "log_m"], ignore_index=True)
    )


def with_polars(root: Path) -> pd.DataFrame:
    """Agregación con polars en modo perezoso."""
    plan = (
        pl.scan_parquet(
            root / "halos" / "**" / "*.parquet",
            hive_partitioning=True,
            hive_schema={"simulation_id": pl.String, "redshift": pl.Float64},
        )
        .with_columns(
            log_m=(pl.col("mass").log10() / BIN).floor() * BIN,
        )
        .group_by("simulation_id", "redshift", "log_m")
        .agg(n=pl.len(), mass_mean=pl.col("mass").mean())
        .sort("simulation_id", "redshift", "log_m")
    )
    result = plan.collect().to_pandas()
    result["n"] = result["n"].astype("int64")
    return result


def with_duckdb(root: Path) -> pd.DataFrame:
    """Agregación en SQL con DuckDB."""
    return Lake(root).query(
        f"""
        SELECT simulation_id, redshift,
               floor(log10(mass) / {BIN}) * {BIN} AS log_m,
               count(*) AS n, avg(mass) AS mass_mean
        FROM halos
        GROUP BY ALL
        ORDER BY simulation_id, redshift, log_m
        """
    )


def timed(name: str, func: Callable[[Path], pd.DataFrame], root: Path) -> pd.DataFrame:
    """Ejecuta `func` tres veces y muestra el mejor tiempo."""
    best = np.inf
    for _ in range(3):
        start = time.perf_counter()
        result = func(root)
        best = min(best, time.perf_counter() - start)
    print(f"{name:7s} {1e3 * best:8.1f} ms  ({len(result)} filas)")
    return result


def main() -> None:
    """Punto de entrada del script."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lake", type=Path, default=Path("data/lake"))
    args = parser.parse_args()
    results = {
        "pandas": timed("pandas", with_pandas, args.lake),
        "polars": timed("polars", with_polars, args.lake),
        "duckdb": timed("duckdb", with_duckdb, args.lake),
    }
    reference = results["pandas"]
    for name, result in results.items():
        pd.testing.assert_frame_equal(
            reference, result, check_dtype=False, check_exact=False, rtol=1e-6
        )
        print(f"{name}: mismo resultado que pandas")


if __name__ == "__main__":
    main()
