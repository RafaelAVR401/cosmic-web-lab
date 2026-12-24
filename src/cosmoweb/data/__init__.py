"""Ingeniería de datos: esquemas, data lake en Parquet, ETL e ingesta."""

from cosmoweb.data.lake import Lake, validate_lake
from cosmoweb.data.schemas import PARTITIONS, TABLES, UNITS

__all__ = ["PARTITIONS", "TABLES", "UNITS", "Lake", "validate_lake"]
