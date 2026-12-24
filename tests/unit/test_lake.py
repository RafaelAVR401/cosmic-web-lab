"""Tests del esquema, del data lake en Parquet y de su validación."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from pandera.errors import SchemaErrors

from cosmoweb.data import Lake, validate_lake
from cosmoweb.data.lake import check_units
from cosmoweb.data.schemas import TABLES, UNITS, arrow_schema, dataframe_schema

BOX = 100.0


def simulation_frame(**overrides: object) -> pd.DataFrame:
    row = {
        "source": "cosmoweb",
        "description": "prueba",
        "omega_m": 0.3175,
        "omega_b": 0.049,
        "h": 0.6711,
        "n_s": 0.9624,
        "sigma8": 0.834,
        "seed": 42,
        "n_particles": 32,
        "box_size": BOX,
        "code_version": "0.1.0",
        "git_commit": None,
    } | overrides
    return pd.DataFrame({k: [v] for k, v in row.items()})


def halo_frame(n: int = 5, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "halo_id": np.arange(n),
            "n_particles": np.arange(n, 0, -1) * 20,
            "mass": np.arange(n, 0, -1) * 1e13,
            "x": rng.uniform(0, BOX, n),
            "y": rng.uniform(0, BOX, n),
            "z": rng.uniform(0, BOX, n),
            "vx": rng.normal(0, 300, n),
            "vy": rng.normal(0, 300, n),
            "vz": rng.normal(0, 300, n),
        }
    )


@pytest.fixture
def lake(tmp_path: Path) -> Lake:
    lake = Lake(tmp_path / "lake")
    lake.write("simulations", simulation_frame(), simulation_id="cw-abc")
    lake.write(
        "halos", halo_frame(), box_size=BOX, simulation_id="cw-abc", redshift=0.0
    )
    lake.write(
        "halos", halo_frame(3, 1), box_size=BOX, simulation_id="cw-abc", redshift=1.0
    )
    return lake


def test_todas_las_tablas_tienen_unidades_y_tipos() -> None:
    for table in TABLES:
        schema = arrow_schema(table, with_partitions=True)
        assert set(schema.names) == set(UNITS[table])
        for field in schema:
            assert field.metadata[b"unit"].decode() == UNITS[table][field.name]


def test_las_particiones_son_carpetas_hive(lake: Lake) -> None:
    path = lake.partition_dir("halos", simulation_id="cw-abc", redshift=0.0)
    assert path.as_posix().endswith("halos/simulation_id=cw-abc/redshift=0.00")
    assert (path / "part-0.parquet").exists()


def test_el_fichero_lleva_unidades_y_no_repite_las_particiones(lake: Lake) -> None:
    path = lake.partition_dir("halos", simulation_id="cw-abc", redshift=0.0)
    schema = pq.read_schema(path / "part-0.parquet")
    assert "simulation_id" not in schema.names
    assert schema.field("mass").metadata[b"unit"] == b"Msun/h"
    assert schema.field("mass").type == "float"  # float32 en disco
    assert check_units(path / "part-0.parquet") == []


def test_duckdb_lee_las_particiones_con_su_tipo(lake: Lake) -> None:
    result = lake.query(
        "SELECT simulation_id, redshift, count(*) AS n FROM halos GROUP BY ALL "
        "ORDER BY redshift"
    )
    assert result["n"].tolist() == [5, 3]
    assert result["redshift"].dtype == np.float64
    assert result["simulation_id"].iloc[0] == "cw-abc"


def test_reescribir_una_particion_no_duplica_filas(lake: Lake) -> None:
    lake.write(
        "halos", halo_frame(), box_size=BOX, simulation_id="cw-abc", redshift=0.0
    )
    n = lake.query("SELECT count(*) AS n FROM halos WHERE redshift = 0")["n"].item()
    assert n == 5


def test_has_partition(lake: Lake) -> None:
    assert lake.has_partition("halos", simulation_id="cw-abc", redshift=0.0)
    assert not lake.has_partition("halos", simulation_id="cw-abc", redshift=2.0)


def test_una_masa_negativa_no_se_escribe(lake: Lake) -> None:
    bad = halo_frame()
    bad.loc[2, "mass"] = -1.0
    with pytest.raises(SchemaErrors, match="greater_than"):
        lake.write("halos", bad, box_size=BOX, simulation_id="cw-abc", redshift=0.5)
    assert not lake.has_partition("halos", simulation_id="cw-abc", redshift=0.5)


def test_una_posicion_fuera_de_la_caja_no_se_escribe(lake: Lake) -> None:
    bad = halo_frame()
    bad.loc[0, "x"] = BOX + 1
    with pytest.raises(SchemaErrors, match="less_than"):
        lake.write("halos", bad, box_size=BOX, simulation_id="cw-abc", redshift=0.5)


def test_la_columna_de_particion_debe_coincidir(lake: Lake) -> None:
    frame = halo_frame()
    frame["redshift"] = 2.0
    with pytest.raises(ValueError, match="no coincide"):
        lake.write("halos", frame, box_size=BOX, simulation_id="cw-abc", redshift=0.0)


def test_un_identificador_mal_formado_se_rechaza(tmp_path: Path) -> None:
    with pytest.raises(SchemaErrors):
        Lake(tmp_path).write("simulations", simulation_frame(), simulation_id="123")


def test_los_halos_necesitan_el_tamano_de_caja() -> None:
    with pytest.raises(ValueError, match="box_size"):
        dataframe_schema("halos")


def test_tabla_desconocida() -> None:
    with pytest.raises(ValueError, match="desconocida"):
        dataframe_schema("galaxias")


def test_validate_lake_acepta_un_lago_correcto(lake: Lake) -> None:
    assert validate_lake(lake.root) == []


def test_validate_lake_detecta_halos_sin_simulacion(lake: Lake) -> None:
    lake.write(
        "halos", halo_frame(), box_size=BOX, simulation_id="cw-otra", redshift=0.0
    )
    problems = validate_lake(lake.root)
    assert any("no está registrada" in p for p in problems)


def test_validate_lake_detecta_unidades_cambiadas(lake: Lake) -> None:
    path = lake.partition_dir("halos", simulation_id="cw-abc", redshift=0.0)
    table = pq.read_table(path / "part-0.parquet")
    schema = table.schema
    index = schema.get_field_index("mass")
    schema = schema.set(index, schema.field("mass").with_metadata({"unit": "kg"}))
    pq.write_table(table.cast(schema), path / "part-0.parquet")
    problems = validate_lake(lake.root)
    assert any("mass declara 'kg'" in p for p in problems)


def test_lago_vacio(tmp_path: Path) -> None:
    lake = Lake(tmp_path / "vacio")
    assert lake.tables() == []
    assert validate_lake(lake.root) == []
