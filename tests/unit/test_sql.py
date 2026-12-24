"""Las consultas de `sql/` funcionan sobre un lago sintético con varias fuentes."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cosmoweb.data import Lake

SQL_DIR = Path(__file__).parents[2] / "sql"
BOX = 100.0


def _simulation(source: str, sigma8: float, seed: int | None) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source": [source],
            "description": ["sintética"],
            "omega_m": [0.3],
            "omega_b": [0.05],
            "h": [0.7],
            "n_s": [0.96],
            "sigma8": [sigma8],
            "seed": [seed],
            "n_particles": [32],
            "box_size": [BOX],
            "code_version": ["test"],
            "git_commit": [None],
        }
    )


def _halos(n: int, rng: np.random.Generator) -> pd.DataFrame:
    mass = np.sort(10 ** rng.uniform(12.5, 15, n))[::-1]
    return pd.DataFrame(
        {
            "halo_id": np.arange(n),
            "n_particles": np.maximum(20, (mass / 1e11).astype(int)),
            "mass": mass,
            "x": rng.uniform(0, BOX, n),
            "y": rng.uniform(0, BOX, n),
            "z": rng.uniform(0, BOX, n),
            "vx": rng.normal(0, 300, n),
            "vy": rng.normal(0, 300, n),
            "vz": rng.normal(0, 300, n),
        }
    )


def _power(scale: float) -> pd.DataFrame:
    k = np.linspace(0.05, 1.0, 10)
    return pd.DataFrame({"k": k, "power": scale * 1e4 * k**-1.5, "n_modes": 50})


@pytest.fixture(scope="module")
def lake(tmp_path_factory: pytest.TempPathFactory) -> Lake:
    lake = Lake(tmp_path_factory.mktemp("lake"))
    rng = np.random.default_rng(0)
    sims = [
        ("cw-a", "cosmoweb", 0.8, 1),
        ("cw-b", "cosmoweb", 0.8, 2),
        ("cw-e1", "cosmoweb-ensemble", 0.7, 3),
        ("cw-e2", "cosmoweb-ensemble", 0.9, 4),
        ("quijote-fid-0", "quijote", 0.834, None),
    ]
    for sim_id, source, sigma8, seed in sims:
        lake.write(
            "simulations", _simulation(source, sigma8, seed), simulation_id=sim_id
        )
        lake.write(
            "snapshots",
            pd.DataFrame({"a": [1.0], "redshift": [0.0], "path": ["x.h5"]}),
            simulation_id=sim_id,
        )
        lake.write(
            "power_spectra", _power(sigma8**2), simulation_id=sim_id, redshift=0.0
        )
        if source != "cosmoweb-ensemble":
            for z, n in ((0.0, 200), (1.0, 80)):
                lake.write(
                    "halos",
                    _halos(n, rng),
                    box_size=BOX,
                    simulation_id=sim_id,
                    redshift=z,
                )
    params = pd.DataFrame(
        {
            "suite": "IllustrisTNG",
            "sim_index": np.arange(4),
            "omega_m": [0.15, 0.25, 0.35, 0.45],
            "sigma8": [0.7, 0.8, 0.9, 1.0],
            "a_sn1": 1.0,
            "a_agn1": 1.0,
            "a_sn2": 1.0,
            "a_agn2": 1.0,
        }
    )
    lake.write("camels_params", params, suite="IllustrisTNG")
    maps = pd.DataFrame({"map_index": np.arange(60), "sim_index": np.arange(60) // 15})
    lake.write("camels_maps", maps, suite="IllustrisTNG", field="Mcdm", redshift=0.0)
    return lake


QUERIES = sorted(SQL_DIR.glob("*.sql"))


def test_hay_diez_consultas() -> None:
    assert len(QUERIES) == 10


@pytest.mark.parametrize("path", QUERIES, ids=lambda p: p.stem)
def test_la_consulta_devuelve_filas(lake: Lake, path: Path) -> None:
    result = lake.query(path.read_text(encoding="utf-8"))
    assert len(result) > 0


def test_la_funcion_de_masa_acumulada_es_creciente_hacia_masas_bajas(
    lake: Lake,
) -> None:
    result = lake.query((SQL_DIR / "02_funcion_masa_acumulada.sql").read_text())
    for _, group in result.groupby("simulation_id"):
        assert group["n_mayor_que_m"].is_monotonic_increasing
        assert group["n_mayor_que_m"].iloc[-1] == pytest.approx(200 / BOX**3)


def test_ranking_cinco_por_catalogo(lake: Lake) -> None:
    result = lake.query((SQL_DIR / "03_ranking_halos.sql").read_text())
    assert result.groupby(["simulation_id", "redshift"]).size().eq(5).all()


def test_mapas_de_camels_por_parametros(lake: Lake) -> None:
    result = lake.query((SQL_DIR / "10_camels_mapas_por_parametros.sql").read_text())
    assert result["n_mapas"].sum() == 60
    assert result["n_simulaciones"].tolist() == [1, 1, 1, 1]
