"""El análisis estadístico completo con simulaciones diminutas."""

import json
from pathlib import Path

import pytest
import yaml

from cosmoweb.stats.analysis import StatsConfig, run_analysis

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> StatsConfig:
    root = tmp_path_factory.mktemp("stats")
    sim = root / "masa.yaml"
    sim.write_text(
        yaml.safe_dump(
            {
                "n_particles": 32,
                "box_size": 64.0,
                "n_steps": 8,
                "seed": 3,
                "backend": "numpy",
                "output_dir": str(root / "sims" / "masa"),
            }
        )
    )
    return StatsConfig(
        output=root / "out",
        cache=root / "cache",
        lake=root / "lake",
        n_particles=16,
        box_size=64.0,
        n_steps=2,
        backend="numpy",
        n_sims=14,
        n_test=4,
        n_pairs=3,
        n_jobs=1,
        k_fraction=0.5,
        hartlap_sizes=(8, 10),
        jackknife_divisions=2,
        mass_simulation=sim,
        min_particles=20,
        per_decade=4,
        bootstrap_resamples=10,
    )


def test_analisis_completo(tiny: StatsConfig) -> None:
    produced = run_analysis(tiny)
    names = {p.name for p in produced}
    assert {
        "estimador.png",
        "covarianza.png",
        "hartlap.png",
        "jackknife.png",
        "funcion_masa.png",
        "bootstrap.png",
        "paired_fixed.png",
        "resultados.json",
        "conclusion.md",
    } <= names
    results = json.loads((tiny.output / "resultados.json").read_text())
    assert results["covarianza"]["n_sims"] == 14
    assert [r["n"] for r in results["hartlap"]["filas"]] == [8, 10]
    assert results["funcion_masa"]["mejor_por_AIC"]
    assert "Press–Schechter" in (tiny.output / "conclusion.md").read_text()
    assert (tiny.cache / "covarianza.npz").exists()


def test_configuracion_del_repositorio() -> None:
    cfg = StatsConfig.from_file(ROOT / "configs" / "estadistica.yaml")
    assert max(cfg.hartlap_sizes) <= cfg.n_sims - cfg.n_test
    assert (ROOT / cfg.mass_simulation).exists()


def test_configuracion_invalida(tmp_path: Path) -> None:
    path = tmp_path / "e.yaml"
    path.write_text("n_sim: 10\n")
    with pytest.raises(ValueError, match="desconocidas"):
        StatsConfig.from_file(path)
    path.write_text("n_sims: 30\nn_test: 20\nhartlap_sizes: [20]\n")
    with pytest.raises(ValueError, match="hartlap"):
        StatsConfig.from_file(path)
    path.write_text("cosmology: {sigma8: 0.7}\noutput: x\n")
    cfg = StatsConfig.from_file(path)
    assert cfg.cosmology.sigma8 == 0.7 and cfg.output == Path("x")
