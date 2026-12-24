"""Fixtures compartidas: simulaciones diminutas para probar el ETL."""

from pathlib import Path

import matplotlib
import pytest

# Sin ventanas: los tests de figuras solo dibujan en memoria.
matplotlib.use("Agg")

from cosmoweb.nbody import SimulationConfig, run_and_save
from cosmoweb.nbody.ensemble import EnsembleConfig, run_ensemble

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def small_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Simulación de 16³ partículas con snapshots a z = 1 y z = 0 (~1 s)."""
    out = tmp_path_factory.mktemp("sims") / "tiny_16"
    config = SimulationConfig(
        n_particles=16,
        box_size=64.0,
        n_steps=6,
        seed=7,
        backend="numpy",
        output_dir=str(out),
        snapshot_redshifts=(1.0, 0.0),
    )
    run_and_save(config)
    return out


@pytest.fixture(scope="session")
def small_ensemble(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Conjunto de 2 simulaciones de 16³ partículas."""
    out = tmp_path_factory.mktemp("ensembles") / "lh_tiny"
    config = EnsembleConfig(
        base=SimulationConfig(
            n_particles=16, box_size=64.0, n_steps=4, backend="numpy"
        ),
        n_sims=2,
        n_jobs=1,
        output_dir=str(out),
    )
    run_ensemble(config)
    return out
