"""Tests del ETL: de las salidas de `cosmoweb simulate` al lago."""

from pathlib import Path

import pytest

from cosmoweb.data import Lake, validate_lake
from cosmoweb.data.build import build_lake, discover_runs, simulation_id
from cosmoweb.nbody import SimulationConfig


def test_el_identificador_no_depende_de_la_carpeta_ni_de_los_hilos() -> None:
    a = SimulationConfig(n_particles=32, output_dir="a", fft_workers=1)
    b = SimulationConfig(n_particles=32, output_dir="b", fft_workers=4)
    c = SimulationConfig(n_particles=32, seed=a.seed + 1)
    assert simulation_id(a) == simulation_id(b)
    assert simulation_id(a) != simulation_id(c)
    assert simulation_id(a).startswith("cw-")


def test_discover_runs(small_run: Path, tmp_path: Path) -> None:
    assert discover_runs(small_run.parent) == [small_run]
    assert discover_runs(tmp_path / "no-existe") == []


def test_build_lake_completo(
    small_run: Path, small_ensemble: Path, tmp_path: Path
) -> None:
    root = tmp_path / "lake"
    report = build_lake(root, small_run.parent, small_ensemble.parent)
    # register: 1 + 2 miembros; halos y P(k): 2 snapshots; P(k) de 2 miembros.
    assert len(report.written) == 3 + 2 + 2 + 2
    lake = Lake(root)
    sources = lake.query("SELECT source, count(*) AS n FROM simulations GROUP BY 1")
    assert dict(zip(sources["source"], sources["n"], strict=True)) == {
        "cosmoweb": 1,
        "cosmoweb-ensemble": 2,
    }
    z = lake.query("SELECT DISTINCT redshift FROM power_spectra ORDER BY 1")
    assert z["redshift"].tolist() == [0.0, 1.0]
    assert validate_lake(root) == []

    again = build_lake(
        root, small_run.parent, small_ensemble.parent, stages=("halos", "measure")
    )
    assert again.written == []
    assert len(again.skipped) == 6
    forced = build_lake(root, small_run.parent, None, stages=("halos",), force=True)
    assert len(forced.written) == 2


def test_etapa_desconocida(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="etapas"):
        build_lake(tmp_path, tmp_path, None, stages=("galaxias",))
