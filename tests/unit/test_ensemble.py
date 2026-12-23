"""Tests del conjunto de simulaciones en hipercubo latino."""

import csv

import h5py
import numpy as np
import pytest

from cosmoweb.nbody import SimulationConfig
from cosmoweb.nbody.ensemble import (
    EnsembleConfig,
    latin_hypercube,
    member_config,
    run_ensemble,
)


def test_hipercubo_latino_un_punto_por_intervalo() -> None:
    n = 50
    design = latin_hypercube(n, [(0.1, 0.5), (0.6, 1.0)], seed=3)
    assert design.shape == (n, 2)
    for column, (low, high) in zip(design.T, [(0.1, 0.5), (0.6, 1.0)], strict=True):
        bins = np.floor((column - low) / (high - low) * n).astype(int)
        assert sorted(bins) == list(range(n))


def test_hipercubo_reproducible_con_la_semilla() -> None:
    a = latin_hypercube(10, [(0.0, 1.0)], seed=1)
    b = latin_hypercube(10, [(0.0, 1.0)], seed=1)
    c = latin_hypercube(10, [(0.0, 1.0)], seed=2)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_member_config_cambia_cosmologia_y_semilla() -> None:
    cfg = EnsembleConfig(base_seed=100)
    member = member_config(cfg, 7, 0.25, 0.9)
    assert member.seed == 107
    assert member.cosmology.omega_m == 0.25
    assert member.cosmology.sigma8 == 0.9
    assert member.fft_workers == 1


def test_configuracion_desde_yaml(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "ens.yaml"
    path.write_text("n_sims: 3\nsigma8_range: [0.7, 0.9]\nbase:\n  n_particles: 8\n")
    cfg = EnsembleConfig.from_file(path)
    assert cfg.n_sims == 3
    assert cfg.sigma8_range == (0.7, 0.9)
    assert cfg.base.n_particles == 8
    with pytest.raises(ValueError, match="desconocidas"):
        EnsembleConfig.from_dict({"nsims": 3})
    lista = tmp_path / "lista.yaml"
    lista.write_text("- 1\n")
    with pytest.raises(ValueError, match="diccionario"):
        EnsembleConfig.from_file(lista)
    with pytest.raises(ValueError):
        EnsembleConfig(n_sims=0)
    with pytest.raises(ValueError):
        EnsembleConfig(omega_m_range=(0.5, 0.1))


def test_conjunto_pequeno_y_reanudable(tmp_path) -> None:  # type: ignore[no-untyped-def]
    base = SimulationConfig(n_particles=8, n_steps=3, box_size=128.0, backend="numba")
    cfg = EnsembleConfig(
        base=base, n_sims=3, n_jobs=1, output_dir=str(tmp_path / "ens")
    )
    params = run_ensemble(cfg)
    with params.open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["index"]) for r in rows] == [0, 1, 2]
    for row in rows:
        with h5py.File(tmp_path / "ens" / row["file"], "r") as h5:
            assert h5["delta"].shape == (8, 8, 8)
            assert h5.attrs["omega_m"] == pytest.approx(float(row["omega_m"]))
            assert h5.attrs["seed"] == int(row["seed"])
    stamp = (tmp_path / "ens" / "sim_0000.h5").stat().st_mtime_ns
    run_ensemble(cfg)  # no recalcula lo que ya existe
    assert (tmp_path / "ens" / "sim_0000.h5").stat().st_mtime_ns == stamp
