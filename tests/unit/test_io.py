"""Tests de lectura y escritura de condiciones iniciales."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from cosmoweb.cosmology import Cosmology
from cosmoweb.ics import load_ics, save_ics, zeldovich_ics


def test_guardar_y_leer_es_identico(tmp_path: Path) -> None:
    cosmo = Cosmology(omega_m=0.3, sigma8=0.8)
    original = zeldovich_ics(cosmo, n=8, box_size=50.0, a_initial=0.05, seed=11)
    path = save_ics(original, tmp_path / "sub" / "ics.h5")
    loaded = load_ics(path)
    assert np.array_equal(loaded.positions, original.positions)
    assert loaded.velocities == pytest.approx(original.velocities, rel=1e-6)
    assert loaded.cosmo == cosmo
    assert loaded.grid == original.grid
    assert loaded.a == original.a
    assert loaded.seed == 11


def test_metadatos_de_reproducibilidad(tmp_path: Path) -> None:
    ics = zeldovich_ics(Cosmology(), n=8, box_size=50.0, a_initial=0.05, seed=1)
    path = save_ics(ics, tmp_path / "ics.h5")
    with h5py.File(path, "r") as f:
        for key in ("cosmoweb_version", "git_commit", "seed", "units_length"):
            assert key in f.attrs
        assert f["positions"].dtype == np.float64
