"""Condiciones iniciales paired-fixed y conjuntos de simulaciones."""

from pathlib import Path

import numpy as np
import pytest

from cosmoweb.cosmology import Cosmology, LinearPower
from cosmoweb.data.build import simulation_id
from cosmoweb.ics import FourierGrid, gaussian_field_fourier
from cosmoweb.nbody import SimulationConfig
from cosmoweb.stats import simulations

GRID = FourierGrid(n=16, box_size=100.0)


def _field(**kwargs: bool) -> np.ndarray:
    power = LinearPower(Cosmology())
    return gaussian_field_fourier(GRID, power, np.random.default_rng(3), **kwargs)


def test_amplitud_fija() -> None:
    delta_k = _field(fixed_amplitude=True)
    power = LinearPower(Cosmology())(GRID.kmag)
    expected = power / GRID.cell_volume * GRID.n**3
    mask = GRID.kmag > 0
    np.testing.assert_allclose(np.abs(delta_k[mask]) ** 2, expected[mask], rtol=1e-10)


def test_fases_invertidas() -> None:
    normal = _field(fixed_amplitude=True)
    paired = _field(fixed_amplitude=True, invert_phases=True)
    np.testing.assert_allclose(paired, -normal)
    # Sin opciones, el campo es el gaussiano de siempre (mismas fases).
    np.testing.assert_allclose(np.angle(_field()[1, 2, 3]), np.angle(normal[1, 2, 3]))


def test_las_opciones_no_cambian_identificadores_antiguos() -> None:
    plain = SimulationConfig()
    assert "fixed_amplitude" not in plain.to_dict()
    fixed = plain.with_updates(fixed_amplitude=True, invert_phases=True)
    assert fixed.to_dict()["invert_phases"] is True
    assert SimulationConfig.from_yaml(fixed.to_yaml()) == fixed
    assert simulation_id(fixed) != simulation_id(plain)


BASE = SimulationConfig(n_particles=8, box_size=64.0, n_steps=2, backend="numpy")


def test_conjunto_y_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "p.npz"
    first = simulations.cached_ensemble(path, BASE, [1, 2, 3], n_jobs=1)
    assert first.power.shape == (3, first.k.size)
    assert np.all(first.k <= simulations.k_max(BASE))

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("debería reutilizar la caché")

    monkeypatch.setattr(simulations, "run_power_ensemble", fail)
    again = simulations.cached_ensemble(path, BASE, [1, 2, 3], n_jobs=1)
    np.testing.assert_array_equal(again.power, first.power)
    with pytest.raises(AssertionError, match="caché"):
        simulations.cached_ensemble(path, BASE, [1, 2, 4], n_jobs=1)
