"""Tests físicos del campo gaussiano: el test de ida y vuelta del P(k)."""

import numpy as np
import pytest

from cosmoweb.cosmology import Cosmology, LinearPower
from cosmoweb.ics import FourierGrid, gaussian_field
from cosmoweb.measure import bin_by_k, measure_power

GRID = FourierGrid(n=64, box_size=256.0)
POWER = LinearPower(Cosmology())


def test_campo_real_y_de_media_cero() -> None:
    delta = gaussian_field(GRID, POWER, np.random.default_rng(0))
    assert delta.shape == (64, 64, 64)
    assert delta.dtype == np.float64
    assert abs(delta.mean()) < 1e-12


def test_misma_semilla_mismo_campo() -> None:
    a = gaussian_field(GRID, POWER, np.random.default_rng(7))
    b = gaussian_field(GRID, POWER, np.random.default_rng(7))
    c = gaussian_field(GRID, POWER, np.random.default_rng(8))
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_misma_semilla_mismas_fases_con_otra_amplitud() -> None:
    """Con la misma semilla, duplicar P(k) multiplica el campo por √2."""
    a = gaussian_field(GRID, POWER, np.random.default_rng(3))
    b = gaussian_field(GRID, lambda k: 2.0 * POWER(k), np.random.default_rng(3))
    assert b == pytest.approx(np.sqrt(2.0) * a, rel=1e-10, abs=1e-14)


def test_ida_y_vuelta_del_espectro() -> None:
    """Generar con P(k) y medir debe devolver P(k) dentro de la varianza cósmica.

    Se compara con el espectro teórico promediado con los mismos modos de
    cada capa, y se normaliza cada residuo por el error gaussiano
    P √(2/N_modes). Si todo es correcto, los residuos tienen media ≈ 0 y
    varianza ≈ 1.
    """
    theory = bin_by_k(POWER(GRID.kmag), GRID)
    residuals = []
    for seed in range(8):
        delta = gaussian_field(GRID, POWER, np.random.default_rng(seed))
        measured = measure_power(delta, GRID.box_size)
        sigma = theory.power * np.sqrt(2.0 / measured.n_modes)
        residuals.append((measured.power - theory.power) / sigma)
    z = np.concatenate(residuals)
    assert abs(z.mean()) < 4.0 / np.sqrt(z.size)
    assert 0.7 < np.mean(z**2) < 1.3


def test_numero_de_modos_coincide_con_la_esfera_completa() -> None:
    """La FFT real guarda medio espacio de k; los pesos deben reconstruir
    exactamente el número de modos de la esfera completa en cada capa."""
    n = 16
    measured = measure_power(np.zeros((n, n, n)), 100.0)
    freqs = np.fft.fftfreq(n, d=1.0 / n)
    nx, ny, nz = np.meshgrid(freqs, freqs, freqs, indexing="ij")
    radius = np.sqrt(nx**2 + ny**2 + nz**2).ravel()
    edges = np.arange(n // 2 + 1) + 0.5
    expected, _ = np.histogram(radius, bins=edges)
    assert np.array_equal(measured.n_modes, expected)


def test_error_gaussiano() -> None:
    delta = gaussian_field(GRID, POWER, np.random.default_rng(0))
    measured = measure_power(delta, GRID.box_size)
    expected = measured.power * np.sqrt(2.0 / measured.n_modes)
    assert measured.gaussian_error == pytest.approx(expected)


def test_campo_no_cubico_da_error() -> None:
    with pytest.raises(ValueError):
        measure_power(np.zeros((8, 8, 4)), 100.0)
