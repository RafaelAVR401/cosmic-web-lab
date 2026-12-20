"""Tests físicos de la aproximación de Zel'dovich."""

import numpy as np
import pytest
from scipy import fft

from cosmoweb.cosmology import Cosmology, LinearPower
from cosmoweb.ics import (
    FourierGrid,
    displacement_field,
    gaussian_field_fourier,
    lagrangian_grid,
    zeldovich_ics,
)


def test_onda_plana_tiene_solucion_analitica() -> None:
    """Para δ = A cos(kx), el desplazamiento es Ψ_x = −(A/k) sin(kx)."""
    grid = FourierGrid(n=32, box_size=100.0)
    amplitude = 0.3
    k = 3 * grid.k_fundamental
    x = np.arange(grid.n) * grid.cell_size
    delta = np.broadcast_to(amplitude * np.cos(k * x)[:, None, None], (grid.n,) * 3)
    psi = displacement_field(fft.rfftn(delta), grid)
    expected = -(amplitude / k) * np.sin(k * x)
    assert psi[0, :, 0, 0] == pytest.approx(expected, abs=1e-12)
    assert np.abs(psi[1]).max() < 1e-12
    assert np.abs(psi[2]).max() < 1e-12


def test_divergencia_del_desplazamiento_es_menos_delta() -> None:
    """δ = −∇·Ψ en todos los modos sin componentes de Nyquist."""
    grid = FourierGrid(n=32, box_size=128.0)
    power = LinearPower(Cosmology())
    delta_k = gaussian_field_fourier(grid, power, np.random.default_rng(1))
    psi = displacement_field(delta_k, grid)
    divergence = sum(
        1j * k_axis * fft.rfftn(psi[axis]) for axis, k_axis in enumerate(grid.kvec)
    )
    any_nyquist = np.logical_or.reduce(np.broadcast_arrays(*grid.nyquist_mask))
    regular = ~any_nyquist
    tolerance = 1e-10 * np.abs(delta_k).max()
    assert -divergence[regular] == pytest.approx(delta_k[regular], abs=tolerance)


def test_malla_lagrangiana() -> None:
    grid = FourierGrid(n=4, box_size=8.0)
    q = lagrangian_grid(grid)
    assert q.shape == (64, 3)
    assert q.min() == 0.0
    assert q.max() == 6.0


@pytest.fixture(scope="module")
def ics_fiducial():  # type: ignore[no-untyped-def]
    return zeldovich_ics(Cosmology(), n=32, box_size=128.0, a_initial=0.02, seed=5)


def test_posiciones_dentro_de_la_caja(ics_fiducial) -> None:  # type: ignore[no-untyped-def]
    assert ics_fiducial.positions.shape == (32**3, 3)
    assert ics_fiducial.positions.min() >= 0.0
    assert ics_fiducial.positions.max() < 128.0


def test_velocidad_proporcional_al_desplazamiento(ics_fiducial) -> None:  # type: ignore[no-untyped-def]
    """En Zel'dovich, v = a H(a) f(a) · (x − q)."""
    ics = ics_fiducial
    box = ics.grid.box_size
    q = lagrangian_grid(ics.grid)
    displacement = (ics.positions - q + box / 2) % box - box / 2
    cosmo = ics.cosmo
    factor = ics.a * cosmo.hubble(ics.a) * cosmo.growth_rate(ics.a)
    assert ics.velocities == pytest.approx(factor * displacement, rel=1e-6, abs=1e-8)


def test_desplazamientos_pequenos_frente_a_la_celda(ics_fiducial) -> None:  # type: ignore[no-untyped-def]
    """A z ≈ 49 las partículas apenas se han movido: lejos del cruce de capas."""
    ics = ics_fiducial
    box = ics.grid.box_size
    q = lagrangian_grid(ics.grid)
    displacement = (ics.positions - q + box / 2) % box - box / 2
    assert displacement.std() < 0.1 * ics.grid.cell_size


def test_a_inicial_fuera_de_rango_da_error() -> None:
    with pytest.raises(ValueError):
        zeldovich_ics(Cosmology(), n=8, box_size=10.0, a_initial=1.5, seed=0)
