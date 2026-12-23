"""Tests del solver de Poisson y del gradiente."""

import numpy as np
import pytest

from cosmoweb.nbody import acceleration_field, gradient, solve_poisson

L = 200.0
N = 32


def _x() -> np.ndarray:
    return np.arange(N) * (L / N)


@pytest.mark.parametrize("mode", [1, 3, 7])
def test_poisson_onda_coseno_es_exacta(mode: int) -> None:
    """∇²Φ = A cos(kx) tiene solución Φ = −(A/k²) cos(kx)."""
    k = 2 * np.pi * mode / L
    amplitude = 0.7
    source = np.broadcast_to(amplitude * np.cos(k * _x())[:, None, None], (N,) * 3)
    potential = solve_poisson(source, L)
    expected = -(amplitude / k**2) * np.cos(k * _x())
    assert potential[:, 3, 5] == pytest.approx(expected, abs=1e-10)


def test_poisson_ignora_la_media() -> None:
    potential = solve_poisson(np.full((N, N, N), 5.0), L)
    assert np.abs(potential).max() < 1e-12


def test_gradiente_fourier_es_exacto_para_un_modo() -> None:
    k = 2 * np.pi * 4 / L
    field = np.broadcast_to(np.sin(k * _x())[None, :, None], (N,) * 3)
    grad = gradient(field, L, method="fourier")
    assert grad[1, 0, :, 0] == pytest.approx(k * np.cos(k * _x()), abs=1e-10)
    assert np.abs(grad[0]).max() < 1e-12
    assert np.abs(grad[2]).max() < 1e-12


def test_gradiente_finito_tiene_error_de_segundo_orden() -> None:
    """Diferencias centradas: el gradiente sale multiplicado por sin(kΔ)/(kΔ)."""
    spacing = L / N
    k = 2 * np.pi * 4 / L
    field = np.broadcast_to(np.sin(k * _x())[:, None, None], (N,) * 3)
    grad = gradient(field, L, method="finite")
    factor = np.sin(k * spacing) / (k * spacing)
    assert grad[0, :, 0, 0] == pytest.approx(factor * k * np.cos(k * _x()), abs=1e-12)


@pytest.mark.parametrize("method", ["finite", "fourier"])
def test_aceleracion_es_menos_el_gradiente_del_potencial(method: str) -> None:
    delta = np.random.default_rng(0).normal(size=(N, N, N))
    omega_m = 0.3
    g = acceleration_field(delta, L, omega_m, method=method)  # type: ignore[arg-type]
    potential = solve_poisson(1.5 * omega_m * delta, L)
    expected = -gradient(potential, L, method=method)  # type: ignore[arg-type]
    assert g == pytest.approx(expected, abs=1e-10)


def test_metodo_desconocido() -> None:
    field = np.zeros((N, N, N))
    with pytest.raises(ValueError, match="gradiente"):
        gradient(field, L, method="spline")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gradiente"):
        acceleration_field(field, L, 0.3, method="spline")  # type: ignore[arg-type]
