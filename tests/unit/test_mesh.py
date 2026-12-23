"""Tests del reparto CIC y de la interpolación."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cosmoweb.ics import FourierGrid, lagrangian_grid
from cosmoweb.nbody import density_contrast, deposit_cic, interpolate_cic
from cosmoweb.nbody.mesh import interpolate_force_finite

BACKENDS = ["numpy", "numba"]
L = 100.0


@pytest.fixture
def particles() -> np.ndarray:
    return np.random.default_rng(0).uniform(-L, 2 * L, size=(5000, 3))


@pytest.mark.parametrize("backend", BACKENDS)
def test_la_masa_total_se_conserva(particles: np.ndarray, backend: str) -> None:
    masses = np.random.default_rng(1).uniform(0.5, 2.0, size=len(particles))
    mesh = deposit_cic(particles, 16, L, mass=masses, backend=backend)  # type: ignore[arg-type]
    assert mesh.sum() == pytest.approx(masses.sum(), rel=1e-12)
    assert mesh.min() >= 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_particula_sobre_un_punto_deja_toda_su_masa_ahi(backend: str) -> None:
    n = 16
    spacing = L / n
    position = np.array([[3 * spacing, 7 * spacing, 15 * spacing]])
    mesh = deposit_cic(position, n, L, mass=2.5, backend=backend)  # type: ignore[arg-type]
    assert mesh[3, 7, 15] == pytest.approx(2.5)
    assert mesh.sum() - mesh[3, 7, 15] == pytest.approx(0.0, abs=1e-14)


@pytest.mark.parametrize("backend", BACKENDS)
def test_periodicidad_reparte_al_otro_lado(backend: str) -> None:
    n = 8
    spacing = L / n
    position = np.array([[L - 0.25 * spacing, 0.0, 0.0]])
    mesh = deposit_cic(position, n, L, backend=backend)  # type: ignore[arg-type]
    assert mesh[n - 1, 0, 0] == pytest.approx(0.25)
    assert mesh[0, 0, 0] == pytest.approx(0.75)


def test_red_regular_da_densidad_uniforme() -> None:
    grid = FourierGrid(n=16, box_size=L)
    delta = density_contrast(lagrangian_grid(grid), 16, L)
    assert np.abs(delta).max() < 1e-12


@pytest.mark.parametrize("n_mesh", [8, 16, 32])
def test_numpy_y_numba_dan_el_mismo_resultado(
    particles: np.ndarray, n_mesh: int
) -> None:
    a = deposit_cic(particles, n_mesh, L, backend="numpy")
    b = deposit_cic(particles, n_mesh, L, backend="numba")
    assert a == pytest.approx(b, abs=1e-10)
    field = np.random.default_rng(2).normal(size=(3, n_mesh, n_mesh, n_mesh))
    fa = interpolate_cic(field, particles, L, backend="numpy")
    fb = interpolate_cic(field, particles, L, backend="numba")
    assert fa == pytest.approx(fb, abs=1e-12)


def test_interpolar_un_campo_constante_da_la_constante(particles: np.ndarray) -> None:
    field = np.full((8, 8, 8), 3.5)
    assert interpolate_cic(field, particles, L) == pytest.approx(3.5)


def test_interpolar_un_campo_lineal_es_exacto_entre_puntos() -> None:
    """CIC reproduce exactamente un campo lineal (lejos del salto periódico)."""
    n = 16
    spacing = L / n
    x = np.arange(n) * spacing
    field = np.broadcast_to((2.0 * x)[:, None, None], (n, n, n)).copy()
    positions = np.random.default_rng(3).uniform(0.0, (n - 2) * spacing, (200, 3))
    assert interpolate_cic(field, positions, L) == pytest.approx(2.0 * positions[:, 0])


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.sampled_from([4, 8, 16]))
def test_reparto_e_interpolacion_son_adjuntos(seed: int, n: int) -> None:
    """Σ_malla f · reparto(m) = Σ_partículas m · interp(f).

    Es la propiedad que impide que una partícula se ejerza fuerza a sí misma:
    el mismo kernel en las dos direcciones.
    """
    rng = np.random.default_rng(seed)
    positions = rng.uniform(0.0, L, size=(50, 3))
    masses = rng.uniform(0.1, 1.0, size=50)
    field = rng.normal(size=(n, n, n))
    lhs = np.sum(field * deposit_cic(positions, n, L, mass=masses))
    rhs = np.sum(masses * interpolate_cic(field, positions, L))
    assert lhs == pytest.approx(rhs, rel=1e-10)


def test_errores_de_forma_y_backend() -> None:
    with pytest.raises(ValueError, match="forma"):
        deposit_cic(np.zeros((5, 2)), 8, L)
    with pytest.raises(ValueError, match="backend"):
        deposit_cic(np.zeros((5, 3)), 8, L, backend="gpu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="backend"):
        interpolate_cic(np.zeros((8, 8, 8)), np.zeros((5, 3)), L, backend="gpu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="field"):
        interpolate_cic(np.zeros((8, 8, 4)), np.zeros((5, 3)), L)


def test_fuerza_fusionada_numba_igual_a_numpy(particles: np.ndarray) -> None:
    """El núcleo fusionado de Numba da lo mismo que gradiente + interpolación."""
    potential = np.random.default_rng(4).normal(size=(16, 16, 16))
    a = interpolate_force_finite(potential, particles, L, backend="numpy")
    b = interpolate_force_finite(potential, particles, L, backend="numba")
    assert a == pytest.approx(b, abs=1e-12)
    with pytest.raises(ValueError, match="backend"):
        interpolate_force_finite(potential, particles, L, backend="gpu")  # type: ignore[arg-type]


def test_fuerza_de_un_potencial_lineal() -> None:
    """Φ = c·y en el interior da g = (0, −c, 0) exactamente."""
    n = 16
    spacing = L / n
    y = np.arange(n) * spacing
    potential = np.broadcast_to((0.5 * y)[None, :, None], (n, n, n)).copy()
    positions = np.random.default_rng(5).uniform(
        2 * spacing, (n - 3) * spacing, (50, 3)
    )
    g = interpolate_force_finite(potential, positions, L)
    assert g[:, 1] == pytest.approx(-0.5)
    assert np.abs(g[:, [0, 2]]).max() < 1e-12
