"""Tests de la cosmología de fondo y del crecimiento lineal."""

import numpy as np
import pytest

from cosmoweb.cosmology import Cosmology

EDS = Cosmology(omega_m=1.0, omega_b=0.04)
"""Einstein–de Sitter: solo materia. Tiene soluciones analíticas."""


def test_valores_por_defecto_son_quijote_fiducial() -> None:
    cosmo = Cosmology()
    assert cosmo.omega_m == 0.3175
    assert cosmo.sigma8 == 0.834


@pytest.mark.parametrize(
    "kwargs",
    [
        {"omega_m": 0.0},
        {"omega_m": 1.5},
        {"omega_b": 0.5},
        {"h": -0.7},
        {"sigma8": 0.0},
    ],
)
def test_parametros_fuera_de_rango_dan_error(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        Cosmology(**kwargs)


def test_cosmologia_es_inmutable() -> None:
    cosmo = Cosmology()
    with pytest.raises(AttributeError):
        cosmo.omega_m = 0.5  # type: ignore[misc]


def test_hoy_e_vale_uno_y_h_vale_h0() -> None:
    cosmo = Cosmology()
    assert cosmo.efunc(1.0) == pytest.approx(1.0)
    assert cosmo.hubble(1.0) == pytest.approx(100.0)


def test_omega_m_a_tiende_a_uno_en_el_pasado() -> None:
    cosmo = Cosmology()
    assert cosmo.omega_m_a(1.0) == pytest.approx(cosmo.omega_m)
    assert cosmo.omega_m_a(1e-3) == pytest.approx(1.0, abs=1e-6)


def test_hubble_en_einstein_de_sitter() -> None:
    a = np.array([0.1, 0.5, 1.0])
    assert EDS.hubble(a) == pytest.approx(100.0 * a**-1.5)


def test_crecimiento_en_einstein_de_sitter_es_d_igual_a() -> None:
    a = np.array([0.01, 0.1, 0.5, 1.0])
    assert EDS.growth_factor(a) == pytest.approx(a, rel=1e-8)
    assert EDS.growth_rate(a) == pytest.approx(1.0, rel=1e-8)


def test_crecimiento_normalizado_a_uno_hoy() -> None:
    assert Cosmology().growth_factor(1.0) == pytest.approx(1.0, rel=1e-12)


def test_crecimiento_es_proporcional_a_a_en_el_pasado() -> None:
    cosmo = Cosmology()
    a = np.array([1e-3, 2e-3, 4e-3])
    ratio = cosmo.growth_factor(a) / a
    assert ratio == pytest.approx(ratio[0], rel=1e-3)


def test_growth_factor_conserva_la_forma() -> None:
    a = np.array([[0.1, 0.2], [0.5, 1.0]])
    assert Cosmology().growth_factor(a).shape == (2, 2)


def test_tasa_de_crecimiento_coincide_con_derivada_numerica() -> None:
    cosmo = Cosmology()
    eps = 1e-4
    for a in [0.1, 0.5, 1.0]:
        d_plus = cosmo.growth_factor(a * np.exp(eps))
        d_minus = cosmo.growth_factor(a * np.exp(-eps))
        numerical = (np.log(d_plus) - np.log(d_minus)) / (2 * eps)
        assert cosmo.growth_rate(a) == pytest.approx(numerical, rel=1e-6)


def test_tasa_de_crecimiento_aproxima_omega_m_a_la_055() -> None:
    cosmo = Cosmology()
    a = np.array([0.2, 0.5, 1.0])
    assert cosmo.growth_rate(a) == pytest.approx(cosmo.omega_m_a(a) ** 0.55, rel=1e-2)


@pytest.mark.parametrize("a", [0.0, -0.5])
def test_factor_de_escala_no_positivo_da_error(a: float) -> None:
    with pytest.raises(ValueError):
        Cosmology().growth_factor(a)
    with pytest.raises(ValueError):
        Cosmology().growth_rate(a)
