"""Tests de las constantes y conversiones de cosmoweb.units."""

import math

import pytest

from cosmoweb import units

# Valor de referencia externo (no calculado con nuestro código):
# 3H₀²/(8πG) ≈ 2,775 × 10¹¹ (M☉/h)(Mpc/h)⁻³, tabulado en cualquier
# libro de cosmología. Es el oráculo independiente del primer test.
RHO_CRIT_REFERENCIA = 2.775e11


def test_rho_crit_coincide_con_valor_de_referencia() -> None:
    assert units.RHO_CRIT == pytest.approx(RHO_CRIT_REFERENCIA, rel=1e-3)


def test_rho_crit_es_coherente_con_h0_y_g() -> None:
    esperado = 3.0 * units.H0**2 / (8.0 * math.pi * units.G)
    assert units.RHO_CRIT == pytest.approx(esperado, rel=1e-12)


@pytest.mark.parametrize("longitud_kpc", [0.0, 1.0, 1000.0, 2.5e4])
def test_kpc_a_mpc_ida_y_vuelta(longitud_kpc: float) -> None:
    longitud_mpc = longitud_kpc * units.KPC_TO_MPC
    assert longitud_mpc / units.KPC_TO_MPC == pytest.approx(longitud_kpc)


def test_1000_kpc_son_1_mpc() -> None:
    assert 1000.0 * units.KPC_TO_MPC == pytest.approx(1.0)


@pytest.mark.parametrize("masa_tng", [0.01, 1.5, 300.0])
def test_masa_tng_ida_y_vuelta(masa_tng: float) -> None:
    masa_msun_h = masa_tng * units.TNG_MASS_UNIT
    assert masa_msun_h / units.TNG_MASS_UNIT == pytest.approx(masa_tng)


def test_masa_tng_a_msun_h() -> None:
    assert 1.5 * units.TNG_MASS_UNIT == pytest.approx(1.5e10)
