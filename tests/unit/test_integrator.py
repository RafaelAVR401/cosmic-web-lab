"""Tests de los factores del integrador KDK."""

import numpy as np
import pytest

from cosmoweb.cosmology import Cosmology
from cosmoweb.nbody import drift, drift_factor, kick, kick_factor, step_factors
from cosmoweb.nbody.integrator import time_steps

EDS = Cosmology(omega_m=1.0, omega_b=0.04)


def test_factores_estandar_en_einstein_de_sitter() -> None:
    """Con E = a^(-3/2): ∫ da/(a³E) = 2(a₀^(-1/2) − a₁^(-1/2))."""
    a0, a1 = 0.1, 0.4
    expected_drift = 2.0 * (a0**-0.5 - a1**-0.5)
    expected_kick = 2.0 * (a1**0.5 - a0**0.5)
    assert drift_factor(EDS, a0, a1, "standard") == pytest.approx(expected_drift)
    assert kick_factor(EDS, a0, a1, a0, "standard") == pytest.approx(expected_kick)


@pytest.mark.parametrize("scheme", ["standard", "fastpm"])
def test_esquemas_coinciden_en_pasos_pequenos(scheme: str) -> None:
    cosmo = Cosmology()
    a0, a1 = 0.5, 0.5001
    ref_drift = drift_factor(cosmo, a0, a1, "standard")
    ref_kick = kick_factor(cosmo, a0, a1, 0.5 * (a0 + a1), "standard")
    assert drift_factor(cosmo, a0, a1, scheme) == pytest.approx(ref_drift, rel=1e-3)  # type: ignore[arg-type]
    assert kick_factor(cosmo, a0, a1, 0.5 * (a0 + a1), scheme) == pytest.approx(  # type: ignore[arg-type]
        ref_kick, rel=1e-3
    )


def test_step_factors_usa_el_punto_medio() -> None:
    cosmo = Cosmology()
    f = step_factors(cosmo, 0.2, 0.4, "fastpm")
    assert f.a0 == 0.2 and f.a1 == 0.4
    assert f.kick_first > 0 and f.kick_second > 0 and f.drift > 0


def test_kick_y_drift() -> None:
    p = np.array([[1.0, 0.0, -1.0]])
    assert kick(p, np.array([[1.0, 1.0, 1.0]]), 0.5) == pytest.approx(
        np.array([[1.5, 0.5, -0.5]])
    )
    x = drift(np.array([[9.5, 0.5, 5.0]]), p, 1.0, 10.0)
    assert x == pytest.approx(np.array([[0.5, 0.5, 4.0]]))


def test_time_steps() -> None:
    lin = time_steps(0.1, 1.0, 9)
    assert lin == pytest.approx(np.linspace(0.1, 1.0, 10))
    log = time_steps(0.01, 1.0, 2, spacing="log")
    assert log == pytest.approx([0.01, 0.1, 1.0])
    with pytest.raises(ValueError):
        time_steps(0.1, 1.0, 0)
    with pytest.raises(ValueError):
        time_steps(0.5, 0.1, 3)
    with pytest.raises(ValueError):
        time_steps(0.1, 1.0, 3, spacing="cuadrático")


def test_esquema_desconocido() -> None:
    cosmo = Cosmology()
    with pytest.raises(ValueError, match="esquema"):
        drift_factor(cosmo, 0.1, 0.2, "euler")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="esquema"):
        kick_factor(cosmo, 0.1, 0.2, 0.1, "euler")  # type: ignore[arg-type]
