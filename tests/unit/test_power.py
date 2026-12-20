"""Tests del espectro lineal y de σ(R)."""

import numpy as np
import pytest
from scipy.integrate import quad

from cosmoweb.cosmology import Cosmology, LinearPower, tophat_window


def test_ventana_vale_uno_en_el_origen() -> None:
    assert tophat_window(0.0) == pytest.approx(1.0)


def test_ventana_valor_exacto_en_pi() -> None:
    # W(π) = 3 (sin π − π cos π) / π³ = 3/π²
    assert tophat_window(np.pi) == pytest.approx(3.0 / np.pi**2, rel=1e-12)


def test_ventana_es_continua_en_el_cambio_a_taylor() -> None:
    below = tophat_window(0.999e-3)
    above = tophat_window(1.001e-3)
    assert below == pytest.approx(above, rel=1e-6)


def test_sigma8_se_recupera_con_una_integral_independiente() -> None:
    cosmo = Cosmology()
    power = LinearPower(cosmo)

    def integrand(lnk: float) -> float:
        k = np.exp(lnk)
        return float(k**3 * power(k) * tophat_window(8.0 * k) ** 2)

    value, _ = quad(integrand, np.log(1e-5), np.log(1e3), limit=500)
    sigma8 = np.sqrt(value / (2 * np.pi**2))
    assert sigma8 == pytest.approx(cosmo.sigma8, rel=1e-4)


def test_sigma_en_r8_es_sigma8() -> None:
    cosmo = Cosmology(sigma8=0.75)
    assert LinearPower(cosmo).sigma(8.0) == pytest.approx(0.75, rel=1e-10)


def test_sigma_decrece_con_el_radio() -> None:
    sigma = LinearPower(Cosmology()).sigma(np.logspace(-1, 2, 30))
    assert np.all(np.diff(sigma) < 0)


def test_espectro_escala_con_d_al_cuadrado() -> None:
    cosmo = Cosmology()
    power = LinearPower(cosmo)
    k = np.array([0.01, 0.1, 1.0])
    growth = cosmo.growth_factor(0.5)
    assert power(k, a=0.5) == pytest.approx(growth**2 * power(k), rel=1e-12)
    assert power.sigma(8.0, a=0.5) == pytest.approx(growth * cosmo.sigma8, rel=1e-10)


def test_espectro_es_cero_en_k_cero() -> None:
    assert LinearPower(Cosmology())(np.array([0.0, 0.1]))[0] == 0.0


def test_maximo_del_espectro_cerca_de_la_igualdad() -> None:
    k = np.logspace(-4, 0, 400)
    k_peak = k[np.argmax(LinearPower(Cosmology())(k))]
    assert 0.01 < k_peak < 0.03


@pytest.mark.slow
def test_espectro_compatible_con_camb() -> None:
    camb = pytest.importorskip("camb")
    cosmo = Cosmology()
    h = cosmo.h
    pars = camb.set_params(
        H0=100 * h,
        ombh2=cosmo.omega_b * h**2,
        omch2=(cosmo.omega_m - cosmo.omega_b) * h**2,
        ns=cosmo.n_s,
        As=2.1e-9,
        mnu=0.0,
        num_massive_neutrinos=0,
        WantTransfer=True,
        kmax=20.0,
    )
    pars.set_matter_power(redshifts=[0.0], kmax=20.0)
    results = camb.get_results(pars)
    kh, _, pk = results.get_matter_power_spectrum(minkh=1e-3, maxkh=5.0, npoints=200)
    pk_camb = pk[0] * (cosmo.sigma8 / results.get_sigma8_0()) ** 2
    ratio = LinearPower(cosmo)(kh) / pk_camb
    # El ajuste sin BAO difiere de CAMB en las oscilaciones bariónicas (±5 %)
    # y en la precisión del propio ajuste (unos pocos por ciento).
    assert np.all(np.abs(ratio - 1.0) < 0.08)
