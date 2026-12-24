"""Cada estimador de cosmoweb.stats con un caso de solución conocida."""

import numpy as np
import pytest
from scipy import stats as sps

from cosmoweb.cosmology import Cosmology
from cosmoweb.stats import (
    MassFunction,
    bin_masses,
    chi2,
    correlation,
    evaluate,
    fit_sheth_tormen,
    gaussian_covariance,
    gaussian_loglike,
    hartlap_factor,
    jackknife_covariance,
    jackknife_power,
    poisson_loglike,
    press_schechter,
    sample_covariance,
    sheth_tormen,
)
from cosmoweb.stats.bootstrap import bootstrap_sheth_tormen
from cosmoweb.stats.massfunction import BinnedCounts, pearson_chi2


def _spd(n: int, seed: int = 0) -> np.ndarray:
    a = np.random.default_rng(seed).normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


def test_covarianza_de_muestras_independientes_es_la_identidad() -> None:
    samples = np.random.default_rng(1).normal(size=(20_000, 3))
    cov = sample_covariance(samples)
    np.testing.assert_allclose(cov, np.eye(3), atol=0.03)
    np.testing.assert_allclose(np.diag(correlation(cov)), 1.0)
    with pytest.raises(ValueError):
        sample_covariance(samples[:1])


def test_prediccion_gaussiana() -> None:
    cov = gaussian_covariance(np.array([10.0, 20.0]), np.array([2.0, 8.0]))
    np.testing.assert_allclose(cov, np.diag([100.0, 100.0]))


def test_factor_de_hartlap() -> None:
    assert hartlap_factor(100, 10) == pytest.approx(88 / 99)
    with pytest.raises(ValueError, match="N_b"):
        hartlap_factor(12, 10)


def test_chi2_con_cholesky_es_el_de_la_inversa() -> None:
    cov = _spd(5)
    r = np.arange(5.0)
    assert chi2(r, cov) == pytest.approx(r @ np.linalg.inv(cov) @ r)
    assert chi2(r, cov, n_sims=50) == pytest.approx(
        chi2(r, cov) * hartlap_factor(50, 5)
    )


def test_log_verosimilitud_gaussiana() -> None:
    cov = _spd(4, 3)
    r = np.array([0.3, -1.0, 2.0, 0.5])
    expected = sps.multivariate_normal(np.zeros(4), cov).logpdf(r)
    assert gaussian_loglike(r, cov) == pytest.approx(expected)


def test_hartlap_corrige_el_sesgo_del_chi2() -> None:
    rng = np.random.default_rng(4)
    n_bins, n_sims = 10, 20
    values = []
    for _ in range(400):
        cov = sample_covariance(rng.normal(size=(n_sims, n_bins)))
        values.append(chi2(rng.normal(size=n_bins), cov, n_sims=n_sims))
    # Con covarianza estimada y Hartlap, <χ²> vuelve a ser N_b.
    assert np.mean(values) == pytest.approx(n_bins, rel=0.1)


def test_covarianza_jackknife() -> None:
    replicas = np.array([[1.0, 2.0], [3.0, 2.0], [2.0, 5.0]])
    diff = replicas - replicas.mean(axis=0)
    np.testing.assert_allclose(jackknife_covariance(replicas), 2 / 3 * diff.T @ diff)
    with pytest.raises(ValueError):
        jackknife_covariance(replicas[:1])


def test_jackknife_de_particulas_aleatorias() -> None:
    pos = np.random.default_rng(5).uniform(0, 64.0, (20_000, 3))
    full, replicas = jackknife_power(pos, 64.0, 16, n_div=2)
    assert replicas.shape == (8, full.power.size)
    # Sin estructura, todas las réplicas miden ~0 tras restar el ruido.
    shot = 64.0**3 / 20_000
    assert np.all(np.abs(replicas.mean(axis=0)) < 0.5 * shot)
    with pytest.raises(ValueError):
        jackknife_power(pos, 64.0, 15, n_div=2)


@pytest.fixture(scope="module")
def mass_function() -> MassFunction:
    return MassFunction(Cosmology())


def test_sigma_de_m8_es_sigma8(mass_function: MassFunction) -> None:
    m8 = 4 / 3 * np.pi * 8.0**3 * mass_function.rho_m
    assert mass_function.sigma(np.array([m8]))[0] == pytest.approx(0.834, rel=1e-3)
    assert np.all(np.diff(mass_function.sigma(np.geomspace(1e11, 1e15, 10))) < 0)


def test_multiplicidades_normalizadas() -> None:
    nu = np.linspace(1e-4, 10, 200_000)
    assert np.trapezoid(press_schechter(nu) / nu, nu) == pytest.approx(1.0, rel=1e-3)
    assert np.trapezoid(sheth_tormen(nu) / nu, nu) == pytest.approx(1.0, rel=0.02)


def test_poisson_y_pearson() -> None:
    counts = np.array([0, 3, 10])
    lam = np.array([0.5, 2.0, 12.0])
    assert poisson_loglike(counts, lam) == pytest.approx(
        sps.poisson.logpmf(counts, lam).sum()
    )
    assert pearson_chi2(counts, lam) == pytest.approx(0.5 + 0.5 + 4 / 12)


def test_bins_de_masa() -> None:
    b = bin_masses(np.array([1e13, 2e13, 5e14]), 1e13, 1e15, per_decade=5)
    assert b.counts.size == 10 and b.counts.sum() == 3
    np.testing.assert_allclose(b.dlnm, np.log(10) / 5)
    np.testing.assert_allclose(b.centers[0], 1e13 * 10**0.1)
    with pytest.raises(ValueError):
        bin_masses(np.array([1.0]), 10.0, 1.0)


def test_el_ajuste_recupera_parametros_conocidos(mass_function: MassFunction) -> None:
    truth = (0.3, 0.75, 0.2)
    volume = 1e9  # caja grande: cuentas sin ruido apreciable
    edges = np.geomspace(1e13, 3e15, 13)
    expected = mass_function.expected_counts(
        edges, volume, lambda nu: sheth_tormen(nu, *truth)
    )
    binned = BinnedCounts(edges=edges, counts=np.round(expected).astype(np.int64))
    fit = fit_sheth_tormen(binned, mass_function, volume)
    np.testing.assert_allclose(fit.params, truth, rtol=0.02)
    ps = evaluate("PS", binned, mass_function, volume, press_schechter)
    assert fit.aic < ps.aic and fit.chi2_reduced < 0.1
    assert fit.aic == pytest.approx(6 - 2 * fit.loglike)
    assert fit.bic == pytest.approx(3 * np.log(12) - 2 * fit.loglike)


def test_bootstrap(mass_function: MassFunction) -> None:
    rng = np.random.default_rng(6)
    masses = 10 ** rng.uniform(13, 14.5, 400) * rng.pareto(3.0, 400).clip(0, 5) + 1e13
    edges = np.geomspace(1e13, masses.max() * 1.0001, 7)
    result = bootstrap_sheth_tormen(masses, edges, mass_function, 1e7, n_resamples=20)
    assert result.samples.shape == (20, 3)
    for interval in (*result.percentile, *result.bca):
        assert interval.low <= interval.high
