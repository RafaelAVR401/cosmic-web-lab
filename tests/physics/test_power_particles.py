"""El estimador de P(k) de partículas corrige el ruido de Poisson y la ventana."""

import numpy as np
import pytest

from cosmoweb.cosmology import Cosmology
from cosmoweb.ics import zeldovich_ics
from cosmoweb.measure import measure_power, measure_power_particles
from cosmoweb.nbody import density_contrast


def test_particulas_aleatorias_no_tienen_potencia_tras_restar_el_ruido() -> None:
    rng = np.random.default_rng(3)
    box, n_part = 100.0, 50_000
    pos = rng.uniform(0, box, (n_part, 3))
    shot = box**3 / n_part
    for deconvolve in (False, True):
        spectrum = measure_power_particles(pos, box, 32, deconvolve=deconvolve)
        # En cada bin, compatible con cero (error relativo ~ 1/sqrt(modos)).
        tolerance = 4 * shot / np.sqrt(spectrum.n_modes) * (3 if deconvolve else 1)
        assert np.all(np.abs(spectrum.power) < tolerance)
    raw = measure_power_particles(
        pos, box, 32, deconvolve=False, subtract_shot_noise=False
    )
    # Sin corregir, a k bajo el ruido es del orden de V / N (allí C(k) ≈ 1).
    low = np.average(raw.power[:5], weights=raw.n_modes[:5])
    assert 0.75 * shot < low < 1.25 * shot
    assert raw.power[-1] < 0.7 * shot  # y a k alto el CIC lo reduce


def test_deconvolucionar_sube_la_potencia_a_k_alto() -> None:
    ics = zeldovich_ics(Cosmology(), n=32, box_size=256.0, a_initial=0.02, seed=1)
    pos = ics.positions
    plain = measure_power_particles(
        pos, 256.0, 64, deconvolve=False, subtract_shot_noise=False
    )
    fixed = measure_power_particles(pos, 256.0, 64, subtract_shot_noise=False)
    assert np.all(fixed.power[-5:] > plain.power[-5:])
    # A k bajo la ventana es ~1 y no cambia nada.
    assert fixed.power[0] == pytest.approx(plain.power[0], rel=0.01)
    # Sin correcciones, coincide con medir el campo de densidad directamente.
    direct = measure_power(density_contrast(pos, 64, 256.0), 256.0)
    np.testing.assert_allclose(plain.power, direct.power, rtol=1e-10)
