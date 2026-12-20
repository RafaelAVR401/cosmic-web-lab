"""Tests de propiedades: deben cumplirse para cualquier cosmología válida."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from cosmoweb.cosmology import Cosmology, LinearPower


@st.composite
def cosmologies(draw: st.DrawFn) -> Cosmology:
    omega_m = draw(st.floats(0.1, 1.0))
    omega_b = draw(st.floats(0.01, min(0.09, 0.5 * omega_m)))
    return Cosmology(
        omega_m=omega_m,
        omega_b=omega_b,
        h=draw(st.floats(0.5, 0.9)),
        n_s=draw(st.floats(0.9, 1.05)),
        sigma8=draw(st.floats(0.6, 1.0)),
    )


@settings(max_examples=25, deadline=None)
@given(cosmologies())
def test_crecimiento_es_creciente(cosmo: Cosmology) -> None:
    growth = cosmo.growth_factor(np.linspace(0.05, 1.0, 12))
    assert np.all(np.diff(growth) > 0)
    assert growth[-1] == 1.0 or abs(growth[-1] - 1.0) < 1e-12


@settings(max_examples=25, deadline=None)
@given(cosmologies())
def test_sigma_es_decreciente(cosmo: Cosmology) -> None:
    sigma = LinearPower(cosmo).sigma(np.logspace(0, 2, 10))
    assert np.all(np.diff(sigma) < 0)
