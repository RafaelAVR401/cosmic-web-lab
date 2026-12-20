"""Tests de la malla de Fourier."""

import numpy as np
import pytest

from cosmoweb.ics import FourierGrid


def test_escalas_caracteristicas() -> None:
    grid = FourierGrid(n=64, box_size=256.0)
    assert grid.cell_size == 4.0
    assert grid.cell_volume == 64.0
    assert grid.volume == 256.0**3
    assert grid.k_fundamental == pytest.approx(2 * np.pi / 256.0)
    assert grid.k_nyquist == pytest.approx(np.pi * 64 / 256.0)


def test_forma_de_la_malla_de_fourier() -> None:
    grid = FourierGrid(n=16, box_size=100.0)
    assert grid.rfft_shape == (16, 16, 9)
    assert grid.kmag.shape == grid.rfft_shape


def test_modo_cero_y_maximo() -> None:
    grid = FourierGrid(n=16, box_size=100.0)
    assert grid.kmag[0, 0, 0] == 0.0
    assert grid.kmag.max() == pytest.approx(np.sqrt(3) * grid.k_nyquist)


def test_mascaras_de_nyquist() -> None:
    grid = FourierGrid(n=8, box_size=10.0)
    nyq_x, _, nyq_z = grid.nyquist_mask
    assert nyq_x.sum() == 1  # el índice n/2 del eje completo
    assert nyq_z[..., -1].all()
    assert not nyq_z[..., :-1].any()


@pytest.mark.parametrize("n", [0, 1, 7])
def test_n_impar_o_pequeno_da_error(n: int) -> None:
    with pytest.raises(ValueError):
        FourierGrid(n=n, box_size=100.0)


def test_caja_no_positiva_da_error() -> None:
    with pytest.raises(ValueError):
        FourierGrid(n=8, box_size=0.0)
