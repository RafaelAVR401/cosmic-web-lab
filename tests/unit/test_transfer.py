"""Tests de la función de transferencia de Eisenstein & Hu."""

import numpy as np
import pytest

from cosmoweb.cosmology import Cosmology, eisenstein_hu_nowiggle


def test_transferencia_tiende_a_uno_a_gran_escala() -> None:
    assert eisenstein_hu_nowiggle(1e-5, Cosmology()) == pytest.approx(1.0, abs=1e-4)


def test_transferencia_es_decreciente() -> None:
    k = np.logspace(-4, 2, 300)
    transfer = eisenstein_hu_nowiggle(k, Cosmology())
    assert np.all(np.diff(transfer) < 0)


def test_transferencia_esta_entre_cero_y_uno() -> None:
    transfer = eisenstein_hu_nowiggle(np.logspace(-4, 3, 100), Cosmology())
    assert np.all((transfer > 0) & (transfer <= 1))


def test_mas_bariones_suprimen_mas_potencia() -> None:
    k = 0.1
    pocos = eisenstein_hu_nowiggle(k, Cosmology(omega_b=0.02))
    muchos = eisenstein_hu_nowiggle(k, Cosmology(omega_b=0.08))
    assert muchos < pocos


def test_mas_materia_desplaza_el_maximo_a_k_mayor() -> None:
    k = 0.1
    poca = eisenstein_hu_nowiggle(k, Cosmology(omega_m=0.2))
    mucha = eisenstein_hu_nowiggle(k, Cosmology(omega_m=0.4))
    assert mucha > poca
