"""La fuerza del PM entre dos partículas sigue la ley 1/r².

Se coloca una partícula fuente y se mide la fuerza radial a distancia r,
promediada en 200 direcciones al azar, frente a la de una masa puntual:

    g(r) = (3/2) Ω_m · L³ / (4π r²)

(la fuente es una sola partícula en la caja, así que su δ integrado vale L³).

- Por debajo de ~2 celdas la fuerza está suavizada por la malla: CIC reparte
  la masa en un cubo de una celda y la fuerza se anula en r = 0.
- Por encima de ~L/8 aparecen las imágenes periódicas de la fuente, que tiran
  en sentido contrario: a L/4 la fuerza es un ~7 % menor que 1/r².
"""

import numpy as np
import pytest

from cosmoweb.nbody import acceleration_field, deposit_cic, interpolate_cic

L = 256.0
N = 64
SPACING = L / N
OMEGA_M = 0.3


def _radial_force_ratio(radii: np.ndarray) -> np.ndarray:
    source = np.array([[L / 2 + 0.3 * SPACING, L / 2 + 0.1 * SPACING, L / 2]])
    delta = deposit_cic(source, N, L) * N**3 - 1.0
    g = acceleration_field(delta, L, OMEGA_M)
    rng = np.random.default_rng(0)
    point_mass = 1.5 * OMEGA_M * L**3 / (4 * np.pi)
    ratios = []
    for r in radii:
        directions = rng.normal(size=(200, 3))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        g_part = interpolate_cic(g, source + r * directions, L)
        radial = -(g_part * directions).sum(axis=1)
        ratios.append(radial.mean() * r**2 / point_mass)
    return np.array(ratios)


def test_ley_del_inverso_del_cuadrado_entre_pocas_celdas_y_l_octavos() -> None:
    radii = np.geomspace(3 * SPACING, L / 8, 8)
    assert _radial_force_ratio(radii) == pytest.approx(1.0, abs=0.03)


def test_hasta_l_cuartos_solo_pesan_las_imagenes_periodicas() -> None:
    radii = np.geomspace(L / 8, L / 4, 4)
    ratios = _radial_force_ratio(radii)
    assert np.all(ratios > 0.88)
    assert np.all(np.diff(ratios) < 0)  # cada vez más baja: las imágenes pesan más


def test_la_fuerza_esta_suavizada_a_menos_de_una_celda() -> None:
    ratios = _radial_force_ratio(np.array([0.5 * SPACING, SPACING]))
    assert np.all(ratios < 0.5)
