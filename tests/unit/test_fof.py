"""Tests de Friends-of-Friends y de las propiedades de los halos."""

from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cosmoweb.cosmology import Cosmology
from cosmoweb.halos import (
    find_halos,
    friends_of_friends,
    halo_properties,
    particle_mass,
)
from cosmoweb.halos.fof import NO_HALO
from cosmoweb.units import RHO_CRIT

BOX = 100.0


def _clump(center: tuple[float, float, float], n: int, radius: float, seed: int):
    rng = np.random.default_rng(seed)
    return np.asarray(center) + rng.uniform(-radius, radius, size=(n, 3))


def test_dos_grumos_separados_dan_dos_halos_ordenados_por_tamano() -> None:
    pos = np.vstack(
        [_clump((20, 20, 20), 30, 0.5, 1), _clump((70, 70, 70), 50, 0.5, 2)]
    )
    labels = friends_of_friends(pos, BOX, linking_length=1.0, min_members=20)
    assert set(labels) == {0, 1}
    # El halo 0 es el más grande (50 partículas).
    assert np.sum(labels == 0) == 50
    assert np.all(labels[30:] == 0)


def test_grupos_pequenos_no_son_halos() -> None:
    pos = np.vstack([_clump((20, 20, 20), 30, 0.5, 1), _clump((70, 70, 70), 5, 0.5, 2)])
    labels = friends_of_friends(pos, BOX, linking_length=1.0, min_members=20)
    assert np.all(labels[30:] == NO_HALO)


def test_un_halo_que_cruza_el_borde_es_uno_solo() -> None:
    pos = _clump((0.0, 50.0, 50.0), 40, 0.6, 3)
    pos = np.mod(pos, BOX)  # la mitad queda cerca de x = 100
    labels = friends_of_friends(pos, BOX, linking_length=1.0, min_members=20)
    assert np.all(labels == 0)


def test_el_centro_respeta_la_periodicidad() -> None:
    pos = np.mod(_clump((0.0, 50.0, 50.0), 40, 0.6, 3), BOX)
    labels = np.zeros(len(pos), dtype=np.int64)
    catalog = halo_properties(labels, pos, np.zeros_like(pos), BOX, 1.0)
    x = catalog.position[0, 0]
    # El centro está junto a x = 0 (o x = 100), no en x = 50.
    assert min(x, BOX - x) < 0.5


def test_masa_y_velocidad_media() -> None:
    pos = _clump((50, 50, 50), 25, 0.5, 4)
    vel = np.tile([100.0, -50.0, 0.0], (25, 1))
    labels = np.zeros(25, dtype=np.int64)
    catalog = halo_properties(labels, pos, vel, BOX, 2.0)
    assert catalog.mass[0] == pytest.approx(50.0)
    np.testing.assert_allclose(catalog.velocity[0], [100.0, -50.0, 0.0])
    assert len(catalog) == 1


def test_masa_de_particula() -> None:
    cosmo = Cosmology()
    m = particle_mass(cosmo, 256.0, 128**3)
    assert m == pytest.approx(cosmo.omega_m * RHO_CRIT * 256.0**3 / 128**3)


def test_red_uniforme_con_b_pequeno_no_tiene_halos() -> None:
    n = 8
    grid = (np.indices((n, n, n)).reshape(3, -1).T + 0.5) * (BOX / n)
    catalog = find_halos(grid, np.zeros_like(grid), BOX, 1.0, b=0.2, min_members=2)
    assert len(catalog) == 0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"linking_length": 0.0}, "linking_length"),
        ({"min_members": 0}, "min_members"),
    ],
)
def test_parametros_invalidos(kwargs: dict[str, Any], message: str) -> None:
    args: dict[str, Any] = {"linking_length": 1.0, "min_members": 20} | kwargs
    with pytest.raises(ValueError, match=message):
        friends_of_friends(np.zeros((5, 3)), BOX, **args)


def test_posiciones_con_forma_incorrecta() -> None:
    with pytest.raises(ValueError):
        friends_of_friends(np.zeros((5, 2)), BOX, linking_length=1.0)


@settings(max_examples=25, deadline=None)
@given(shift=st.tuples(*[st.floats(0, BOX, allow_nan=False)] * 3))
def test_trasladar_la_caja_no_cambia_los_halos(
    shift: tuple[float, float, float],
) -> None:
    pos = np.vstack(
        [_clump((20, 20, 20), 30, 0.5, 1), _clump((70, 70, 70), 50, 0.5, 2)]
    )
    base = friends_of_friends(pos, BOX, linking_length=1.0)
    moved = friends_of_friends(
        np.mod(pos + np.asarray(shift), BOX), BOX, linking_length=1.0
    )
    np.testing.assert_array_equal(base, moved)
