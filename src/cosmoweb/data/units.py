"""Conversión de unidades de las fuentes externas a las del proyecto.

Es el único sitio del código donde se convierten unidades de datos externos.
Cada fuente usa las suyas:

| Fuente | Longitud | Masa | Velocidad |
| --- | --- | --- | --- |
| cosmoweb | Mpc/h | M☉/h | km/s (peculiar) |
| IllustrisTNG | ckpc/h | 10¹⁰ M☉/h | km/s, a dividir por a |
| Quijote (FoF) | kpc/h | 10¹⁰ M☉/h | km/s, a dividir por a |

En los catálogos de grupos de TNG y de Quijote, la velocidad peculiar se
obtiene dividiendo `GroupVel` por a, es decir, multiplicando por (1 + z).
Ver la documentación de cada fuente.

Las funciones devuelven float64; al guardar en el lago se convierten a float32
donde basta esa precisión.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cosmoweb.units import KPC_TO_MPC, TNG_MASS_UNIT

KPC_H_TO_MPC_H = KPC_TO_MPC
"""De kpc/h (o ckpc/h) a Mpc/h comóviles."""

GADGET_MASS_TO_MSUN_H = TNG_MASS_UNIT
"""De 10¹⁰ M☉/h (unidad de masa de Gadget, TNG y Quijote) a M☉/h."""


def kpc_to_mpc(length: ArrayLike) -> NDArray[np.float64]:
    """Longitudes en kpc/h → Mpc/h."""
    return np.asarray(length, dtype=np.float64) * KPC_H_TO_MPC_H


def gadget_mass_to_msun(mass: ArrayLike) -> NDArray[np.float64]:
    """Masas en 10¹⁰ M☉/h → M☉/h."""
    return np.asarray(mass, dtype=np.float64) * GADGET_MASS_TO_MSUN_H


def group_velocity_to_peculiar(velocity: ArrayLike, a: float) -> NDArray[np.float64]:
    """`GroupVel` (km/s/a) de TNG y Quijote → velocidad peculiar en km/s.

    Parameters
    ----------
    velocity : array_like
        Velocidad tal como viene en el catálogo.
    a : float
        Factor de escala del snapshot (1 a z = 0, donde no cambia nada).
    """
    if not 0.0 < a <= 1.0:
        raise ValueError("a debe estar en (0, 1]")
    return np.asarray(velocity, dtype=np.float64) / a
