"""Función de transferencia de la materia.

Implementa el ajuste sin oscilaciones bariónicas ("no-wiggle") de
Eisenstein & Hu (1998), ApJ 496, 605, ecuaciones 26 y 28–31.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cosmoweb.cosmology.background import Cosmology

T_CMB: float = 2.7255
"""Temperatura actual del fondo de microondas, en K."""


def eisenstein_hu_nowiggle(
    k: ArrayLike, cosmo: Cosmology, t_cmb: float = T_CMB
) -> NDArray[np.float64]:
    r"""Función de transferencia de Eisenstein & Hu sin BAO.

    Parameters
    ----------
    k : array_like
        Número de onda $k$ en $h\,\mathrm{Mpc}^{-1}$.
    cosmo : Cosmology
        Cosmología.
    t_cmb : float, optional
        Temperatura del CMB en K.

    Returns
    -------
    ndarray
        T(k), con T → 1 cuando k → 0.
    """
    k = np.asarray(k, dtype=np.float64)
    h = cosmo.h
    omh2 = cosmo.omega_m * h**2
    obh2 = cosmo.omega_b * h**2
    fb = cosmo.omega_b / cosmo.omega_m
    theta = t_cmb / 2.7

    # Escala de sonido aproximada, en Mpc (ec. 26)
    s = 44.5 * np.log(9.83 / omh2) / np.sqrt(1.0 + 10.0 * obh2**0.75)
    # Supresión por bariones (ec. 31)
    alpha_gamma = (
        1.0 - 0.328 * np.log(431.0 * omh2) * fb + 0.38 * np.log(22.3 * omh2) * fb**2
    )
    k_mpc = k * h  # k en 1/Mpc
    gamma_eff = (
        cosmo.omega_m
        * h
        * (alpha_gamma + (1.0 - alpha_gamma) / (1.0 + (0.43 * k_mpc * s) ** 4))
    )  # ec. 30
    q = k * theta**2 / gamma_eff  # ec. 28 (k en h/Mpc)
    l0 = np.log(2.0 * np.e + 1.8 * q)
    c0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    return np.asarray(l0 / (l0 + c0 * q**2))  # ec. 29
