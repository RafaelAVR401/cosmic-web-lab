"""Condiciones iniciales con la aproximación de Zel'dovich.

Cada partícula parte de un punto q de una malla regular y se desplaza
x = q + D(a) Ψ(q), con Ψ_k = i k δ_k / k² (de modo que δ = −∇·Ψ) y
velocidad peculiar v = a H(a) f(a) D(a) Ψ.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import fft

from cosmoweb.cosmology import Cosmology, LinearPower
from cosmoweb.ics.gaussian import gaussian_field_fourier
from cosmoweb.ics.grid import FourierGrid


def displacement_field(
    delta_k: NDArray[np.complex128], grid: FourierGrid
) -> NDArray[np.float64]:
    """Campo de desplazamiento lineal Ψ a partir de δ_k.

    Parameters
    ----------
    delta_k : ndarray of complex
        Coeficientes de `rfftn` del campo de densidad lineal.
    grid : FourierGrid
        Malla.

    Returns
    -------
    ndarray
        Ψ con forma (3, N, N, N), en Mpc/h. Cumple δ = −∇·Ψ salvo en los
        modos de Nyquist, que se anulan.
    """
    k2 = grid.kmag**2
    k2_safe = np.where(k2 > 0.0, k2, 1.0)
    psi = np.empty((3, grid.n, grid.n, grid.n))
    axes = zip(grid.kvec, grid.nyquist_mask, strict=True)
    for axis, (k_axis, nyq) in enumerate(axes):
        psi_k = 1j * k_axis * delta_k / k2_safe
        psi_k = np.where(nyq, 0.0, psi_k)
        psi_k[0, 0, 0] = 0.0
        psi[axis] = fft.irfftn(psi_k, s=(grid.n,) * 3, workers=-1)
    return psi


def lagrangian_grid(grid: FourierGrid) -> NDArray[np.float64]:
    """Posiciones iniciales q en los vértices de la malla, forma (N³, 3)."""
    coords = np.arange(grid.n) * grid.cell_size
    qx, qy, qz = np.meshgrid(coords, coords, coords, indexing="ij")
    return np.stack([qx.ravel(), qy.ravel(), qz.ravel()], axis=1)


@dataclass(frozen=True)
class InitialConditions:
    """Partículas de las condiciones iniciales.

    Attributes
    ----------
    positions : ndarray
        Posiciones comóviles en Mpc/h, forma (N³, 3), dentro de [0, L).
    velocities : ndarray
        Velocidades peculiares en km/s, forma (N³, 3).
    a : float
        Factor de escala inicial.
    grid : FourierGrid
        Malla usada.
    cosmo : Cosmology
        Cosmología.
    seed : int
        Semilla del generador.
    """

    positions: NDArray[np.float64]
    velocities: NDArray[np.float64]
    a: float
    grid: FourierGrid
    cosmo: Cosmology
    seed: int


def zeldovich_ics(
    cosmo: Cosmology,
    n: int,
    box_size: float,
    a_initial: float,
    seed: int,
) -> InitialConditions:
    """Genera condiciones iniciales con la aproximación de Zel'dovich.

    El campo lineal se genera hoy (a = 1) y se escala con D(a_initial).

    Parameters
    ----------
    cosmo : Cosmology
        Cosmología.
    n : int
        Partículas por lado (N³ en total). Debe ser par.
    box_size : float
        Lado de la caja en Mpc/h.
    a_initial : float
        Factor de escala inicial; típicamente 0,02 (z ≈ 49).
    seed : int
        Semilla del generador de números aleatorios.

    Returns
    -------
    InitialConditions
        Posiciones y velocidades de las partículas.
    """
    if not 0.0 < a_initial < 1.0:
        raise ValueError("a_initial debe estar en (0, 1)")
    grid = FourierGrid(n=n, box_size=box_size)
    power = LinearPower(cosmo)
    rng = np.random.default_rng(seed)
    delta_k = gaussian_field_fourier(grid, power, rng)
    psi = displacement_field(delta_k, grid).reshape(3, -1).T

    growth = float(cosmo.growth_factor(a_initial))
    rate = float(cosmo.growth_rate(a_initial))
    hubble = float(cosmo.hubble(a_initial))

    positions = np.mod(lagrangian_grid(grid) + growth * psi, box_size)
    velocities = a_initial * hubble * rate * growth * psi
    return InitialConditions(
        positions=positions,
        velocities=velocities,
        a=a_initial,
        grid=grid,
        cosmo=cosmo,
        seed=seed,
    )
