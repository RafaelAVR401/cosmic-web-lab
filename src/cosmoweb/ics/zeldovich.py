r"""Condiciones iniciales con la aproximación de Zel'dovich.

Cada partícula parte de un punto $\mathbf{q}$ de una malla regular y se
desplaza

$$
\mathbf{x} = \mathbf{q} + D(a)\,\mathbf{\Psi}(\mathbf{q}),
\qquad
\mathbf{\Psi}_\mathbf{k} = \frac{i\mathbf{k}}{k^2}\,\delta_\mathbf{k}
\quad (\text{de modo que } \delta = -\nabla\cdot\mathbf{\Psi}),
$$

con velocidad peculiar
$\mathbf{v} = a\,H(a)\,f(a)\,D(a)\,\mathbf{\Psi}$.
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
    r"""Desplazamiento lineal $\mathbf{\Psi}$ a partir de $\delta_\mathbf{k}$.

    Parameters
    ----------
    delta_k : ndarray of complex
        Coeficientes de `rfftn` del campo de densidad lineal.
    grid : FourierGrid
        Malla.

    Returns
    -------
    ndarray
        $\mathbf{\Psi}$ con forma $(3, N, N, N)$, en $\mathrm{Mpc}/h$. Cumple
        $\delta = -\nabla\cdot\mathbf{\Psi}$ salvo en los modos de Nyquist,
        que se anulan.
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
    r"""Posiciones iniciales $\mathbf{q}$ en la malla, forma $(N^3, 3)$."""
    coords = np.arange(grid.n) * grid.cell_size
    qx, qy, qz = np.meshgrid(coords, coords, coords, indexing="ij")
    return np.stack([qx.ravel(), qy.ravel(), qz.ravel()], axis=1)


@dataclass(frozen=True)
class InitialConditions:
    r"""Partículas de las condiciones iniciales.

    Attributes
    ----------
    positions : ndarray
        Posiciones comóviles en $\mathrm{Mpc}/h$, forma $(N^3, 3)$, dentro de
        $[0, L)$.
    velocities : ndarray
        Velocidades peculiares en $\mathrm{km\,s^{-1}}$, forma $(N^3, 3)$.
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
    *,
    fixed_amplitude: bool = False,
    invert_phases: bool = False,
) -> InitialConditions:
    r"""Genera condiciones iniciales con la aproximación de Zel'dovich.

    El campo lineal se genera hoy ($a = 1$) y se escala con
    $D(a_\mathrm{initial})$.

    Parameters
    ----------
    cosmo : Cosmology
        Cosmología.
    n : int
        Partículas por lado ($N^3$ en total). Debe ser par.
    box_size : float
        Lado de la caja $L$ en $\mathrm{Mpc}/h$.
    a_initial : float
        Factor de escala inicial; típicamente $0.02$ ($z \approx 49$).
    seed : int
        Semilla del generador de números aleatorios.
    fixed_amplitude, invert_phases : bool, optional
        Simulaciones *paired-fixed* (ver `gaussian_field_fourier`).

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
    delta_k = gaussian_field_fourier(
        grid,
        power,
        rng,
        fixed_amplitude=fixed_amplitude,
        invert_phases=invert_phases,
    )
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
