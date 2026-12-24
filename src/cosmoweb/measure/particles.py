r"""Espectro de potencias de un conjunto de partículas.

Repartir partículas en una malla con CIC introduce dos efectos que se
corrigen aquí, modo a modo:

- **Ruido de Poisson.** Con $N_p$ partículas discretas, $|\delta_\mathbf{k}|^2/V$
  tiene un sesgo aditivo. Tras el reparto CIC y su *aliasing*, ese sesgo no
  es $V/N_p$ sino $V/N_p \cdot C(\mathbf{k})$, con
  $C(\mathbf{k}) = \prod_i \left[1 - \tfrac{2}{3}\sin^2(k_i\Delta/2)\right]$
  (Jing 2005). Se resta.
- **Ventana CIC.** El reparto suaviza el campo: cada modo queda multiplicado
  por $W(\mathbf{k}) = \prod_i \mathrm{sinc}^2(k_i\Delta/2)$. Se divide la
  potencia por $W^2$.

Falta el *aliasing* de la señal (la potencia de escalas menores que la celda
que se pliega sobre las mayores), que se trata en el módulo 5. Por eso
conviene quedarse con $k \lesssim k_\mathrm{Ny}/2$.
"""

import numpy as np
from numpy.typing import NDArray
from scipy import fft

from cosmoweb.ics.grid import FourierGrid
from cosmoweb.measure.power_spectrum import PowerSpectrum, bin_by_k
from cosmoweb.nbody.mesh import Backend, density_contrast


def measure_power_particles(
    positions: NDArray[np.float64],
    box_size: float,
    n_mesh: int,
    *,
    deconvolve: bool = True,
    subtract_shot_noise: bool = True,
    backend: Backend = "numpy",
) -> PowerSpectrum:
    """P(k) de partículas de igual masa en una caja periódica.

    Parameters
    ----------
    positions : ndarray
        Posiciones de forma (N, 3), en Mpc/h.
    box_size : float
        Lado de la caja, en Mpc/h.
    n_mesh : int
        Puntos de malla por lado para el reparto CIC.
    deconvolve : bool, optional
        Divide por la ventana CIC.
    subtract_shot_noise : bool, optional
        Resta el ruido de Poisson, V / N · C(k).
    backend : {"numpy", "numba"}, optional
        Implementación del reparto.
    """
    grid = FourierGrid(n=n_mesh, box_size=box_size)
    delta = density_contrast(positions, n_mesh, box_size, backend)
    delta_k = grid.cell_volume * fft.rfftn(delta, workers=-1)
    power = np.abs(delta_k) ** 2 / grid.volume
    half_cell = [k_axis * grid.cell_size / 2 for k_axis in grid.kvec]
    if subtract_shot_noise:
        aliased_shot = np.ones(grid.rfft_shape)
        for x in half_cell:
            aliased_shot = aliased_shot * (1 - 2 / 3 * np.sin(x) ** 2)
        power = power - grid.volume / positions.shape[0] * aliased_shot
    if deconvolve:
        window = np.ones(grid.rfft_shape)
        for x in half_cell:
            window = window * np.sinc(x / np.pi) ** 2
        power = power / window**2
    return bin_by_k(power, grid)
