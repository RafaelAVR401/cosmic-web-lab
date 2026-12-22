"""Estimador del espectro de potencias de un campo en una malla.

Versión sencilla para campos definidos directamente en la malla (sin
partículas). En el módulo 5 se ampliará con el reparto CIC, la
deconvolución de la ventana y la resta del ruido de Poisson.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import fft

from cosmoweb.ics.grid import FourierGrid


@dataclass(frozen=True)
class PowerSpectrum:
    r"""Espectro medido en capas de $k$.

    Attributes
    ----------
    k : ndarray
        Media de $\lvert\mathbf{k}\rvert$ de los modos de cada capa, en
        $h\,\mathrm{Mpc}^{-1}$.
    power : ndarray
        $P(k)$ estimado en $(\mathrm{Mpc}/h)^3$.
    n_modes : ndarray
        Número de modos de cada capa en la esfera completa de k. La mitad
        son independientes, porque $\delta_{-\mathbf{k}} = \delta^*_\mathbf{k}$.
    """

    k: NDArray[np.float64]
    power: NDArray[np.float64]
    n_modes: NDArray[np.int64]

    @property
    def gaussian_error(self) -> NDArray[np.float64]:
        r"""Error gaussiano de cada capa, $\sigma_P = P\sqrt{2/N_\text{modos}}$."""
        return np.asarray(self.power * np.sqrt(2.0 / self.n_modes))


def _half_space_weights(grid: FourierGrid) -> NDArray[np.float64]:
    r"""Peso de cada coeficiente de `rfftn` en la esfera completa de $k$.

    Los planos $k_z = 0$ y $k_z = k_\mathrm{Ny}$ aparecen una vez; el resto
    representa también a su modo opuesto, así que cuenta doble.
    """
    weights = np.full(grid.rfft_shape, 2.0)
    weights[..., 0] = 1.0
    weights[..., -1] = 1.0
    return weights


def bin_by_k(
    values: NDArray[np.float64], grid: FourierGrid, n_bins: int | None = None
) -> PowerSpectrum:
    r"""Promedia una magnitud de Fourier en capas de $\lvert\mathbf{k}\rvert$.

    Las capas tienen anchura $k_f$ y van desde $k_f/2$ hasta $k_\mathrm{Ny}$. El
    modo $k = 0$ se excluye.

    Parameters
    ----------
    values : ndarray
        Magnitud con la forma de `rfftn`, $(N, N, N/2 + 1)$.
    grid : FourierGrid
        Malla.
    n_bins : int, optional
        Número de capas. Por defecto, hasta $k_\mathrm{Ny}$.

    Returns
    -------
    PowerSpectrum
        Media ponderada en cada capa.
    """
    kf = grid.k_fundamental
    if n_bins is None:
        n_bins = int(grid.k_nyquist / kf)
    edges = kf * (np.arange(n_bins + 1) + 0.5)
    weights = _half_space_weights(grid).ravel()
    kmag = grid.kmag.ravel()
    flat = values.ravel()
    index = np.digitize(kmag, edges) - 1
    valid = (index >= 0) & (index < n_bins)

    counts = np.bincount(index[valid], weights=weights[valid], minlength=n_bins)
    k_sum = np.bincount(index[valid], weights=(weights * kmag)[valid], minlength=n_bins)
    v_sum = np.bincount(index[valid], weights=(weights * flat)[valid], minlength=n_bins)
    filled = counts > 0
    return PowerSpectrum(
        k=k_sum[filled] / counts[filled],
        power=v_sum[filled] / counts[filled],
        n_modes=counts[filled].astype(np.int64),
    )


def measure_power(
    delta: NDArray[np.float64], box_size: float, n_bins: int | None = None
) -> PowerSpectrum:
    r"""Mide el espectro de potencias de un campo en una malla periódica.

    $$
    \hat P(k) = \frac{\langle \lvert\delta_\mathbf{k}\rvert^2 \rangle}{V},
    \qquad
    \delta_\mathbf{k} = V_c \cdot \texttt{rfftn}(\delta_\mathbf{x}).
    $$

    Parameters
    ----------
    delta : ndarray
        Contraste de densidad de forma $(N, N, N)$.
    box_size : float
        Lado de la caja $L$ en $\mathrm{Mpc}/h$.
    n_bins : int, optional
        Número de capas de k.

    Returns
    -------
    PowerSpectrum
        Espectro medido.
    """
    n = delta.shape[0]
    if delta.shape != (n, n, n):
        raise ValueError("delta debe ser un cubo (N, N, N)")
    grid = FourierGrid(n=n, box_size=box_size)
    delta_k = grid.cell_volume * fft.rfftn(delta, workers=-1)
    power_modes = np.abs(delta_k) ** 2 / grid.volume
    return bin_by_k(power_modes, grid, n_bins)
