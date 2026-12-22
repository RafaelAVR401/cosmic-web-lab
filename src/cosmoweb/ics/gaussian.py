"""Campos aleatorios gaussianos con un espectro de potencias dado."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy import fft

from cosmoweb.ics.grid import FourierGrid

PowerFunction = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def gaussian_field_fourier(
    grid: FourierGrid,
    power: PowerFunction,
    rng: np.random.Generator,
) -> NDArray[np.complex128]:
    r"""Coeficientes de la FFT real de un campo gaussiano con espectro $P(k)$.

    Se genera ruido blanco real de varianza 1 en cada celda, se transforma
    y cada modo se multiplica por $\sqrt{P(k)/V_c}$. Partir de ruido real
    garantiza la simetría hermítica y, con la misma semilla, las mismas
    fases para cualquier espectro.

    Parameters
    ----------
    grid : FourierGrid
        Malla.
    power : callable
        $P(k)$ en $(\mathrm{Mpc}/h)^3$, con $k$ en $h\,\mathrm{Mpc}^{-1}$.
    rng : numpy.random.Generator
        Generador de números aleatorios.

    Returns
    -------
    ndarray of complex
        $\delta_\mathbf{k}$ en la convención de `rfftn` (sin normalizar), forma
        $(N, N, N/2 + 1)$. El modo $k = 0$ es cero.
    """
    noise = rng.standard_normal((grid.n, grid.n, grid.n))
    noise_k = fft.rfftn(noise, workers=-1)
    amplitude = np.sqrt(power(grid.kmag) / grid.cell_volume)
    delta_k = noise_k * amplitude
    delta_k[0, 0, 0] = 0.0
    return np.asarray(delta_k)


def gaussian_field(
    grid: FourierGrid,
    power: PowerFunction,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    r"""Campo de contraste de densidad gaussiano en el espacio real.

    Parameters
    ----------
    grid : FourierGrid
        Malla.
    power : callable
        $P(k)$ en $(\mathrm{Mpc}/h)^3$, con $k$ en $h\,\mathrm{Mpc}^{-1}$.
    rng : numpy.random.Generator
        Generador de números aleatorios.

    Returns
    -------
    ndarray
        $\delta(\mathbf{x})$ de forma $(N, N, N)$, con media cero.
    """
    delta_k = gaussian_field_fourier(grid, power, rng)
    return np.asarray(fft.irfftn(delta_k, s=(grid.n,) * 3, workers=-1))
