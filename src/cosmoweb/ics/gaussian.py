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
    *,
    fixed_amplitude: bool = False,
    invert_phases: bool = False,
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
    fixed_amplitude : bool, optional
        Campo de amplitud fija (*fixed*, Angulo y Pontzen 2016): cada modo
        tiene exactamente $\lvert\delta_\mathbf{k}\rvert^2 = P(k)\,V$ y solo
        la fase es aleatoria. Ya no es un campo gaussiano, pero su $P(k)$ no
        tiene varianza cósmica en las condiciones iniciales.
    invert_phases : bool, optional
        Suma $\pi$ a todas las fases ($\delta_\mathbf{k} \to -\delta_\mathbf{k}$):
        la pareja (*paired*) de la simulación con la misma semilla. Donde una
        tiene un pico, la otra tiene un valle.

    Returns
    -------
    ndarray of complex
        $\delta_\mathbf{k}$ en la convención de `rfftn` (sin normalizar), forma
        $(N, N, N/2 + 1)$. El modo $k = 0$ es cero.
    """
    noise = rng.standard_normal((grid.n, grid.n, grid.n))
    noise_k = fft.rfftn(noise, workers=-1)
    if fixed_amplitude:
        # El ruido blanco de varianza 1 tiene <|ruido_k|²> = N³: se conserva la
        # fase y se fija el módulo a ese valor esperado en todos los modos.
        modulus = np.abs(noise_k)
        noise_k = noise_k / np.where(modulus > 0, modulus, 1.0) * np.sqrt(grid.n**3)
    if invert_phases:
        noise_k = -noise_k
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
