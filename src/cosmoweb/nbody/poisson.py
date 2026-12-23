r"""Ecuación de Poisson y fuerza gravitatoria en una malla periódica.

Con unidades $H_0 = 1$ y coordenadas comóviles, el potencial peculiar es
$\phi = \Phi / a$, donde $\Phi$ no depende explícitamente del tiempo:

$$
\nabla^2 \Phi = \tfrac{3}{2}\,\Omega_m\,\delta .
$$

En Fourier, $\nabla^2 \to -k^2$ y la ecuación se resuelve dividiendo:

$$
\Phi_\mathbf{k} = -\tfrac{3}{2}\,\Omega_m\,\frac{\delta_\mathbf{k}}{k^2},
\qquad \Phi_{\mathbf{k}=0} = 0 .
$$

La aceleración que entra en el integrador es $\mathbf{g} = -\nabla\Phi$, en
unidades de $H_0^2\,\mathrm{Mpc}/h$.

La FFT se usa sin factores de volumen: para resolver Poisson basta con que
la ida y la vuelta sean inversas, y la constante $V_c$ de la convención de
`cosmoweb.ics.grid` se cancela.
"""

from collections.abc import Iterator
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import fft

from cosmoweb.ics.grid import FourierGrid

GradientMethod = Literal["fourier", "finite"]


@lru_cache(maxsize=8)
def _grid(n: int, box_size: float) -> FourierGrid:
    """Malla de Fourier reutilizable: se calcula una vez por (n, L)."""
    return FourierGrid(n=n, box_size=box_size)


@lru_cache(maxsize=8)
def _inverse_laplacian(n: int, box_size: float) -> NDArray[np.float64]:
    """$-1/k^2$ en la malla de `rfftn`, con 0 en el modo k = 0."""
    k2 = _grid(n, box_size).kmag ** 2
    return np.where(k2 > 0.0, -1.0 / np.where(k2 > 0.0, k2, 1.0), 0.0)


def solve_poisson(
    source: NDArray[np.float64], box_size: float, workers: int = -1
) -> NDArray[np.float64]:
    r"""Resuelve $\nabla^2 \Phi = s$ en una caja periódica.

    Parameters
    ----------
    source : ndarray
        Término fuente $s$ de forma (n, n, n). Su media se ignora (el modo
        $k = 0$ no tiene solución periódica).
    box_size : float
        Lado de la caja $L$, en Mpc/h.
    workers : int, optional
        Hilos de la FFT (-1 = todos).

    Returns
    -------
    ndarray
        Potencial $\Phi$ de forma (n, n, n), con media cero.
    """
    n = source.shape[0]
    source_k = fft.rfftn(source, workers=workers)
    return np.asarray(
        fft.irfftn(
            source_k * _inverse_laplacian(n, box_size), s=source.shape, workers=workers
        )
    )


def gradient(
    potential: NDArray[np.float64],
    box_size: float,
    method: GradientMethod = "fourier",
    workers: int = -1,
) -> NDArray[np.float64]:
    r"""Gradiente de un campo periódico.

    Parameters
    ----------
    potential : ndarray
        Campo de forma (n, n, n).
    box_size : float
        Lado de la caja $L$, en Mpc/h.
    method : {"fourier", "finite"}, optional
        `"fourier"` multiplica por $i\mathbf{k}$ (exacto para los modos de la
        malla; la componente de Nyquist se anula). `"finite"` usa diferencias
        centradas de segundo orden, $[f_{i+1} - f_{i-1}]/(2\Delta)$, con la
        periodicidad aplicada mediante `np.roll`.
    workers : int, optional
        Hilos de la FFT.

    Returns
    -------
    ndarray
        Las tres componentes, forma (3, n, n, n).
    """
    n = potential.shape[0]
    if method == "finite":
        spacing = box_size / n
        return np.stack(
            [
                (np.roll(potential, -1, axis=ax) - np.roll(potential, 1, axis=ax))
                / (2.0 * spacing)
                for ax in range(3)
            ]
        )
    if method != "fourier":
        raise ValueError(f"método de gradiente desconocido: {method!r}")
    grid = _grid(n, box_size)
    potential_k = fft.rfftn(potential, workers=workers)
    out = np.empty((3, n, n, n))
    for axis, (k_axis, nyq) in enumerate(
        zip(grid.kvec, grid.nyquist_mask, strict=True)
    ):
        component = np.where(nyq, 0.0, 1j * k_axis * potential_k)
        out[axis] = fft.irfftn(component, s=potential.shape, workers=workers)
    return out


def acceleration_components(
    delta: NDArray[np.float64],
    box_size: float,
    omega_m: float,
    method: GradientMethod = "finite",
    workers: int = -1,
) -> Iterator[NDArray[np.float64]]:
    r"""Componentes de la aceleración $\mathbf{g} = -\nabla\Phi$.

    El potencial cumple $\nabla^2\Phi = \tfrac32\Omega_m\delta$.

    Devuelve las tres componentes una a una (un generador) para no tener las
    tres mallas en memoria a la vez: con una malla de $256^3$ cada componente
    ocupa 134 MB.

    Parameters
    ----------
    delta : ndarray
        Contraste de densidad, forma (n, n, n).
    box_size : float
        Lado de la caja $L$, en Mpc/h.
    omega_m : float
        Densidad de materia actual.
    method : {"finite", "fourier"}, optional
        Cómo se calcula el gradiente (ver `gradient`).
    workers : int, optional
        Hilos de la FFT.

    Yields
    ------
    ndarray
        $g_x$, $g_y$ y $g_z$ en la malla, cada una de forma (n, n, n).
    """
    n = delta.shape[0]
    potential_k = fft.rfftn(1.5 * omega_m * delta, workers=workers)
    potential_k *= _inverse_laplacian(n, box_size)
    if method == "finite":
        potential = fft.irfftn(potential_k, s=delta.shape, workers=workers)
        spacing = box_size / n
        for axis in range(3):
            yield -(
                np.roll(potential, -1, axis=axis) - np.roll(potential, 1, axis=axis)
            ) / (2.0 * spacing)
    elif method == "fourier":
        grid = _grid(n, box_size)
        for k_axis, nyq in zip(grid.kvec, grid.nyquist_mask, strict=True):
            component = np.where(nyq, 0.0, -1j * k_axis * potential_k)
            yield np.asarray(fft.irfftn(component, s=delta.shape, workers=workers))
    else:
        raise ValueError(f"método de gradiente desconocido: {method!r}")


def acceleration_field(
    delta: NDArray[np.float64],
    box_size: float,
    omega_m: float,
    method: GradientMethod = "finite",
    workers: int = -1,
) -> NDArray[np.float64]:
    r"""Las tres componentes de $\mathbf{g}$ juntas, forma (3, n, n, n).

    Ver `acceleration_components`.
    """
    return np.stack(
        list(acceleration_components(delta, box_size, omega_m, method, workers))
    )
