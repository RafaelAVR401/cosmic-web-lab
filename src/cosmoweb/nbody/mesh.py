r"""Reparto de masa en la malla e interpolación con Cloud-in-Cell (CIC).

Convención: la malla tiene $N^3$ puntos en las posiciones
$\mathbf{x}_\mathbf{i} = \Delta\,\mathbf{i}$, con $\Delta = L/N$; cada punto
representa la celda de lado $\Delta$ centrada en él. Es la misma convención
que la malla lagrangiana de las condiciones iniciales, así que una partícula
sin desplazar cae exactamente sobre un punto de la malla.

CIC trata cada partícula como un cubo de lado $\Delta$ y reparte su masa
entre los 8 puntos de malla que lo rodean, con pesos proporcionales al
volumen solapado:

$$
w(d) = 1 - |d| \quad \text{si } |d| < 1, \qquad d = (x - x_i)/\Delta,
$$

en cada eje; el peso total es el producto de los tres. La interpolación usa
los mismos pesos, condición necesaria para que una partícula no se ejerza
fuerza a sí misma.

Hay dos implementaciones con el mismo resultado:

- `"numpy"`: vectorizada con `np.bincount`, una pasada por vecino.
- `"numba"`: bucles compilados con Numba, más rápidos y sin arrays
  temporales de tamaño $8N$.
"""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

Backend = Literal["numpy", "numba"]

_CORNERS = tuple((ox, oy, oz) for ox in (0, 1) for oy in (0, 1) for oz in (0, 1))


def _cell_coordinates(
    positions: NDArray[np.float64], n: int, box_size: float
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Índice del punto de malla inferior y distancia a él, en unidades de celda.

    Returns
    -------
    tuple of ndarray
        `(i0, d)`, ambos de forma $(N_p, 3)$: `i0` en $[0, N)$ y `d` en
        $[0, 1)$.
    """
    u = np.mod(positions, box_size) * (n / box_size)
    i0 = np.floor(u)
    d = u - i0
    return np.mod(i0.astype(np.int64), n), d


def _check_positions(positions: NDArray[np.float64]) -> None:
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions debe tener forma (N, 3)")


def deposit_cic(
    positions: NDArray[np.float64],
    n: int,
    box_size: float,
    mass: NDArray[np.float64] | float = 1.0,
    backend: Backend = "numpy",
) -> NDArray[np.float64]:
    """Reparte la masa de las partículas en una malla periódica con CIC.

    Parameters
    ----------
    positions : ndarray
        Posiciones de forma (N_p, 3), en Mpc/h. Se aplican condiciones
        periódicas, así que pueden estar fuera de [0, L).
    n : int
        Puntos de malla por lado.
    box_size : float
        Lado de la caja L, en Mpc/h.
    mass : float or ndarray, optional
        Masa de cada partícula (un escalar o un array de forma (N_p,)).
    backend : {"numpy", "numba"}, optional
        Implementación.

    Returns
    -------
    ndarray
        Masa en cada punto de malla, forma (n, n, n). Su suma es la masa total.
    """
    _check_positions(positions)
    masses = np.broadcast_to(np.asarray(mass, dtype=np.float64), positions.shape[:1])
    if backend == "numba":
        from cosmoweb.nbody._numba_kernels import deposit_cic_numba

        u = np.mod(positions, box_size) * (n / box_size)
        return deposit_cic_numba(
            np.ascontiguousarray(u), n, np.ascontiguousarray(masses)
        )
    if backend != "numpy":
        raise ValueError(f"backend desconocido: {backend!r}")

    i0, d = _cell_coordinates(positions, n, box_size)
    i1 = np.mod(i0 + 1, n)
    out = np.zeros(n**3)
    for ox, oy, oz in _CORNERS:
        ix = i1[:, 0] if ox else i0[:, 0]
        iy = i1[:, 1] if oy else i0[:, 1]
        iz = i1[:, 2] if oz else i0[:, 2]
        wx = d[:, 0] if ox else 1.0 - d[:, 0]
        wy = d[:, 1] if oy else 1.0 - d[:, 1]
        wz = d[:, 2] if oz else 1.0 - d[:, 2]
        linear = (ix * n + iy) * n + iz
        out += np.bincount(linear, weights=masses * wx * wy * wz, minlength=n**3)
    return out.reshape(n, n, n)


def density_contrast(
    positions: NDArray[np.float64],
    n: int,
    box_size: float,
    backend: Backend = "numpy",
) -> NDArray[np.float64]:
    r"""Contraste de densidad $\delta$ en la malla, con partículas de igual masa.

    $$
    \delta_\mathbf{i} = \frac{m_\mathbf{i}}{\bar m} - 1,
    \qquad \bar m = N_p / n^3,
    $$

    donde $m_\mathbf{i}$ es el número de partículas repartido en el punto
    $\mathbf{i}$ por CIC.
    """
    counts = deposit_cic(positions, n, box_size, backend=backend)
    mean = positions.shape[0] / n**3
    return counts / mean - 1.0


def interpolate_cic(
    field: NDArray[np.float64],
    positions: NDArray[np.float64],
    box_size: float,
    backend: Backend = "numpy",
) -> NDArray[np.float64]:
    """Interpola uno o varios campos de la malla a las partículas con CIC.

    Parameters
    ----------
    field : ndarray
        Campo de forma (n, n, n), o (m, n, n, n) para m componentes (por
        ejemplo, las tres de la aceleración).
    positions : ndarray
        Posiciones de forma (N_p, 3), en Mpc/h.
    box_size : float
        Lado de la caja L, en Mpc/h.
    backend : {"numpy", "numba"}, optional
        Implementación.

    Returns
    -------
    ndarray
        Valores en las partículas: forma (N_p,) para un campo, o (N_p, m)
        para m componentes.
    """
    _check_positions(positions)
    single = field.ndim == 3
    stacked = field[np.newaxis] if single else field
    n = stacked.shape[-1]
    if stacked.shape[1:] != (n, n, n):
        raise ValueError("field debe tener forma (n, n, n) o (m, n, n, n)")
    flat = np.ascontiguousarray(stacked.reshape(stacked.shape[0], -1))

    if backend == "numba":
        from cosmoweb.nbody._numba_kernels import interpolate_cic_numba

        u = np.mod(positions, box_size) * (n / box_size)
        out = interpolate_cic_numba(flat, np.ascontiguousarray(u), n)
    elif backend == "numpy":
        i0, d = _cell_coordinates(positions, n, box_size)
        i1 = np.mod(i0 + 1, n)
        out = np.zeros((positions.shape[0], flat.shape[0]))
        for ox, oy, oz in _CORNERS:
            ix = i1[:, 0] if ox else i0[:, 0]
            iy = i1[:, 1] if oy else i0[:, 1]
            iz = i1[:, 2] if oz else i0[:, 2]
            wx = d[:, 0] if ox else 1.0 - d[:, 0]
            wy = d[:, 1] if oy else 1.0 - d[:, 1]
            wz = d[:, 2] if oz else 1.0 - d[:, 2]
            linear = (ix * n + iy) * n + iz
            out += (wx * wy * wz)[:, np.newaxis] * flat[:, linear].T
    else:
        raise ValueError(f"backend desconocido: {backend!r}")
    return out[:, 0] if single else out


def interpolate_force_finite(
    potential: NDArray[np.float64],
    positions: NDArray[np.float64],
    box_size: float,
    backend: Backend = "numpy",
) -> NDArray[np.float64]:
    r"""$-\nabla\Phi$ con diferencias centradas, interpolado a las partículas.

    Con `"numpy"` calcula las tres mallas del gradiente con `np.roll` y las
    interpola. Con `"numba"` hace lo mismo sin crear las mallas (ver
    `_numba_kernels.interpolate_fd_gradient_numba`); los dos dan el mismo
    resultado.

    Parameters
    ----------
    potential : ndarray
        Potencial $\Phi$ de forma (n, n, n).
    positions : ndarray
        Posiciones de forma (N_p, 3), en Mpc/h.
    box_size : float
        Lado de la caja $L$, en Mpc/h.
    backend : {"numpy", "numba"}, optional
        Implementación.

    Returns
    -------
    ndarray
        Aceleración en cada partícula, forma (N_p, 3).
    """
    _check_positions(positions)
    n = potential.shape[0]
    spacing = box_size / n
    if backend == "numba":
        from cosmoweb.nbody._numba_kernels import interpolate_fd_gradient_numba

        u = np.mod(positions, box_size) * (n / box_size)
        flat = np.ascontiguousarray(potential).reshape(-1)
        return np.asarray(
            interpolate_fd_gradient_numba(flat, np.ascontiguousarray(u), n, spacing)
        )
    if backend != "numpy":
        raise ValueError(f"backend desconocido: {backend!r}")
    out = np.empty_like(positions, dtype=np.float64)
    for axis in range(3):
        component = -(
            np.roll(potential, -1, axis=axis) - np.roll(potential, 1, axis=axis)
        ) / (2.0 * spacing)
        out[:, axis] = interpolate_cic(component, positions, box_size)
    return out
