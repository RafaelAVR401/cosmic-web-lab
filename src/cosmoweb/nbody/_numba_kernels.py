"""Núcleos CIC compilados con Numba.

Se importan solo cuando se pide `backend="numba"`, para que el resto del
paquete no pague el tiempo de importar Numba.

Las posiciones llegan ya en unidades de celda, `u = x * n / L`, dentro de
[0, n].

Reparto en serie, interpolación en paralelo:

- La interpolación es trivial de paralelizar: cada partícula escribe solo su
  propia fila del resultado.
- El reparto no: si dos hilos suman a la vez en la misma celda, una de las
  sumas se pierde (condición de carrera). La solución habitual es que cada
  hilo reparta en su propia copia de la malla y sumar las copias al final.
  Se probó con 8 copias y, en un portátil de 2 núcleos, era más lento que el
  bucle en serie (poner a cero y sumar 8 mallas de 256³ cuesta más de lo que
  se gana), así que el reparto se queda en serie: más simple, sin carreras y
  con resultado idéntico bit a bit en cualquier máquina.
"""

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray


@njit(cache=True)
def _deposit_range(
    u: NDArray[np.float64],
    mass: NDArray[np.float64],
    n: int,
    start: int,
    stop: int,
    out: NDArray[np.float64],
) -> None:
    for p in range(start, stop):
        fx = np.floor(u[p, 0])
        fy = np.floor(u[p, 1])
        fz = np.floor(u[p, 2])
        dx = u[p, 0] - fx
        dy = u[p, 1] - fy
        dz = u[p, 2] - fz
        ix = int(fx) % n
        iy = int(fy) % n
        iz = int(fz) % n
        jx = (ix + 1) % n
        jy = (iy + 1) % n
        jz = (iz + 1) % n
        m = mass[p]
        tx = 1.0 - dx
        ty = 1.0 - dy
        tz = 1.0 - dz
        out[(ix * n + iy) * n + iz] += m * tx * ty * tz
        out[(ix * n + iy) * n + jz] += m * tx * ty * dz
        out[(ix * n + jy) * n + iz] += m * tx * dy * tz
        out[(ix * n + jy) * n + jz] += m * tx * dy * dz
        out[(jx * n + iy) * n + iz] += m * dx * ty * tz
        out[(jx * n + iy) * n + jz] += m * dx * ty * dz
        out[(jx * n + jy) * n + iz] += m * dx * dy * tz
        out[(jx * n + jy) * n + jz] += m * dx * dy * dz


def deposit_cic_numba(
    u: NDArray[np.float64], n: int, mass: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Reparto CIC; `u` son las posiciones en unidades de celda."""
    out = np.zeros(n * n * n)
    _deposit_range(u, mass, n, 0, u.shape[0], out)
    return out.reshape(n, n, n)


@njit(parallel=True, cache=True)
def interpolate_cic_numba(
    flat: NDArray[np.float64], u: NDArray[np.float64], n: int
) -> NDArray[np.float64]:
    """Interpolación CIC de `m` campos aplanados, forma (m, n³), a las partículas.

    Cada partícula escribe solo su propia fila del resultado, así que el
    bucle en paralelo no tiene condiciones de carrera.
    """
    n_part = u.shape[0]
    m = flat.shape[0]
    out = np.zeros((n_part, m))
    for p in prange(n_part):
        fx = np.floor(u[p, 0])
        fy = np.floor(u[p, 1])
        fz = np.floor(u[p, 2])
        dx = u[p, 0] - fx
        dy = u[p, 1] - fy
        dz = u[p, 2] - fz
        ix = int(fx) % n
        iy = int(fy) % n
        iz = int(fz) % n
        jx = (ix + 1) % n
        jy = (iy + 1) % n
        jz = (iz + 1) % n
        tx = 1.0 - dx
        ty = 1.0 - dy
        tz = 1.0 - dz
        for c in range(m):
            f = flat[c]
            out[p, c] = (
                f[(ix * n + iy) * n + iz] * tx * ty * tz
                + f[(ix * n + iy) * n + jz] * tx * ty * dz
                + f[(ix * n + jy) * n + iz] * tx * dy * tz
                + f[(ix * n + jy) * n + jz] * tx * dy * dz
                + f[(jx * n + iy) * n + iz] * dx * ty * tz
                + f[(jx * n + iy) * n + jz] * dx * ty * dz
                + f[(jx * n + jy) * n + iz] * dx * dy * tz
                + f[(jx * n + jy) * n + jz] * dx * dy * dz
            )
    return out


@njit(parallel=True, cache=True)
def interpolate_fd_gradient_numba(
    potential: NDArray[np.float64], u: NDArray[np.float64], n: int, spacing: float
) -> NDArray[np.float64]:
    """−∇Φ con diferencias centradas, evaluado directamente en las partículas.

    Equivale a calcular las tres mallas del gradiente y luego interpolarlas
    con CIC, pero sin crear esas mallas: en cada uno de los 8 vecinos de la
    partícula se calcula la diferencia centrada sobre la marcha. Ahorra
    memoria (3 mallas) y las pasadas de `np.roll`.

    Parameters
    ----------
    potential : ndarray
        Potencial aplanado, forma (n³,).
    u : ndarray
        Posiciones en unidades de celda, forma (N, 3).
    n : int
        Puntos de malla por lado.
    spacing : float
        Lado de una celda.
    """
    n_part = u.shape[0]
    out = np.zeros((n_part, 3))
    inv = 1.0 / (2.0 * spacing)
    for p in prange(n_part):
        fx = np.floor(u[p, 0])
        fy = np.floor(u[p, 1])
        fz = np.floor(u[p, 2])
        dx = u[p, 0] - fx
        dy = u[p, 1] - fy
        dz = u[p, 2] - fz
        base_x = int(fx) % n
        base_y = int(fy) % n
        base_z = int(fz) % n
        gx = 0.0
        gy = 0.0
        gz = 0.0
        for ox in range(2):
            ix = (base_x + ox) % n
            wx = dx if ox else 1.0 - dx
            for oy in range(2):
                iy = (base_y + oy) % n
                wy = dy if oy else 1.0 - dy
                for oz in range(2):
                    iz = (base_z + oz) % n
                    w = wx * wy * (dz if oz else 1.0 - dz)
                    gx += w * (
                        potential[(((ix + 1) % n) * n + iy) * n + iz]
                        - potential[(((ix - 1) % n) * n + iy) * n + iz]
                    )
                    gy += w * (
                        potential[(ix * n + (iy + 1) % n) * n + iz]
                        - potential[(ix * n + (iy - 1) % n) * n + iz]
                    )
                    gz += w * (
                        potential[(ix * n + iy) * n + (iz + 1) % n]
                        - potential[(ix * n + iy) * n + (iz - 1) % n]
                    )
        out[p, 0] = -gx * inv
        out[p, 1] = -gy * inv
        out[p, 2] = -gz * inv
    return out
