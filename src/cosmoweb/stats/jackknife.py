r"""Jackknife espacial del espectro de potencias dentro de una sola caja.

La caja se divide en $N_d^3$ subcajas. En cada réplica se quita una subcaja
(sus partículas), se mide $P(k)$ con el resto y la covarianza se estima con
la dispersión entre réplicas:

$$
\hat C^{\mathrm{JK}}_{ij} = \frac{N - 1}{N} \sum_{r=1}^{N}
    (P_i^r - \bar P_i)(P_j^r - \bar P_j), \qquad N = N_d^3 .
$$

El factor $(N - 1)/N$ (y no $1/(N - 1)$) compensa que las réplicas
comparten casi todos los datos y por eso se parecen mucho entre sí.

Al quitar una subcaja, la región vacía no debe contar como un vacío real:
se calcula $\delta$ con la densidad media del volumen que queda, se pone
$\delta = 0$ en la subcaja quitada y el espectro se divide por la fracción
de volumen que queda, $f_V = 1 - 1/N$. Se aplican las mismas correcciones
de ventana y ruido de Poisson que en `measure_power_particles`.
"""

import numpy as np
from numpy.typing import NDArray
from scipy import fft

from cosmoweb.ics.grid import FourierGrid
from cosmoweb.measure.power_spectrum import PowerSpectrum, bin_by_k
from cosmoweb.nbody.mesh import deposit_cic


def jackknife_power(
    positions: NDArray[np.float64],
    box_size: float,
    n_mesh: int,
    n_div: int = 3,
    n_bins: int | None = None,
) -> tuple[PowerSpectrum, NDArray[np.float64]]:
    """P(k) de la caja entera y de cada réplica jackknife.

    Parameters
    ----------
    positions : ndarray
        Posiciones (N, 3) en Mpc/h.
    box_size : float
        Lado de la caja.
    n_mesh : int
        Malla del reparto CIC (múltiplo de `n_div`).
    n_div : int, optional
        Subcajas por lado; hay `n_div**3` réplicas.
    n_bins : int, optional
        Bins de k (por defecto, hasta la frecuencia de Nyquist).

    Returns
    -------
    full : PowerSpectrum
        Espectro de la caja entera (sin quitar nada).
    replicas : ndarray
        Espectros de las réplicas, forma (n_div**3, n_bins).
    """
    if n_mesh % n_div:
        raise ValueError("n_mesh debe ser múltiplo de n_div")
    grid = FourierGrid(n=n_mesh, box_size=box_size)
    counts = deposit_cic(positions, n_mesh, box_size)
    cell = n_mesh // n_div
    labels = (np.arange(n_mesh) // cell).astype(np.int64)
    sub = (
        labels[:, None, None] * n_div**2
        + labels[None, :, None] * n_div
        + labels[None, None, :]
    )

    # Las mismas correcciones que `measure_power_particles`: ruido de Poisson
    # con aliasing de CIC y ventana CIC, para comparar con el conjunto.
    half = [k * grid.cell_size / 2 for k in grid.kvec]
    window2 = np.ones(grid.rfft_shape)
    aliased = np.ones(grid.rfft_shape)
    for x in half:
        window2 = window2 * np.sinc(x / np.pi) ** 4
        aliased = aliased * (1 - 2 / 3 * np.sin(x) ** 2)

    def spectrum(mask: NDArray[np.bool_]) -> PowerSpectrum:
        kept = counts * mask
        mean = kept.sum() / mask.sum()
        delta = np.where(mask, kept / mean - 1.0, 0.0)
        delta_k = grid.cell_volume * fft.rfftn(delta, workers=-1)
        volume = grid.volume * mask.mean()
        power = np.abs(delta_k) ** 2 / volume - volume / kept.sum() * aliased
        return bin_by_k(power / window2, grid, n_bins)

    full = spectrum(np.ones_like(counts, dtype=bool))
    replicas = np.stack([spectrum(sub != r).power for r in range(n_div**3)])
    return full, replicas


def jackknife_covariance(replicas: NDArray[np.float64]) -> NDArray[np.float64]:
    """Covarianza jackknife, (N−1)/N · Σ (P_r − P̄)(P_r − P̄)ᵀ."""
    replicas = np.asarray(replicas, dtype=np.float64)
    n = replicas.shape[0]
    if n < 2:
        raise ValueError("hacen falta al menos 2 réplicas")
    diff = replicas - replicas.mean(axis=0)
    return np.asarray((n - 1) / n * diff.T @ diff)
