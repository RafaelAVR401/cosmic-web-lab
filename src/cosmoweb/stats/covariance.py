r"""Covarianza del espectro de potencias y $\chi^2$ con covarianzas estimadas.

Con $N_s$ simulaciones independientes, la covarianza muestral entre los bins
$i$ y $j$ es

$$
\hat C_{ij} = \frac{1}{N_s - 1} \sum_{s=1}^{N_s}
    (P_i^s - \bar P_i)(P_j^s - \bar P_j).
$$

$\hat C$ es insesgada, pero su **inversa no**: con pocas simulaciones,
$\hat C^{-1}$ sobreestima la precisión y el $\chi^2$ sale demasiado grande.
Hartlap, Simon y Schneider (2007) dan el factor que lo corrige cuando los
datos son gaussianos:

$$
\Psi = \frac{N_s - N_b - 2}{N_s - 1}\, \hat C^{-1},
$$

con $N_b$ bins. Si $N_s \le N_b + 2$ la inversa ni siquiera existe de forma
fiable: hacen falta bastantes más simulaciones que bins.

Para resolver con la covarianza nunca se calcula `inv(C)`: se factoriza con
Cholesky ($C = L L^\mathsf{T}$) y se resuelve el sistema, que es más estable
y más rápido.
"""

import numpy as np
from numpy.typing import NDArray
from scipy import linalg


def sample_covariance(samples: NDArray[np.float64]) -> NDArray[np.float64]:
    """Covarianza muestral insesgada de `samples`, de forma (N_s, N_b)."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[0] < 2:
        raise ValueError("hacen falta al menos 2 muestras en un array (N_s, N_b)")
    return np.asarray(np.cov(samples, rowvar=False, ddof=1))


def correlation(cov: NDArray[np.float64]) -> NDArray[np.float64]:
    r"""Matriz de correlación $r_{ij} = C_{ij} / \sqrt{C_{ii} C_{jj}}$."""
    sigma = np.sqrt(np.diag(cov))
    return np.asarray(cov / np.outer(sigma, sigma))


def gaussian_covariance(
    power: NDArray[np.float64], n_modes: NDArray[np.float64]
) -> NDArray[np.float64]:
    r"""Predicción gaussiana: diagonal, $C_{ii} = 2 P_i^2 / N_{\mathrm{modos},i}$.

    `n_modes` cuenta los modos de la esfera completa, la mitad de ellos
    independientes (por eso el 2, y no 1).
    """
    return np.diag(2.0 * np.asarray(power) ** 2 / np.asarray(n_modes))


def hartlap_factor(n_sims: int, n_bins: int) -> float:
    """Factor de Hartlap (N_s − N_b − 2)/(N_s − 1) para la inversa de la covarianza."""
    if n_sims <= n_bins + 2:
        raise ValueError(
            f"con {n_sims} simulaciones y {n_bins} bins la inversa no es fiable: "
            "hacen falta más de N_b + 2 simulaciones"
        )
    return (n_sims - n_bins - 2) / (n_sims - 1)


def chi2(
    residual: NDArray[np.float64],
    cov: NDArray[np.float64],
    *,
    n_sims: int | None = None,
) -> float:
    r"""$\chi^2 = r^\mathsf{T} C^{-1} r$ resolviendo con Cholesky.

    Parameters
    ----------
    residual : ndarray
        Datos menos modelo, longitud $N_b$.
    cov : ndarray
        Covarianza $(N_b, N_b)$, simétrica y definida positiva.
    n_sims : int, optional
        Si la covarianza se estimó con `n_sims` simulaciones, se aplica el
        factor de Hartlap.
    """
    residual = np.asarray(residual, dtype=np.float64)
    cho = linalg.cho_factor(cov, lower=True)
    value = float(residual @ linalg.cho_solve(cho, residual))
    if n_sims is not None:
        value *= hartlap_factor(n_sims, residual.size)
    return value


def gaussian_loglike(residual: NDArray[np.float64], cov: NDArray[np.float64]) -> float:
    r"""Log-verosimilitud gaussiana, $-\tfrac12[\chi^2 + \ln\det(2\pi C)]$.

    El determinante sale de la diagonal de Cholesky,
    $\ln\det C = 2\sum_i \ln L_{ii}$, sin calcularlo directamente (que
    desbordaría con muchos bins).
    """
    cho = linalg.cho_factor(cov, lower=True)
    logdet = 2.0 * float(np.sum(np.log(np.diag(cho[0]))))
    n = residual.size
    return -0.5 * (chi2(residual, cov) + logdet + n * np.log(2 * np.pi))
