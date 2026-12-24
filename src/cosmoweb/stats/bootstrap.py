r"""Intervalos bootstrap de los parámetros ajustados de Sheth–Tormen.

El bootstrap no paramétrico remuestrea los **halos** con reemplazo, vuelve
a contar en los mismos bins y vuelve a ajustar. La dispersión de los
parámetros entre remuestras aproxima su incertidumbre sin suponer nada
sobre su distribución.

Dos formas de convertir esas remuestras en un intervalo del 68 %:

- **Percentil**: los percentiles 16 y 84 de las remuestras. Sencillo, pero
  sesgado si la distribución del estimador es asimétrica o está desplazada.
- **BCa** (*bias-corrected and accelerated*): corrige el sesgo (cuántas
  remuestras quedan por debajo del valor original) y la asimetría (con un
  jackknife). Es el método por defecto de `scipy.stats.bootstrap`.

El jackknife de BCa quita los halos de uno en uno: con 4 000 halos serían
4 000 ajustes. Pero el ajuste solo depende de las cuentas por bin, y quitar
un halo solo cambia el bin en el que está: hay tantas cuentas distintas como
bins. Por eso el estadístico guarda en caché el ajuste de cada vector de
cuentas, y el jackknife cuesta unos pocos ajustes.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from cosmoweb.stats.massfunction import (
    BinnedCounts,
    MassFunction,
    fit_sheth_tormen,
)


@dataclass(frozen=True)
class Interval:
    """Intervalo de un parámetro."""

    low: float
    high: float


@dataclass(frozen=True)
class BootstrapResult:
    """Intervalos de (A, a, p) por dos métodos y las remuestras."""

    estimate: tuple[float, float, float]
    percentile: tuple[Interval, Interval, Interval]
    bca: tuple[Interval, Interval, Interval]
    samples: NDArray[np.float64]
    bca_valid: bool = True


def _intervals(
    low: NDArray[np.float64], high: NDArray[np.float64]
) -> tuple[Interval, Interval, Interval]:
    a, b, c = (Interval(float(lo), float(hi)) for lo, hi in zip(low, high, strict=True))
    return a, b, c


def bootstrap_sheth_tormen(
    masses: NDArray[np.float64],
    edges: NDArray[np.float64],
    model: MassFunction,
    volume: float,
    *,
    n_resamples: int = 499,
    confidence: float = 0.68,
    seed: int = 0,
) -> BootstrapResult:
    """Intervalos percentil y BCa de (A, a, p) remuestreando halos."""
    masses = np.asarray(masses, dtype=np.float64)
    cache: dict[bytes, NDArray[np.float64]] = {}

    def fit(sample: NDArray[np.float64]) -> NDArray[np.float64]:
        counts, _ = np.histogram(sample, bins=edges)
        key = counts.tobytes()
        if key not in cache:
            binned = BinnedCounts(edges=edges, counts=counts.astype(np.int64))
            cache[key] = np.asarray(fit_sheth_tormen(binned, model, volume).params)
        return cache[key]

    estimate = fit(masses)
    with warnings.catch_warnings():
        # Con muy pocos halos, BCa puede no estar definido (y lo avisa): en
        # ese caso se usa el intervalo percentil y se indica en `bca_valid`.
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", stats.DegenerateDataWarning)
        res = stats.bootstrap(
            (masses,),
            fit,
            vectorized=False,
            n_resamples=n_resamples,
            confidence_level=confidence,
            method="BCa",
            random_state=np.random.default_rng(seed),
        )
    samples = np.asarray(res.bootstrap_distribution).T
    # El intervalo percentil sale de las mismas remuestras: no hace falta
    # repetir el bootstrap.
    tail = 50 * (1 - confidence)
    low_p, high_p = np.percentile(samples, [tail, 100 - tail], axis=0)
    low_b, high_b = res.confidence_interval
    bca_valid = bool(np.all(np.isfinite(low_b)) and np.all(np.isfinite(high_b)))
    if not bca_valid:
        low_b, high_b = low_p, high_p
    return BootstrapResult(
        estimate=tuple(float(v) for v in estimate),  # type: ignore[arg-type]
        percentile=_intervals(low_p, high_p),
        bca=_intervals(low_b, high_b),
        bca_valid=bca_valid,
        samples=samples,
    )
