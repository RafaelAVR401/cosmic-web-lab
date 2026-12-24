r"""Función de masa de halos: medida, modelos y ajuste por máxima verosimilitud.

**Modelos.** Un halo de masa $M$ se forma a partir de una esfera de radio
$R$ con $M = \tfrac{4\pi}{3}\bar\rho_m R^3$. La varianza lineal del campo
suavizado a esa escala, $\sigma(M)$, y la altura del pico
$\nu = \delta_c / \sigma(M, z)$, con $\delta_c = 1{,}686$, determinan la
abundancia:

$$
\frac{dn}{d\ln M} = \frac{\bar\rho_m}{M}\, f(\nu)
    \left|\frac{d\ln\sigma}{d\ln M}\right|,
$$

$$
f_\mathrm{PS}(\nu) = \sqrt{\frac{2}{\pi}}\,\nu\, e^{-\nu^2/2}, \qquad
f_\mathrm{ST}(\nu) = A\sqrt{\frac{2a}{\pi}}
    \left[1 + (a\nu^2)^{-p}\right] \nu\, e^{-a\nu^2/2}.
$$

Press–Schechter (1974) supone colapso esférico; Sheth y Tormen (1999) lo
corrigen con colapso elipsoidal ($A = 0{,}322$, $a = 0{,}707$, $p = 0{,}3$).

**Medida.** Se cuentan halos en bins logarítmicos de masa. Las cuentas son
de Poisson, no gaussianas: en la cola de alta masa hay 0, 1 o 2 halos por
bin y la aproximación gaussiana ($\sigma = \sqrt{N}$, con $N = 0$ dando
$\sigma = 0$) falla. Por eso el ajuste maximiza la verosimilitud de Poisson:

$$
\ln \mathcal{L} = \sum_i \left[N_i \ln \lambda_i - \lambda_i - \ln N_i!\right],
\qquad \lambda_i = V \int_{\text{bin } i} \frac{dn}{d\ln M}\, d\ln M .
$$
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, special

from cosmoweb.cosmology import Cosmology, LinearPower
from cosmoweb.units import RHO_CRIT

DELTA_C = 1.686
ST_DEFAULT = (0.322, 0.707, 0.3)
"""Parámetros de Sheth–Tormen (A, a, p) de partida."""

Multiplicity = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def press_schechter(nu: NDArray[np.float64]) -> NDArray[np.float64]:
    """Multiplicidad de Press–Schechter, f(ν) = √(2/π) ν exp(−ν²/2)."""
    nu = np.asarray(nu, dtype=np.float64)
    return np.asarray(np.sqrt(2 / np.pi) * nu * np.exp(-(nu**2) / 2))


def sheth_tormen(
    nu: NDArray[np.float64], A: float = 0.322, a: float = 0.707, p: float = 0.3
) -> NDArray[np.float64]:
    """Multiplicidad de Sheth–Tormen con parámetros (A, a, p)."""
    nu = np.asarray(nu, dtype=np.float64)
    anu2 = a * nu**2
    return np.asarray(
        A * np.sqrt(2 * a / np.pi) * (1 + anu2 ** (-p)) * nu * np.exp(-anu2 / 2)
    )


@dataclass(frozen=True)
class MassFunction:
    r"""$dn/d\ln M$ de una cosmología a un redshift, para cualquier $f(\nu)$.

    $\sigma(M)$ se tabula una vez en una rejilla logarítmica de masas,
    integrando en $\ln k$ (`LinearPower.sigma`), y su derivada se calcula
    con `np.gradient` en escala logarítmica. Después todo se interpola.
    """

    cosmo: Cosmology
    redshift: float = 0.0
    log_m_min: float = 10.0
    log_m_max: float = 16.5
    n_table: int = 400

    @cached_property
    def rho_m(self) -> float:
        """Densidad media de materia, en (M☉/h)/(Mpc/h)³."""
        return self.cosmo.omega_m * RHO_CRIT

    @cached_property
    def _table(self) -> tuple[NDArray[np.float64], ...]:
        log_m = np.linspace(self.log_m_min, self.log_m_max, self.n_table)
        mass = 10.0**log_m
        radius = np.cbrt(3 * mass / (4 * np.pi * self.rho_m))
        a = 1.0 / (1.0 + self.redshift)
        sigma = LinearPower(self.cosmo).sigma(radius, a=a)
        dlns_dlnm = np.gradient(np.log(sigma), np.log(mass))
        return log_m, sigma, dlns_dlnm

    def sigma(self, mass: NDArray[np.float64]) -> NDArray[np.float64]:
        """σ(M, z) del campo lineal."""
        log_m, sigma, _ = self._table
        return np.asarray(np.interp(np.log10(mass), log_m, sigma))

    def nu(self, mass: NDArray[np.float64]) -> NDArray[np.float64]:
        """Altura del pico ν = δ_c / σ(M, z)."""
        return DELTA_C / self.sigma(mass)

    def dn_dlnm(
        self, mass: NDArray[np.float64], multiplicity: Multiplicity = press_schechter
    ) -> NDArray[np.float64]:
        """dn/dlnM en (Mpc/h)⁻³ con la multiplicidad dada."""
        mass = np.asarray(mass, dtype=np.float64)
        log_m, sigma, dlns = self._table
        nu = DELTA_C / np.interp(np.log10(mass), log_m, sigma)
        slope = np.abs(np.interp(np.log10(mass), log_m, dlns))
        return np.asarray(self.rho_m / mass * multiplicity(nu) * slope)

    def expected_counts(
        self,
        edges: NDArray[np.float64],
        volume: float,
        multiplicity: Multiplicity = press_schechter,
        n_sub: int = 16,
    ) -> NDArray[np.float64]:
        r"""Halos esperados en cada bin, $V \int dn/d\ln M\, d\ln M$.

        Se integra con `n_sub` subintervalos por bin (regla del trapecio en
        $\ln M$): con bins anchos, evaluar solo en el centro subestima o
        sobreestima según la curvatura.
        """
        lnm = np.log(np.asarray(edges, dtype=np.float64))
        out = np.empty(lnm.size - 1)
        for i, (lo, hi) in enumerate(zip(lnm[:-1], lnm[1:], strict=True)):
            x = np.linspace(lo, hi, n_sub + 1)
            out[i] = volume * np.trapezoid(self.dn_dlnm(np.exp(x), multiplicity), x)
        return out


@dataclass(frozen=True)
class BinnedCounts:
    """Cuentas de halos en bins logarítmicos de masa."""

    edges: NDArray[np.float64]
    counts: NDArray[np.int64]

    @property
    def centers(self) -> NDArray[np.float64]:
        """Centro geométrico de cada bin (centro en log M)."""
        return np.asarray(np.sqrt(self.edges[1:] * self.edges[:-1]))

    @property
    def dlnm(self) -> NDArray[np.float64]:
        """Anchura de cada bin en ln M."""
        return np.asarray(np.diff(np.log(self.edges)))


def bin_masses(
    masses: NDArray[np.float64], m_min: float, m_max: float, per_decade: int = 5
) -> BinnedCounts:
    """Cuenta halos entre `m_min` y `m_max` en bins con `per_decade` por década."""
    if not 0 < m_min < m_max:
        raise ValueError("se necesita 0 < m_min < m_max")
    n_bins = max(1, int(np.ceil(per_decade * np.log10(m_max / m_min))))
    edges = np.geomspace(m_min, m_max, n_bins + 1)
    counts, _ = np.histogram(masses, bins=edges)
    return BinnedCounts(edges=edges, counts=counts.astype(np.int64))


def poisson_loglike(counts: NDArray[np.int64], expected: NDArray[np.float64]) -> float:
    """ln L de Poisson, Σ [N ln λ − λ − ln N!]."""
    expected = np.clip(np.asarray(expected, dtype=np.float64), 1e-300, None)
    counts = np.asarray(counts, dtype=np.float64)
    return float(
        np.sum(counts * np.log(expected) - expected - special.gammaln(counts + 1))
    )


def pearson_chi2(counts: NDArray[np.int64], expected: NDArray[np.float64]) -> float:
    """χ² de Pearson, Σ (N − λ)²/λ, con la varianza del modelo (no la de los datos)."""
    expected = np.asarray(expected, dtype=np.float64)
    return float(np.sum((np.asarray(counts) - expected) ** 2 / expected))


@dataclass(frozen=True)
class FitResult:
    """Resultado de un modelo frente a unas cuentas."""

    name: str
    params: tuple[float, ...]
    n_free: int
    loglike: float
    chi2: float
    n_bins: int

    @property
    def dof(self) -> int:
        """Grados de libertad, bins menos parámetros libres."""
        return self.n_bins - self.n_free

    @property
    def chi2_reduced(self) -> float:
        """χ² por grado de libertad."""
        return self.chi2 / self.dof

    @property
    def aic(self) -> float:
        """Criterio de Akaike, 2k − 2 ln L."""
        return 2 * self.n_free - 2 * self.loglike

    @property
    def bic(self) -> float:
        """Criterio bayesiano de Schwarz, k ln n − 2 ln L."""
        return self.n_free * np.log(self.n_bins) - 2 * self.loglike


def evaluate(
    name: str,
    binned: BinnedCounts,
    model: MassFunction,
    volume: float,
    multiplicity: Multiplicity,
    params: tuple[float, ...] = (),
    n_free: int = 0,
) -> FitResult:
    """ln L de Poisson y χ² de Pearson de un modelo sin ajustar (o ya ajustado)."""
    expected = model.expected_counts(binned.edges, volume, multiplicity)
    return FitResult(
        name=name,
        params=params,
        n_free=n_free,
        loglike=poisson_loglike(binned.counts, expected),
        chi2=pearson_chi2(binned.counts, expected),
        n_bins=binned.counts.size,
    )


def fit_sheth_tormen(
    binned: BinnedCounts,
    model: MassFunction,
    volume: float,
    start: tuple[float, float, float] = ST_DEFAULT,
) -> FitResult:
    """Ajusta (A, a, p) de Sheth–Tormen maximizando la verosimilitud de Poisson.

    Se minimiza −ln L con Nelder–Mead (no necesita derivadas) dentro de
    límites físicos: A, a > 0 y p < 0,5 (con p ≥ 0,5 la función de masa no
    es integrable en ν → 0).
    """

    def negative(theta: NDArray[np.float64]) -> float:
        A, a, p = theta
        if A <= 0 or a <= 0 or not -1.0 < p < 0.5:
            return np.inf
        expected = model.expected_counts(
            binned.edges, volume, lambda nu: sheth_tormen(nu, A, a, p)
        )
        return -poisson_loglike(binned.counts, expected)

    result = optimize.minimize(
        negative,
        np.asarray(start),
        method="Nelder-Mead",
        options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 4000},
    )
    A, a, p = (float(v) for v in result.x)
    return evaluate(
        "Sheth–Tormen ajustado",
        binned,
        model,
        volume,
        lambda nu: sheth_tormen(nu, A, a, p),
        params=(A, a, p),
        n_free=3,
    )
