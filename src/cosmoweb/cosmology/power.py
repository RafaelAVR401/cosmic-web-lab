"""Espectro de potencias lineal y varianza del campo suavizado."""

from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import simpson

from cosmoweb.cosmology.background import Cosmology
from cosmoweb.cosmology.transfer import eisenstein_hu_nowiggle

R8: float = 8.0
r"""Radio de suavizado que define $\sigma_8$, en $\mathrm{Mpc}/h$."""

_LNK_MIN = np.log(1e-5)
_LNK_MAX = np.log(1e3)
_N_INTEGRATION = 8001


def tophat_window(x: ArrayLike) -> NDArray[np.float64]:
    r"""Transformada de Fourier del filtro top-hat esférico.

    $$
    W(x) = \frac{3\,(\sin x - x\cos x)}{x^3}.
    $$

    Para $x < 10^{-3}$ se usa el desarrollo de Taylor $1 - x^2/10$, porque
    la fórmula directa pierde precisión por cancelación catastrófica.

    Parameters
    ----------
    x : array_like
        Argumento adimensional, $x = kR$.

    Returns
    -------
    ndarray
        $W(x)$, con $W(0) = 1$.
    """
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-3
    safe = np.where(small, 1.0, x)
    exact = 3.0 * (np.sin(safe) - safe * np.cos(safe)) / safe**3
    return np.where(small, 1.0 - x**2 / 10.0, exact)


class LinearPower:
    r"""Espectro de potencias lineal de la materia, normalizado a $\sigma_8$.

    $$
    P(k, a) = A\, k^{n_s}\, T^2(k)\, D^2(a),
    $$

    con $T(k)$ de Eisenstein & Hu sin BAO y $A$ fijada para que
    $\sigma(R = 8\ \mathrm{Mpc}/h,\ a = 1) = \sigma_8$.

    Parameters
    ----------
    cosmo : Cosmology
        Cosmología.
    """

    def __init__(self, cosmo: Cosmology) -> None:
        self.cosmo = cosmo

    def _shape(self, k: NDArray[np.float64]) -> NDArray[np.float64]:
        r"""Espectro sin normalizar, $k^{n_s}\, T^2(k)$."""
        transfer = eisenstein_hu_nowiggle(k, self.cosmo)
        return np.asarray(k**self.cosmo.n_s * transfer**2)

    @cached_property
    def amplitude(self) -> float:
        r"""Amplitud $A$ en $(\mathrm{Mpc}/h)^{3 + n_s}$, fijada por $\sigma_8$."""
        sigma2_unit = self._sigma2_of_shape(np.array([R8]))[0]
        return float(self.cosmo.sigma8**2 / sigma2_unit)

    def _sigma2_of_shape(self, radius: NDArray[np.float64]) -> NDArray[np.float64]:
        r"""$\sigma^2(R)$ del espectro sin normalizar, integrando en $\ln k$.

        $$
        \sigma^2(R) = \frac{1}{2\pi^2} \int k^3 P(k)\, W^2(kR)\, \mathrm{d}\ln k.
        $$
        """
        lnk = np.linspace(_LNK_MIN, _LNK_MAX, _N_INTEGRATION)
        k = np.exp(lnk)
        integrand = (
            k[None, :] ** 3
            * self._shape(k)[None, :]
            * tophat_window(k[None, :] * radius[:, None]) ** 2
        )
        return np.asarray(simpson(integrand, x=lnk, axis=1) / (2.0 * np.pi**2))

    def __call__(self, k: ArrayLike, a: float = 1.0) -> NDArray[np.float64]:
        r"""$P(k, a)$ en $(\mathrm{Mpc}/h)^3$.

        Parameters
        ----------
        k : array_like
            Número de onda en $h\,\mathrm{Mpc}^{-1}$. Se admite $k = 0$, donde
            $P = 0$.
        a : float, optional
            Factor de escala.

        Returns
        -------
        ndarray
            Espectro lineal con la misma forma que `k`.
        """
        k = np.asarray(k, dtype=np.float64)
        growth = float(self.cosmo.growth_factor(a)) if a != 1.0 else 1.0
        safe_k = np.where(k > 0.0, k, 1.0)
        p = self.amplitude * self._shape(safe_k) * growth**2
        return np.where(k > 0.0, p, 0.0)

    def sigma(self, radius: ArrayLike, a: float = 1.0) -> NDArray[np.float64]:
        r"""Desviación típica del campo lineal suavizado con un top-hat.

        Parameters
        ----------
        radius : array_like
            Radio del filtro en Mpc/h.
        a : float, optional
            Factor de escala.

        Returns
        -------
        ndarray
            $\sigma(R, a)$.
        """
        r = np.atleast_1d(np.asarray(radius, dtype=np.float64))
        growth = float(self.cosmo.growth_factor(a)) if a != 1.0 else 1.0
        s2 = self.amplitude * self._sigma2_of_shape(r)
        result = np.sqrt(s2) * growth
        return result.reshape(np.shape(radius))
