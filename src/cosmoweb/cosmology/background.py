r"""Cosmología de fondo y crecimiento lineal en ΛCDM plano.

Se desprecia la radiación (válido para $z \lesssim 100$), de modo que
$\Omega_\Lambda = 1 - \Omega_m$. Todas las tasas de expansión están en
$\mathrm{km\,s^{-1}}\,(\mathrm{Mpc}/h)^{-1}$.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad

from cosmoweb import units


@dataclass(frozen=True)
class Cosmology:
    r"""Parámetros de un universo ΛCDM plano.

    Los valores por defecto son la cosmología fiducial de Quijote.

    Parameters
    ----------
    omega_m : float
        Densidad de materia total actual, $\Omega_m$.
    omega_b : float
        Densidad de bariones actual, $\Omega_b$. Solo afecta a la forma de
        $T(k)$.
    h : float
        Parámetro de Hubble adimensional,
        $H_0 = 100\,h\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$.
    n_s : float
        Índice espectral del espectro primordial.
    sigma8 : float
        Desviación típica del campo lineal suavizado a $8\ \mathrm{Mpc}/h$, hoy,
        $\sigma_8$.

    Raises
    ------
    ValueError
        Si algún parámetro está fuera de su rango físico.
    """

    omega_m: float = 0.3175
    omega_b: float = 0.049
    h: float = 0.6711
    n_s: float = 0.9624
    sigma8: float = 0.834

    def __post_init__(self) -> None:
        if not 0.0 < self.omega_m <= 1.0:
            raise ValueError(f"omega_m debe estar en (0, 1], no {self.omega_m}")
        if not 0.0 <= self.omega_b < self.omega_m:
            raise ValueError(f"omega_b debe estar en [0, omega_m), no {self.omega_b}")
        if not 0.0 < self.h:
            raise ValueError(f"h debe ser positivo, no {self.h}")
        if not 0.0 < self.sigma8:
            raise ValueError(f"sigma8 debe ser positivo, no {self.sigma8}")

    @property
    def omega_lambda(self) -> float:
        r"""Energía oscura actual, $\Omega_\Lambda = 1 - \Omega_m$ (universo plano)."""
        return 1.0 - self.omega_m

    def efunc(self, a: ArrayLike) -> NDArray[np.float64]:
        r"""$E(a) = H(a)/H_0$, adimensional.

        Parameters
        ----------
        a : array_like
            Factor de escala ($a = 1$ hoy).

        Returns
        -------
        ndarray
            $\sqrt{\Omega_m a^{-3} + \Omega_\Lambda}$.
        """
        a = np.asarray(a, dtype=np.float64)
        return np.sqrt(self.omega_m * a**-3 + self.omega_lambda)

    def hubble(self, a: ArrayLike) -> NDArray[np.float64]:
        r"""$H(a)$ en $\mathrm{km\,s^{-1}}\,(\mathrm{Mpc}/h)^{-1}$."""
        return units.H0 * self.efunc(a)

    def omega_m_a(self, a: ArrayLike) -> NDArray[np.float64]:
        r"""Densidad de materia, $\Omega_m(a) = \Omega_m a^{-3}/E^2(a)$."""
        a = np.asarray(a, dtype=np.float64)
        return self.omega_m * a**-3 / self.efunc(a) ** 2

    def _growth_integral(self, a: float) -> float:
        r"""$I(a) = \int_0^a \mathrm{d}a' / [a' E(a')]^3$, convergente en $a' \to 0$."""
        value, _ = quad(
            lambda x: 1.0 / (x * float(self.efunc(x))) ** 3,
            0.0,
            a,
            epsabs=0.0,
            epsrel=1e-10,
            limit=200,
        )
        return float(value)

    def _growth_unnormalized(self, a: float) -> float:
        return float(self.efunc(a)) * self._growth_integral(a)

    def growth_factor(self, a: ArrayLike) -> NDArray[np.float64]:
        r"""Factor de crecimiento lineal $D(a)$, normalizado a $D(1) = 1$.

        Usa la solución integral para ΛCDM sin radiación:

        $$
        D(a) \propto E(a) \int_0^a \frac{\mathrm{d}a'}{\left[a' E(a')\right]^3}.
        $$

        Parameters
        ----------
        a : array_like
            Factor de escala, positivo.

        Returns
        -------
        ndarray
            $D(a)$, con la misma forma que `a`.
        """
        a_arr = np.asarray(a, dtype=np.float64)
        if np.any(a_arr <= 0.0):
            raise ValueError("el factor de escala debe ser positivo")
        d1 = self._growth_unnormalized(1.0)
        values = [self._growth_unnormalized(float(x)) / d1 for x in a_arr.ravel()]
        return np.asarray(values).reshape(a_arr.shape)

    def growth_rate(self, a: ArrayLike) -> NDArray[np.float64]:
        r"""Tasa de crecimiento $f(a) = \mathrm{d}\ln D / \mathrm{d}\ln a$.

        Se calcula de forma exacta derivando $D \propto E\,I$:

        $$
        f(a) = -\frac{3}{2}\,\Omega_m(a) + \frac{1}{a^2 E^3(a)\, I(a)}.
        $$

        Es aproximadamente $\Omega_m(a)^{0.55}$.
        """
        a_arr = np.asarray(a, dtype=np.float64)
        if np.any(a_arr <= 0.0):
            raise ValueError("el factor de escala debe ser positivo")
        values = []
        for x in a_arr.ravel():
            e = float(self.efunc(x))
            integral = self._growth_integral(float(x))
            om = float(self.omega_m_a(x))
            values.append(-1.5 * om + 1.0 / (x**2 * e**3 * integral))
        return np.asarray(values).reshape(a_arr.shape)
