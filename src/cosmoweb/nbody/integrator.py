r"""Integrador leapfrog kick–drift–kick (KDK) con el factor de escala como tiempo.

Variables (unidades $H_0 = 1$, longitudes en Mpc/h):

- posición comóvil $\mathbf{x}$;
- momento $\mathbf{p} = a^2\,\mathrm{d}\mathbf{x}/\mathrm{d}t$. La velocidad
  peculiar es $\mathbf{v} = \mathbf{p}/a$, en unidades de
  $H_0\,\mathrm{Mpc}/h = 100\ \mathrm{km\,s^{-1}}$.

Ecuaciones del movimiento, con $E(a) = H(a)/H_0$ y
$\mathbf{g} = -\nabla\Phi$, $\nabla^2\Phi = \tfrac32\Omega_m\delta$:

$$
\frac{\mathrm{d}\mathbf{x}}{\mathrm{d}a} = \frac{\mathbf{p}}{a^3 E(a)},
\qquad
\frac{\mathrm{d}\mathbf{p}}{\mathrm{d}a} = \frac{\mathbf{g}}{a^2 E(a)} .
$$

Un paso KDK de $a_0$ a $a_1$ (con $a_{1/2}$ el punto medio):

1. kick: $\mathbf{p} \mathrel{+}= \mathbf{g}(\mathbf{x}_0)\,K(a_0, a_{1/2})$;
2. drift: $\mathbf{x} \mathrel{+}= \mathbf{p}\,D(a_0, a_1)$;
3. kick: $\mathbf{p} \mathrel{+}= \mathbf{g}(\mathbf{x}_1)\,K(a_{1/2}, a_1)$.

Hay dos formas de calcular los factores $K$ y $D$:

- `"standard"`: las integrales exactas de las ecuaciones de arriba,
  suponiendo $\mathbf{g}$ y $\mathbf{p}$ constantes durante el subpaso.
- `"fastpm"` (Feng et al. 2016): factores elegidos para que el crecimiento
  lineal (la solución de Zel'dovich) sea exacto con cualquier número de
  pasos. Con $G_p(a) = a^2 E(a) D(a) f(a)$ (el momento de Zel'dovich por
  unidad de desplazamiento) y $G_f(a) = \tfrac32\Omega_m D(a)$ (la fuerza
  lineal por unidad de desplazamiento):

$$
D = \frac{D(a_1) - D(a_0)}{G_p(a_{1/2})},
\qquad
K = \frac{G_p(a_1) - G_p(a_0)}{G_f(a_\mathrm{fuerza})} .
$$
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad

from cosmoweb.cosmology import Cosmology

Scheme = Literal["standard", "fastpm"]


def momentum_growth(cosmo: Cosmology, a: float) -> float:
    r"""$G_p(a) = a^2 E(a) D(a) f(a)$: momento lineal por unidad de $\Psi$."""
    return float(a**2 * cosmo.efunc(a) * cosmo.growth_factor(a) * cosmo.growth_rate(a))


def force_growth(cosmo: Cosmology, a: float) -> float:
    r"""$G_f(a) = \tfrac32\Omega_m D(a)$: fuerza lineal por unidad de $\Psi$."""
    return float(1.5 * cosmo.omega_m * cosmo.growth_factor(a))


def drift_factor(cosmo: Cosmology, a0: float, a1: float, scheme: Scheme) -> float:
    r"""Factor de drift $D(a_0, a_1)$: $\Delta\mathbf{x} = \mathbf{p}\,D$."""
    if scheme == "standard":
        value, _ = quad(lambda a: 1.0 / (a**3 * float(cosmo.efunc(a))), a0, a1)
        return float(value)
    if scheme == "fastpm":
        a_mid = 0.5 * (a0 + a1)
        growth = float(cosmo.growth_factor(a1) - cosmo.growth_factor(a0))
        return growth / momentum_growth(cosmo, a_mid)
    raise ValueError(f"esquema desconocido: {scheme!r}")


def kick_factor(
    cosmo: Cosmology, a0: float, a1: float, a_force: float, scheme: Scheme
) -> float:
    r"""Factor de kick $K(a_0, a_1)$: $\Delta\mathbf{p} = \mathbf{g}\,K$.

    `a_force` es el instante en que se evaluó la fuerza (solo lo usa el
    esquema `"fastpm"`).
    """
    if scheme == "standard":
        value, _ = quad(lambda a: 1.0 / (a**2 * float(cosmo.efunc(a))), a0, a1)
        return float(value)
    if scheme == "fastpm":
        delta_gp = momentum_growth(cosmo, a1) - momentum_growth(cosmo, a0)
        return delta_gp / force_growth(cosmo, a_force)
    raise ValueError(f"esquema desconocido: {scheme!r}")


@dataclass(frozen=True)
class StepFactors:
    """Los tres factores de un paso KDK completo de `a0` a `a1`."""

    a0: float
    a1: float
    kick_first: float
    drift: float
    kick_second: float


def step_factors(cosmo: Cosmology, a0: float, a1: float, scheme: Scheme) -> StepFactors:
    """Factores del paso KDK de `a0` a `a1`."""
    a_mid = 0.5 * (a0 + a1)
    return StepFactors(
        a0=a0,
        a1=a1,
        kick_first=kick_factor(cosmo, a0, a_mid, a0, scheme),
        drift=drift_factor(cosmo, a0, a1, scheme),
        kick_second=kick_factor(cosmo, a_mid, a1, a1, scheme),
    )


def time_steps(
    a_initial: float, a_final: float, n_steps: int, spacing: str = "linear"
) -> NDArray[np.float64]:
    """Factores de escala de los extremos de los pasos, de `a_initial` a `a_final`.

    Parameters
    ----------
    spacing : {"linear", "log"}
        Pasos iguales en a o en ln a.
    """
    if n_steps < 1:
        raise ValueError("n_steps debe ser al menos 1")
    if not 0.0 < a_initial < a_final:
        raise ValueError("se necesita 0 < a_initial < a_final")
    if spacing == "linear":
        return np.linspace(a_initial, a_final, n_steps + 1)
    if spacing == "log":
        return np.geomspace(a_initial, a_final, n_steps + 1)
    raise ValueError(f"espaciado desconocido: {spacing!r}")


def kick(
    momenta: NDArray[np.float64], acceleration: NDArray[np.float64], factor: float
) -> NDArray[np.float64]:
    """Kick: actualiza los momentos con la aceleración en las partículas."""
    return momenta + factor * acceleration


def drift(
    positions: NDArray[np.float64],
    momenta: NDArray[np.float64],
    factor: float,
    box_size: float,
) -> NDArray[np.float64]:
    """Drift: mueve las partículas y aplica la periodicidad con `np.mod`."""
    return np.mod(positions + factor * momenta, box_size)
