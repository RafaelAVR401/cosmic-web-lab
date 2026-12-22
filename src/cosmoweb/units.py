r"""Constantes físicas y factores de conversión de unidades.

Convenciones del proyecto
-------------------------
- Longitudes: $\mathrm{Mpc}/h$ (comóviles).
- Masas: $M_\odot/h$.
- Velocidades: $\mathrm{km\,s^{-1}}$.

Con estas unidades, $h$ desaparece de casi todas las fórmulas: $H_0$ vale
siempre $100\ \mathrm{km\,s^{-1}}\,(\mathrm{Mpc}/h)^{-1}$, sea cual sea la
cosmología.
"""

import math
from typing import Final

H0: Final[float] = 100.0
r"""Constante de Hubble en $\mathrm{km\,s^{-1}}\,(\mathrm{Mpc}/h)^{-1}$.

Equivale a $H_0 = 100\,h\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$ expresado en
unidades con $h$.
"""

G: Final[float] = 4.300917e-9
r"""Constante de gravitación en $\mathrm{Mpc}\,(\mathrm{km/s})^2\,M_\odot^{-1}$.

El valor numérico es el mismo en
$(\mathrm{Mpc}/h)\,(\mathrm{km/s})^2\,(M_\odot/h)^{-1}$, porque los factores
de $h$ de la longitud y de la masa se cancelan en $GM/r$.
"""

RHO_CRIT: Final[float] = 3.0 * H0**2 / (8.0 * math.pi * G)
r"""Densidad crítica actual, en $(M_\odot/h)\,(\mathrm{Mpc}/h)^{-3}$.

$$
\rho_\mathrm{crit} = \frac{3H_0^2}{8\pi G} \approx 2.775\times10^{11}.
$$

Se calcula a partir de `H0` y `G` para que las tres constantes sean
coherentes entre sí.
"""

KPC_TO_MPC: Final[float] = 1.0e-3
"""Factor de conversión de kpc a Mpc (adimensional).

Ejemplo: las longitudes de IllustrisTNG vienen en ckpc/h; multiplicando
por este factor se obtienen Mpc/h comóviles.
"""

TNG_MASS_UNIT: Final[float] = 1.0e10
"""Unidad de masa de IllustrisTNG, en M☉/h.

Las masas de los catálogos de TNG vienen en unidades de 10¹⁰ M☉/h;
multiplicando por este factor se obtienen M☉/h.
"""
