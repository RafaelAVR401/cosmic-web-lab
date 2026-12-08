"""Constantes físicas y factores de conversión de unidades.

Convenciones del proyecto
-------------------------
- Longitudes: Mpc/h (comóviles).
- Masas: M☉/h.
- Velocidades: km/s.

Con estas unidades, h desaparece de casi todas las fórmulas: H₀ vale
siempre 100 km s⁻¹ (Mpc/h)⁻¹, sea cual sea la cosmología.
"""

import math
from typing import Final

H0: Final[float] = 100.0
"""Constante de Hubble en km s⁻¹ (Mpc/h)⁻¹.

Equivale a H₀ = 100 h km s⁻¹ Mpc⁻¹ expresado en unidades con h.
"""

G: Final[float] = 4.300917e-9
"""Constante de gravitación en Mpc (km/s)² M☉⁻¹.

El valor numérico es el mismo en (Mpc/h) (km/s)² (M☉/h)⁻¹, porque los
factores de h de la longitud y de la masa se cancelan en G·M/r.
"""

RHO_CRIT: Final[float] = 3.0 * H0**2 / (8.0 * math.pi * G)
"""Densidad crítica actual, 3H₀²/(8πG), en (M☉/h) (Mpc/h)⁻³.

Se calcula a partir de H0 y G para que las tres constantes sean
coherentes entre sí. Su valor es ≈ 2,775 × 10¹¹.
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
