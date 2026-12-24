"""Visualización: funciones de gráfico reutilizables para el análisis exploratorio.

Todas siguen el mismo contrato:

- Reciben un `Axes` opcional (o crean su propia figura si no se les da).
- Devuelven la `Figure`, para que quien llama decida si la guarda o la
  muestra.
- Nunca llaman a `plt.show()`: eso es cosa del notebook o del script.
"""

from cosmoweb.viz.animation import animate_projections, save_animation
from cosmoweb.viz.camels import plot_camels_grid
from cosmoweb.viz.compare import plot_comparison
from cosmoweb.viz.fields import plot_field, plot_projections, project_density
from cosmoweb.viz.halos import (
    halos_3d,
    plot_halo_environment,
    plot_mass_function,
    plot_mass_velocity,
    plot_velocities,
)
from cosmoweb.viz.statistics import density_pdf, lognormal_pdf, plot_density_pdf
from cosmoweb.viz.style import STYLE_PATH, style

__all__ = [
    "STYLE_PATH",
    "animate_projections",
    "density_pdf",
    "halos_3d",
    "lognormal_pdf",
    "plot_camels_grid",
    "plot_comparison",
    "plot_density_pdf",
    "plot_field",
    "plot_halo_environment",
    "plot_mass_function",
    "plot_mass_velocity",
    "plot_projections",
    "plot_velocities",
    "project_density",
    "save_animation",
    "style",
]
