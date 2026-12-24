"""Hoja de estilo de matplotlib del proyecto y utilidades comunes."""

from collections.abc import Iterator
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter

STYLE_PATH = Path(str(files("cosmoweb.viz") / "cosmoweb.mplstyle"))
"""Ruta de `cosmoweb.mplstyle`, instalada dentro del paquete."""

ACCENT = "#1f5fbf"
"""Color de acento: lo que dice el título de la figura."""

MUTED = "#8a8a8a"
"""Gris para el contexto y las referencias."""


@contextmanager
def style() -> Iterator[None]:
    """Aplica el estilo del proyecto dentro de un bloque `with`.

    Fuera del bloque, matplotlib vuelve a su estilo anterior: importar
    `cosmoweb.viz` no cambia la configuración global de nadie.
    """
    with plt.style.context(str(STYLE_PATH)):
        yield


def figure_and_axes(
    ax: Axes | None, figsize: tuple[float, float] | None = None
) -> tuple[Figure, Axes]:
    """La figura de `ax`, o una figura nueva con un solo panel si `ax` es None."""
    if ax is not None:
        figure = ax.get_figure()
        if not isinstance(figure, Figure):
            raise ValueError("el Axes no pertenece a una Figure")
        return figure, ax
    figure, new_ax = plt.subplots(figsize=figsize)
    return figure, new_ax


def log_ticks(vmin: float, vmax: float) -> list[float]:
    """Marcas 1-2-5 entre `vmin` y `vmax` para una escala logarítmica."""
    low, high = int(np.floor(np.log10(vmin))), int(np.ceil(np.log10(vmax)))
    marks = [m * 10.0**e for e in range(low, high + 1) for m in (1, 2, 5)]
    inside = [m for m in marks if vmin <= m <= vmax]
    # Con muchas décadas, solo las potencias de 10.
    if len(inside) > 7:
        inside = [m for m in inside if np.isclose(np.log10(m) % 1, 0)]
    return inside


def plain_number(value: float, _position: object = None) -> str:
    """Número legible con coma decimal (0,2 · 1 · 50) o potencia de 10 si es grande."""
    if value != 0 and not 1e-3 <= abs(value) < 1e4:
        exponent = int(np.floor(np.log10(abs(value))))
        mantissa = value / 10.0**exponent
        if np.isclose(mantissa, 1.0):
            return f"$10^{{{exponent}}}$"
        return f"${mantissa:.0f}\\cdot 10^{{{exponent}}}$"
    return f"{value:.3g}".replace(".", ",")


def log_colorbar(colorbar: Colorbar) -> Colorbar:
    """Pone en una barra de color logarítmica marcas 1-2-5 legibles."""
    vmin, vmax = colorbar.mappable.get_clim()
    if vmin is not None and vmax is not None and vmin > 0:
        colorbar.set_ticks(log_ticks(float(vmin), float(vmax)))
        colorbar.ax.yaxis.set_major_formatter(FuncFormatter(plain_number))
        colorbar.ax.yaxis.set_minor_formatter(NullFormatter())
    return colorbar


def number(value: float, decimals: int = 2) -> str:
    """Número con coma decimal, como se escribe en español."""
    return f"{value:.{decimals}f}".replace(".", ",")
