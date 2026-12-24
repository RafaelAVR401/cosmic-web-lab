"""Rejilla de mapas de CAMELS ordenados por parámetro cosmológico.

Cada simulación de CAMELS tiene un Ω_m y un σ_8 distintos (además de cuatro
parámetros de astrofísica). Ordenar sus mapas por un parámetro y ponerlos en
fila, con la misma escala de color, es la forma más rápida de ver a simple
vista qué hace cada uno, antes de entrenar ningún modelo.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from numpy.typing import NDArray

from cosmoweb.viz.style import log_colorbar, number

MAP_LABEL = r"densidad de materia oscura [M$_\odot$/h / (Mpc/h)$^2$]"

MAP_SIZE = 25.0
"""Lado de los mapas 2D de CAMELS, en Mpc/h."""


def pick_spread(values: pd.Series, n: int) -> list[int]:
    """Índices de `n` filas repartidas por todo el rango de `values`."""
    order = values.sort_values().index.to_list()
    if len(order) <= n:
        return order
    positions = np.linspace(0, len(order) - 1, n).round().astype(int)
    return [order[i] for i in positions]


def plot_camels_grid(
    maps: NDArray[np.float32],
    params: pd.DataFrame,
    *,
    per_row: int = 5,
    title: str | None = None,
) -> Figure:
    """Dos filas de mapas: ordenados por Ω_m (arriba) y por σ_8 (abajo).

    Parameters
    ----------
    maps : ndarray
        Un mapa por simulación, de forma (n_sims, 256, 256), en el mismo
        orden que `params`.
    params : DataFrame
        Columnas `omega_m` y `sigma8`, una fila por mapa.
    """
    if len(maps) != len(params):
        raise ValueError("hace falta una fila de parámetros por mapa")
    params = params.reset_index(drop=True)
    positive = maps[maps > 0]
    vmin, vmax = np.percentile(positive, [1, 99.7])
    norm = LogNorm(vmin=float(vmin), vmax=float(vmax))
    fig, axes = plt.subplots(
        2, per_row, figsize=(2.3 * per_row + 0.8, 5.4), squeeze=False
    )
    rows = (("omega_m", "Ω$_m$"), ("sigma8", "σ$_8$"))
    for row, (column, symbol) in zip(axes, rows, strict=True):
        for ax, i in zip(row, pick_spread(params[column], per_row), strict=False):
            ax.imshow(
                np.clip(maps[i], vmin, None),
                origin="lower",
                cmap="magma",
                norm=norm,
                extent=(0, MAP_SIZE, 0, MAP_SIZE),
            )
            ax.set_title(
                f"{symbol} = {number(float(params.loc[i, column]))}",
                fontsize=9,
                fontweight="normal",
            )
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(f"ordenados por {symbol}")
    mappable = plt.cm.ScalarMappable(norm=norm, cmap="magma")
    log_colorbar(
        fig.colorbar(mappable, ax=list(axes.ravel()), shrink=0.8, label=MAP_LABEL)
    )
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    return fig
