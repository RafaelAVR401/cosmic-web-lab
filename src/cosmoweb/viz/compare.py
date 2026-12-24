r"""Comparar dos campos con las mismas fases iniciales.

Dos simulaciones con la misma semilla parten del mismo campo gaussiano,
solo con distinta amplitud: cualquier diferencia entre ellas es física, no
azar. Se dibujan los dos campos con la misma escala y su diferencia en
escala logarítmica,

$$
\Delta = \log_{10}\Sigma_A - \log_{10}\Sigma_B,
$$

con un colormap divergente centrado en cero (`RdBu_r`): rojo donde A es
más denso, azul donde lo es B.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from numpy.typing import NDArray

from cosmoweb.viz.fields import plot_field, shared_log_norm
from cosmoweb.viz.style import log_colorbar


def plot_comparison(
    field_a: NDArray[np.float64],
    field_b: NDArray[np.float64],
    labels: tuple[str, str],
    box_size: float,
    *,
    title: str | None = None,
) -> Figure:
    """Dos campos con escala común y su diferencia logarítmica."""
    if field_a.shape != field_b.shape:
        raise ValueError("los dos campos deben tener la misma forma")
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), sharex=True, sharey=True)
    norm = shared_log_norm([field_a, field_b])
    for ax, field, label in zip(axes[:2], (field_a, field_b), labels, strict=True):
        plot_field(field, box_size, ax=ax, norm=norm, colorbar=False)
        ax.set_title(label, fontsize=10, fontweight="normal")
    mappable = plt.cm.ScalarMappable(norm=norm, cmap="magma")
    log_colorbar(
        fig.colorbar(
            mappable, ax=list(axes[:2]), label=r"$1 + \delta$ proyectada", shrink=0.8
        )
    )
    diff = np.log10(np.clip(field_a, 1e-3, None)) - np.log10(
        np.clip(field_b, 1e-3, None)
    )
    limit = float(np.percentile(np.abs(diff), 99.5)) or 1.0
    plot_field(
        diff,
        box_size,
        ax=axes[2],
        norm=TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit),
        cmap="RdBu_r",
        label=r"$\Delta \log_{10}(1 + \delta)$",
    )
    axes[2].set_title(
        f"{labels[0]} menos {labels[1]}", fontsize=10, fontweight="normal"
    )
    for ax in axes[1:]:
        ax.set_ylabel("")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    return fig
