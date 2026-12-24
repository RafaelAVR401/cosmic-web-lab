r"""Exploración de catálogos de halos.

Las funciones reciben el catálogo como `DataFrame` con las columnas de la
tabla `halos` del lago (`mass`, `x`, `y`, `z`, `vx`, `vy`, `vz`...), que es
lo que devuelve `Lake.query`. Así el análisis exploratorio parte de los
mismos datos validados que el resto del proyecto.

El radio de un halo se aproxima por el de una esfera con 180 veces la
densidad media, que es la sobredensidad típica de un grupo FoF con
$b = 0{,}2$:

$$
R_{180m} = \left(\frac{3 M}{4 \pi \cdot 180\, \Omega_m \rho_\mathrm{crit}}\right)^{1/3}.
$$
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from numpy.typing import NDArray
from scipy import ndimage, stats

from cosmoweb.units import RHO_CRIT
from cosmoweb.viz.style import ACCENT, MUTED, figure_and_axes, log_colorbar, number

AXES = ("vx", "vy", "vz")


def halo_radius(mass: NDArray[np.float64], omega_m: float) -> NDArray[np.float64]:
    """Radio $R_{180m}$ en Mpc/h de halos de masa `mass` (M☉/h)."""
    rho = 180.0 * omega_m * RHO_CRIT
    return np.asarray(np.cbrt(3.0 * np.asarray(mass) / (4.0 * np.pi * rho)))


def plot_mass_function(
    masses: Mapping[str, NDArray[np.float64]],
    box_size: float,
    *,
    ax: Axes | None = None,
    bin_width: float = 0.2,
    title: str | None = None,
) -> Figure:
    r"""Función de masa diferencial $dn/d\log_{10}M$ de uno o varios catálogos.

    Las barras de error son de Poisson, $\sqrt{N}$: con pocos cúmulos, la
    incertidumbre en la cola de alta masa es grande y conviene verla.
    """
    fig, ax = figure_and_axes(ax, figsize=(6.4, 4.2))
    all_logm = np.log10(np.concatenate([np.asarray(m) for m in masses.values()]))
    if all_logm.size == 0:
        raise ValueError("no hay halos")
    edges = np.arange(
        np.floor(all_logm.min() / bin_width) * bin_width,
        all_logm.max() + bin_width,
        bin_width,
    )
    volume = box_size**3
    greys = np.linspace(0.45, 0.78, max(1, len(masses) - 1))
    for i, (label, mass) in enumerate(masses.items()):
        counts, _ = np.histogram(np.log10(mass), bins=edges)
        centers = 0.5 * (edges[1:] + edges[:-1])
        keep = counts > 0
        dn = counts / (volume * bin_width)
        err = np.sqrt(counts) / (volume * bin_width)
        ax.errorbar(
            centers[keep],
            dn[keep],
            yerr=err[keep],
            marker="o",
            color=ACCENT if i == 0 else str(greys[i - 1]),
            label=label,
            capsize=0,
        )
    ax.set_yscale("log")
    ax.set_xlabel(r"$\log_{10} M$  [M$_\odot$/h]")
    ax.set_ylabel(r"$dn/d\log_{10}M$  [(Mpc/h)$^{-3}$]")
    if len(masses) > 1:
        ax.legend()
    if title:
        ax.set_title(title)
    return fig


def plot_velocities(
    halos: pd.DataFrame, *, ax: Axes | None = None, title: str | None = None
) -> Figure:
    """Distribución de las tres componentes de la velocidad peculiar.

    Si el universo es isótropo, las tres componentes deben tener la misma
    distribución, aproximadamente gaussiana con media cero. Se superpone la
    gaussiana con la dispersión medida y se marcan los *outliers* (más de
    4σ), que suelen ser halos en plena fusión o errores.
    """
    fig, ax = figure_and_axes(ax, figsize=(6.4, 4.2))
    long = halos.melt(value_vars=list(AXES), var_name="componente", value_name="v")
    sns.histplot(
        data=long,
        x="v",
        hue="componente",
        stat="density",
        common_norm=False,
        element="step",
        fill=False,
        bins=40,
        palette=[ACCENT, MUTED, "#d9822b"],
        ax=ax,
    )
    sigma = float(long["v"].std())
    grid = np.linspace(-4.5 * sigma, 4.5 * sigma, 300)
    ax.plot(
        grid,
        stats.norm.pdf(grid, 0.0, sigma),
        color="0.2",
        linestyle="--",
        linewidth=1.0,
        label="gaussiana",
    )
    outliers = int((long["v"].abs() > 4 * sigma).sum())
    ax.set_xlabel("velocidad peculiar [km/s]")
    ax.set_ylabel("densidad de probabilidad")
    ax.text(
        0.98,
        0.95,
        f"σ = {sigma:.0f} km/s\n{outliers} componentes a más de 4σ",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
    )
    if title:
        ax.set_title(title)
    return fig


def plot_mass_velocity(
    halos: pd.DataFrame, *, ax: Axes | None = None, title: str | None = None
) -> Figure:
    """Masa frente a módulo de la velocidad, con la correlación de Spearman.

    Se usa Spearman (por rangos) y no Pearson porque la masa abarca varios
    órdenes de magnitud y la relación, si existe, no tiene por qué ser
    lineal.
    """
    fig, ax = figure_and_axes(ax, figsize=(6.4, 4.2))
    speed = np.sqrt(halos["vx"] ** 2 + halos["vy"] ** 2 + halos["vz"] ** 2)
    logm = np.log10(halos["mass"])
    rho, p_value = stats.spearmanr(logm, speed)
    sns.histplot(
        x=logm,
        y=speed,
        bins=40,
        cmap="Blues",
        ax=ax,
        cbar=True,
        cbar_kws={"label": "halos por celda"},
    )
    ax.set_xlabel(r"$\log_{10} M$  [M$_\odot$/h]")
    ax.set_ylabel("|v| [km/s]")
    ax.text(
        0.98,
        0.95,
        f"Spearman ρ = {number(float(rho))}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
    )
    if title:
        ax.set_title(title)
    return fig


def _periodic_offset(
    values: NDArray[np.float64], center: float, box_size: float
) -> NDArray[np.float64]:
    return np.asarray(np.mod(values - center + box_size / 2, box_size) - box_size / 2)


def plot_halo_environment(
    positions: NDArray[np.float64],
    halos: pd.DataFrame,
    box_size: float,
    omega_m: float,
    *,
    halo_index: int = 0,
    size: float = 30.0,
    depth: float = 10.0,
    pixels: int = 120,
    ax: Axes | None = None,
    title: str | None = None,
) -> Figure:
    """Entorno de un halo: partículas alrededor y halos vecinos con su radio.

    Se dibuja una ventana de `size` × `size` Mpc/h centrada en el halo y
    de `depth` Mpc/h de profundidad, con el halo en el centro aunque esté
    junto al borde de la caja (posiciones relativas periódicas).
    """
    fig, ax = figure_and_axes(ax, figsize=(5.4, 4.8))
    target = halos.iloc[halo_index]
    center = np.array([target["x"], target["y"], target["z"]], dtype=np.float64)
    rel = np.column_stack(
        [_periodic_offset(positions[:, i], center[i], box_size) for i in range(3)]
    )
    half = size / 2
    inside = (np.abs(rel[:, 0]) < half) & (np.abs(rel[:, 1]) < half)
    inside &= np.abs(rel[:, 2]) < depth / 2
    image, _, _ = np.histogram2d(
        rel[inside, 0],
        rel[inside, 1],
        bins=pixels,
        range=[[-half, half], [-half, half]],
    )
    mean = positions.shape[0] * (size / pixels) ** 2 * depth / box_size**3
    # Con píxeles pequeños, una sola partícula ya es "muy denso": se suaviza
    # con una gaussiana de 1,5 píxeles para ver la estructura y no el ruido.
    image = ndimage.gaussian_filter(image / mean, 1.5)
    shown = ax.imshow(
        np.clip(image.T, 1.0, None),
        origin="lower",
        extent=(-half, half, -half, half),
        norm=LogNorm(vmin=1.0, vmax=max(10.0, float(image.max()))),
        cmap="magma",
    )
    log_colorbar(
        fig.colorbar(shown, ax=ax, label=r"$1 + \delta$ proyectada", shrink=0.85)
    )
    hrel = np.column_stack(
        [
            _periodic_offset(halos[c].to_numpy(), center[i], box_size)
            for i, c in enumerate("xyz")
        ]
    )
    near = (np.abs(hrel[:, 0]) < half) & (np.abs(hrel[:, 1]) < half)
    near &= np.abs(hrel[:, 2]) < depth / 2
    radii = halo_radius(halos["mass"].to_numpy()[near], omega_m)
    for (x, y), r in zip(hrel[near, :2], radii, strict=True):
        ax.add_patch(Circle((x, y), r, fill=False, color="white", linewidth=0.7))
    ax.set_xlabel("x − x$_\\mathrm{halo}$ [Mpc/h]")
    ax.set_ylabel("y − y$_\\mathrm{halo}$ [Mpc/h]")
    ax.set_aspect("equal")
    ax.text(
        0.02,
        0.02,
        f"M = {target['mass']:.2e} M☉/h · {int(near.sum()) - 1} halos vecinos",
        transform=ax.transAxes,
        color="white",
        fontsize=9,
    )
    if title:
        ax.set_title(title)
    return fig


def halos_3d(halos: pd.DataFrame, box_size: float, *, min_mass: float = 0.0) -> Any:
    """Gráfico 3D interactivo (plotly) de los halos, coloreados por masa.

    Returns
    -------
    plotly.graph_objects.Figure
        Se guarda con `fig.write_html(ruta, include_plotlyjs="cdn")`.
    """
    import plotly.graph_objects as go

    sel = halos[halos["mass"] >= min_mass]
    logm = np.log10(sel["mass"])
    fig = go.Figure(
        go.Scatter3d(
            x=sel["x"],
            y=sel["y"],
            z=sel["z"],
            mode="markers",
            marker={
                "size": 2 + 3 * (logm - logm.min()),
                "color": logm,
                "colorscale": "Magma",
                "colorbar": {"title": "log₁₀ M"},
                "opacity": 0.8,
            },
            text=[f"{m:.2e} M☉/h" for m in sel["mass"]],
            hovertemplate="%{text}<extra></extra>",
        )
    )
    axis = {"range": [0, box_size], "title": "Mpc/h"}
    fig.update_layout(
        scene={"xaxis": axis, "yaxis": axis, "zaxis": axis, "aspectmode": "cube"},
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        title=f"{len(sel)} halos con M ≥ {min_mass:.1e} M☉/h",
    )
    return fig
