r"""Proyecciones del campo de densidad.

Dibujar millones de partículas como puntos es lento y satura la imagen. Lo
habitual es repartirlas en una malla (CIC, como en el código PM), quedarse
con una **loncha** de grosor fijo y promediar $1 + \delta$ a lo largo de la
línea de visión:

$$
\Sigma(x, y) = \frac{1}{n_z} \sum_{k = k_0}^{k_0 + n_z - 1}
    \left[1 + \delta(x, y, z_k)\right].
$$

$\Sigma$ es la densidad proyectada en unidades de la media: 1 es la media,
10 es diez veces más denso. Como va de ~0,1 en los vacíos a ~100 en los
halos, se dibuja con escala logarítmica.
"""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from numpy.typing import NDArray
from scipy import ndimage

from cosmoweb.nbody.mesh import Backend, density_contrast
from cosmoweb.viz.style import figure_and_axes, log_colorbar

DENSITY_LABEL = r"$1 + \delta$ proyectada"


def project_density(
    positions: NDArray[np.float64],
    box_size: float,
    n_mesh: int,
    *,
    axis: int = 2,
    thickness: float | None = None,
    start: float = 0.0,
    smoothing: float = 0.0,
    backend: Backend = "numpy",
) -> NDArray[np.float64]:
    """Densidad $1 + \\delta$ media en una loncha de la caja.

    Parameters
    ----------
    positions : ndarray
        Posiciones de forma (N, 3), en Mpc/h.
    box_size : float
        Lado de la caja, en Mpc/h.
    n_mesh : int
        Puntos de malla por lado (la resolución de la imagen).
    axis : int, optional
        Eje de la línea de visión (0, 1 o 2).
    thickness : float, optional
        Grosor de la loncha en Mpc/h. Por defecto, la caja entera.
    start : float, optional
        Comienzo de la loncha a lo largo de `axis`, en Mpc/h.
    smoothing : float, optional
        Anchura (σ) de un suavizado gaussiano de la imagen, en celdas. Un
        valor de ~1 borra la huella de la red inicial de partículas en los
        vacíos, donde hay muy pocas partículas por celda.

    Returns
    -------
    ndarray
        Imagen (n_mesh, n_mesh) de $1 + \\delta$ media; el primer índice
        recorre el primer eje que no es `axis`.
    """
    if axis not in (0, 1, 2):
        raise ValueError("axis debe ser 0, 1 o 2")
    cell = box_size / n_mesh
    n_cells = n_mesh if thickness is None else max(1, round(thickness / cell))
    if n_cells > n_mesh:
        raise ValueError("la loncha es más gruesa que la caja")
    first = round(start / cell) % n_mesh
    cells = (first + np.arange(n_cells)) % n_mesh
    rho = 1.0 + density_contrast(positions, n_mesh, box_size, backend)
    slab = np.take(rho, cells, axis=axis)
    image = slab.mean(axis=axis)
    if smoothing > 0:
        image = ndimage.gaussian_filter(image, smoothing, mode="wrap")
    return np.asarray(image, dtype=np.float64)


def shared_log_norm(
    fields: Sequence[NDArray[np.float64]], low: float = 2.0, high: float = 99.8
) -> LogNorm:
    """Escala logarítmica común a varios paneles, por percentiles.

    Se calcula con todos los paneles juntos: si cada panel tuviera su
    propia escala, el mismo color significaría densidades distintas y la
    comparación sería engañosa.
    """
    values = np.concatenate([np.ravel(f) for f in fields])
    positive = values[values > 0]
    if positive.size == 0:
        raise ValueError("no hay densidades positivas que dibujar")
    vmin, vmax = np.percentile(positive, [low, high])
    return LogNorm(vmin=float(vmin), vmax=float(max(vmax, vmin * 1.01)))


def plot_field(
    field: NDArray[np.float64],
    box_size: float,
    *,
    ax: Axes | None = None,
    norm: Normalize | None = None,
    cmap: str = "magma",
    colorbar: bool = True,
    label: str = DENSITY_LABEL,
    title: str | None = None,
) -> Figure:
    """Dibuja un campo 2D sobre la caja, con ejes en Mpc/h.

    Por defecto usa escala logarítmica (densidades); para diferencias, pasa
    una `Normalize` o `TwoSlopeNorm` y un colormap divergente.
    """
    fig, ax = figure_and_axes(ax, figsize=(5.0, 4.2))
    if norm is None:
        norm = shared_log_norm([field])
    image = ax.imshow(
        np.clip(field.T, 1e-12, None) if isinstance(norm, LogNorm) else field.T,
        origin="lower",
        extent=(0.0, box_size, 0.0, box_size),
        cmap=cmap,
        norm=norm,
    )
    ax.set_xlabel("x [Mpc/h]")
    ax.set_ylabel("y [Mpc/h]")
    ax.set_aspect("equal")
    if title:
        ax.set_title(title)
    if colorbar:
        bar = fig.colorbar(image, ax=ax, label=label, shrink=0.85)
        if isinstance(norm, LogNorm):
            log_colorbar(bar)
    return fig


def plot_projections(
    fields: Sequence[NDArray[np.float64]],
    labels: Sequence[str],
    box_size: float,
    *,
    ncols: int | None = None,
    cmap: str = "magma",
    title: str | None = None,
) -> Figure:
    """*Small multiples*: varios campos con la misma escala de color.

    Una sola barra de color para todos los paneles deja claro que la escala
    es común. Los ejes se comparten, así que solo se rotulan los bordes.
    """
    if len(fields) != len(labels) or not fields:
        raise ValueError("hace falta el mismo número (>0) de campos y de etiquetas")
    ncols = ncols or len(fields)
    nrows = int(np.ceil(len(fields) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(2.9 * ncols + 0.8, 2.9 * nrows + 0.6),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    norm = shared_log_norm(fields)
    flat = axes.ravel()
    for ax, field, label in zip(flat, fields, labels, strict=False):
        plot_field(field, box_size, ax=ax, norm=norm, cmap=cmap, colorbar=False)
        ax.set_title(label, fontsize=10, fontweight="normal")
        ax.label_outer()
    for ax in flat[len(fields) :]:
        ax.set_visible(False)
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    log_colorbar(fig.colorbar(mappable, ax=list(flat), label=DENSITY_LABEL, shrink=0.8))
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    return fig
