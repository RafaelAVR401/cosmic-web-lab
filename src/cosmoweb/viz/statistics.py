r"""PDF de un punto de la densidad y el modelo lognormal.

La PDF de un punto es el histograma de $1 + \delta$ en las celdas de la
malla. En teoría lineal $\delta$ es gaussiano, pero no puede bajar de
$-1$ (densidad negativa), así que en cuanto $\sigma_\delta \sim 1$ la PDF se
vuelve asimétrica: muchas celdas algo vacías y pocas muy densas.

El **modelo lognormal** (Coles y Jones 1991) supone que $\ln(1 + \delta)$ es
gaussiano. Con media nula de $\delta$, su varianza y su media quedan fijadas
por la varianza medida de $\delta$:

$$
\sigma_{\ln}^2 = \ln\left(1 + \sigma_\delta^2\right), \qquad
\mu_{\ln} = -\frac{\sigma_{\ln}^2}{2}.
$$

Funciona sorprendentemente bien cerca del máximo y falla en las colas: en
los vacíos más profundos y en los halos, donde la gravedad no lineal ya no
se parece a una transformación local de un campo gaussiano.
"""

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from cosmoweb.viz.style import figure_and_axes

LN10 = float(np.log(10.0))


def density_pdf(
    delta: NDArray[np.float64], bins: int | NDArray[np.float64] = 60
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    r"""PDF de $x = \log_{10}(1 + \delta)$ en las celdas no vacías.

    Returns
    -------
    centers : ndarray
        Centros de los bins en $x$.
    pdf : ndarray
        Densidad de probabilidad por unidad de $x$ (integra a la fracción de
        celdas no vacías).
    empty_fraction : float
        Fracción de celdas con $1 + \delta = 0$, que no tienen logaritmo.
    """
    rho = np.ravel(1.0 + delta)
    filled = rho > 0
    x = np.log10(rho[filled])
    counts, edges = np.histogram(x, bins=bins)
    widths = np.diff(edges)
    pdf = counts / (rho.size * widths)
    centers = 0.5 * (edges[1:] + edges[:-1])
    return centers, pdf.astype(np.float64), float(1.0 - filled.mean())


def lognormal_pdf(x: NDArray[np.float64], variance: float) -> NDArray[np.float64]:
    r"""PDF lognormal de $x = \log_{10}(1 + \delta)$ con $\langle\delta\rangle = 0$.

    Parameters
    ----------
    x : ndarray
        Valores de $\log_{10}(1 + \delta)$.
    variance : float
        Varianza de $\delta$, $\sigma_\delta^2$.
    """
    if variance <= 0:
        raise ValueError("la varianza debe ser positiva")
    s2 = np.log1p(variance)
    ln_rho = LN10 * np.asarray(x)
    gauss = np.exp(-((ln_rho + s2 / 2) ** 2) / (2 * s2)) / np.sqrt(2 * np.pi * s2)
    return np.asarray(LN10 * gauss, dtype=np.float64)


def plot_density_pdf(
    deltas: Mapping[str, NDArray[np.float64]],
    *,
    ax: Axes | None = None,
    bins: int = 60,
    title: str | None = None,
) -> Figure:
    """PDF de $\\log_{10}(1 + \\delta)$ de varios campos y su modelo lognormal.

    Cada campo se dibuja con línea continua y su lognormal (misma varianza)
    con línea discontinua del mismo color, en escala logarítmica para que
    se vean las colas.
    """
    fig, ax = figure_and_axes(ax, figsize=(6.4, 4.2))
    # Tonos de un solo color, de claro (alto z) a oscuro (z = 0): el orden
    # temporal se lee en el color.
    colors = plt.get_cmap("Blues")(np.linspace(0.4, 0.95, len(deltas)))
    for (label, delta), color in zip(deltas.items(), colors, strict=True):
        centers, pdf, empty = density_pdf(delta, bins=bins)
        model = lognormal_pdf(centers, float(np.var(delta)))
        suffix = f" ({100 * empty:.0f} % vacías)" if empty >= 0.005 else ""
        ax.plot(centers, pdf, color=color, label=f"{label}{suffix}")
        ax.plot(centers, model, color=color, linestyle="--", linewidth=1.0)
    ax.plot([], [], color="0.4", linestyle="--", linewidth=1.0, label="lognormal")
    ax.set_yscale("log")
    ax.set_ylim(bottom=1e-4)
    ax.set_xlabel(r"$\log_{10}(1 + \delta)$")
    ax.set_ylabel("densidad de probabilidad")
    ax.legend(loc="lower center")
    if title:
        ax.set_title(title)
    return fig
