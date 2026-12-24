"""Animación de la evolución del campo de densidad.

Cada fotograma es una proyección (`project_density`) en un factor de escala
distinto. Todos comparten la escala de color del último fotograma: así se
ve crecer el contraste. Con escalas distintas en cada fotograma, todas las
imágenes parecerían igual de contrastadas.
"""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.artist import Artist
from numpy.typing import NDArray

from cosmoweb.viz.fields import DENSITY_LABEL, shared_log_norm
from cosmoweb.viz.style import log_colorbar


def animate_projections(
    frames: Sequence[NDArray[np.float64]],
    scale_factors: Sequence[float],
    box_size: float,
    *,
    cmap: str = "magma",
    interval_ms: int = 100,
) -> FuncAnimation:
    """Animación de proyecciones con escala de color fija.

    Parameters
    ----------
    frames : sequence of ndarray
        Proyecciones 2D en orden temporal.
    scale_factors : sequence of float
        Factor de escala de cada fotograma (para el título).
    box_size : float
        Lado de la caja, en Mpc/h.
    """
    if len(frames) != len(scale_factors) or not frames:
        raise ValueError("hace falta un factor de escala por fotograma")
    norm = shared_log_norm([frames[-1]])
    fig, ax = plt.subplots(figsize=(4.4, 3.9), dpi=80)
    image = ax.imshow(
        np.clip(frames[0].T, norm.vmin, None),
        origin="lower",
        extent=(0.0, box_size, 0.0, box_size),
        cmap=cmap,
        norm=norm,
    )
    log_colorbar(fig.colorbar(image, ax=ax, label=DENSITY_LABEL, shrink=0.85))
    ax.set_xlabel("x [Mpc/h]")
    ax.set_ylabel("y [Mpc/h]")
    title = ax.set_title("")

    def update(i: int) -> list[Artist]:
        image.set_data(np.clip(frames[i].T, norm.vmin, None))
        a = scale_factors[i]
        title.set_text(f"a = {a:.2f}   (z = {1 / a - 1:.1f})".replace(".", ","))
        return [image, title]

    update(0)
    return FuncAnimation(
        fig, update, frames=len(frames), interval=interval_ms, blit=False
    )


def save_animation(animation: FuncAnimation, path: str | Path, fps: int = 10) -> Path:
    """Guarda la animación como GIF (con Pillow: no necesita ffmpeg)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(str(path), writer=PillowWriter(fps=fps), dpi=80)
    # FuncAnimation no expone su figura en la API pública.
    figure = getattr(animation, "_fig", None)
    if figure is not None:
        plt.close(figure)
    return path
