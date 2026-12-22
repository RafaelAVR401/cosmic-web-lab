r"""Mallas de números de onda para campos periódicos en una caja.

Convención de Fourier (ver la página Convenciones):

- Malla real de $N^3$ celdas en una caja de lado $L$, celda $\Delta = L/N$.
- Se usa la FFT real de NumPy/SciPy: `rfftn` sin normalizar e `irfftn`
  con el factor $1/N^3$.
- La transformada continua se aproxima como
  $\delta_\mathbf{k} = V_c \cdot \texttt{rfftn}(\delta_\mathbf{x})$, con
  $V_c = \Delta^3$, y el espectro como
  $P(k) = \langle \lvert\delta_\mathbf{k}\rvert^2 \rangle / V$, con $V = L^3$.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class FourierGrid:
    r"""Números de onda de una malla periódica, para la FFT real.

    Parameters
    ----------
    n : int
        Celdas por lado. Debe ser par.
    box_size : float
        Lado de la caja $L$ en $\mathrm{Mpc}/h$.
    """

    n: int
    box_size: float

    def __post_init__(self) -> None:
        if self.n < 2 or self.n % 2 != 0:
            raise ValueError(f"n debe ser un entero par mayor que 1, no {self.n}")
        if self.box_size <= 0.0:
            raise ValueError("box_size debe ser positivo")

    @property
    def cell_size(self) -> float:
        r"""Lado de una celda, $\Delta = L/N$, en $\mathrm{Mpc}/h$."""
        return self.box_size / self.n

    @property
    def cell_volume(self) -> float:
        r"""Volumen de una celda, $V_c = \Delta^3$, en $(\mathrm{Mpc}/h)^3$."""
        return self.cell_size**3

    @property
    def volume(self) -> float:
        r"""Volumen de la caja, $V = L^3$, en $(\mathrm{Mpc}/h)^3$."""
        return float(self.box_size**3)

    @property
    def k_fundamental(self) -> float:
        r"""Modo fundamental $k_f = 2\pi/L$, en $h\,\mathrm{Mpc}^{-1}$."""
        return 2.0 * np.pi / self.box_size

    @property
    def k_nyquist(self) -> float:
        r"""Nyquist, $k_\mathrm{Ny} = \pi N/L$, en $h\,\mathrm{Mpc}^{-1}$."""
        return np.pi * self.n / self.box_size

    @cached_property
    def k_axes(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Componentes de $k$ a lo largo de un eje completo y del eje reducido.

        Returns
        -------
        tuple of ndarray
            ($k$ completo de longitud $N$, $k$ reducido de longitud $N/2 + 1$).
        """
        k_full = 2.0 * np.pi * np.fft.fftfreq(self.n, d=self.cell_size)
        k_half = 2.0 * np.pi * np.fft.rfftfreq(self.n, d=self.cell_size)
        return k_full, k_half

    @cached_property
    def kvec(self) -> tuple[NDArray[np.float64], ...]:
        """Componentes $(k_x, k_y, k_z)$ con broadcasting a la forma de `rfftn`."""
        k_full, k_half = self.k_axes
        kx = k_full[:, None, None]
        ky = k_full[None, :, None]
        kz = k_half[None, None, :]
        return kx, ky, kz

    @cached_property
    def kmag(self) -> NDArray[np.float64]:
        r"""Módulo $\lvert\mathbf{k}\rvert$ en la malla de `rfftn`, en h/Mpc."""
        kx, ky, kz = self.kvec
        return np.sqrt(kx**2 + ky**2 + kz**2)

    @cached_property
    def nyquist_mask(self) -> tuple[NDArray[np.bool_], ...]:
        """Para cada eje, dónde la componente de $k$ está en la frecuencia de Nyquist.

        Las derivadas de primer orden no están bien definidas en esos modos
        y se anulan para que el resultado siga siendo real.
        """
        kx, ky, kz = self.kvec
        tol = 1e-12 * self.k_nyquist
        return (
            np.abs(np.abs(kx) - self.k_nyquist) < tol,
            np.abs(np.abs(ky) - self.k_nyquist) < tol,
            np.abs(np.abs(kz) - self.k_nyquist) < tol,
        )

    @property
    def rfft_shape(self) -> tuple[int, int, int]:
        """Forma de los arrays en el espacio de Fourier, $(N, N, N/2 + 1)$."""
        return (self.n, self.n, self.n // 2 + 1)
