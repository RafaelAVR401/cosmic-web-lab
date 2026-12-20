"""Mallas de números de onda para campos periódicos en una caja.

Convención de Fourier (ver docs/convenciones.md):

- Malla real de N³ celdas en una caja de lado L, celda Δ = L/N.
- Se usa la FFT real de NumPy/SciPy: `rfftn` sin normalizar y `irfftn`
  con el factor 1/N³.
- La transformada continua se aproxima como δ_k = V_c · rfftn(δ_x),
  con V_c = Δ³, y el espectro como P(k) = ⟨|δ_k|²⟩ / V, con V = L³.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class FourierGrid:
    """Números de onda de una malla periódica, para la FFT real.

    Parameters
    ----------
    n : int
        Celdas por lado. Debe ser par.
    box_size : float
        Lado de la caja en Mpc/h.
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
        """Lado de una celda, Δ = L/N, en Mpc/h."""
        return self.box_size / self.n

    @property
    def cell_volume(self) -> float:
        """Volumen de una celda, V_c = Δ³, en (Mpc/h)³."""
        return self.cell_size**3

    @property
    def volume(self) -> float:
        """Volumen de la caja, V = L³, en (Mpc/h)³."""
        return float(self.box_size**3)

    @property
    def k_fundamental(self) -> float:
        """Modo fundamental k_f = 2π/L, en h/Mpc."""
        return 2.0 * np.pi / self.box_size

    @property
    def k_nyquist(self) -> float:
        """Frecuencia de Nyquist k_Ny = πN/L, en h/Mpc."""
        return np.pi * self.n / self.box_size

    @cached_property
    def k_axes(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Componentes de k a lo largo de un eje completo y del eje reducido.

        Returns
        -------
        tuple of ndarray
            (k completo de longitud N, k reducido de longitud N/2 + 1).
        """
        k_full = 2.0 * np.pi * np.fft.fftfreq(self.n, d=self.cell_size)
        k_half = 2.0 * np.pi * np.fft.rfftfreq(self.n, d=self.cell_size)
        return k_full, k_half

    @cached_property
    def kvec(self) -> tuple[NDArray[np.float64], ...]:
        """Componentes (kx, ky, kz) con broadcasting a la forma de `rfftn`."""
        k_full, k_half = self.k_axes
        kx = k_full[:, None, None]
        ky = k_full[None, :, None]
        kz = k_half[None, None, :]
        return kx, ky, kz

    @cached_property
    def kmag(self) -> NDArray[np.float64]:
        """Módulo |k| en cada punto de la malla de `rfftn`, en h/Mpc."""
        kx, ky, kz = self.kvec
        return np.sqrt(kx**2 + ky**2 + kz**2)

    @cached_property
    def nyquist_mask(self) -> tuple[NDArray[np.bool_], ...]:
        """Para cada eje, dónde la componente de k está en la frecuencia de Nyquist.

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
        """Forma de los arrays en el espacio de Fourier, (N, N, N/2 + 1)."""
        return (self.n, self.n, self.n // 2 + 1)
