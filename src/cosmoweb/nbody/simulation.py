"""Orquestación de una simulación particle-mesh.

La clase `Simulation` no contiene física: llama en orden a las funciones
puras de `mesh`, `poisson` e `integrator`. Así cada pieza se puede testear y
acelerar por separado.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cosmoweb.cosmology import Cosmology
from cosmoweb.ics import zeldovich_ics
from cosmoweb.nbody.config import SimulationConfig
from cosmoweb.nbody.integrator import (
    drift,
    kick,
    step_factors,
    time_steps,
)
from cosmoweb.nbody.mesh import (
    density_contrast,
    interpolate_cic,
    interpolate_force_finite,
)
from cosmoweb.nbody.poisson import acceleration_components, solve_poisson
from cosmoweb.units import H0

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ParticleState:
    """Estado de las partículas en un instante.

    Attributes
    ----------
    positions : ndarray
        Posiciones comóviles, forma (N, 3), en Mpc/h, dentro de [0, L).
    momenta : ndarray
        Momentos p = a² dx/dt, forma (N, 3), en unidades H₀ Mpc/h.
    a : float
        Factor de escala.
    """

    positions: NDArray[np.float64]
    momenta: NDArray[np.float64]
    a: float

    @property
    def velocities(self) -> NDArray[np.float64]:
        """Velocidades peculiares v = p / a, en km/s."""
        return self.momenta / self.a * H0

    @property
    def redshift(self) -> float:
        """Redshift z = 1/a − 1."""
        return 1.0 / self.a - 1.0


SnapshotCallback = Callable[[ParticleState], None]


class Simulation:
    """Simulación particle-mesh descrita por una `SimulationConfig`.

    Parameters
    ----------
    config : SimulationConfig
        Configuración completa.
    """

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.cosmo: Cosmology = config.cosmology.to_cosmology()

    def initial_state(self) -> ParticleState:
        """Condiciones iniciales de Zel'dovich (módulo 1) como estado PM.

        El módulo 1 da velocidades peculiares en km/s; el momento es
        p = a v / (100 km/s).
        """
        cfg = self.config
        ics = zeldovich_ics(
            self.cosmo,
            n=cfg.n_particles,
            box_size=cfg.box_size,
            a_initial=cfg.a_initial,
            seed=cfg.seed,
            fixed_amplitude=cfg.fixed_amplitude,
            invert_phases=cfg.invert_phases,
        )
        momenta = ics.a * ics.velocities / H0
        return ParticleState(positions=ics.positions, momenta=momenta, a=ics.a)

    def accelerations(self, positions: NDArray[np.float64]) -> NDArray[np.float64]:
        """Aceleración g = −∇Φ en cada partícula, forma (N, 3).

        CIC para la densidad, Poisson en Fourier, gradiente y la misma
        interpolación CIC de vuelta. Con diferencias finitas, el gradiente y
        la interpolación se hacen juntos (`interpolate_force_finite`); con
        Fourier, componente a componente para ahorrar memoria.
        """
        cfg = self.config
        delta = density_contrast(positions, cfg.mesh_size, cfg.box_size, cfg.backend)
        if cfg.gradient == "finite":
            potential = solve_poisson(
                1.5 * self.cosmo.omega_m * delta, cfg.box_size, cfg.fft_workers
            )
            return interpolate_force_finite(
                potential, positions, cfg.box_size, cfg.backend
            )
        out = np.empty_like(positions)
        components = acceleration_components(
            delta,
            cfg.box_size,
            self.cosmo.omega_m,
            method=cfg.gradient,
            workers=cfg.fft_workers,
        )
        for axis, field in enumerate(components):
            out[:, axis] = interpolate_cic(field, positions, cfg.box_size, cfg.backend)
        return out

    def step_boundaries(self) -> NDArray[np.float64]:
        """Factores de escala de los pasos, incluidos los de los snapshots."""
        cfg = self.config
        grid = time_steps(cfg.a_initial, cfg.a_final, cfg.n_steps, cfg.spacing)
        extra = [1.0 / (1.0 + z) for z in cfg.snapshot_redshifts]
        return np.unique(np.concatenate([grid, extra]))

    def run(
        self,
        state: ParticleState | None = None,
        on_snapshot: SnapshotCallback | None = None,
    ) -> ParticleState:
        """Integra de `z_initial` a `z_final`.

        Parameters
        ----------
        state : ParticleState, optional
            Estado inicial. Por defecto, las condiciones de Zel'dovich.
        on_snapshot : callable, optional
            Se llama con el estado en cada redshift de `snapshot_redshifts`.

        Returns
        -------
        ParticleState
            Estado final.
        """
        cfg = self.config
        if state is None:
            state = self.initial_state()
        snapshot_a = {round(1.0 / (1.0 + z), 12) for z in cfg.snapshot_redshifts}
        boundaries = self.step_boundaries()
        scheme = cfg.scheme
        logger.info(
            "Simulación: %d³ partículas, malla %d³, L = %g Mpc/h, %d pasos "
            "(%s, %s), backend %s",
            cfg.n_particles,
            cfg.mesh_size,
            cfg.box_size,
            len(boundaries) - 1,
            cfg.spacing,
            scheme,
            cfg.backend,
        )
        if round(state.a, 12) in snapshot_a and on_snapshot is not None:
            on_snapshot(state)

        positions, momenta = state.positions, state.momenta
        accel = self.accelerations(positions)
        total_start = time.perf_counter()
        for i, (a0, a1) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
            start = time.perf_counter()
            factors = step_factors(self.cosmo, float(a0), float(a1), scheme)
            momenta = kick(momenta, accel, factors.kick_first)
            positions = drift(positions, momenta, factors.drift, cfg.box_size)
            accel = self.accelerations(positions)
            momenta = kick(momenta, accel, factors.kick_second)
            logger.debug(
                "paso %d/%d: a = %.4f -> %.4f (%.2f s)",
                i + 1,
                len(boundaries) - 1,
                a0,
                a1,
                time.perf_counter() - start,
            )
            if on_snapshot is not None and round(float(a1), 12) in snapshot_a:
                on_snapshot(ParticleState(positions, momenta, float(a1)))
        logger.info("Simulación terminada en %.1f s", time.perf_counter() - total_start)
        return ParticleState(positions, momenta, float(boundaries[-1]))
