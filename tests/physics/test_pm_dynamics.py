"""Tests físicos de la simulación PM completa (versiones pequeñas para la CI)."""

import h5py
import numpy as np
import pytest

from cosmoweb.ics import FourierGrid, lagrangian_grid
from cosmoweb.measure import measure_power
from cosmoweb.nbody import (
    CosmologyConfig,
    ParticleState,
    Simulation,
    SimulationConfig,
    config_from_snapshot,
    density_contrast,
    load_snapshot,
    run_and_save,
)
from cosmoweb.nbody.integrator import momentum_growth

L = 256.0


def _small(**changes: object) -> SimulationConfig:
    base = SimulationConfig(n_particles=32, box_size=L, n_steps=10, backend="numba")
    return base.with_updates(**changes)


def test_el_momento_total_se_conserva() -> None:
    """Con el mismo kernel CIC y un gradiente antisimétrico, Σp = 0 siempre."""
    sim = Simulation(_small(n_particles=16, n_steps=5))
    final = sim.run()
    total = np.abs(final.momenta.sum(axis=0)).max()
    typical = np.abs(final.momenta).sum() / len(final.momenta)
    assert total < 1e-10 * typical * len(final.momenta)


@pytest.mark.parametrize(
    ("scheme", "n_steps", "tolerance"),
    [("fastpm", 10, 0.015), ("standard", 40, 0.015), ("standard", 10, 0.08)],
)
def test_pancake_de_zeldovich(scheme: str, n_steps: int, tolerance: float) -> None:
    """Una onda plana 1D tiene solución exacta (Zel'dovich) hasta el cruce.

    Se elige la amplitud para que las capas se crucen en a = 1 y se integra
    hasta a = 0,5. Las posiciones y los momentos deben seguir
    x = q + D(a) Ψ y p = G_p(a) Ψ. Con FastPM basta con 10 pasos; el esquema
    estándar necesita unos 40 para el mismo error.
    """
    cfg = _small(scheme=scheme, n_steps=n_steps, z_final=1.0, snapshot_redshifts=())
    sim = Simulation(cfg)
    cosmo = sim.cosmo
    q = lagrangian_grid(FourierGrid(n=cfg.n_particles, box_size=L))
    k = 2 * np.pi / L
    psi = np.zeros_like(q)
    psi[:, 0] = np.sin(k * q[:, 0]) / (k * float(cosmo.growth_factor(1.0)))
    a_i = cfg.a_initial
    start = ParticleState(
        positions=np.mod(q + float(cosmo.growth_factor(a_i)) * psi, L),
        momenta=momentum_growth(cosmo, a_i) * psi,
        a=a_i,
    )
    final = sim.run(start)
    growth = float(cosmo.growth_factor(final.a))
    expected_x = np.mod(q + growth * psi, L)
    error_x = (final.positions - expected_x + L / 2) % L - L / 2
    expected_p = momentum_growth(cosmo, final.a) * psi
    max_displacement = growth * np.abs(psi[:, 0]).max()
    assert np.abs(error_x).max() < tolerance * max_displacement
    momentum_error = np.abs(final.momenta[:, 0] - expected_p[:, 0]).max()
    assert momentum_error < tolerance * np.abs(expected_p[:, 0]).max()


def _growth_ratio(cfg: SimulationConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sim = Simulation(cfg)
    start = sim.initial_state()
    final = sim.run(start)
    n = cfg.n_particles
    p0 = measure_power(density_contrast(start.positions, n, L), L)
    p1 = measure_power(density_contrast(final.positions, n, L), L)
    expected = (
        float(sim.cosmo.growth_factor(final.a))
        / float(sim.cosmo.growth_factor(start.a))
    ) ** 2
    return p0.k, p1.power / p0.power / expected, p0.n_modes


def test_crecimiento_lineal_exacto_con_amplitud_pequena() -> None:
    """Con σ₈ = 0,1 el régimen es lineal hasta z = 0: P crece como D² en
    todas las escalas grandes, al 2 %."""
    cfg = _small(cosmology=CosmologyConfig(sigma8=0.1), snapshot_redshifts=())
    k, ratio, _ = _growth_ratio(cfg)
    assert ratio[k < 0.1] == pytest.approx(1.0, abs=0.02)


def test_crecimiento_a_k_pequeno_en_la_cosmologia_fiducial() -> None:
    """A k < 0,05 h/Mpc el P(k) crece como D(a)² (dentro del 10 %: con
    L = 256 Mpc/h esas capas tienen pocos modos y el acoplamiento no lineal
    entre modos ya se nota a z = 0)."""
    k, ratio, modes = _growth_ratio(_small(snapshot_redshifts=()))
    low = k < 0.05
    assert np.average(ratio[low], weights=modes[low]) == pytest.approx(1.0, abs=0.1)


def test_snapshot_reproducible_a_partir_de_sus_metadatos(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = _small(
        n_particles=16,
        n_steps=4,
        output_dir=str(tmp_path / "a"),
        snapshot_redshifts=(1.0, 0.0),
    )
    first = run_and_save(cfg)
    assert [p.name for p in first] == ["snapshot_z1.00.h5", "snapshot_z0.00.h5"]

    again = config_from_snapshot(first[-1]).with_updates(output_dir=str(tmp_path / "b"))
    second = run_and_save(again)
    a, b = load_snapshot(first[-1]), load_snapshot(second[-1])
    assert np.array_equal(a.state.positions, b.state.positions)
    assert np.array_equal(a.state.momenta, b.state.momenta)
    assert a.config.with_updates(output_dir="x") == b.config.with_updates(
        output_dir="x"
    )

    with h5py.File(first[-1], "r") as f:
        assert f.attrs["redshift"] == pytest.approx(0.0, abs=1e-12)
        assert f.attrs["seed"] == cfg.seed
        assert "git_commit" in f.attrs
        assert "cosmoweb_version" in f.attrs
        assert f["velocities"].dtype == np.float32
    assert (tmp_path / "a" / "config.yaml").exists()


def test_velocidades_en_km_s() -> None:
    state = ParticleState(
        positions=np.zeros((1, 3)), momenta=np.array([[0.5, 0.0, 0.0]]), a=0.5
    )
    assert state.velocities[0, 0] == pytest.approx(100.0)
    assert state.redshift == pytest.approx(1.0)


def test_snapshot_en_el_redshift_inicial() -> None:
    cfg = _small(n_particles=8, n_steps=2, snapshot_redshifts=(49.0, 0.0))
    seen: list[float] = []
    Simulation(cfg).run(on_snapshot=lambda s: seen.append(round(s.redshift, 6)))
    assert seen == [49.0, 0.0]


def test_gradiente_fourier_con_la_misma_malla_tambien_funciona() -> None:
    """La opción de Fourier se mantiene para comparar (ver docs/simulacion.md)."""
    cfg = _small(n_particles=16, n_mesh=16, gradient="fourier", n_steps=3)
    final = Simulation(cfg).run()
    assert np.all(np.isfinite(final.positions))
    assert np.abs(final.momenta.sum(axis=0)).max() < 1e-8
