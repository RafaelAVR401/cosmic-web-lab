"""Análisis estadístico del módulo 5 con un comando: `cosmoweb stats`.

Pasos (cada uno con su figura y sus números en `resultados.json`):

1. **Estimador.** Valida el estimador de P(k) con un campo gaussiano de
   espectro conocido, con condiciones iniciales y, si están en el lago, con
   los espectros de Quijote.
2. **Covarianza.** Estima la covarianza de P(k) con cientos de
   simulaciones pequeñas de semillas distintas y la compara con la
   predicción gaussiana.
3. **Hartlap.** Mide cómo se sesga el χ² al invertir covarianzas estimadas
   con 20, 50 o 200 simulaciones, con y sin el factor de Hartlap.
4. **Jackknife.** Compara la covarianza jackknife de una sola caja con la
   del conjunto de simulaciones.
5. **Función de masa.** Ajusta Sheth–Tormen por máxima verosimilitud de
   Poisson y compara Press–Schechter, Sheth–Tormen y el ajuste con χ²
   reducido, AIC y BIC.
6. **Bootstrap.** Intervalos percentil y BCa de los parámetros ajustados.
7. **Paired-fixed.** Cuánto baja la varianza de P(k) con simulaciones de
   amplitud fija y fases opuestas.

Las simulaciones se guardan en caché (`data/stats/`): la primera ejecución
tarda unos minutos y las siguientes, segundos.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.figure import Figure
from numpy.typing import NDArray
from scipy import stats

from cosmoweb.cosmology import LinearPower
from cosmoweb.data.lake import Lake
from cosmoweb.halos import particle_mass
from cosmoweb.ics import FourierGrid, gaussian_field, zeldovich_ics
from cosmoweb.measure import bin_by_k, measure_power, measure_power_particles
from cosmoweb.nbody.config import CosmologyConfig, SimulationConfig
from cosmoweb.nbody.simulation import Simulation
from cosmoweb.stats.bootstrap import BootstrapResult, bootstrap_sheth_tormen
from cosmoweb.stats.covariance import (
    chi2,
    correlation,
    gaussian_covariance,
    hartlap_factor,
    sample_covariance,
)
from cosmoweb.stats.jackknife import jackknife_covariance, jackknife_power
from cosmoweb.stats.massfunction import (
    FitResult,
    MassFunction,
    bin_masses,
    evaluate,
    fit_sheth_tormen,
    press_schechter,
    sheth_tormen,
)
from cosmoweb.stats.simulations import PowerEnsemble, cached_ensemble
from cosmoweb.viz.style import ACCENT, MUTED, number, style

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StatsConfig:
    """Configuración del análisis (ver `configs/estadistica.yaml`)."""

    output: Path = Path("reports/estadistica")
    cache: Path = Path("data/stats")
    lake: Path = Path("data/lake")
    n_particles: int = 64
    box_size: float = 128.0
    n_steps: int = 10
    backend: str = "numba"
    n_sims: int = 250
    n_test: int = 50
    n_pairs: int = 50
    first_seed: int = 1000
    n_jobs: int = -1
    k_fraction: float = 0.5
    hartlap_sizes: tuple[int, ...] = (20, 50, 200)
    jackknife_divisions: int = 4
    mass_simulation: Path = Path("configs/fiducial_128.yaml")
    min_particles: int = 50
    per_decade: int = 5
    bootstrap_resamples: int = 499
    cosmology: CosmologyConfig = field(default_factory=CosmologyConfig)

    @classmethod
    def from_file(cls, path: str | Path) -> "StatsConfig":
        """Lee el YAML y rechaza claves desconocidas."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"claves desconocidas en {path}: {sorted(unknown)}")
        for key in ("output", "cache", "lake", "mass_simulation"):
            if key in data:
                data[key] = Path(data[key])
        if "hartlap_sizes" in data:
            data["hartlap_sizes"] = tuple(int(n) for n in data["hartlap_sizes"])
        if "cosmology" in data:
            data["cosmology"] = CosmologyConfig(**data["cosmology"])
        cfg = cls(**data)
        if max(cfg.hartlap_sizes) > cfg.n_sims - cfg.n_test:
            raise ValueError("hartlap_sizes no puede superar n_sims − n_test")
        return cfg

    def base_simulation(self) -> SimulationConfig:
        """Configuración de las simulaciones pequeñas del conjunto."""
        return SimulationConfig(
            n_particles=self.n_particles,
            box_size=self.box_size,
            n_steps=self.n_steps,
            backend=self.backend,  # type: ignore[arg-type]
            cosmology=self.cosmology,
        )


def _mean(values: NDArray[np.float64]) -> float | None:
    """Media, o None si no hay valores (para que el JSON no lleve NaN)."""
    return float(np.mean(values)) if np.size(values) else None


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    logger.info("figura %s", path)
    return path


# ---------------------------------------------------------------------------
# 1. Estimador
# ---------------------------------------------------------------------------


def _binned_expectation(
    grid: FourierGrid, power: NDArray[np.float64], n_bins: int
) -> NDArray[np.float64]:
    """Valor esperado de P en cada bin: la media de P(|k|) sobre sus modos."""
    return bin_by_k(power, grid, n_bins).power


def validate_estimator(
    cfg: StatsConfig, lake: Lake, ensemble: PowerEnsemble
) -> tuple[Path, dict[str, Any]]:
    """Campo gaussiano, condiciones iniciales y Quijote (o teoría lineal)."""
    cosmo = cfg.cosmology.to_cosmology()
    linear = LinearPower(cosmo)
    n, box = 2 * cfg.n_particles, cfg.box_size
    grid = FourierGrid(n=n, box_size=box)
    n_bins = int(grid.k_nyquist / grid.k_fundamental)

    # (a) Campo gaussiano en la malla: P conocido, sin partículas.
    delta = gaussian_field(grid, linear, np.random.default_rng(7))
    measured = measure_power(delta, box, n_bins)
    expected = _binned_expectation(grid, linear(grid.kmag), n_bins)
    sigma = expected * np.sqrt(2.0 / measured.n_modes)
    chi2_field = float(np.sum(((measured.power - expected) / sigma) ** 2))
    p_field = float(stats.chi2.sf(chi2_field, len(expected)))

    # (b) Partículas de las condiciones iniciales (z = 49): reparto CIC,
    # FFT, ventana y bins. Sin restar ruido de Poisson: las partículas parten
    # de una red regular, no de un proceso de Poisson, y no tienen ese ruido.
    # Restar V/N aquí daría un P(k) negativo (V/N es mayor que la señal).
    ics = zeldovich_ics(cosmo, cfg.n_particles, box, 0.02, seed=7)
    particles = measure_power_particles(
        ics.positions, box, n, subtract_shot_noise=False
    )
    keep = particles.k <= np.pi * cfg.n_particles / box / 2
    growth2 = float(cosmo.growth_factor(0.02)) ** 2
    expected_p = _binned_expectation(grid, linear(grid.kmag) * growth2, n_bins)[
        : particles.k.size
    ][keep]
    ratio_ics = particles.power[keep] / expected_p
    err_ics = np.sqrt(2.0 / particles.n_modes[keep])

    # (c) Quijote (si se ha ingerido) frente a la fiducial de 128³.
    info: dict[str, Any] = {
        "campo_gaussiano": {"chi2": chi2_field, "n_bins": len(expected), "p": p_field},
        "condiciones_iniciales": {
            "cociente_medio": float(np.mean(ratio_ics)),
            "cociente_max_desviacion": float(np.max(np.abs(ratio_ics - 1))),
        },
    }
    quijote = None
    if "power_spectra" in lake.tables():
        quijote = lake.query(
            "SELECT k, avg(power) AS power, count(*) AS n FROM power_spectra "
            "WHERE simulation_id LIKE 'quijote-%' AND redshift = 0 "
            "GROUP BY k ORDER BY k"
        )
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    ax = axes[0]
    ax.axhspan(-1, 1, color="0.9", zorder=0)
    ax.plot(measured.k, (measured.power - expected) / sigma, "o", color=ACCENT, ms=3)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("k [h/Mpc]")
    ax.set_ylabel("(medido − esperado) / σ")
    ax.set_title(
        f"Campo gaussiano: χ² = {number(chi2_field, 1)} con {len(expected)} bins "
        f"(p = {number(p_field)})",
        fontsize=10,
    )
    ax = axes[1]
    ax.fill_between(particles.k[keep], 1 - err_ics, 1 + err_ics, color="0.9")
    ax.plot(particles.k[keep], ratio_ics, "o-", color=ACCENT, ms=3)
    ax.axhline(1, color=MUTED, lw=1)
    ax.set_xlabel("k [h/Mpc]")
    ax.set_ylabel("P medido / D² P lineal")
    ax.set_title("Partículas a z = 49: reparto CIC y ventana corregida", fontsize=10)
    ax = axes[2]
    if quijote is not None and len(quijote) > 0:
        ours = lake.query(
            "SELECT p.k, p.power FROM power_spectra p JOIN simulations s USING "
            "(simulation_id) WHERE s.source = 'cosmoweb' AND s.n_particles = 128 "
            "AND p.redshift = 0 ORDER BY p.k"
        )
        q_interp = np.interp(ours["k"], quijote["k"], quijote["power"])
        linear_range = ours["k"] <= 0.1
        ratio_q = (ours["power"] / q_interp)[linear_range]
        ax.plot(ours["k"][linear_range], ratio_q, "o-", color=ACCENT, ms=3)
        ax.set_ylabel("P cosmoweb / P Quijote")
        ax.set_title(
            f"Frente a Quijote ({int(quijote['n'].max())} realizaciones), k ≤ 0,1",
            fontsize=10,
        )
        info["quijote"] = {"cociente_medio": float(np.mean(ratio_q))}
    else:
        # Sin Quijote: el conjunto de simulaciones frente a la teoría lineal.
        # Debe coincidir a k bajo y separarse donde empieza el régimen no lineal.
        lin = linear(ensemble.k)
        err = ensemble.power.std(axis=0, ddof=1) / np.sqrt(ensemble.power.shape[0])
        ax.fill_between(ensemble.k, 1 - err / lin, 1 + err / lin, color="0.9")
        ax.plot(ensemble.k, ensemble.mean / lin, "o-", color=ACCENT, ms=3)
        ax.set_ylabel("P medio / P lineal (z = 0)")
        ax.set_title(
            f"Media de {ensemble.power.shape[0]} simulaciones frente a teoría lineal",
            fontsize=10,
        )
        info["quijote"] = None
        info["lineal_k_minimo"] = float(ensemble.mean[0] / lin[0])
    ax.axhline(1, color=MUTED, lw=1)
    ax.set_xlabel("k [h/Mpc]")
    fig.suptitle(
        "El estimador de P(k) recupera el espectro conocido dentro de sus errores",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    return _save(fig, cfg.output / "estimador.png"), info


# ---------------------------------------------------------------------------
# 2-4. Covarianza, Hartlap y jackknife
# ---------------------------------------------------------------------------


def run_ensembles(
    cfg: StatsConfig,
) -> tuple[PowerEnsemble, PowerEnsemble, PowerEnsemble]:
    """Conjunto estándar y pares paired-fixed (con caché en disco)."""
    base = cfg.base_simulation()
    seeds = list(range(cfg.first_seed, cfg.first_seed + cfg.n_sims))
    pair_seeds = list(
        range(cfg.first_seed + 100_000, cfg.first_seed + 100_000 + cfg.n_pairs)
    )
    common = {"k_fraction": cfg.k_fraction, "n_jobs": cfg.n_jobs}
    standard = cached_ensemble(cfg.cache / "potencias.npz", base, seeds, **common)
    fixed = cached_ensemble(
        cfg.cache / "fixed.npz", base, pair_seeds, fixed_amplitude=True, **common
    )
    paired = cached_ensemble(
        cfg.cache / "fixed_paired.npz",
        base,
        pair_seeds,
        fixed_amplitude=True,
        invert_phases=True,
        **common,
    )
    return standard, fixed, paired


def covariance_figure(
    cfg: StatsConfig, ens: PowerEnsemble
) -> tuple[Path, dict[str, Any]]:
    """Matriz de correlación y varianza frente a la predicción gaussiana."""
    cov = sample_covariance(ens.power)
    corr = correlation(cov)
    gauss = np.diag(gaussian_covariance(ens.mean, ens.n_modes))
    ratio = np.sqrt(np.diag(cov) / gauss)
    n = ens.power.shape[0]
    band = 1 / np.sqrt(2 * (n - 1))
    cfg.cache.mkdir(parents=True, exist_ok=True)
    np.savez(
        cfg.cache / "covarianza.npz",
        k=ens.k,
        n_modes=ens.n_modes,
        mean=ens.mean,
        cov=cov,
        n_sims=n,
    )
    high = ens.k > 0.4
    off = corr[np.ix_(high, high)][~np.eye(int(high.sum()), dtype=bool)]
    low = ens.k < 0.2
    off_low = corr[np.ix_(low, low)][~np.eye(int(low.sum()), dtype=bool)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    image = ax1.imshow(
        corr,
        origin="lower",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        extent=(ens.k[0], ens.k[-1], ens.k[0], ens.k[-1]),
    )
    fig.colorbar(image, ax=ax1, label="correlación r")
    ax1.set_xlabel("k [h/Mpc]")
    ax1.set_ylabel("k′ [h/Mpc]")
    ax1.set_title("Matriz de correlación de P(k)", fontsize=10)
    ax2.fill_between(
        ens.k, 1 - band, 1 + band, color="0.9", label="error de estimación"
    )
    ax2.plot(ens.k, ratio, "o-", color=ACCENT, ms=3, label=f"{n} simulaciones")
    ax2.axhline(1, color=MUTED, lw=1)
    ax2.set_xlabel("k [h/Mpc]")
    ax2.set_ylabel("σ medido / σ gaussiano")
    ax2.legend()
    ax2.set_title("Error de P(k) frente a la predicción gaussiana", fontsize=10)
    fig.suptitle(
        f"A k > 0,4 h/Mpc los bins se acoplan: correlación media "
        f"{number(_mean(off) or np.nan)} "
        f"(frente a {number(_mean(off_low) or np.nan)} a k < 0,2)",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    info = {
        "n_sims": n,
        "n_bins": int(ens.k.size),
        "k_max": float(ens.k[-1]),
        "correlacion_media_k_alto": _mean(off),
        "correlacion_media_k_bajo": _mean(off_low),
        "sigma_sobre_gauss_k_bajo": _mean(ratio[low]),
        "sigma_sobre_gauss_k_alto": _mean(ratio[high]),
    }
    return _save(fig, cfg.output / "covarianza.png"), info


def hartlap_figure(cfg: StatsConfig, ens: PowerEnsemble) -> tuple[Path, dict[str, Any]]:
    """χ² de simulaciones reservadas con covarianzas de N simulaciones."""
    n_bins = ens.k.size
    test = ens.power[-cfg.n_test :]
    rows = []
    for n_sims in cfg.hartlap_sizes:
        train = ens.power[:n_sims]
        cov = sample_covariance(train)
        mean = train.mean(axis=0)
        # La media de entrenamiento también tiene ruido: Cov(P − P̄) = C (1 + 1/N).
        expected = n_bins * (1 + 1 / n_sims)
        raw = np.array([chi2(p - mean, cov) for p in test]) / expected
        corrected = raw * hartlap_factor(n_sims, n_bins)
        rows.append(
            (
                n_sims,
                raw.mean(),
                raw.std() / np.sqrt(raw.size),
                corrected.mean(),
                corrected.std() / np.sqrt(raw.size),
            )
        )
    table = np.array(rows)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.errorbar(
        table[:, 0],
        table[:, 1],
        table[:, 2],
        fmt="o-",
        color=MUTED,
        label="sin corrección",
    )
    ax.errorbar(
        table[:, 0],
        table[:, 3],
        table[:, 4],
        fmt="o-",
        color=ACCENT,
        label="con el factor de Hartlap",
    )
    grid = np.linspace(n_bins + 3, max(cfg.hartlap_sizes) * 1.1, 200)
    ax.plot(
        grid,
        (grid - 1) / (grid - n_bins - 2),
        ":",
        color=MUTED,
        lw=1,
        label="sesgo teórico (N−1)/(N−N_b−2)",
    )
    ax.axhline(1, color="0.2", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(list(cfg.hartlap_sizes), [str(n) for n in cfg.hartlap_sizes])
    ax.minorticks_off()
    ax.set_xlabel("simulaciones usadas para la covarianza, N")
    ax.set_ylabel("⟨χ²⟩ / valor esperado")
    ax.legend()
    first = table[0]
    ax.set_title(
        f"Con N = {int(first[0])} y {n_bins} bins, el χ² sale "
        f"{number(first[1], 1)} veces mayor sin Hartlap",
    )
    info = {
        "n_bins": n_bins,
        "n_test": cfg.n_test,
        "filas": [
            {
                "n": int(r[0]),
                "sin_hartlap": float(r[1]),
                "con_hartlap": float(r[3]),
                "error": float(r[4]),
            }
            for r in table
        ],
    }
    return _save(fig, cfg.output / "hartlap.png"), info


def jackknife_figure(
    cfg: StatsConfig, ens: PowerEnsemble
) -> tuple[Path, dict[str, Any]]:
    """Error jackknife de una caja frente al error entre simulaciones."""
    base = cfg.base_simulation().with_updates(seed=cfg.first_seed, fft_workers=-1)
    state = Simulation(base).run()
    n_bins = ens.k.size
    _, replicas = jackknife_power(
        state.positions,
        cfg.box_size,
        2 * cfg.n_particles,
        cfg.jackknife_divisions,
        n_bins=None,
    )
    replicas = replicas[:, :n_bins]
    sigma_jk = np.sqrt(np.diag(jackknife_covariance(replicas)))
    sigma_ens = np.sqrt(np.diag(sample_covariance(ens.power)))
    ratio = sigma_jk / sigma_ens
    sub = cfg.box_size / cfg.jackknife_divisions
    k_sub = 2 * np.pi / sub
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(ens.k, ratio, "o-", color=ACCENT, ms=3)
    ax.axhline(1, color=MUTED, lw=1)
    ax.axvline(k_sub, color=MUTED, ls=":", lw=1)
    ax.text(
        k_sub * 1.03,
        0.03,
        "k = 2π / lado de subcaja",
        va="bottom",
        fontsize=9,
        color="0.35",
        transform=ax.get_xaxis_transform(),
    )
    ax.set_xlabel("k [h/Mpc]")
    ax.set_ylabel("σ jackknife / σ entre simulaciones")
    low = ens.k < k_sub
    ax.set_title(
        f"Jackknife de una caja: {number(_mean(ratio[low]) or np.nan)} del error "
        f"real a k bajo, {number(_mean(ratio[~low]) or np.nan)} a k alto",
    )
    info = {
        "subcajas": cfg.jackknife_divisions**3,
        "lado_subcaja": sub,
        "cociente_medio_k_bajo": _mean(ratio[low]),
        "cociente_medio_k_alto": _mean(ratio[~low]),
    }
    return _save(fig, cfg.output / "jackknife.png"), info


# ---------------------------------------------------------------------------
# 5-6. Función de masa y bootstrap
# ---------------------------------------------------------------------------


def _poisson_interval(
    counts: NDArray[np.int64], level: float = 0.68
) -> tuple[NDArray, NDArray]:
    """Intervalo exacto (Garwood) de una cuenta de Poisson: no es ±√N."""
    tail = (1 - level) / 2
    counts = np.asarray(counts)
    low = np.where(counts > 0, stats.chi2.ppf(tail, 2 * counts) / 2, 0.0)
    high = stats.chi2.ppf(1 - tail, 2 * (counts + 1)) / 2
    return low, high


def mass_function_analysis(
    cfg: StatsConfig, lake: Lake
) -> tuple[list[Path], dict[str, Any]]:
    """Ajuste de Sheth–Tormen, comparación de modelos y bootstrap."""
    from cosmoweb.report import ensure_lake, ensure_run

    sim = SimulationConfig.from_file(cfg.mass_simulation)
    run_dir = ensure_run(cfg.mass_simulation)
    sim_id = ensure_lake(lake, run_dir)
    halos = lake.query(
        f"SELECT mass FROM halos WHERE simulation_id = '{sim_id}' AND redshift = 0"
    )["mass"].to_numpy(dtype=np.float64)
    cosmo = sim.cosmology.to_cosmology()
    m_p = particle_mass(cosmo, sim.box_size, sim.n_particles**3)
    # El mínimo se fija antes de mirar el resultado (configs/estadistica.yaml):
    # elegirlo después para que el ajuste salga mejor sería p-hacking.
    m_min = cfg.min_particles * m_p
    binned = bin_masses(halos, m_min, float(halos.max()) * 1.0001, cfg.per_decade)
    volume = sim.box_size**3
    model = MassFunction(cosmo)
    results: list[FitResult] = [
        evaluate("Press–Schechter", binned, model, volume, press_schechter),
        evaluate(
            "Sheth–Tormen (A, a, p de 1999)",
            binned,
            model,
            volume,
            sheth_tormen,
            params=(0.322, 0.707, 0.3),
        ),
        fit_sheth_tormen(binned, model, volume),
    ]
    boot = bootstrap_sheth_tormen(
        halos[halos >= m_min],
        binned.edges,
        model,
        volume,
        n_resamples=cfg.bootstrap_resamples,
    )
    paths = [
        _mass_function_figure(cfg, binned, model, volume, results),
        _bootstrap_figure(cfg, boot),
    ]
    best = min(results, key=lambda r: r.aic)
    info = {
        "simulation_id": sim_id,
        "masa_minima": m_min,
        "halos_en_el_ajuste": int(binned.counts.sum()),
        "bins": int(binned.counts.size),
        "modelos": [
            {
                "modelo": r.name,
                "parametros": list(r.params),
                "k": r.n_free,
                "lnL": r.loglike,
                "chi2": r.chi2,
                "dof": r.dof,
                "chi2_reducido": r.chi2_reduced,
                "AIC": r.aic,
                "BIC": r.bic,
            }
            for r in results
        ],
        "mejor_por_AIC": best.name,
        "bootstrap": {
            "estimacion": list(boot.estimate),
            "percentil": [[i.low, i.high] for i in boot.percentile],
            "BCa": [[i.low, i.high] for i in boot.bca],
            "remuestras": int(boot.samples.shape[0]),
            "bca_valido": boot.bca_valid,
        },
    }
    info["conclusion"] = mass_function_conclusion(results, boot)
    return paths, info


def mass_function_conclusion(results: list[FitResult], boot: BootstrapResult) -> str:
    """Párrafo con la conclusión cuantitativa (lo pide el curso)."""
    ps, st, fit = results
    names = ("A", "a", "p")
    intervals = ", ".join(
        f"{n} = {number(v, 3)} [{number(i.low, 3)}, {number(i.high, 3)}]"
        for n, v, i in zip(names, fit.params, boot.bca, strict=True)
    )
    return (
        f"Con {fit.n_bins} bins de masa, Press–Schechter es incompatible con los "
        f"halos FoF (χ² reducido = {number(ps.chi2_reduced, 1)}, AIC = "
        f"{number(ps.aic, 1)}). Sheth–Tormen con los parámetros de 1999 mejora "
        f"mucho (χ² reducido = {number(st.chi2_reduced, 1)}, "
        f"AIC = {number(st.aic, 1)}) "
        f"pero todavía no describe los datos. Ajustado por máxima verosimilitud de "
        f"Poisson ({intervals}, intervalos BCa del 68 %) llega a χ² reducido = "
        f"{number(fit.chi2_reduced, 2)} y AIC = {number(fit.aic, 1)}: la diferencia de "
        f"AIC con Sheth–Tormen sin ajustar, {number(st.aic - fit.aic, 1)}, justifica "
        f"de sobra sus tres parámetros libres (BIC: {number(st.bic - fit.bic, 1)})."
    ) + _bound_note(boot)


def _bound_note(boot: BootstrapResult) -> str:
    """Avisa si un intervalo llega al límite impuesto al parámetro p."""
    if boot.bca[2].low <= -0.999:
        return (
            " El intervalo de p llega al límite impuesto en el ajuste (−1): los "
            "datos apenas lo determinan, y A y a absorben su efecto."
        )
    return ""


def _mass_function_figure(
    cfg: StatsConfig,
    binned: Any,
    model: MassFunction,
    volume: float,
    results: list[FitResult],
) -> Path:
    centers, width = binned.centers, binned.dlnm
    density = binned.counts / (volume * width)
    low, high = _poisson_interval(binned.counts)
    err = np.vstack(
        [density - low / (volume * width), high / (volume * width) - density]
    )
    fine = np.geomspace(binned.edges[0], binned.edges[-1], 200)
    A, a, p = results[2].params
    curves = [
        ("Press–Schechter", model.dn_dlnm(fine, press_schechter), MUTED, ":"),
        ("Sheth–Tormen 1999", model.dn_dlnm(fine, sheth_tormen), MUTED, "--"),
        (
            "Sheth–Tormen ajustado",
            model.dn_dlnm(fine, lambda nu: sheth_tormen(nu, A, a, p)),
            ACCENT,
            "-",
        ),
    ]
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(6.4, 6.0), sharex=True, height_ratios=(2, 1)
    )
    top.errorbar(
        centers,
        density,
        err,
        fmt="o",
        color="0.15",
        ms=4,
        label="halos FoF (intervalo de Poisson exacto)",
    )
    for label, curve, color, ls in curves:
        top.plot(fine, curve, color=color, ls=ls, label=label)
    top.set_xscale("log")
    top.set_yscale("log")
    top.set_ylabel(r"$dn/d\ln M$  [(Mpc/h)$^{-3}$]")
    top.legend(fontsize=8)
    for label, _, color, ls in curves:
        expected = model.expected_counts(
            binned.edges,
            volume,
            {"Press–Schechter": press_schechter, "Sheth–Tormen 1999": sheth_tormen}.get(
                label, lambda nu: sheth_tormen(nu, A, a, p)
            ),
        )
        bottom.plot(
            centers, binned.counts / expected, color=color, ls=ls, marker="o", ms=3
        )
    bottom.axhline(1, color="0.2", lw=1)
    bottom.set_xlabel(r"$M$  [M$_\odot$/h]")
    bottom.set_ylabel("datos / modelo")
    ps, st, fit = results
    top.set_title(
        f"χ² reducido: PS {number(ps.chi2_reduced, 1)} · "
        f"ST {number(st.chi2_reduced, 1)} · "
        f"ST ajustado {number(fit.chi2_reduced, 2)}",
    )
    return _save(fig, cfg.output / "funcion_masa.png")


def _bootstrap_figure(cfg: StatsConfig, boot: BootstrapResult) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, name, values, est, perc, bca in zip(
        axes,
        ("A", "a", "p"),
        boot.samples.T,
        boot.estimate,
        boot.percentile,
        boot.bca,
        strict=True,
    ):
        ax.hist(values, bins=30, color="0.8")
        ax.axvline(est, color="0.15", lw=1.5, label="estimación")
        for interval, color, ls, label in (
            (perc, MUTED, "--", "percentil"),
            (bca, ACCENT, "-", "BCa"),
        ):
            for v in (interval.low, interval.high):
                ax.axvline(v, color=color, ls=ls, lw=1.2)
            ax.plot([], [], color=color, ls=ls, label=f"{label} 68 %")
        ax.set_xlabel(name)
        ax.set_yticks([])
    axes[0].legend(fontsize=8)
    fig.suptitle(
        f"Bootstrap de Sheth–Tormen ({boot.samples.shape[0]} remuestras de halos): "
        "p está mal determinado",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    return _save(fig, cfg.output / "bootstrap.png")


# ---------------------------------------------------------------------------
# 7. Paired-fixed
# ---------------------------------------------------------------------------


def paired_fixed_figure(
    cfg: StatsConfig,
    standard: PowerEnsemble,
    fixed: PowerEnsemble,
    paired: PowerEnsemble,
) -> tuple[Path, dict[str, Any]]:
    """Varianza de la media de una pareja paired-fixed frente a dos estándar."""
    n = min(cfg.n_pairs, standard.power.shape[0] // 2)
    pf = 0.5 * (fixed.power[:n] + paired.power[:n])
    std = 0.5 * (standard.power[0 : 2 * n : 2] + standard.power[1 : 2 * n : 2])
    ratio = pf.std(axis=0, ddof=1) / std.std(axis=0, ddof=1)
    bias = pf.mean(axis=0) / standard.mean
    bias_err = std.std(axis=0, ddof=1) / np.sqrt(n) / standard.mean
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax1.plot(standard.k, ratio, "o-", color=ACCENT, ms=3)
    ax1.axhline(1, color=MUTED, lw=1)
    ax1.set_yscale("log")
    ax1.set_xlabel("k [h/Mpc]")
    ax1.set_ylabel("σ paired-fixed / σ estándar")
    ax1.set_title(f"Media de 2 simulaciones, {n} parejas de cada tipo", fontsize=10)
    ax2.fill_between(standard.k, 1 - bias_err, 1 + bias_err, color="0.9")
    ax2.plot(standard.k, bias, "o-", color=ACCENT, ms=3)
    ax2.axhline(1, color=MUTED, lw=1)
    ax2.set_xlabel("k [h/Mpc]")
    ax2.set_ylabel("P paired-fixed / P estándar")
    ax2.set_title("Sin sesgo: el P(k) medio es el mismo", fontsize=10)
    low = standard.k < 0.2
    reduction = _mean(1 / ratio[low] ** 2) or float("nan")
    fig.suptitle(
        f"Paired-fixed divide la varianza de P(k) por {number(reduction, 0)} "
        "a k < 0,2 h/Mpc",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    info = {
        "parejas": n,
        "reduccion_varianza_k_bajo": reduction,
        "reduccion_varianza_k_alto": _mean(1 / ratio[~low] ** 2),
        "sesgo_max_en_sigmas": float(np.max(np.abs(bias - 1) / bias_err)),
    }
    return _save(fig, cfg.output / "paired_fixed.png"), info


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------


def run_analysis(cfg: StatsConfig) -> list[Path]:
    """Ejecuta los siete pasos y guarda `resultados.json` y `conclusion.md`."""
    lake = Lake(cfg.lake)
    produced: list[Path] = []
    results: dict[str, Any] = {}
    with style():
        standard, fixed, paired = run_ensembles(cfg)
        path, results["estimador"] = validate_estimator(cfg, lake, standard)
        produced.append(path)
        for key, step in (
            ("covarianza", covariance_figure),
            ("hartlap", hartlap_figure),
            ("jackknife", jackknife_figure),
        ):
            path, results[key] = step(cfg, standard)
            produced.append(path)
        paths, results["funcion_masa"] = mass_function_analysis(cfg, lake)
        produced += paths
        path, results["paired_fixed"] = paired_fixed_figure(
            cfg, standard, fixed, paired
        )
        produced.append(path)
    out = cfg.output / "resultados.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    conclusion = cfg.output / "conclusion.md"
    conclusion.write_text(
        results["funcion_masa"]["conclusion"] + "\n", encoding="utf-8"
    )
    return [*produced, out, conclusion]
