"""Informe exploratorio reproducible: todas las figuras con un comando.

`cosmoweb report configs/informe.yaml` hace, en orden:

1. Ejecuta las simulaciones que falten (si ya están en disco, no las repite).
2. Las registra en el lago y calcula sus halos y su P(k) (idempotente).
3. Genera las figuras en `reports/figures/`.

Las figuras salen siempre del mismo código y de los mismos datos, así que el
informe se puede regenerar en cualquier máquina (o en la CI) y da lo mismo.
Los notebooks sirven para explorar; las figuras finales salen de aquí.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from numpy.typing import NDArray

from cosmoweb.data.build import (
    build_halos,
    build_power,
    register_run,
)
from cosmoweb.data.lake import Lake
from cosmoweb.nbody.config import SimulationConfig
from cosmoweb.nbody.mesh import density_contrast
from cosmoweb.nbody.simulation import ParticleState, Simulation
from cosmoweb.nbody.snapshot import (
    Snapshot,
    load_snapshot,
    run_and_save,
    snapshot_filename,
)
from cosmoweb.viz import (
    animate_projections,
    halos_3d,
    lognormal_pdf,
    plot_camels_grid,
    plot_comparison,
    plot_density_pdf,
    plot_halo_environment,
    plot_mass_function,
    plot_mass_velocity,
    plot_projections,
    plot_velocities,
    project_density,
    save_animation,
    style,
)
from cosmoweb.viz.statistics import density_pdf
from cosmoweb.viz.style import number

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReportConfig:
    """Qué datos usa el informe y dónde deja las figuras.

    Las rutas son relativas a la carpeta desde la que se ejecuta el comando
    (la raíz del repositorio).
    """

    fiducial: Path
    sigma8_pair: Path | None = None
    lake: Path = Path("data/lake")
    output: Path = Path("reports/figures")
    slab: float = 20.0
    animation_particles: int = 64
    animation_frames: int = 50
    camels: Path | None = Path("data/processed/camels/maps.zarr")
    camels_field: str = "Mcdm"

    @classmethod
    def from_file(cls, path: str | Path) -> "ReportConfig":
        """Lee la configuración de un YAML (ver `configs/informe.yaml`)."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"claves desconocidas en {path}: {sorted(unknown)}")
        if "fiducial" not in data:
            raise ValueError(f"{path}: falta la clave 'fiducial'")
        paths = ("fiducial", "sigma8_pair", "lake", "output", "camels")
        for key in paths:
            if data.get(key) is not None:
                data[key] = Path(data[key])
        return cls(**data)


# ---------------------------------------------------------------------------
# Datos: simulaciones y lago
# ---------------------------------------------------------------------------


def ensure_run(config_path: Path) -> Path:
    """Carpeta de la simulación de `config_path`; la ejecuta si falta algún snapshot."""
    config = SimulationConfig.from_file(config_path)
    run_dir = Path(config.output_dir)
    expected = [run_dir / snapshot_filename(z) for z in config.snapshot_redshifts]
    if not all(p.exists() for p in expected) or not (run_dir / "config.yaml").exists():
        logger.info("simulando %s (no estaba en %s)", config_path, run_dir)
        run_and_save(config)
    return run_dir


def ensure_lake(lake: Lake, run_dir: Path) -> str:
    """Registra la simulación y calcula sus halos y su P(k) si faltan."""
    sim_id = register_run(lake, run_dir)
    build_halos(lake, run_dir)
    build_power(lake, run_dir)
    return sim_id


def load_run(run_dir: Path) -> list[Snapshot]:
    """Snapshots de una simulación, ordenados de alto a bajo redshift."""
    snaps = [load_snapshot(p) for p in run_dir.glob("snapshot_z*.h5")]
    return sorted(snaps, key=lambda s: s.state.a)


def _z(snap: Snapshot) -> float:
    return max(snap.state.redshift, 0.0)


def _zlabel(z: float) -> str:
    return f"z = {number(z, 1 if z != int(z) else 0)}"


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    logger.info("figura %s", path)
    return path


def figure_projections(snaps: list[Snapshot], cfg: ReportConfig) -> tuple[Path, dict]:
    """Proyecciones de log(1 + δ) en cuatro factores de escala (small multiples)."""
    chosen = snaps[-4:]
    sim = chosen[-1].config
    # Una celda por partícula: con una malla más fina, en los vacíos se ve la
    # red inicial de partículas en vez de la densidad.
    n_mesh = sim.n_particles
    fields = [
        project_density(
            s.state.positions, sim.box_size, n_mesh, thickness=cfg.slab, smoothing=0.7
        )
        for s in chosen
    ]
    sigmas = [float(np.std(f)) for f in fields]
    labels = [f"a = {number(s.state.a)}  ({_zlabel(_z(s))})" for s in chosen]
    title = (
        f"La red cósmica emerge: la dispersión de la densidad proyectada pasa de "
        f"{number(sigmas[0])} a {number(sigmas[-1])}"
    )
    fig = plot_projections(fields, labels, sim.box_size, title=title)
    path = _save(fig, cfg.output / "proyecciones.png")
    return path, {"sigma_proyeccion": dict(zip(labels, sigmas, strict=True))}


def figure_density_pdf(snaps: list[Snapshot], cfg: ReportConfig) -> tuple[Path, dict]:
    """PDF de un punto en varios redshifts frente al modelo lognormal."""
    sim = snaps[-1].config
    # Malla de la mitad de la red de partículas: 8 partículas por celda de
    # media, para que haya pocas celdas vacías incluso a z = 0.
    n_mesh = max(8, sim.n_particles // 2)
    deltas = {
        _zlabel(_z(s)): density_contrast(s.state.positions, n_mesh, sim.box_size)
        for s in snaps
    }
    final = deltas[_zlabel(_z(snaps[-1]))]
    centers, pdf, _ = density_pdf(final)
    model = lognormal_pdf(centers, float(np.var(final)))
    x = np.log10(np.clip(1 + final, 1e-12, None))
    lo, hi = np.percentile(x[np.isfinite(x) & (final > -1)], [1.0, 99.9])
    ratio_lo = float(np.interp(lo, centers, pdf) / np.interp(lo, centers, model))
    ratio_hi = float(np.interp(hi, centers, pdf) / np.interp(hi, centers, model))
    title = (
        f"A z = 0 la lognormal falla en las colas: medido/modelo = "
        f"{number(ratio_lo, 1)} en vacíos, {number(ratio_hi, 1)} en la cola densa"
    )
    fig = plot_density_pdf(deltas, title=title)
    fig.axes[0].set_title(title, fontsize=10)
    path = _save(fig, cfg.output / "pdf_densidad.png")
    return path, {"pdf_ratio_vacios": ratio_lo, "pdf_ratio_densa": ratio_hi}


def _halos(lake: Lake, sim_id: str) -> pd.DataFrame:
    return lake.query(
        f"SELECT * FROM halos WHERE simulation_id = '{sim_id}' ORDER BY mass DESC"
    )


def figure_halos(
    lake: Lake, sim_id: str, snaps: list[Snapshot], cfg: ReportConfig
) -> tuple[list[Path], dict]:
    """Función de masa, velocidades, masa-velocidad, entorno y vista 3D."""
    sim = snaps[-1].config
    box = sim.box_size
    halos = _halos(lake, sim_id)
    if halos.empty:
        msg = "La simulación no tiene halos: prueba con más partículas o pasos."
        return [_placeholder(msg, cfg.output / "halos_masa.png")], {"halos_z0": 0}
    by_z = {z: g for z, g in halos.groupby("redshift")}
    zs = sorted(by_z)
    final = by_z[zs[0]].sort_values("mass", ascending=False).reset_index(drop=True)
    masses = {_zlabel(z): by_z[z]["mass"].to_numpy() for z in zs if z <= 1.0}
    massive_now = int((final["mass"] > 1e14).sum())
    previous = by_z.get(1.0)
    massive_then = int((previous["mass"] > 1e14).sum()) if previous is not None else 0
    title = (
        f"De z = 1 a z = 0 los cúmulos (M > 10¹⁴ M☉/h) pasan de "
        f"{massive_then} a {massive_now}"
    )
    paths = [
        _save(
            plot_mass_function(masses, box, title=title), cfg.output / "halos_masa.png"
        )
    ]
    sigmas = [float(final[c].std()) for c in ("vx", "vy", "vz")]
    title = "Velocidades isótropas: σ = " + " · ".join(f"{s:.0f}" for s in sigmas)
    paths.append(
        _save(
            plot_velocities(final, title=title + " km/s"),
            cfg.output / "halos_velocidades.png",
        )
    )
    fig = plot_mass_velocity(final, title="La velocidad casi no depende de la masa")
    paths.append(_save(fig, cfg.output / "halos_masa_velocidad.png"))
    top = final.iloc[0]
    fig = plot_halo_environment(
        snaps[-1].state.positions,
        final,
        box,
        sim.cosmology.omega_m,
        title=f"El halo más masivo, {top['mass']:.1e} M☉/h, y su entorno",
    )
    paths.append(_save(fig, cfg.output / "halo_entorno.png"))
    interactive = halos_3d(final, box, min_mass=float(final["mass"].quantile(0.5)))
    html = cfg.output / "halos_3d.html"
    html.parent.mkdir(parents=True, exist_ok=True)
    interactive.write_html(html, include_plotlyjs="cdn")
    paths.append(html)
    summary = final[["n_particles", "mass", "vx", "vy", "vz"]].describe()
    summary.to_csv(cfg.output / "halos_resumen.csv")
    info = {
        "halos_z0": len(final),
        "masa_max": float(top["mass"]),
        "cumulos_z0": massive_now,
        "cumulos_z1": massive_then,
        "sigma_v": sigmas,
    }
    return paths, info


def figure_sigma8(
    run_a: list[Snapshot], run_b: list[Snapshot], cfg: ReportConfig
) -> tuple[Path, dict]:
    """Misma semilla, distinto σ8: la diferencia es solo física."""
    a, b = run_a[-1], run_b[-1]
    if a.config.seed != b.config.seed:
        raise ValueError("la comparación de σ8 necesita la misma semilla")
    box = a.config.box_size
    n_mesh = a.config.n_particles
    fa, fb = (
        project_density(
            s.state.positions, box, n_mesh, thickness=cfg.slab, smoothing=0.7
        )
        for s in (a, b)
    )
    sa, sb = (float(np.std(np.log10(f[f > 0]))) for f in (fa, fb))
    s8a, s8b = a.config.cosmology.sigma8, b.config.cosmology.sigma8
    labels = (f"σ8 = {number(s8a, 3)}", f"σ8 = {number(s8b, 3)}")
    title = (
        f"Mismas fases, distinto σ8: la dispersión de log(1 + δ) es "
        f"{number(sa / sb)} veces mayor con σ8 = {number(s8a, 3)}"
    )
    fig = plot_comparison(fa, fb, labels, box, title=title)
    return _save(fig, cfg.output / "sigma8.png"), {"ratio_dispersion": sa / sb}


def figure_animation(fiducial: SimulationConfig, cfg: ReportConfig) -> Path:
    """GIF de la evolución, con una simulación pequeña y muchos fotogramas."""
    a_values = np.linspace(fiducial.a_initial, 1.0, cfg.animation_frames)
    small = fiducial.with_updates(
        n_particles=cfg.animation_particles,
        n_mesh=2 * cfg.animation_particles,
        n_steps=cfg.animation_frames - 1,
        spacing="linear",
        snapshot_redshifts=tuple(float(1 / a - 1) for a in a_values),
        output_dir="",
    )
    frames: list[NDArray[np.float64]] = []
    scale: list[float] = []

    def collect(state: ParticleState) -> None:
        frames.append(
            project_density(
                state.positions,
                small.box_size,
                small.n_particles,
                thickness=cfg.slab,
                smoothing=0.7,
            )
        )
        scale.append(state.a)

    Simulation(small).run(on_snapshot=collect)
    animation = animate_projections(frames, scale, small.box_size)
    return save_animation(animation, cfg.output / "evolucion.gif", fps=10)


def _placeholder(message: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 2.2))
    ax.axis("off")
    ax.text(
        0.5, 0.5, message, ha="center", va="center", fontsize=11, color="0.3", wrap=True
    )
    return _save(fig, path)


def figure_camels(lake: Lake, cfg: ReportConfig) -> tuple[Path, dict]:
    """Rejilla de mapas de CAMELS ordenados por Ω_m y σ8 (si están descargados)."""
    path = cfg.output / "camels.png"
    store = cfg.camels
    if (
        store is None
        or not Path(store).exists()
        or "camels_params" not in lake.tables()
    ):
        msg = (
            "Sin datos de CAMELS: ejecuta `cosmoweb ingest camels` y vuelve a "
            "generar el informe."
        )
        return _placeholder(msg, path), {}
    import zarr

    group = zarr.open_group(str(store), mode="r")
    if cfg.camels_field not in group:
        return _placeholder(
            f"El almacén no tiene el campo {cfg.camels_field}.", path
        ), {}
    array = group[cfg.camels_field]
    assert isinstance(array, zarr.Array)
    params = lake.query("SELECT * FROM camels_params ORDER BY sim_index")
    n_sims = min(len(params), array.shape[0] // 15)
    maps = np.stack([np.asarray(array[15 * i]) for i in range(n_sims)])
    params = params.iloc[:n_sims]
    log_mean = np.log10(maps.reshape(n_sims, -1).mean(axis=1))
    r_om = float(np.corrcoef(params["omega_m"], log_mean)[0, 1])
    r_s8 = float(np.corrcoef(params["sigma8"], log_mean)[0, 1])
    title = (
        f"Correlación con la densidad media del mapa: Ω$_m$ r = {number(r_om)}, "
        f"σ$_8$ r = {number(r_s8)} ({n_sims} simulaciones)"
    )
    fig = plot_camels_grid(maps, params, title=title)
    return _save(fig, path), {"camels_r_omega_m": r_om, "camels_r_sigma8": r_s8}


def figure_cover(snap: Snapshot, path: Path) -> Path:
    """Figura de portada para el README: una loncha fina a z = 0, sin ejes."""
    sim = snap.config
    n_mesh = 2 * sim.n_particles
    field = project_density(
        snap.state.positions, sim.box_size, n_mesh, thickness=16.0, smoothing=1.2
    )
    band = field[:, n_mesh // 4 : 3 * n_mesh // 4]
    fig = plt.figure(figsize=(10, 5), dpi=120, layout="none")
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    positive = band[band > 0]
    vmin, vmax = np.percentile(positive, [2, 99.8])
    ax.imshow(
        np.clip(band.T, vmin, None),
        origin="lower",
        cmap="magma",
        norm=LogNorm(vmin=vmin, vmax=vmax),
        aspect="auto",
    )
    ax.axis("off")
    ax.text(
        0.015,
        0.93,
        "Cosmic Web Lab",
        transform=ax.transAxes,
        color="white",
        fontsize=22,
        fontweight="bold",
        va="top",
    )
    ax.text(
        0.015,
        0.80,
        f"{sim.n_particles}³ partículas · {sim.box_size:.0f} Mpc/h · z = 0",
        transform=ax.transAxes,
        color="white",
        fontsize=12,
        va="top",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches=None, pad_inches=0)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------


def build_report(cfg: ReportConfig, *, animation: bool = True) -> list[Path]:
    """Genera todas las figuras del informe.

    Returns
    -------
    list of Path
        Ficheros generados (PNG, GIF, HTML, CSV y `resumen.json`).
    """
    lake = Lake(cfg.lake)
    fid_dir = ensure_run(cfg.fiducial)
    fid_id = ensure_lake(lake, fid_dir)
    snaps = load_run(fid_dir)
    if len(snaps) < 2:
        raise ValueError("la simulación fiducial necesita al menos dos snapshots")
    produced: list[Path] = []
    summary: dict[str, Any] = {"simulation_id": fid_id}
    with style():
        path, info = figure_projections(snaps, cfg)
        produced.append(path)
        summary.update(info)
        path, info = figure_density_pdf(snaps, cfg)
        produced.append(path)
        summary.update(info)
        paths, info = figure_halos(lake, fid_id, snaps, cfg)
        produced += paths
        summary.update(info)
        if cfg.sigma8_pair is not None:
            pair_dir = ensure_run(cfg.sigma8_pair)
            ensure_lake(lake, pair_dir)
            path, info = figure_sigma8(snaps, load_run(pair_dir), cfg)
            produced.append(path)
            summary.update(info)
        if animation:
            produced.append(figure_animation(snaps[-1].config, cfg))
        path, info = figure_camels(lake, cfg)
        produced.append(path)
        summary.update(info)
        produced.append(figure_cover(snaps[-1], cfg.output / "portada.png"))
    summary_path = cfg.output / "resumen.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    produced.append(summary_path)
    return produced
