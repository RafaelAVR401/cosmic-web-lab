"""Interfaz de línea de comandos de cosmoweb."""

import logging
from dataclasses import replace
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Annotated

import typer

from cosmoweb import units
from cosmoweb.cosmology import Cosmology
from cosmoweb.ics import save_ics, zeldovich_ics

app = typer.Typer(no_args_is_help=True)

LogLevel = Annotated[
    str, typer.Option("--log-level", help="DEBUG, INFO, WARNING o ERROR.")
]


def _setup_logging(level: str) -> None:
    """Configura el logging de la aplicación (formato con hora y módulo)."""
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


@app.callback()
def main() -> None:
    """Cosmic Web Lab: simulación y análisis de estructuras cosmológicas."""


@app.command()
def version() -> None:
    """Muestra la versión instalada del paquete."""
    typer.echo(package_version("cosmoweb"))


@app.command()
def info() -> None:
    """Muestra las constantes y las unidades del proyecto."""
    typer.echo("Unidades: longitudes en Mpc/h, masas en M☉/h, velocidades en km/s")
    typer.echo(f"H0       = {units.H0:g} km s⁻¹ (Mpc/h)⁻¹")
    typer.echo(f"G        = {units.G:.6e} Mpc (km/s)² M☉⁻¹")
    typer.echo(f"rho_crit = {units.RHO_CRIT:.4e} (M☉/h) (Mpc/h)⁻³")


@app.command()
def ics(
    output: Annotated[Path, typer.Option(help="Fichero HDF5 de salida.")] = Path(
        "data/ics/ics.h5"
    ),
    n: Annotated[int, typer.Option(help="Partículas por lado (par).")] = 64,
    box_size: Annotated[float, typer.Option(help="Lado de la caja en Mpc/h.")] = 256.0,
    z: Annotated[float, typer.Option(help="Redshift inicial.")] = 49.0,
    seed: Annotated[int, typer.Option(help="Semilla aleatoria.")] = 42,
    omega_m: Annotated[float, typer.Option(help="Ω_m.")] = 0.3175,
    sigma8: Annotated[float, typer.Option(help="σ₈.")] = 0.834,
) -> None:
    """Genera condiciones iniciales de Zel'dovich y las guarda en HDF5."""
    cosmo = Cosmology(omega_m=omega_m, sigma8=sigma8)
    a_initial = 1.0 / (1.0 + z)
    result = zeldovich_ics(
        cosmo, n=n, box_size=box_size, a_initial=a_initial, seed=seed
    )
    path = save_ics(result, output)
    typer.echo(f"{n}³ partículas a z = {z:g} guardadas en {path}")


@app.command()
def simulate(
    config: Annotated[
        Path, typer.Argument(help="Fichero YAML de configuración.", exists=True)
    ],
    output_dir: Annotated[
        Path | None, typer.Option(help="Sustituye a output_dir del YAML.")
    ] = None,
    log_level: LogLevel = "INFO",
) -> None:
    """Ejecuta una simulación particle-mesh y guarda sus snapshots."""
    from cosmoweb.nbody import SimulationConfig, run_and_save

    _setup_logging(log_level)
    cfg = SimulationConfig.from_file(config)
    if output_dir is not None:
        cfg = cfg.with_updates(output_dir=str(output_dir))
    for path in run_and_save(cfg):
        typer.echo(f"Snapshot guardado en {path}")


@app.command()
def ensemble(
    config: Annotated[
        Path, typer.Argument(help="Fichero YAML del conjunto.", exists=True)
    ],
    n_jobs: Annotated[
        int | None, typer.Option(help="Procesos en paralelo (sustituye al YAML).")
    ] = None,
    log_level: LogLevel = "INFO",
) -> None:
    """Genera un conjunto de simulaciones en un hipercubo latino de (Ω_m, σ₈)."""
    from cosmoweb.nbody.ensemble import EnsembleConfig, run_ensemble

    _setup_logging(log_level)
    cfg = EnsembleConfig.from_file(config)
    if n_jobs is not None:
        cfg = replace(cfg, n_jobs=n_jobs)
    path = run_ensemble(cfg)
    typer.echo(f"Tabla de parámetros en {path}")
