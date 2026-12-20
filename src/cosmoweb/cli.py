"""Interfaz de línea de comandos de cosmoweb."""

from importlib.metadata import version as package_version
from pathlib import Path
from typing import Annotated

import typer

from cosmoweb import units
from cosmoweb.cosmology import Cosmology
from cosmoweb.ics import save_ics, zeldovich_ics

app = typer.Typer(no_args_is_help=True)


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
