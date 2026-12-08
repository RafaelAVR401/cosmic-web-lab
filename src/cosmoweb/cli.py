"""Interfaz de línea de comandos de cosmoweb."""

from importlib.metadata import version as package_version

import typer

from cosmoweb import units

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
