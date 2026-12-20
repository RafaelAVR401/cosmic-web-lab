"""Tests de la interfaz de línea de comandos."""

from importlib.metadata import version as package_version

from typer.testing import CliRunner

from cosmoweb.cli import app

runner = CliRunner()


def test_version_muestra_la_version_instalada() -> None:
    resultado = runner.invoke(app, ["version"])
    assert resultado.exit_code == 0
    assert package_version("cosmoweb") in resultado.output


def test_info_muestra_rho_crit() -> None:
    resultado = runner.invoke(app, ["info"])
    assert resultado.exit_code == 0
    assert "rho_crit" in resultado.output


def test_help_lista_los_comandos() -> None:
    resultado = runner.invoke(app, ["--help"])
    assert resultado.exit_code == 0
    assert "version" in resultado.output
    assert "info" in resultado.output


def test_ics_genera_el_fichero(tmp_path) -> None:  # type: ignore[no-untyped-def]
    salida = tmp_path / "ics.h5"
    resultado = runner.invoke(
        app, ["ics", "--output", str(salida), "--n", "8", "--box-size", "50"]
    )
    assert resultado.exit_code == 0
    assert salida.exists()
    assert "guardadas" in resultado.output
