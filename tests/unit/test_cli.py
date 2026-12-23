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


def test_simulate_ejecuta_y_guarda(tmp_path) -> None:  # type: ignore[no-untyped-def]
    config = tmp_path / "sim.yaml"
    config.write_text("n_particles: 8\nn_steps: 2\nbox_size: 64.0\n")
    salida = tmp_path / "run"
    argumentos = ["simulate", str(config), "--output-dir", str(salida)]
    resultado = runner.invoke(app, [*argumentos, "--log-level", "WARNING"])
    assert resultado.exit_code == 0, resultado.output
    assert (salida / "snapshot_z0.00.h5").exists()
    assert (salida / "config.yaml").exists()


def test_ensemble_genera_la_tabla(tmp_path) -> None:  # type: ignore[no-untyped-def]
    config = tmp_path / "ens.yaml"
    config.write_text(
        f"n_sims: 2\noutput_dir: {tmp_path / 'ens'}\n"
        "base:\n  n_particles: 8\n  n_steps: 2\n  box_size: 64.0\n"
    )
    resultado = runner.invoke(
        app, ["ensemble", str(config), "--n-jobs", "1", "--log-level", "WARNING"]
    )
    assert resultado.exit_code == 0, resultado.output
    assert (tmp_path / "ens" / "params.csv").exists()
