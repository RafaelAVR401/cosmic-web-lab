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


def test_parse_realizations() -> None:
    from cosmoweb.cli import parse_realizations

    assert parse_realizations("0-3,8") == [0, 1, 2, 3, 8]
    assert parse_realizations("5") == [5]


def test_lake_build_query_y_validate(small_run, tmp_path) -> None:  # type: ignore[no-untyped-def]
    lake = str(tmp_path / "lake")
    sims = str(small_run.parent)
    resultado = runner.invoke(
        app,
        ["lake", "build", "--lake", lake, "--sims", sims, "--skip-ensembles",
         "--log-level", "WARNING"],
    )  # fmt: skip
    assert resultado.exit_code == 0, resultado.output
    assert "5 particiones escritas" in resultado.output

    resultado = runner.invoke(app, ["lake", "validate", "--lake", lake])
    assert resultado.exit_code == 0
    assert "Lago válido" in resultado.output

    sql = tmp_path / "consulta.sql"
    sql.write_text("SELECT count(*) AS n FROM snapshots")
    resultado = runner.invoke(app, ["lake", "query", str(sql), "--lake", lake])
    assert resultado.exit_code == 0
    assert "2" in resultado.output

    salida = tmp_path / "res.csv"
    resultado = runner.invoke(
        app,
        ["lake", "query", "SELECT 1 AS uno", "--lake", lake, "--output", str(salida)],
    )
    assert salida.read_text().splitlines() == ["uno", "1"]
    parquet = tmp_path / "res.parquet"
    runner.invoke(
        app,
        ["lake", "query", "SELECT 1 AS uno", "--lake", lake, "--output", str(parquet)],
    )
    assert parquet.exists()


def test_lake_halos_y_measure_por_simulacion(small_run, tmp_path) -> None:  # type: ignore[no-untyped-def]
    lake = str(tmp_path / "lake")
    for etapa in ("halos", "measure"):
        resultado = runner.invoke(
            app, ["lake", etapa, str(small_run), "--lake", lake, "--log-level", "ERROR"]
        )
        assert resultado.exit_code == 0, resultado.output
        assert "2 particiones escritas" in resultado.output


def test_lake_validate_falla_con_problemas(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from cosmoweb.data import Lake

    lake = Lake(tmp_path / "lake")
    import pandas as pd

    lake.write(
        "snapshots",
        pd.DataFrame({"a": [1.0], "redshift": [0.0], "path": ["x"]}),
        simulation_id="cw-x",
    )
    frame = pd.DataFrame(
        {"halo_id": [0], "n_particles": [20], "mass": [1e13], "x": [1.0], "y": [1.0],
         "z": [1.0], "vx": [0.0], "vy": [0.0], "vz": [0.0]}
    )  # fmt: skip
    lake.write("halos", frame, box_size=10.0, simulation_id="cw-x", redshift=0.0)
    resultado = runner.invoke(app, ["lake", "validate", "--lake", str(lake.root)])
    assert resultado.exit_code == 1


def test_ingest_quijote_plan() -> None:
    resultado = runner.invoke(
        app,
        ["ingest", "quijote-plan", "--destination", "MI-ID", "--realizations", "0-1"],
    )
    assert resultado.exit_code == 0
    assert "globus transfer" in resultado.output


def test_ingest_quijote_carga_ficheros_locales(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import numpy as np

    from cosmoweb.data.sources.quijote import write_group_tab

    raw = tmp_path / "raw"
    pk = raw / "Pk/matter/fiducial/0/Pk_m_z=0.txt"
    pk.parent.mkdir(parents=True)
    np.savetxt(pk, [[0.01, 1e4], [0.02, 9e3]])
    fof = raw / "Halos/FoF/fiducial/0/groups_004/group_tab_004.0"
    fof.parent.mkdir(parents=True)
    write_group_tab(
        fof,
        np.array([30], np.int32),
        np.array([2.0], np.float32),
        np.full((1, 3), 5e5, np.float32),
        np.zeros((1, 3), np.float32),
    )
    resultado = runner.invoke(
        app,
        ["ingest", "quijote", "--local-root", str(tmp_path / "raw"), "--realizations",
         "0", "--lake", str(tmp_path / "lake")],
    )  # fmt: skip
    assert resultado.exit_code == 0, resultado.output
    assert "1 catálogos" in resultado.output


def test_ingest_tng_sin_clave(monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.delenv("TNG_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    resultado = runner.invoke(app, ["ingest", "tng", "--lake", str(tmp_path / "lake")])
    assert resultado.exit_code == 2
    assert "TNG_API_KEY" in resultado.output


def test_ingest_camels(monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from cosmoweb.data.sources import camels

    llamadas = {}

    def falso(session, lake, **kwargs):  # type: ignore[no-untyped-def]
        llamadas.update(kwargs)
        return {"maps": tmp_path / "m.npy"}

    monkeypatch.setattr(camels, "ingest_camels", falso)
    resultado = runner.invoke(
        app, ["ingest", "camels", "--n-maps", "15", "--field", "Mgas", "--lake",
              str(tmp_path)],
    )  # fmt: skip
    assert resultado.exit_code == 0, resultado.output
    assert llamadas["n_maps"] == 15 and llamadas["field"] == "Mgas"


def test_report_cli(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from cosmoweb import report as report_module

    llamadas = {}

    def falso(cfg, animation=True):  # type: ignore[no-untyped-def]
        llamadas["cfg"] = cfg
        llamadas["animation"] = animation
        return [tmp_path / "a.png"]

    monkeypatch.setattr(report_module, "build_report", falso)
    config = tmp_path / "informe.yaml"
    config.write_text("fiducial: configs/fiducial_128.yaml\n")
    resultado = runner.invoke(
        app, ["report", str(config), "--output", str(tmp_path / "f"), "--no-animation"]
    )
    assert resultado.exit_code == 0, resultado.output
    assert llamadas["cfg"].output == tmp_path / "f"
    assert llamadas["animation"] is False
    assert "1 ficheros" in resultado.output


def test_stats_cli(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from cosmoweb.stats import analysis

    llamadas = {}

    def falso(cfg):  # type: ignore[no-untyped-def]
        llamadas["cfg"] = cfg
        return [tmp_path / "a.png", tmp_path / "b.json"]

    monkeypatch.setattr(analysis, "run_analysis", falso)
    resultado = runner.invoke(app, ["stats", "--output", str(tmp_path / "o")])
    assert resultado.exit_code == 0, resultado.output
    assert llamadas["cfg"].output == tmp_path / "o"
    assert "2 ficheros" in resultado.output
