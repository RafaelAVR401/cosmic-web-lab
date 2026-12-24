"""Interfaz de línea de comandos de cosmoweb."""

import logging
from dataclasses import replace
from importlib.metadata import version as package_version
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from cosmoweb import units
from cosmoweb.cosmology import Cosmology
from cosmoweb.ics import save_ics, zeldovich_ics

if TYPE_CHECKING:
    from cosmoweb.data.build import BuildReport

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


# --------------------------------------------------------------------------
# Data lake (módulo 3)
# --------------------------------------------------------------------------

lake_app = typer.Typer(
    no_args_is_help=True, help="Data lake de halos y espectros (Parquet + DuckDB)."
)
app.add_typer(lake_app, name="lake")

LakeDir = Annotated[Path, typer.Option("--lake", help="Carpeta del data lake.")]
Force = Annotated[
    bool, typer.Option("--force", help="Recalcula aunque la partición ya exista.")
]


def _report(report: "BuildReport") -> None:
    typer.echo(
        f"{len(report.written)} particiones escritas, {len(report.skipped)} ya existían"
    )


@lake_app.command("build")
def lake_build(
    lake: LakeDir = Path("data/lake"),
    sims: Annotated[
        Path, typer.Option(help="Carpeta con una subcarpeta por simulación.")
    ] = Path("data/sims"),
    ensembles: Annotated[
        Path, typer.Option(help="Carpeta con conjuntos de simulaciones.")
    ] = Path("data/ensembles"),
    skip_ensembles: Annotated[
        bool, typer.Option("--skip-ensembles", help="No incluye los conjuntos.")
    ] = False,
    stage: Annotated[
        list[str] | None,
        typer.Option(help="register, halos o measure; repetible (por defecto, todas)."),
    ] = None,
    b: Annotated[float, typer.Option(help="Longitud de enlace FoF.")] = 0.2,
    min_members: Annotated[int, typer.Option(help="Partículas mínimas.")] = 20,
    mesh_factor: Annotated[int, typer.Option(help="Malla de P(k) / red.")] = 2,
    force: Force = False,
    log_level: LogLevel = "INFO",
) -> None:
    """Construye el lago con todas las simulaciones encontradas."""
    from cosmoweb.data.build import STAGES, build_lake

    _setup_logging(log_level)
    report = build_lake(
        lake,
        sims,
        None if skip_ensembles else ensembles,
        stages=tuple(stage or STAGES),
        b=b,
        min_members=min_members,
        mesh_factor=mesh_factor,
        force=force,
    )
    _report(report)


@lake_app.command("halos")
def lake_halos(
    run_dir: Annotated[Path, typer.Argument(help="Carpeta de una simulación.")],
    lake: LakeDir = Path("data/lake"),
    b: Annotated[float, typer.Option(help="Longitud de enlace FoF.")] = 0.2,
    min_members: Annotated[int, typer.Option(help="Partículas mínimas.")] = 20,
    force: Force = False,
    log_level: LogLevel = "INFO",
) -> None:
    """Registra una simulación y ejecuta Friends-of-Friends en sus snapshots."""
    from cosmoweb.data.build import build_halos, register_run
    from cosmoweb.data.lake import Lake

    _setup_logging(log_level)
    register_run(Lake(lake), run_dir)
    _report(build_halos(Lake(lake), run_dir, b=b, min_members=min_members, force=force))


@lake_app.command("measure")
def lake_measure(
    run_dir: Annotated[Path, typer.Argument(help="Carpeta de una simulación.")],
    lake: LakeDir = Path("data/lake"),
    mesh_factor: Annotated[int, typer.Option(help="Malla de P(k) / red.")] = 2,
    force: Force = False,
    log_level: LogLevel = "INFO",
) -> None:
    """Registra una simulación y mide el P(k) de sus snapshots."""
    from cosmoweb.data.build import build_power, register_run
    from cosmoweb.data.lake import Lake

    _setup_logging(log_level)
    register_run(Lake(lake), run_dir)
    _report(build_power(Lake(lake), run_dir, mesh_factor=mesh_factor, force=force))


@lake_app.command("query")
def lake_query(
    sql: Annotated[
        str, typer.Argument(help="Consulta SQL, o ruta de un fichero .sql.")
    ],
    lake: LakeDir = Path("data/lake"),
    output: Annotated[
        Path | None, typer.Option(help="Guarda el resultado (.csv o .parquet).")
    ] = None,
) -> None:
    """Ejecuta SQL (DuckDB) sobre las tablas del lago."""
    import pandas as pd

    from cosmoweb.data.lake import Lake

    if sql.endswith(".sql") and Path(sql).exists():
        sql = Path(sql).read_text(encoding="utf-8")
    result = Lake(lake).query(sql)
    if output is None:
        with pd.option_context("display.width", 120, "display.max_columns", 20):
            typer.echo(result.to_string(index=False))
    elif output.suffix == ".parquet":
        result.to_parquet(output, index=False)
    else:
        result.to_csv(output, index=False)


@lake_app.command("validate")
def lake_validate(lake: LakeDir = Path("data/lake")) -> None:
    """Valida unidades y contenido de todas las tablas del lago."""
    from cosmoweb.data.lake import validate_lake

    problems = validate_lake(lake)
    for problem in problems:
        typer.echo(problem, err=True)
    if problems:
        raise typer.Exit(code=1)
    typer.echo("Lago válido")


# --------------------------------------------------------------------------
# Ingesta de datos externos (módulo 3)
# --------------------------------------------------------------------------

ingest_app = typer.Typer(
    no_args_is_help=True, help="Ingesta de CAMELS, Quijote e IllustrisTNG."
)
app.add_typer(ingest_app, name="ingest")


def parse_realizations(text: str) -> list[int]:
    """Convierte "0-9" o "0,3,7" (o una mezcla, "0-3,8") en una lista."""
    result: list[int] = []
    for part in text.split(","):
        start, sep, end = part.strip().partition("-")
        if sep:
            result.extend(range(int(start), int(end) + 1))
        else:
            result.append(int(start))
    return result


@ingest_app.command("camels")
def ingest_camels_cmd(
    field: Annotated[str, typer.Option(help="Campo (Mcdm, Mgas, T...).")] = "Mcdm",
    n_maps: Annotated[int, typer.Option(help="Mapas a descargar.")] = 150,
    suite: Annotated[str, typer.Option(help="IllustrisTNG, SIMBA o Astrid.")] = (
        "IllustrisTNG"
    ),
    lake: LakeDir = Path("data/lake"),
    raw_dir: Annotated[Path, typer.Option(help="Datos crudos.")] = Path(
        "data/raw/camels"
    ),
    zarr_store: Annotated[Path, typer.Option(help="Almacén Zarr.")] = Path(
        "data/processed/camels/maps.zarr"
    ),
    force: Force = False,
    log_level: LogLevel = "INFO",
) -> None:
    """Descarga los primeros mapas 2D de CAMELS y sus parámetros."""
    from cosmoweb.data.sources.camels import ingest_camels
    from cosmoweb.data.sources.http import make_session

    _setup_logging(log_level)
    paths = ingest_camels(
        make_session(),
        lake,
        field=field,
        n_maps=n_maps,
        suite=suite,
        raw_dir=raw_dir,
        zarr_store=zarr_store,
        force=force,
    )
    for name, path in paths.items():
        typer.echo(f"{name}: {path}")


@ingest_app.command("quijote-plan")
def ingest_quijote_plan(
    destination: Annotated[
        str, typer.Option(help="Tu colección de Globus (Globus Connect Personal).")
    ],
    destination_dir: Annotated[
        str, typer.Option(help="Carpeta de destino en esa colección.")
    ] = "/~/cosmic-web-lab/data/raw/quijote",
    realizations: Annotated[str, typer.Option(help='Por ejemplo "0-9".')] = "0-9",
) -> None:
    """Imprime los comandos de Globus para traer halos y P(k) de Quijote."""
    from cosmoweb.data.sources.quijote import transfer_plan

    typer.echo(
        transfer_plan(parse_realizations(realizations), destination, destination_dir)
    )


@ingest_app.command("quijote")
def ingest_quijote_cmd(
    local_root: Annotated[
        Path, typer.Option(help="Carpeta con los ficheros traídos por Globus.")
    ] = Path("data/raw/quijote"),
    realizations: Annotated[str, typer.Option(help='Por ejemplo "0-9".')] = "0-9",
    lake: LakeDir = Path("data/lake"),
    log_level: LogLevel = "INFO",
) -> None:
    """Carga en el lago los halos y P(k) de Quijote ya descargados."""
    from cosmoweb.data.sources.quijote import ingest_quijote

    _setup_logging(log_level)
    written = ingest_quijote(lake, local_root, parse_realizations(realizations))
    typer.echo(f"{len(written)} catálogos cargados")


@ingest_app.command("tng")
def ingest_tng_cmd(
    simulation: Annotated[str, typer.Option(help="Simulación de TNG.")] = (
        "TNG100-1-Dark"
    ),
    snapshot: Annotated[int, typer.Option(help="Snapshot (99 es z = 0).")] = 99,
    redshift: Annotated[float, typer.Option(help="Redshift del snapshot.")] = 0.0,
    lake: LakeDir = Path("data/lake"),
    raw_dir: Annotated[Path, typer.Option(help="Datos crudos.")] = Path("data/raw/tng"),
    log_level: LogLevel = "INFO",
) -> None:
    """Descarga el catálogo de grupos de TNG (necesita TNG_API_KEY)."""
    from cosmoweb.data.sources.tng import MissingAPIKeyError, ingest_tng

    _setup_logging(log_level)
    try:
        sim_id = ingest_tng(
            lake,
            simulation=simulation,
            snapshot=snapshot,
            redshift=redshift,
            raw_dir=raw_dir,
        )
    except MissingAPIKeyError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    typer.echo(f"Cargado como {sim_id}")


# --------------------------------------------------------------------------
# Informe exploratorio (módulo 4)
# --------------------------------------------------------------------------


@app.command()
def report(
    config: Annotated[Path, typer.Argument(help="Configuración del informe.")] = Path(
        "configs/informe.yaml"
    ),
    output: Annotated[
        Path | None,
        typer.Option(help="Carpeta de las figuras (sustituye la del YAML)."),
    ] = None,
    animation: Annotated[
        bool, typer.Option("--animation/--no-animation", help="Genera el GIF.")
    ] = True,
    log_level: LogLevel = "INFO",
) -> None:
    """Genera el informe exploratorio: simula lo que falte y dibuja las figuras."""
    from dataclasses import replace

    from cosmoweb.report import ReportConfig, build_report

    _setup_logging(log_level)
    cfg = ReportConfig.from_file(config)
    if output is not None:
        cfg = replace(cfg, output=output)
    produced = build_report(cfg, animation=animation)
    typer.echo(f"{len(produced)} ficheros en {cfg.output}")


# --------------------------------------------------------------------------
# Análisis estadístico (módulo 5)
# --------------------------------------------------------------------------


@app.command("stats")
def stats_command(
    config: Annotated[Path, typer.Argument(help="Configuración del análisis.")] = Path(
        "configs/estadistica.yaml"
    ),
    output: Annotated[
        Path | None, typer.Option(help="Carpeta de resultados (sustituye la del YAML).")
    ] = None,
    log_level: LogLevel = "INFO",
) -> None:
    """Covarianza de P(k), función de masa y comparación de modelos."""
    from dataclasses import replace

    from cosmoweb.stats.analysis import StatsConfig, run_analysis

    _setup_logging(log_level)
    cfg = StatsConfig.from_file(config)
    if output is not None:
        cfg = replace(cfg, output=output)
    produced = run_analysis(cfg)
    typer.echo(f"{len(produced)} ficheros en {cfg.output}")
