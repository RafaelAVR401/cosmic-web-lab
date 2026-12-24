"""El informe se genera de principio a fin con simulaciones diminutas."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cosmoweb import report
from cosmoweb.data import Lake
from cosmoweb.report import ReportConfig, build_report


def _sim_yaml(path: Path, out: Path, sigma8: float) -> Path:
    config = {
        "n_particles": 32,
        "box_size": 64.0,
        "n_steps": 8,
        "seed": 3,
        "backend": "numpy",
        "output_dir": str(out),
        "snapshot_redshifts": [1.0, 0.0],
        "cosmology": {"sigma8": sigma8},
    }
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture(scope="module")
def configs(tmp_path_factory: pytest.TempPathFactory) -> ReportConfig:
    root = tmp_path_factory.mktemp("informe")
    fid = _sim_yaml(root / "fid.yaml", root / "sims" / "fid", 0.834)
    low = _sim_yaml(root / "low.yaml", root / "sims" / "low", 0.6)
    return ReportConfig(
        fiducial=fid,
        sigma8_pair=low,
        lake=root / "lake",
        output=root / "figuras",
        slab=16.0,
        animation_particles=8,
        animation_frames=4,
        camels=root / "no-existe.zarr",
    )


def test_informe_completo(configs: ReportConfig) -> None:
    produced = build_report(configs)
    names = {p.name for p in produced}
    expected = {
        "proyecciones.png",
        "pdf_densidad.png",
        "halos_masa.png",
        "halos_velocidades.png",
        "halos_masa_velocidad.png",
        "halo_entorno.png",
        "halos_3d.html",
        "sigma8.png",
        "evolucion.gif",
        "camels.png",
        "portada.png",
        "resumen.json",
    }
    assert expected <= names
    assert all(p.exists() and p.stat().st_size > 0 for p in produced)
    summary = json.loads((configs.output / "resumen.json").read_text())
    assert summary["halos_z0"] > 0
    assert summary["ratio_dispersion"] > 1  # más σ8, más contraste


def test_segunda_vez_no_simula(
    configs: ReportConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_report(configs, animation=False)

    def fail(config: object) -> None:
        raise AssertionError("no debería volver a simular")

    monkeypatch.setattr(report, "run_and_save", fail)
    produced = build_report(configs, animation=False)
    assert not any(p.name == "evolucion.gif" for p in produced)


def test_camels_con_datos(configs: ReportConfig, tmp_path: Path) -> None:
    import zarr

    rng = np.random.default_rng(0)
    store = tmp_path / "maps.zarr"
    group = zarr.open_group(str(store), mode="w")
    array = group.create_array("Mcdm", shape=(45, 16, 16), dtype="float32")
    array[...] = rng.lognormal(size=(45, 16, 16)).astype(np.float32)
    lake = Lake(tmp_path / "lake")
    params = pd.DataFrame(
        {
            "suite": "IllustrisTNG",
            "sim_index": np.arange(3),
            "omega_m": [0.2, 0.3, 0.4],
            "sigma8": [0.7, 0.8, 0.9],
            "a_sn1": 1.0,
            "a_agn1": 1.0,
            "a_sn2": 1.0,
            "a_agn2": 1.0,
        }
    )
    lake.write("camels_params", params, suite="IllustrisTNG")
    cfg = ReportConfig(fiducial=configs.fiducial, camels=store, output=tmp_path / "f")
    path, info = report.figure_camels(lake, cfg)
    assert path.exists() and set(info) == {"camels_r_omega_m", "camels_r_sigma8"}
    other = ReportConfig(
        fiducial=configs.fiducial, camels=store, camels_field="T", output=tmp_path / "f"
    )
    assert report.figure_camels(lake, other)[1] == {}


def test_config_desde_yaml(tmp_path: Path) -> None:
    path = tmp_path / "informe.yaml"
    path.write_text("fiducial: configs/x.yaml\noutput: figs\ncamels: null\n")
    cfg = ReportConfig.from_file(path)
    assert cfg.fiducial == Path("configs/x.yaml")
    assert cfg.output == Path("figs") and cfg.camels is None
    path.write_text("fiducial: a.yaml\ncolor: rojo\n")
    with pytest.raises(ValueError, match="desconocidas"):
        ReportConfig.from_file(path)
    path.write_text("output: figs\n")
    with pytest.raises(ValueError, match="fiducial"):
        ReportConfig.from_file(path)


def test_sigma8_necesita_la_misma_semilla(configs: ReportConfig) -> None:
    build_report(configs, animation=False)
    snaps = report.load_run(
        Path(yaml.safe_load(configs.fiducial.read_text())["output_dir"])
    )
    changed = replace(snaps[-1], config=snaps[-1].config.with_updates(seed=99))
    other = [*snaps[:-1], changed]
    with pytest.raises(ValueError, match="semilla"):
        report.figure_sigma8(snaps, other, configs)


def test_informe_configs_del_repositorio() -> None:
    root = Path(__file__).parents[2]
    cfg = ReportConfig.from_file(root / "configs" / "informe.yaml")
    assert (root / cfg.fiducial).exists()
    assert cfg.sigma8_pair is not None and (root / cfg.sigma8_pair).exists()
