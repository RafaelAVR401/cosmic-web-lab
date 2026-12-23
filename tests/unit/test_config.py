"""Tests de la configuración YAML."""

import pytest

from cosmoweb.nbody import CosmologyConfig, SimulationConfig


def test_valores_por_defecto() -> None:
    cfg = SimulationConfig()
    assert cfg.mesh_size == 2 * cfg.n_particles
    assert cfg.a_initial == pytest.approx(0.02)
    assert cfg.a_final == pytest.approx(1.0)
    assert cfg.cosmology.to_cosmology().omega_m == pytest.approx(0.3175)


def test_ida_y_vuelta_por_yaml() -> None:
    cfg = SimulationConfig(
        n_particles=16,
        n_mesh=48,
        snapshot_redshifts=(1.0, 0.0),
        cosmology=CosmologyConfig(sigma8=0.9),
    )
    assert SimulationConfig.from_yaml(cfg.to_yaml()) == cfg


def test_fichero_parcial_usa_defectos(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "sim.yaml"
    path.write_text("n_particles: 8\ncosmology:\n  omega_m: 0.25\n")
    cfg = SimulationConfig.from_file(path)
    assert cfg.n_particles == 8
    assert cfg.cosmology.omega_m == 0.25
    assert cfg.cosmology.sigma8 == 0.834


@pytest.mark.parametrize(
    "texto",
    ["n_step: 10\n", "cosmology:\n  omega_M: 0.3\n"],
)
def test_claves_desconocidas_son_un_error(texto: str) -> None:
    with pytest.raises(ValueError, match="desconocidas"):
        SimulationConfig.from_yaml(texto)


def test_yaml_que_no_es_diccionario() -> None:
    with pytest.raises(ValueError, match="diccionario"):
        SimulationConfig.from_yaml("- 1\n- 2\n")


@pytest.mark.parametrize(
    "cambios",
    [
        {"n_particles": 7},
        {"n_mesh": 9},
        {"box_size": -1.0},
        {"z_initial": 0.0},
        {"n_steps": 0},
        {"scheme": "rk4"},
        {"backend": "gpu"},
        {"gradient": "spline"},
        {"spacing": "raro"},
        {"snapshot_redshifts": (60.0,)},
    ],
)
def test_valores_invalidos(cambios: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SimulationConfig(**cambios)  # type: ignore[arg-type]


def test_with_updates_valida_de_nuevo() -> None:
    cfg = SimulationConfig()
    assert cfg.with_updates(seed=7).seed == 7
    with pytest.raises(ValueError):
        cfg.with_updates(n_steps=0)
