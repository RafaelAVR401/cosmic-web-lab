"""Tests mínimos de cosmoweb.viz: cada función se ejecuta y devuelve una figura."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from cosmoweb import viz
from cosmoweb.viz.camels import pick_spread
from cosmoweb.viz.fields import shared_log_norm
from cosmoweb.viz.halos import halo_radius
from cosmoweb.viz.style import log_ticks, plain_number

BOX = 32.0


@pytest.fixture(autouse=True)
def no_show(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ninguna función de viz puede llamar a plt.show()."""

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("cosmoweb.viz no debe llamar a plt.show()")

    monkeypatch.setattr(plt, "show", fail)
    yield
    plt.close("all")


@pytest.fixture
def positions() -> np.ndarray:
    rng = np.random.default_rng(1)
    clumps = rng.uniform(0, BOX, (20, 3))
    members = clumps[rng.integers(0, 20, 3000)] + rng.normal(0, 0.6, (3000, 3))
    return np.mod(np.vstack([members, rng.uniform(0, BOX, (1000, 3))]), BOX)


@pytest.fixture
def halos() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    n = 300
    return pd.DataFrame(
        {
            "mass": np.sort(10 ** rng.uniform(12.5, 15, n))[::-1],
            "x": rng.uniform(0, BOX, n),
            "y": rng.uniform(0, BOX, n),
            "z": rng.uniform(0, BOX, n),
            "vx": rng.normal(0, 300, n),
            "vy": rng.normal(0, 300, n),
            "vz": rng.normal(0, 300, n),
        }
    )


def test_proyeccion_conserva_la_media(positions: np.ndarray) -> None:
    whole = viz.project_density(positions, BOX, 16)
    slab = viz.project_density(positions, BOX, 16, axis=0, thickness=8.0, start=4.0)
    smooth = viz.project_density(positions, BOX, 16, smoothing=1.0)
    assert whole.shape == slab.shape == (16, 16)
    assert whole.mean() == pytest.approx(1.0)
    assert smooth.mean() == pytest.approx(1.0)
    assert smooth.std() < whole.std()


@pytest.mark.parametrize(
    ("kwargs", "message"), [({"axis": 3}, "axis"), ({"thickness": 64.0}, "gruesa")]
)
def test_proyeccion_parametros_invalidos(
    positions: np.ndarray, kwargs: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        viz.project_density(positions, BOX, 16, **kwargs)  # type: ignore[arg-type]


def test_escala_comun() -> None:
    norm = shared_log_norm([np.full((4, 4), 0.5), np.full((4, 4), 8.0)])
    assert norm.vmin is not None and norm.vmax is not None
    assert norm.vmin < 1 < norm.vmax
    with pytest.raises(ValueError):
        shared_log_norm([np.zeros((2, 2))])


def test_plot_field_usa_el_axes_dado(positions: np.ndarray) -> None:
    fig, ax = plt.subplots()
    out = viz.plot_field(viz.project_density(positions, BOX, 16), BOX, ax=ax, title="t")
    assert out is fig


def test_small_multiples(positions: np.ndarray) -> None:
    field = viz.project_density(positions, BOX, 16)
    fig = viz.plot_projections(
        [field, 2 * field, field], ["a", "b", "c"], BOX, ncols=2, title="t"
    )
    assert isinstance(fig, Figure)
    with pytest.raises(ValueError):
        viz.plot_projections([field], ["a", "b"], BOX)


def test_pdf_normalizada(positions: np.ndarray) -> None:
    from cosmoweb.nbody.mesh import density_contrast

    delta = density_contrast(positions, 16, BOX)
    centers, pdf, empty = viz.density_pdf(delta, bins=30)
    width = centers[1] - centers[0]
    assert np.sum(pdf) * width == pytest.approx(1 - empty, rel=1e-6)
    x = np.linspace(-3, 2, 4000)
    model = viz.lognormal_pdf(x, 2.0)
    assert np.sum(model) * (x[1] - x[0]) == pytest.approx(1.0, rel=1e-3)
    with pytest.raises(ValueError):
        viz.lognormal_pdf(x, 0.0)
    fig = viz.plot_density_pdf({"z = 1": 0.5 * delta, "z = 0": delta}, title="t")
    assert isinstance(fig, Figure)


def test_graficos_de_halos(halos: pd.DataFrame, positions: np.ndarray) -> None:
    figs = [
        viz.plot_mass_function(
            {"z = 0": halos["mass"], "z = 1": halos["mass"] / 3}, BOX, title="t"
        ),
        viz.plot_velocities(halos, title="t"),
        viz.plot_mass_velocity(halos, title="t"),
        viz.plot_halo_environment(positions, halos, BOX, 0.3, size=10.0, title="t"),
    ]
    assert all(isinstance(f, Figure) for f in figs)
    with pytest.raises(ValueError):
        viz.plot_mass_function({"vacío": np.array([])}, BOX)


def test_radio_de_halo() -> None:
    r = halo_radius(np.array([1e12, 8e12]), 0.3)
    assert r[1] / r[0] == pytest.approx(2.0)
    assert 0.1 < r[0] < 1.0  # un halo de 10¹² M☉/h mide unos cientos de kpc/h


def test_halos_3d(halos: pd.DataFrame) -> None:
    fig = viz.halos_3d(halos, BOX, min_mass=1e14)
    assert len(fig.data) == 1
    assert len(fig.data[0].x) == int((halos["mass"] >= 1e14).sum())


def test_comparacion(positions: np.ndarray) -> None:
    a = viz.project_density(positions, BOX, 16)
    fig = viz.plot_comparison(a, np.sqrt(a), ("A", "B"), BOX, title="t")
    assert len(fig.axes) >= 3
    with pytest.raises(ValueError):
        viz.plot_comparison(a, a[:8], ("A", "B"), BOX)


def test_animacion_gif(positions: np.ndarray, tmp_path: Path) -> None:
    frames = [viz.project_density(positions * s, BOX, 8) for s in (0.5, 0.8, 1.0)]
    animation = viz.animate_projections(frames, [0.3, 0.6, 1.0], BOX)
    path = viz.save_animation(animation, tmp_path / "evolucion.gif", fps=5)
    assert path.read_bytes()[:3] == b"GIF"
    with pytest.raises(ValueError):
        viz.animate_projections(frames, [1.0], BOX)


def test_rejilla_de_camels() -> None:
    rng = np.random.default_rng(3)
    maps = rng.lognormal(size=(6, 32, 32)).astype(np.float32)
    params = pd.DataFrame(
        {"omega_m": rng.uniform(0.1, 0.5, 6), "sigma8": rng.uniform(0.6, 1.0, 6)}
    )
    assert isinstance(viz.plot_camels_grid(maps, params, per_row=3, title="t"), Figure)
    with pytest.raises(ValueError):
        viz.plot_camels_grid(maps[:2], params)
    assert pick_spread(pd.Series([3.0, 1.0, 2.0]), 5) == [1, 2, 0]


def test_estilo_no_cambia_la_configuracion_global() -> None:
    before = plt.rcParams["axes.spines.top"]
    with viz.style():
        assert plt.rcParams["axes.spines.top"] is False
    assert plt.rcParams["axes.spines.top"] == before
    assert viz.STYLE_PATH.exists()


def test_marcas_y_numeros() -> None:
    assert log_ticks(0.2, 13) == [0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
    assert len(log_ticks(1e-3, 1e6)) <= 10
    assert plain_number(0.5) == "0,5"
    assert plain_number(1e10) == "$10^{10}$"
    assert plain_number(2e9) == "$2\\cdot 10^{9}$"
