"""Tests de la ingesta de CAMELS con un servidor simulado."""

import io
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import responses
import zarr

from cosmoweb.data import Lake, validate_lake
from cosmoweb.data.sources import camels
from cosmoweb.data.sources.http import make_session, read_manifest

FIXTURES = Path(__file__).parents[1] / "fixtures"
N_SOURCE = 40


def _npy_bytes() -> tuple[bytes, np.ndarray]:
    rng = np.random.default_rng(0)
    maps = rng.lognormal(size=(N_SOURCE, 256, 256)).astype(np.float32)
    buffer = io.BytesIO()
    np.save(buffer, maps)
    return buffer.getvalue(), maps


NPY, MAPS = _npy_bytes()


def _serve(request):  # type: ignore[no-untyped-def]
    start, end = (int(v) for v in request.headers["Range"][6:].split("-"))
    return 206, {}, NPY[start : end + 1]


@pytest.fixture
def server() -> Iterator[responses.RequestsMock]:
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        mock.add_callback(responses.GET, camels.maps_url("Mcdm"), callback=_serve)
        mock.get(
            camels.params_url(),
            body=(FIXTURES / "camels_params_sample.txt").read_text(),
        )
        yield mock


def test_urls() -> None:
    assert camels.maps_url("Mgas", z=0.0).endswith(
        "/IllustrisTNG/Maps_Mgas_IllustrisTNG_LH_z=0.00.npy"
    )
    assert camels.params_url("SIMBA").endswith("/SIMBA/params_LH_SIMBA.txt")
    with pytest.raises(ValueError, match="campo"):
        camels.maps_url("Galaxias")
    with pytest.raises(ValueError, match="suite"):
        camels.maps_url("Mcdm", suite="EAGLE")


def test_parse_params() -> None:
    frame = camels.parse_params((FIXTURES / "camels_params_sample.txt").read_text())
    assert list(frame.columns) == ["suite", "sim_index", *camels.PARAM_NAMES]
    assert frame.loc[0, "omega_m"] == pytest.approx(0.309)
    assert frame["sim_index"].tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="columnas"):
        camels.parse_params("1 2 3\n")


def test_cabecera_npy() -> None:
    layout = camels.parse_npy_header(NPY[:1024])
    assert layout.shape == (N_SOURCE, 256, 256)
    assert layout.dtype == np.float32
    assert layout.item_bytes == 256 * 256 * 4
    assert NPY[layout.header_bytes :][: layout.item_bytes] == MAPS[0].tobytes()


def test_descarga_solo_los_mapas_pedidos(server, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    path = camels.fetch_maps(make_session(), "Mcdm", 5, tmp_path)
    np.testing.assert_array_equal(np.load(path), MAPS[:5])
    manifest = read_manifest(path)
    assert manifest is not None
    assert manifest.extra["n_maps"] == 5
    # Se pidió la cabecera y los 5 mapas: nunca el fichero entero.
    pedidos = [c.request.headers["Range"] for c in server.calls]
    assert len(pedidos) == 2
    start, end = (int(v) for v in pedidos[1][6:].split("-"))
    assert end - start + 1 == 5 * 256 * 256 * 4


def test_demasiados_mapas(server, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="n_maps"):
        camels.fetch_maps(make_session(), "Mcdm", N_SOURCE + 1, tmp_path)


def test_ingesta_completa(server, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    store = tmp_path / "maps.zarr"
    camels.ingest_camels(
        make_session(),
        tmp_path / "lake",
        n_maps=30,
        raw_dir=tmp_path / "raw",
        zarr_store=store,
    )
    array = zarr.open_group(str(store), mode="r")["Mcdm"]
    assert isinstance(array, zarr.Array)
    assert array.shape == (30, 256, 256)
    assert array.chunks == (1, 256, 256)
    np.testing.assert_array_equal(array[7], MAPS[7])
    lake = Lake(tmp_path / "lake")
    sims = lake.query("SELECT DISTINCT sim_index FROM camels_maps ORDER BY 1")
    assert sims["sim_index"].tolist() == [0, 1]
    assert validate_lake(lake.root) == []
    # Repetir la ingesta no descarga de nuevo ni duplica filas.
    n_calls = len(server.calls)
    camels.ingest_camels(
        make_session(), tmp_path / "lake", n_maps=30, raw_dir=tmp_path / "raw",
        zarr_store=store,
    )  # fmt: skip
    assert len(server.calls) == n_calls
    assert lake.query("SELECT count(*) AS n FROM camels_maps")["n"].item() == 30
