"""Tests del cliente de la API de TNG con un servidor simulado."""

import io
from pathlib import Path

import h5py
import numpy as np
import pytest
import responses

from cosmoweb.data import Lake, validate_lake
from cosmoweb.data.sources import tng

SIM = "TNG100-1-Dark"
META = {"name": SIM, "boxsize": 75000.0, "omega_0": 0.3089, "hubble": 0.6774,
        "num_dm": 1820**3}  # fmt: skip
FIELDS = {
    "GroupLen": np.array([500, 30, 10, 2000], dtype=np.int32),
    "GroupMass": np.array([30.0, 1.8, 0.6, 120.0], dtype=np.float32),
    "GroupPos": np.array(
        [[1e3, 2e3, 74999.99], [5e3, 5e3, 5e3], [1, 1, 1], [7e4, 1e4, 3e4]],
        dtype=np.float32,
    ),  # fmt: skip
    "GroupVel": np.full((4, 3), 100.0, dtype=np.float32),
}


def _hdf5(field: str) -> bytes:
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as f:
        f.create_dataset(f"Group/{field}", data=FIELDS[field])
    return buffer.getvalue()


def test_clave_desde_variable_de_entorno(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(tng.ENV_VAR, "abc123")
    assert tng.load_api_key("no-existe.env") == "abc123"


def test_clave_desde_fichero_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(tng.ENV_VAR, raising=False)
    env = tmp_path / ".env"
    env.write_text("# comentario\nOTRA=1\nTNG_API_KEY='xyz789'\n")
    assert tng.load_api_key(env) == "xyz789"


def test_sin_clave(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(tng.ENV_VAR, raising=False)
    with pytest.raises(tng.MissingAPIKeyError, match=".env"):
        tng.load_api_key(tmp_path / ".env")


@responses.activate
def test_envia_la_clave_y_pagina() -> None:
    base = f"{tng.API_ROOT}/{SIM}/snapshots/99/subhalos/"
    responses.get(
        base,
        json={
            "count": 3,
            "next": base + "?offset=2",
            "results": [{"id": 0}, {"id": 1}],
        },
        match=[responses.matchers.query_param_matcher({"limit": "2", "offset": "0"})],
    )
    responses.get(
        base + "?offset=2",
        json={"count": 3, "next": None, "results": [{"id": 2}]},
    )
    client = tng.TNGClient("clave-secreta")
    ids = [r["id"] for r in client.paginate(f"{SIM}/snapshots/99/subhalos", limit=2)]
    assert ids == [0, 1, 2]
    assert all(c.request.headers["api-key"] == "clave-secreta" for c in responses.calls)


@responses.activate
def test_clave_rechazada() -> None:
    responses.get(f"{tng.API_ROOT}/{SIM}/", status=403)
    with pytest.raises(PermissionError):
        tng.TNGClient("mala", tng.make_session(retries=0)).simulation(SIM)


def test_caja_y_particiones_conocidas() -> None:
    assert tng.box_and_particles(META) == (75.0, 1820)
    assert tng.box_and_particles({"name": "TNG300-1-Dark"}) == (205.0, 2500)
    with pytest.raises(ValueError):
        tng.box_and_particles({"name": "Otra"})


def test_tabla_de_halos() -> None:
    frame = tng.halo_frame(
        FIELDS["GroupLen"], FIELDS["GroupMass"], FIELDS["GroupPos"],
        FIELDS["GroupVel"], box_size=75.0, redshift=0.0,
    )  # fmt: skip
    # Se descarta el grupo de 10 partículas y se ordena por tamaño.
    assert frame["n_particles"].tolist() == [2000, 500, 30]
    assert frame.loc[0, "mass"] == pytest.approx(1.2e12)
    assert frame.loc[0, "x"] == pytest.approx(70.0)
    assert (frame[["x", "y", "z"]] < 75.0).all().all()


@responses.activate
def test_ingesta_completa(tmp_path: Path) -> None:
    responses.get(f"{tng.API_ROOT}/{SIM}/", json=META)
    for field in tng.GROUP_FIELDS:
        responses.get(
            f"{tng.API_ROOT}/{SIM}/files/groupcat-99/",
            body=_hdf5(field),
            match=[responses.matchers.query_param_matcher({"Group": field})],
        )
    client = tng.TNGClient("clave")
    sim_id = tng.ingest_tng(tmp_path / "lake", raw_dir=tmp_path / "raw", client=client)
    assert sim_id == "tng-TNG100-1-Dark"
    lake = Lake(tmp_path / "lake")
    sim = lake.query("SELECT box_size, n_particles, source FROM simulations")
    assert sim.iloc[0].tolist() == [75.0, 1820, "tng"]
    assert lake.query("SELECT count(*) AS n FROM halos")["n"].item() == 3
    assert validate_lake(lake.root) == []
    # La clave no se guarda en ningún fichero descargado ni en los manifiestos.
    for path in (tmp_path / "raw").iterdir():
        assert b"clave" not in path.read_bytes()


def test_campo_no_soportado(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="campo"):
        tng.TNGClient("x").download_group_field(SIM, 99, "GroupSFR", tmp_path)
