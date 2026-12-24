"""Tests de las descargas HTTP (sin red: `responses` simula el servidor)."""

from pathlib import Path

import pytest
import responses
from requests.adapters import HTTPAdapter

from cosmoweb.data.sources.http import (
    DownloadError,
    download,
    fetch_range,
    is_complete,
    make_session,
    read_manifest,
)

URL = "https://example.org/datos.bin"
BODY = bytes(range(256)) * 40


def test_la_sesion_reintenta_errores_pasajeros() -> None:
    session = make_session(retries=3, backoff=0.5, headers={"X-Test": "1"})
    adapter = session.get_adapter("https://x")
    assert isinstance(adapter, HTTPAdapter)
    retry = adapter.max_retries
    assert retry.total == 3
    assert 503 in retry.status_forcelist and 429 in retry.status_forcelist
    assert retry.respect_retry_after_header
    assert retry.allowed_methods is not None
    assert "POST" not in retry.allowed_methods
    assert session.headers["X-Test"] == "1"


@responses.activate
def test_descarga_con_manifiesto_y_sin_repetir(tmp_path: Path) -> None:
    responses.get(URL, body=BODY, headers={"Content-Length": str(len(BODY))})
    dest = tmp_path / "datos.bin"
    manifest = download(make_session(), URL, dest, extra={"origen": "test"})
    assert dest.read_bytes() == BODY
    assert manifest.bytes == len(BODY)
    assert manifest.extra == {"origen": "test"}
    assert read_manifest(dest) == manifest
    assert is_complete(dest)
    assert not (tmp_path / "datos.bin.part").exists()
    # La segunda vez no se pide nada al servidor.
    download(make_session(), URL, dest)
    assert len(responses.calls) == 1


@responses.activate
def test_si_el_fichero_cambia_en_disco_se_vuelve_a_descargar(tmp_path: Path) -> None:
    responses.get(URL, body=BODY)
    dest = tmp_path / "datos.bin"
    download(make_session(), URL, dest)
    dest.write_bytes(b"corrupto")
    assert not is_complete(dest)
    download(make_session(), URL, dest)
    assert dest.read_bytes() == BODY
    assert len(responses.calls) == 2


@responses.activate
def test_limite_de_tamano_por_cabecera(tmp_path: Path) -> None:
    responses.get(URL, body=BODY, headers={"Content-Length": str(len(BODY))})
    with pytest.raises(DownloadError, match="límite"):
        download(make_session(), URL, tmp_path / "x", max_bytes=100)
    assert not (tmp_path / "x").exists()


@responses.activate
def test_limite_de_tamano_sin_cabecera(tmp_path: Path) -> None:
    responses.get(URL, body=BODY, auto_calculate_content_length=False)
    with pytest.raises(DownloadError):
        download(make_session(), URL, tmp_path / "x", max_bytes=100)
    assert not (tmp_path / "x.part").exists()


@pytest.mark.parametrize(
    ("status", "message"), [(404, "no existe"), (403, "denegado"), (500, "HTTP 500")]
)
@responses.activate
def test_errores_http(tmp_path: Path, status: int, message: str) -> None:
    responses.get(URL, status=status)
    with pytest.raises(DownloadError, match=message):
        download(make_session(retries=0), URL, tmp_path / "x")


def _range_callback(request):  # type: ignore[no-untyped-def]
    start, end = (int(v) for v in request.headers["Range"][6:].split("-"))
    return 206, {}, BODY[start : end + 1]


@responses.activate
def test_peticion_range() -> None:
    responses.add_callback(responses.GET, URL, callback=_range_callback)
    assert fetch_range(make_session(), URL, 100, 50) == BODY[100:150]
    assert responses.calls[0].request.headers["Range"] == "bytes=100-149"


@responses.activate
def test_servidor_que_ignora_range() -> None:
    responses.get(URL, body=BODY, status=200)
    assert fetch_range(make_session(), URL, 10, 20) == BODY[10:30]


@responses.activate
def test_range_mas_alla_del_final() -> None:
    responses.get(URL, body=BODY[:50], status=200)
    with pytest.raises(DownloadError, match="llegaron"):
        fetch_range(make_session(), URL, 40, 20)


def test_range_invalido() -> None:
    with pytest.raises(ValueError):
        fetch_range(make_session(), URL, 0, 0)
