"""Descargas HTTP robustas, reanudables en el sentido de idempotentes.

Tres ideas que se repiten en cualquier ingesta de datos externos:

- **Reintentos con espera exponencial.** Un error 429 o 5xx suele ser
  pasajero. `make_session` reintenta solo esos errores, esperando cada vez
  más y respetando la cabecera `Retry-After` si el servidor la envía.
- **Escritura atómica.** Se descarga a `fichero.part` y solo al terminar se
  renombra. Un corte deja un `.part`, nunca un fichero a medias con el
  nombre bueno.
- **Procedencia.** Junto a cada fichero se guarda un manifiesto JSON con la
  URL, el tamaño, el SHA-256 y la fecha. Si el fichero ya existe y su
  SHA-256 coincide con el del manifiesto, no se vuelve a descargar.
"""

import hashlib
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests
from pydantic import BaseModel, Field
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from cosmoweb.provenance import cosmoweb_version

logger = logging.getLogger(__name__)

CHUNK_SIZE = 1 << 20
"""Tamaño de los bloques de lectura (1 MiB)."""

TIMEOUT = (10.0, 120.0)
"""Segundos de espera para conectar y entre bloques recibidos."""

RETRY_STATUS = (429, 500, 502, 503, 504)


class DownloadError(RuntimeError):
    """Una descarga que no se puede completar."""


class Manifest(BaseModel):
    """Procedencia de un fichero descargado o derivado de una descarga."""

    url: str
    path: str
    bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    downloaded_at: datetime
    cosmoweb_version: str
    extra: dict[str, Any] = Field(default_factory=dict)


def make_session(
    *, retries: int = 5, backoff: float = 1.0, headers: dict[str, str] | None = None
) -> requests.Session:
    """Sesión HTTP con reintentos para errores pasajeros (429 y 5xx).

    La espera entre intentos crece como `backoff * 2**n` segundos. Solo se
    reintentan métodos idempotentes (GET y HEAD): repetirlos no cambia nada
    en el servidor.
    """
    retry = Retry(
        total=retries,
        backoff_factor=backoff,
        status_forcelist=RETRY_STATUS,
        allowed_methods=frozenset({"GET", "HEAD"}),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers["User-Agent"] = f"cosmoweb/{cosmoweb_version()}"
    if headers:
        session.headers.update(headers)
    return session


def sha256_file(path: str | Path) -> str:
    """SHA-256 de un fichero, leído por bloques (no se carga entero)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_path(path: str | Path) -> Path:
    """Ruta del manifiesto de un fichero: `<fichero>.manifest.json`."""
    path = Path(path)
    return path.with_name(path.name + ".manifest.json")


def write_manifest(
    path: str | Path, url: str, extra: dict[str, Any] | None = None
) -> Manifest:
    """Calcula y guarda el manifiesto de un fichero que ya está en disco."""
    path = Path(path)
    manifest = Manifest(
        url=url,
        path=path.name,
        bytes=path.stat().st_size,
        sha256=sha256_file(path),
        downloaded_at=datetime.now(UTC),
        cosmoweb_version=cosmoweb_version(),
        extra=extra or {},
    )
    manifest_path(path).write_text(manifest.model_dump_json(indent=2) + "\n")
    return manifest


def read_manifest(path: str | Path) -> Manifest | None:
    """Manifiesto de un fichero, o None si no tiene."""
    mpath = manifest_path(path)
    if not mpath.exists():
        return None
    return Manifest.model_validate_json(mpath.read_text())


def is_complete(path: str | Path) -> bool:
    """El fichero existe y coincide con su manifiesto (tamaño y SHA-256)."""
    path = Path(path)
    manifest = read_manifest(path)
    if manifest is None or not path.exists():
        return False
    return path.stat().st_size == manifest.bytes and sha256_file(path) == (
        manifest.sha256
    )


def _check_response(response: requests.Response, url: str) -> None:
    if response.status_code in (401, 403):
        raise DownloadError(
            f"{url}: acceso denegado ({response.status_code}). "
            "¿Falta la clave de la API o no es válida?"
        )
    if response.status_code == 404:
        raise DownloadError(f"{url}: no existe (404)")
    if response.status_code >= 400:
        raise DownloadError(f"{url}: error HTTP {response.status_code}")


def download(
    session: requests.Session,
    url: str,
    dest: str | Path,
    *,
    max_bytes: int | None = None,
    params: dict[str, str] | None = None,
    force: bool = False,
    extra: dict[str, Any] | None = None,
) -> Manifest:
    """Descarga `url` a `dest` con escritura atómica y manifiesto.

    Parameters
    ----------
    session : requests.Session
        Sesión (normalmente de `make_session`).
    url : str
        Dirección del fichero.
    dest : str or Path
        Fichero de destino.
    max_bytes : int, optional
        Tamaño máximo aceptado. Se comprueba con la cabecera `Content-Length`
        antes de descargar nada y, de nuevo, mientras se descarga.
    params : dict, optional
        Parámetros de la consulta (`?campo=valor`).
    force : bool, optional
        Descarga aunque el fichero ya esté completo.
    extra : dict, optional
        Datos adicionales para el manifiesto.

    Returns
    -------
    Manifest
        El manifiesto del fichero (nuevo o el que ya había).
    """
    dest = Path(dest)
    if not force and is_complete(dest):
        logger.info("%s ya está descargado: se omite", dest.name)
        manifest = read_manifest(dest)
        assert manifest is not None
        return manifest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with session.get(url, params=params, stream=True, timeout=TIMEOUT) as response:
        _check_response(response, url)
        declared = response.headers.get("Content-Length")
        if max_bytes is not None and declared is not None and int(declared) > max_bytes:
            raise DownloadError(
                f"{url}: ocupa {int(declared)} bytes, más que el límite {max_bytes}"
            )
        written = 0
        with part.open("wb") as f:
            for block in response.iter_content(CHUNK_SIZE):
                written += len(block)
                if max_bytes is not None and written > max_bytes:
                    f.close()
                    part.unlink()
                    raise DownloadError(f"{url}: supera el límite de {max_bytes} bytes")
                f.write(block)
    if declared is not None and written != int(declared):
        part.unlink()
        raise DownloadError(
            f"{url}: descarga incompleta ({written} de {declared} bytes)"
        )
    part.replace(dest)
    logger.info("descargado %s (%d bytes)", dest.name, written)
    return write_manifest(dest, response.url, extra)


def fetch_range(session: requests.Session, url: str, start: int, length: int) -> bytes:
    """Lee `length` bytes de `url` a partir de `start` (petición HTTP Range).

    Si el servidor atiende la cabecera `Range` responde 206 con solo esos
    bytes. Si la ignora y responde 200 con el fichero entero, se lee por
    bloques y se corta en cuanto se tienen los bytes pedidos: nunca se
    descarga más de `start + length` bytes.
    """
    if start < 0 or length <= 0:
        raise ValueError("start debe ser >= 0 y length > 0")
    end = start + length - 1
    headers = {"Range": f"bytes={start}-{end}"}
    with session.get(url, headers=headers, stream=True, timeout=TIMEOUT) as response:
        _check_response(response, url)
        if response.status_code == 206:
            data = response.content
        else:
            logger.warning("%s no admite Range: se lee desde el principio", url)
            buffer = bytearray()
            for block in response.iter_content(CHUNK_SIZE):
                buffer += block
                if len(buffer) > end:
                    break
            data = bytes(buffer[start : end + 1])
    if len(data) != length:
        raise DownloadError(f"{url}: se pidieron {length} bytes y llegaron {len(data)}")
    return data
