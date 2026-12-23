"""Procedencia de los resultados: versión del paquete y commit de git."""

import subprocess
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version


def git_commit() -> str:
    """Hash del commit actual, o "unknown" si no hay repositorio git."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip()


def cosmoweb_version() -> str:
    """Versión instalada de cosmoweb, o "unknown" si no está instalado."""
    try:
        return package_version("cosmoweb")
    except PackageNotFoundError:
        return "unknown"
