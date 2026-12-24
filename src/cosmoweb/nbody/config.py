"""Configuración de una simulación, leída de un fichero YAML.

Todo parámetro que cambia el resultado vive aquí, nunca fijo en el código.
Así una simulación queda descrita por completo por su fichero de
configuración, que además se guarda dentro de cada snapshot.

Ejemplo de fichero (los campos que falten toman el valor por defecto)::

    n_particles: 128
    n_mesh: 256
    box_size: 256.0
    z_initial: 49.0
    n_steps: 20
    seed: 42
    output_dir: data/sims/fiducial_128
    snapshot_redshifts: [1.0, 0.0]
    cosmology:
      omega_m: 0.3175
      sigma8: 0.834
"""

from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal

import yaml

from cosmoweb.cosmology import Cosmology
from cosmoweb.nbody.integrator import Scheme
from cosmoweb.nbody.mesh import Backend
from cosmoweb.nbody.poisson import GradientMethod

_SCHEMES = ("standard", "fastpm")
_BACKENDS = ("numpy", "numba")
_GRADIENTS = ("fourier", "finite")
_SPACINGS = ("linear", "log")


@dataclass(frozen=True)
class CosmologyConfig:
    """Parámetros cosmológicos; por defecto, la cosmología fiducial de Quijote."""

    omega_m: float = 0.3175
    omega_b: float = 0.049
    h: float = 0.6711
    n_s: float = 0.9624
    sigma8: float = 0.834

    def to_cosmology(self) -> Cosmology:
        """Objeto `Cosmology` con estos parámetros (lo valida)."""
        return Cosmology(**asdict(self))


@dataclass(frozen=True)
class SimulationConfig:
    """Parámetros de una simulación particle-mesh.

    Attributes
    ----------
    n_particles : int
        Partículas por lado (N³ en total). Par.
    n_mesh : int or None
        Puntos de malla por lado para la fuerza. Por defecto, el doble que
        `n_particles` (ver docs/simulacion.md: con la misma resolución la
        fuerza queda suavizada y el crecimiento sale bajo).
    box_size : float
        Lado de la caja, en Mpc/h.
    z_initial, z_final : float
        Redshifts de inicio y final.
    n_steps : int
        Número de pasos KDK.
    spacing : {"linear", "log"}
        Pasos iguales en a o en ln a.
    scheme : {"fastpm", "standard"}
        Factores del integrador (ver `cosmoweb.nbody.integrator`).
    seed : int
        Semilla de las condiciones iniciales.
    fixed_amplitude, invert_phases : bool
        Condiciones iniciales *paired-fixed* (módulo 5): amplitud de los modos
        fijada y fases invertidas. Por defecto, un campo gaussiano normal.
    backend : {"numpy", "numba"}
        Implementación del CIC.
    gradient : {"finite", "fourier"}
        Cálculo del gradiente del potencial. Por defecto, diferencias
        finitas: con una malla más fina que la red de partículas, el
        gradiente de Fourier amplifica el patrón de la red y la fuerza sale
        un 5–40 % alta (ver docs/simulacion.md).
    fft_workers : int
        Hilos de la FFT (-1 = todos).
    output_dir : str
        Carpeta de salida.
    snapshot_redshifts : tuple of float
        Redshifts en los que se guarda un snapshot.
    cosmology : CosmologyConfig
        Parámetros cosmológicos.
    """

    n_particles: int = 64
    n_mesh: int | None = None
    box_size: float = 256.0
    z_initial: float = 49.0
    z_final: float = 0.0
    n_steps: int = 20
    spacing: Literal["linear", "log"] = "linear"
    scheme: Scheme = "fastpm"
    seed: int = 42
    fixed_amplitude: bool = False
    invert_phases: bool = False
    backend: Backend = "numpy"
    gradient: GradientMethod = "finite"
    fft_workers: int = -1
    output_dir: str = "data/sims/default"
    snapshot_redshifts: tuple[float, ...] = (0.0,)
    cosmology: CosmologyConfig = field(default_factory=CosmologyConfig)

    def __post_init__(self) -> None:
        if self.n_particles < 2 or self.n_particles % 2:
            raise ValueError("n_particles debe ser par y al menos 2")
        if self.mesh_size < 2 or self.mesh_size % 2:
            raise ValueError("n_mesh debe ser par y al menos 2")
        if self.box_size <= 0.0:
            raise ValueError("box_size debe ser positivo")
        if not self.z_initial > self.z_final >= 0.0:
            raise ValueError("se necesita z_initial > z_final >= 0")
        if self.n_steps < 1:
            raise ValueError("n_steps debe ser al menos 1")
        for name, value, allowed in (
            ("spacing", self.spacing, _SPACINGS),
            ("scheme", self.scheme, _SCHEMES),
            ("backend", self.backend, _BACKENDS),
            ("gradient", self.gradient, _GRADIENTS),
        ):
            if value not in allowed:
                raise ValueError(f"{name} debe ser uno de {allowed}, no {value!r}")
        for z in self.snapshot_redshifts:
            if not self.z_initial >= z >= self.z_final:
                raise ValueError(
                    f"el snapshot en z = {z} está fuera de [{self.z_final}, "
                    f"{self.z_initial}]"
                )

    @property
    def mesh_size(self) -> int:
        """Puntos de malla por lado que se usan de verdad."""
        return self.n_mesh if self.n_mesh is not None else 2 * self.n_particles

    @property
    def a_initial(self) -> float:
        """Factor de escala inicial."""
        return 1.0 / (1.0 + self.z_initial)

    @property
    def a_final(self) -> float:
        """Factor de escala final."""
        return 1.0 / (1.0 + self.z_final)

    def to_dict(self) -> dict[str, Any]:
        """Diccionario de tipos simples, apto para YAML."""
        data = asdict(self)
        data["snapshot_redshifts"] = list(self.snapshot_redshifts)
        # Las opciones paired-fixed solo se escriben si están activadas: así
        # las configuraciones anteriores al módulo 5 dan el mismo YAML y, por
        # tanto, el mismo `simulation_id` en el lago.
        for flag in ("fixed_amplitude", "invert_phases"):
            if not data[flag]:
                del data[flag]
        return data

    def to_yaml(self) -> str:
        """La configuración completa como texto YAML."""
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    def with_updates(self, **changes: Any) -> "SimulationConfig":
        """Copia con algunos campos cambiados (y validados de nuevo)."""
        return replace(self, **changes)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SimulationConfig":
        """Construye la configuración y rechaza claves desconocidas.

        Una errata en el YAML (por ejemplo `n_step`) daría una simulación con
        el valor por defecto sin avisar; por eso es un error.
        """
        data = dict(data)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(
                f"claves desconocidas en la configuración: {sorted(unknown)}"
            )
        cosmo_data = data.pop("cosmology", None) or {}
        cosmo_known = {f.name for f in fields(CosmologyConfig)}
        cosmo_unknown = set(cosmo_data) - cosmo_known
        if cosmo_unknown:
            raise ValueError(
                f"claves desconocidas en cosmology: {sorted(cosmo_unknown)}"
            )
        if "snapshot_redshifts" in data:
            data["snapshot_redshifts"] = tuple(
                float(z) for z in data["snapshot_redshifts"]
            )
        return cls(cosmology=CosmologyConfig(**cosmo_data), **data)

    @classmethod
    def from_yaml(cls, text: str) -> "SimulationConfig":
        """Lee la configuración de un texto YAML."""
        data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            raise ValueError("el YAML de configuración debe ser un diccionario")
        return cls.from_dict(data)

    @classmethod
    def from_file(cls, path: str | Path) -> "SimulationConfig":
        """Lee la configuración de un fichero YAML."""
        return cls.from_yaml(Path(path).read_text(encoding="utf-8"))
