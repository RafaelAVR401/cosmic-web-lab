r"""Buscador de halos Friends-of-Friends (FoF).

Dos partículas son "amigas" si están a menos de la longitud de enlace
$\ell = b\,\bar d$, con $\bar d = L / N^{1/3}$ la separación media entre
partículas y $b = 0{,}2$ por convenio. Un grupo FoF es el conjunto de
partículas conectadas por cadenas de amigos: las componentes conexas del
grafo cuyos vértices son las partículas y cuyas aristas son los pares de
amigos. Con $b = 0{,}2$ los grupos encierran una sobredensidad media de unas
180 veces la densidad de fondo, parecida a la de un halo virializado.

Implementación:

1. `scipy.spatial.cKDTree` con `boxsize=L` encuentra todos los pares a menos
   de $\ell$ teniendo en cuenta la periodicidad de la caja.
2. `scipy.sparse.csgraph.connected_components` agrupa los pares en
   componentes conexas.
3. Los grupos con al menos `min_members` partículas son halos.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from cosmoweb.cosmology import Cosmology
from cosmoweb.units import RHO_CRIT

NO_HALO = -1


def particle_mass(cosmo: Cosmology, box_size: float, n_particles: int) -> float:
    r"""Masa de cada partícula, en $M_\odot/h$.

    $$
    m_p = \frac{\Omega_m\,\rho_\mathrm{crit}\,L^3}{N_p},
    $$

    con $N_p$ el número total de partículas.
    """
    return float(cosmo.omega_m * RHO_CRIT * box_size**3 / n_particles)


def friends_of_friends(
    positions: NDArray[np.float64],
    box_size: float,
    linking_length: float,
    min_members: int = 20,
) -> NDArray[np.int64]:
    """Etiqueta cada partícula con el halo FoF al que pertenece.

    Parameters
    ----------
    positions : ndarray
        Posiciones de forma (N, 3), en Mpc/h.
    box_size : float
        Lado de la caja periódica, en Mpc/h.
    linking_length : float
        Longitud de enlace en Mpc/h (normalmente 0,2 veces la separación
        media).
    min_members : int, optional
        Partículas mínimas para que un grupo cuente como halo.

    Returns
    -------
    ndarray of int64
        Para cada partícula, el identificador de su halo (0, 1, 2…, ordenados
        de más a menos partículas) o -1 si no pertenece a ninguno.
    """
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions debe tener forma (N, 3)")
    if linking_length <= 0.0 or linking_length >= box_size / 2:
        raise ValueError("linking_length debe estar en (0, L/2)")
    if min_members < 2:
        raise ValueError("min_members debe ser al menos 2")
    n = positions.shape[0]
    # cKDTree exige posiciones en [0, L); np.mod puede dar exactamente L por
    # redondeo con valores negativos diminutos, así que se recorta.
    wrapped = np.mod(positions, box_size)
    wrapped[wrapped >= box_size] = 0.0
    tree = cKDTree(wrapped, boxsize=box_size)
    pairs = tree.query_pairs(r=linking_length, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
        shape=(n, n),
    )
    _, components = connected_components(graph, directed=False)

    sizes = np.bincount(components)
    big = np.flatnonzero(sizes >= min_members)
    # Halos ordenados de mayor a menor; a igualdad, por la etiqueta de
    # scipy, para que el orden sea determinista.
    order = big[np.lexsort((big, -sizes[big]))]
    relabel = np.full(sizes.size, NO_HALO, dtype=np.int64)
    relabel[order] = np.arange(order.size)
    return relabel[components]


@dataclass(frozen=True)
class HaloCatalog:
    """Catálogo de halos FoF.

    Attributes
    ----------
    halo_id : ndarray of int64
        Identificador, 0 para el halo más masivo.
    n_particles : ndarray of int64
        Número de partículas.
    mass : ndarray of float64
        Masa en M☉/h.
    position : ndarray of float64
        Centro de masas, forma (N_h, 3), en Mpc/h, dentro de [0, L).
    velocity : ndarray of float64
        Velocidad media, forma (N_h, 3), en km/s.
    """

    halo_id: NDArray[np.int64]
    n_particles: NDArray[np.int64]
    mass: NDArray[np.float64]
    position: NDArray[np.float64]
    velocity: NDArray[np.float64]

    def __len__(self) -> int:
        return int(self.halo_id.size)


def halo_properties(
    labels: NDArray[np.int64],
    positions: NDArray[np.float64],
    velocities: NDArray[np.float64],
    box_size: float,
    mass_per_particle: float,
) -> HaloCatalog:
    """Masa, centro de masas y velocidad media de cada halo.

    El centro de masas de un halo que cruza el borde de la caja no se puede
    calcular promediando posiciones: un halo con partículas en x = 0,1 y
    x = 255,9 tiene su centro en x ≈ 0, no en 128. Por eso cada partícula se
    mide respecto a una partícula de referencia de su halo, tomando la imagen
    periódica más cercana, y el resultado se devuelve a [0, L).
    """
    members = labels >= 0
    halo = labels[members]
    pos = positions[members]
    vel = velocities[members]
    n_halos = int(labels.max()) + 1 if members.any() else 0

    counts = np.bincount(halo, minlength=n_halos)
    # Los identificadores van de 0 a n_halos - 1 sin huecos, así que
    # np.unique da el primer índice de cada halo: su partícula de referencia.
    _, first = np.unique(halo, return_index=True)
    reference = pos[first[halo]]
    offset = np.mod(pos - reference + box_size / 2, box_size) - box_size / 2

    centre = np.empty((n_halos, 3))
    mean_velocity = np.empty((n_halos, 3))
    for axis in range(3):
        centre[:, axis] = np.bincount(halo, weights=offset[:, axis], minlength=n_halos)
        mean_velocity[:, axis] = np.bincount(
            halo, weights=vel[:, axis], minlength=n_halos
        )
    centre = np.mod(pos[first] + centre / counts[:, None], box_size)
    centre[centre >= box_size] = 0.0
    mean_velocity /= counts[:, None]
    return HaloCatalog(
        halo_id=np.arange(n_halos, dtype=np.int64),
        n_particles=counts.astype(np.int64),
        mass=(counts * mass_per_particle).astype(np.float64),
        position=centre,
        velocity=mean_velocity,
    )


def find_halos(
    positions: NDArray[np.float64],
    velocities: NDArray[np.float64],
    box_size: float,
    mass_per_particle: float,
    b: float = 0.2,
    min_members: int = 20,
) -> HaloCatalog:
    """FoF completo: enlaza las partículas y calcula las propiedades.

    Parameters
    ----------
    positions, velocities : ndarray
        Forma (N, 3), en Mpc/h y km/s.
    box_size : float
        Lado de la caja, en Mpc/h.
    mass_per_particle : float
        Masa de cada partícula, en M☉/h (ver `particle_mass`).
    b : float, optional
        Longitud de enlace en unidades de la separación media.
    min_members : int, optional
        Partículas mínimas por halo.
    """
    mean_separation = box_size / np.cbrt(positions.shape[0])
    labels = friends_of_friends(positions, box_size, b * mean_separation, min_members)
    return halo_properties(labels, positions, velocities, box_size, mass_per_particle)
