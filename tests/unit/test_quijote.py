"""Tests del lector de Quijote con ficheros sintéticos en su formato."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cosmoweb.data import Lake, validate_lake
from cosmoweb.data.sources import quijote


def _groups(n: int = 4) -> dict[str, Any]:
    rng = np.random.default_rng(1)
    return {
        "length": np.array([40, 300, 25, 100][:n], dtype=np.int32),
        "mass": np.array([3.0, 22.0, 1.9, 7.5][:n], dtype=np.float32),
        "position": rng.uniform(0, 1e6, (n, 3)).astype(np.float32),  # kpc/h
        "velocity": rng.normal(0, 200, (n, 3)).astype(np.float32),
    }


@pytest.mark.parametrize("with_sfr", [False, True])
def test_lee_group_tab(tmp_path: Path, with_sfr: bool) -> None:
    g = _groups()
    path = tmp_path / "group_tab_004.0"
    quijote.write_group_tab(path, **g, with_sfr=with_sfr)
    assert path.stat().st_size == 24 + (88 if with_sfr else 84) * 4
    groups = quijote.read_group_tab(path)
    np.testing.assert_array_equal(groups.length, g["length"])
    np.testing.assert_array_equal(groups.mass, g["mass"])
    np.testing.assert_array_equal(groups.position, g["position"])
    np.testing.assert_array_equal(groups.velocity, g["velocity"])


def test_rechaza_un_tamano_que_no_cuadra(tmp_path: Path) -> None:
    path = tmp_path / "group_tab_004.0"
    quijote.write_group_tab(path, **_groups())
    path.write_bytes(path.read_bytes() + b"\0\0")
    with pytest.raises(ValueError, match="bytes"):
        quijote.read_group_tab(path)


def test_fichero_sin_grupos(tmp_path: Path) -> None:
    path = tmp_path / "group_tab_004.0"
    empty = {k: v[:0] for k, v in _groups().items()}
    quijote.write_group_tab(path, **empty)
    assert len(quijote.read_group_tab(path).length) == 0


def test_conversion_de_unidades() -> None:
    g = _groups()
    frame = quijote.halo_frame(quijote.FoFGroups(**g), redshift=1.0)
    first = int(np.argmax(g["length"]))
    assert frame.loc[0, "n_particles"] == 300
    assert frame.loc[0, "mass"] == pytest.approx(22.0e10, rel=1e-6)
    assert frame.loc[0, "x"] == pytest.approx(g["position"][first, 0] / 1e3, rel=1e-6)
    # Velocidad peculiar = GroupVel · (1 + z).
    assert frame.loc[0, "vx"] == pytest.approx(2 * g["velocity"][first, 0], rel=1e-6)
    assert frame["n_particles"].is_monotonic_decreasing


def test_plan_de_globus() -> None:
    plan = quijote.transfer_plan(range(2), "MI-COLECCION", "/datos/quijote/")
    assert "globus login" in plan
    assert "Halos/FoF/fiducial/1/groups_004/group_tab_004.0" in plan
    assert "Pk/matter/fiducial/0/Pk_m_z=0.txt" in plan
    assert f"{quijote.GLOBUS_COLLECTION}:/ MI-COLECCION:/datos/quijote/" in plan
    with pytest.raises(ValueError, match="redshifts"):
        quijote.transfer_plan([0], "X", "/d", redshifts=(0.25,))


def _write_realization(root: Path, i: int) -> None:
    pk = root / f"Pk/matter/fiducial/{i}/Pk_m_z=0.txt"
    pk.parent.mkdir(parents=True)
    k = np.linspace(0.01, 0.5, 20)
    np.savetxt(pk, np.column_stack([k, 1e4 * k**-1.5]))
    fof = root / f"Halos/FoF/fiducial/{i}/groups_004/group_tab_004.0"
    fof.parent.mkdir(parents=True)
    quijote.write_group_tab(fof, **_groups())


def test_ingesta_de_ficheros_locales(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    for i in (0, 1):
        _write_realization(raw, i)
    written = quijote.ingest_quijote(tmp_path / "lake", raw, [0, 1])
    assert written == ["quijote-fid-0 z=0.00", "quijote-fid-1 z=0.00"]
    lake = Lake(tmp_path / "lake")
    n = lake.query("SELECT simulation_id, count(*) AS n FROM halos GROUP BY 1")
    assert n["n"].tolist() == [4, 4]
    pk = lake.query("SELECT count(*) AS n, count(n_modes) AS m FROM power_spectra")
    assert pk["n"].item() == 40 and pk["m"].item() == 0
    assert validate_lake(lake.root) == []
    assert (raw / "Pk/matter/fiducial/0/Pk_m_z=0.txt.manifest.json").exists()


def test_falta_un_fichero(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="transferencia"):
        quijote.ingest_quijote(tmp_path / "lake", tmp_path / "raw", [3])
