"""B2 — hetero flake as a PotentialManager component (structure-only).

A flake carved from a matched hetero *bilayer* (two materials), corner-typed,
and registered as ``flake_1``/``flake_2`` PM components with corner regions.
The heavier tests need real ``lmp_serial`` (interface minimize + ``run 0``
smoke) and are skipped when it is not on PATH.
"""
import shutil
from pathlib import Path

import pytest

LMP = shutil.which("lmp_serial")
MAT, POT = "frictionsim2d/data/materials", "frictionsim2d/data/potentials/sw"


def _lammps_atom_types(path):
    """Return the LAMMPS atom-type column (integers) from a data file.

    ASE's ``get_array('numbers')`` maps LAMMPS types to chemical *elements* by
    mass, collapsing the two TMDs' shared sulfur types — so distinct LAMMPS
    types must be counted from the data file's Atoms section, not via ASE.
    """
    lines = Path(path).read_text().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.strip().startswith("Atoms")) + 2
    types = []
    for ln in lines[start:]:
        parts = ln.split()
        if not parts or not parts[0].isdigit():
            break
        types.append(int(parts[1]))
    return types


def _flake_sheets(settings):
    from frictionsim2d.core.config import SheetConfig
    return [
        SheetConfig(mat="h-MoS2", cif_path=f"{MAT}/h-MoS2.cif", pot_path=f"{POT}/mos2_jiang3.sw",
                    pot_type="sw/mod", x=12.0, y=12.0, layers=[1]),
        SheetConfig(mat="h-WS2", cif_path=f"{MAT}/h-WS2.cif", pot_path=f"{POT}/sw_lammps/t-WS2.sw",
                    pot_type="sw/mod", x=12.0, y=12.0, layers=[1]),
    ]


@pytest.mark.skipif(LMP is None, reason="lmp_serial not on PATH")
def test_hetero_flake_carries_both_materials_types(tmp_path):
    from frictionsim2d.core.config import load_settings, FlakeConfig
    from frictionsim2d.builders.construction.hetero_stack import build_hetero_flake_component
    from ase.io import read
    settings = load_settings()
    settings.geometry.flake_corner_radius = 3.0
    flake_cfg = FlakeConfig(shape="hexagon", size=20.0)
    path, dims = build_hetero_flake_component(_flake_sheets(settings), settings, flake_cfg, tmp_path)
    assert Path(path).exists()
    atoms = read(str(path), format="lammps-data")
    n_types = len(set(atoms.get_array("numbers"))) if atoms.has("numbers") else None
    text = Path(path).read_text()
    # after corner-doubling, both materials' types present -> header type count is doubled bilayer types
    import re
    m = re.search(r"(\d+)\s+atom types", text)
    assert m and int(m.group(1)) >= 4         # >=2 bilayer types each doubled core/corner


@pytest.mark.skipif(LMP is None, reason="lmp_serial not on PATH")
def test_corner_types_double_every_bilayer_type_and_find_vertices(tmp_path):
    from frictionsim2d.core.config import load_settings, FlakeConfig
    from frictionsim2d.builders.construction.hetero_stack import build_hetero_flake_component
    settings = load_settings()
    settings.geometry.flake_corner_radius = 3.0
    path, _ = build_hetero_flake_component(_flake_sheets(settings), settings,
                                           FlakeConfig(shape="hexagon", size=20.0), tmp_path)
    # Count distinct LAMMPS atom types straight from the data file: ASE would
    # collapse the two TMDs' shared sulfur types by mass, hiding the split.
    types = _lammps_atom_types(path)
    distinct = set(types)
    # every bilayer type doubled core/corner -> >= 4 distinct types
    assert len(distinct) >= 4
    # corner types are the even ids (2t); at least one corner atom exists (vertices found)
    assert any(t % 2 == 0 for t in distinct)


@pytest.mark.skipif(LMP is None, reason="lmp_serial not on PATH")
def test_hetero_flake_ilp_splits_chalcogens_like_its_components(tmp_path):
    """Under ilp/tmd the carved flake has each material's S top/bottom types,
    exactly the block flake_1/flake_2 register (both files label S once)."""
    from types import SimpleNamespace
    from frictionsim2d.core.config import GlobalSettings, FlakeConfig
    from frictionsim2d.builders.construction.hetero_stack import build_hetero_flake_component
    from frictionsim2d.potentials.manager import PotentialManager
    settings = GlobalSettings()
    settings.geometry.flake_corner_radius = 3.0
    general = SimpleNamespace(interlayer_style="ilp", interlayer_file=None)
    sheets = _flake_sheets(settings)
    flake_cfg = FlakeConfig(shape="hexagon", size=20.0)
    path, _dims = build_hetero_flake_component(
        sheets, settings, flake_cfg, tmp_path, interlayer_general=general)
    text = Path(path).read_text()
    assert "12 atom types" in text         # (Mo, S top, S bottom, W, S, S) x core/corner

    pm = PotentialManager(settings)
    pm.set_interlayer("ilp")
    for i, sheet in enumerate(sheets):
        pm.register_component(f"flake_{i + 1}", sheet, regions=[None, "corner"])
    assert len(pm.types) == 12
    assert set(_lammps_atom_types(path)) <= set(range(1, 13))


def test_hetero_flake_matching_reads_lattice_match(tmp_path, monkeypatch):
    """[lattice_match] bounds the flake's coincidence search, as for a stack."""
    from types import SimpleNamespace
    from frictionsim2d.builders.construction import hetero_stack

    class Stop(Exception):
        pass

    seen = {}

    def fake_match(*_args, **kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(hetero_stack, 'build_monolayer', lambda sheet, **_: (tmp_path / sheet.mat,))
    monkeypatch.setattr(hetero_stack, 'build_matched_supercells', fake_match)
    settings = SimpleNamespace()
    limits = SimpleNamespace(strain_tol=0.05, max_supercell=7, area_tol=0.2)
    with pytest.raises(Stop):
        hetero_stack.build_hetero_flake_component(
            _flake_sheets(settings), settings, None, tmp_path, lattice_match=limits)
    assert seen == {'strain_tol': 0.05, 'max_supercell': 7, 'area_tol': 0.2}
