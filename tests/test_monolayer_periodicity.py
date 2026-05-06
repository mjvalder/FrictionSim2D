from pathlib import Path

import pytest

from src.builders import components
from src.core.config import SheetConfig


def _write_lammps_charge_file(path: Path, xhi: float, yhi: float, atoms: list[tuple[int, int, float, float, float]]) -> None:
    lines = [
        "LAMMPS data file",
        "",
        f"{len(atoms)} atoms",
        "1 atom types",
        "",
        f"0.0 {xhi} xlo xhi",
        f"0.0 {yhi} ylo yhi",
        "0.0 20.0 zlo zhi",
        "",
        "Atoms # charge",
        "",
    ]
    for atom_id, atom_type, x, y, z in atoms:
        lines.append(f"{atom_id} {atom_type} 0.0 {x} {y} {z}")
    lines.extend(["", "Velocities", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


class _FakeAtomsk:
    def __init__(self) -> None:
        self.case = "good"

    def convert(self, input_file: Path, output_file: Path) -> None:
        self.case = "bad" if "bad" in Path(input_file).name else "good"
        output_file.write_text("unit", encoding="utf-8")

    def orthogonalize(self, _input_file: Path, output_file: Path) -> None:
        # One-cell orthogonal sheet used to compute unit dimensions (1x1).
        _write_lammps_charge_file(
            output_file,
            xhi=1.0,
            yhi=1.0,
            atoms=[(1, 1, 0.25, 0.25, 0.0)],
        )

    def duplicate(self, _input_file: Path, output_file: Path, _a: int, _b: int, _c: int) -> None:
        if self.case == "good":
            atoms = [
                (1, 1, 0.25, 0.25, 0.0),
                (2, 1, 1.25, 0.25, 0.0),
                (3, 1, 0.25, 1.25, 0.0),
                (4, 1, 1.25, 1.25, 0.0),
            ]
        else:
            # Broken translational symmetry in X/Y for one site.
            atoms = [
                (1, 1, 0.25, 0.25, 0.0),
                (2, 1, 1.35, 0.25, 0.0),
                (3, 1, 0.25, 1.25, 0.0),
                (4, 1, 1.25, 1.25, 0.0),
            ]
        _write_lammps_charge_file(output_file, xhi=2.0, yhi=2.0, atoms=atoms)

    def charge2atom(self, _path: Path) -> None:
        return


class _FakeAxisMultipleAtomsk(_FakeAtomsk):
    def duplicate(self, _input_file: Path, output_file: Path, _a: int, _b: int, _c: int) -> None:
        atoms = [
            (1, 1, 0.25, 0.25, 0.0),
            (2, 1, 1.25, 0.25, 0.0),
            (3, 1, 0.25, 1.25, 0.0),
            (4, 1, 1.25, 1.25, 0.0),
            (5, 1, 0.25, 2.25, 0.0),
            (6, 1, 1.25, 2.25, 0.0),
            (7, 1, 0.25, 3.25, 0.0),
            (8, 1, 1.25, 3.25, 0.0),
        ]
        _write_lammps_charge_file(output_file, xhi=2.0, yhi=4.0, atoms=atoms)


@pytest.fixture
def _patch_monolayer_dependencies(monkeypatch):
    monkeypatch.setattr("src.builders.components.get_material_path", lambda p: Path(p))
    monkeypatch.setattr("src.builders.components.cifread", lambda _p: {"elements": ["X"]})
    monkeypatch.setattr("src.builders.components.count_atomtypes", lambda _pot, _els: {"X": 1})
    monkeypatch.setattr("src.builders.components.check_potential_cif_compatibility", lambda _cif, _pot: 1)
    monkeypatch.setattr("src.builders.components.renumber_atom_types", lambda *_a, **_k: None)


def _make_sheet_config(cif_path: Path, pot_path: Path) -> SheetConfig:
    return SheetConfig(
        mat="fake_sheet",
        pot_type="sw",
        pot_path=str(pot_path),
        cif_path=str(cif_path),
        x=2.0,
        y=2.0,
        layers=[1],
    )


def test_build_monolayer_periodicity_passes_for_periodic_fake_cif(tmp_path: Path, _patch_monolayer_dependencies) -> None:
    good_cif = tmp_path / "good_fake.cif"
    good_cif.write_text("data_fake_good", encoding="utf-8")
    pot_path = tmp_path / "fake.sw"
    pot_path.write_text("# fake potential", encoding="utf-8")

    config = _make_sheet_config(good_cif, pot_path)

    base_path, dims, pot_counts, total_types, supercell_dims = components.build_monolayer(
        config, _FakeAtomsk()
    )

    assert base_path.exists()
    assert dims["xhi"] == 2.0
    assert dims["yhi"] == 2.0
    assert pot_counts == {"X": 1}
    assert total_types == 1
    assert supercell_dims["xhi"] == 1.0
    assert supercell_dims["yhi"] == 1.0


def test_build_monolayer_periodicity_fails_for_broken_fake_cif(tmp_path: Path, _patch_monolayer_dependencies) -> None:
    bad_cif = tmp_path / "bad_fake.cif"
    bad_cif.write_text("data_fake_bad", encoding="utf-8")
    pot_path = tmp_path / "fake.sw"
    pot_path.write_text("# fake potential", encoding="utf-8")

    config = _make_sheet_config(bad_cif, pot_path)

    with pytest.raises(RuntimeError, match="Monolayer periodicity check failed"):
        components.build_monolayer(config, _FakeAtomsk())


def test_build_monolayer_periodicity_accepts_larger_axis_repeat(tmp_path: Path, _patch_monolayer_dependencies) -> None:
    good_cif = tmp_path / "axis_multiple_fake.cif"
    good_cif.write_text("data_fake_axis_multiple", encoding="utf-8")
    pot_path = tmp_path / "fake.sw"
    pot_path.write_text("# fake potential", encoding="utf-8")

    config = _make_sheet_config(good_cif, pot_path)
    config = config.model_copy(update={'x': 2.0, 'y': 4.0})

    base_path, dims, _pot_counts, _total_types, supercell_dims = components.build_monolayer(
        config, _FakeAxisMultipleAtomsk()
    )

    assert base_path.exists()
    assert dims["xhi"] == 2.0
    assert dims["yhi"] == 4.0
    assert supercell_dims["xhi"] == 1.0
    assert supercell_dims["yhi"] == 1.0
