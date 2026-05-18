"""Tests for verifying that stacked layers are actually shifted."""

import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.builders.components import (
    _verify_hetero_layer_shift_application,
    _verify_layer_shift_application,
    stack_multilayer_sheet,
)


def _write_lammps_charge_file(
    path: Path,
    xhi: float,
    yhi: float,
    atoms: list[tuple[int, int, float, float, float]],
    atom_style: str = "charge",
    with_images: bool = False,
) -> None:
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
        f"Atoms # {atom_style}",
        "",
    ]
    for atom_id, atom_type, x, y, z in atoms:
        if atom_style == "charge":
            if with_images:
                lines.append(f"{atom_id} {atom_type} 0.0 {x} {y} {z} 0 0 0")
            else:
                lines.append(f"{atom_id} {atom_type} 0.0 {x} {y} {z}")
        else:
            if with_images:
                lines.append(f"{atom_id} {atom_type} {x} {y} {z} 0 0 0")
            else:
                lines.append(f"{atom_id} {atom_type} {x} {y} {z}")
    lines.extend(["", "Velocities", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def test_verify_layer_shift_application_passes(tmp_path: Path, caplog) -> None:
    base_path = tmp_path / "base.lmp"
    stacked_path = tmp_path / "stacked.lmp"

    caplog.set_level(logging.INFO, logger="src.builders.components")

    _write_lammps_charge_file(
        base_path,
        xhi=2.0,
        yhi=2.0,
        atoms=[
            (1, 1, 0.25, 0.25, 0.0),
            (2, 1, 0.75, 0.25, 0.0),
        ],
        atom_style="atomic",
        with_images=True,
    )
    _write_lammps_charge_file(
        stacked_path,
        xhi=2.0,
        yhi=2.0,
        atoms=[
            (1, 1, 0.25, 0.25, 0.0),
            (3, 1, 0.75, 0.75, 1.0),
            (2, 1, 0.75, 0.25, 0.0),
            (4, 1, 1.25, 0.75, 1.0),
        ],
        atom_style="atomic",
        with_images=True,
    )

    success = _verify_layer_shift_application(
        "fake_mat",
        "hexagonal",
        base_path,
        stacked_path,
        {'xlo': 0.0, 'xhi': 2.0, 'ylo': 0.0, 'yhi': 2.0},
        [0.0, 0.5],
        [0.0, 0.5],
    )

    captured = caplog.text
    assert success is True
    assert "fake_mat" in captured
    assert "lattice=hexagonal" in captured
    assert "shift=successful" in captured


def test_verify_layer_shift_application_warns_when_unshifted(tmp_path: Path, caplog) -> None:
    base_path = tmp_path / "base.lmp"
    stacked_path = tmp_path / "stacked_bad.lmp"

    caplog.set_level(logging.WARNING, logger="src.builders.components")

    _write_lammps_charge_file(
        base_path,
        xhi=2.0,
        yhi=2.0,
        atoms=[
            (1, 1, 0.25, 0.25, 0.0),
            (2, 1, 0.75, 0.25, 0.0),
        ],
    )
    _write_lammps_charge_file(
        stacked_path,
        xhi=2.0,
        yhi=2.0,
        atoms=[
            (1, 1, 0.25, 0.25, 0.0),
            (2, 1, 0.75, 0.25, 0.0),
            (3, 1, 0.25, 0.25, 0.0),
            (4, 1, 0.75, 0.25, 0.0),
        ],
    )

    success = _verify_layer_shift_application(
        "fake_mat",
        "hexagonal",
        base_path,
        stacked_path,
        {'xlo': 0.0, 'xhi': 2.0, 'ylo': 0.0, 'yhi': 2.0},
        [0.0, 0.5],
        [0.0, 0.5],
    )

    captured = caplog.text
    assert success is False
    assert "fake_mat" in captured
    assert "shift=failed" in captured


def test_verify_layer_shift_application_handles_buckled_layers(tmp_path: Path, caplog) -> None:
    base_path = tmp_path / "base_buckled.lmp"
    stacked_path = tmp_path / "stacked_buckled.lmp"

    caplog.set_level(logging.INFO, logger="src.builders.components")

    _write_lammps_charge_file(
        base_path,
        xhi=2.0,
        yhi=2.0,
        atoms=[
            (1, 1, 0.25, 0.25, 0.00),
            (2, 1, 0.75, 0.25, 0.20),
        ],
        atom_style="atomic",
        with_images=True,
    )
    _write_lammps_charge_file(
        stacked_path,
        xhi=2.0,
        yhi=2.0,
        atoms=[
            (1, 1, 0.25, 0.25, 0.00),
            (3, 1, 0.75, 0.75, 1.00),
            (2, 1, 0.75, 0.25, 0.20),
            (4, 1, 1.25, 0.75, 1.20),
        ],
        atom_style="atomic",
        with_images=True,
    )

    success = _verify_layer_shift_application(
        "buckled_mat",
        "hexagonal",
        base_path,
        stacked_path,
        {'xlo': 0.0, 'xhi': 2.0, 'ylo': 0.0, 'yhi': 2.0},
        [0.0, 0.5],
        [0.0, 0.5],
    )

    captured = caplog.text
    assert success is True
    assert "buckled_mat" in captured
    assert "shift=successful" in captured


def test_verify_layer_shift_application_ignores_layer_type_renumbering(
    tmp_path: Path,
    caplog,
) -> None:
    base_path = tmp_path / "base_types.lmp"
    stacked_path = tmp_path / "stacked_types.lmp"

    caplog.set_level(logging.INFO, logger="src.builders.components")

    _write_lammps_charge_file(
        base_path,
        xhi=2.0,
        yhi=2.0,
        atoms=[
            (1, 1, 0.25, 0.25, 0.00),
            (2, 2, 0.75, 0.25, 0.00),
        ],
        atom_style="atomic",
        with_images=True,
    )
    # Layer 2 uses different type ids (as in production after renumbering).
    _write_lammps_charge_file(
        stacked_path,
        xhi=2.0,
        yhi=2.0,
        atoms=[
            (1, 1, 0.25, 0.25, 0.00),
            (3, 3, 0.75, 0.75, 1.00),
            (2, 2, 0.75, 0.25, 0.00),
            (4, 4, 1.25, 0.75, 1.00),
        ],
        atom_style="atomic",
        with_images=True,
    )

    success = _verify_layer_shift_application(
        "renumbered_types_mat",
        "hexagonal",
        base_path,
        stacked_path,
        {'xlo': 0.0, 'xhi': 2.0, 'ylo': 0.0, 'yhi': 2.0},
        [0.0, 0.5],
        [0.0, 0.5],
    )

    captured = caplog.text
    assert success is True
    assert "renumbered_types_mat" in captured
    assert "shift=successful" in captured


def test_verify_hetero_layer_shift_application_passes(tmp_path: Path, caplog) -> None:
    src_a = tmp_path / "src_a.lmp"
    src_b = tmp_path / "src_b.lmp"
    stacked = tmp_path / "hetero_ok.lmp"

    caplog.set_level(logging.INFO, logger="src.builders.components")

    _write_lammps_charge_file(
        src_a,
        xhi=2.0,
        yhi=2.0,
        atoms=[
            (1, 1, 0.25, 0.25, 0.0),
            (2, 1, 0.75, 0.25, 0.0),
        ],
        atom_style="atomic",
        with_images=True,
    )
    _write_lammps_charge_file(
        src_b,
        xhi=2.0,
        yhi=2.0,
        atoms=[
            (1, 1, 0.20, 0.30, 0.0),
            (2, 1, 0.60, 0.30, 0.0),
            (3, 1, 1.00, 0.30, 0.0),
        ],
        atom_style="atomic",
        with_images=True,
    )
    _write_lammps_charge_file(
        stacked,
        xhi=2.0,
        yhi=2.0,
        atoms=[
            (1, 1, 0.25, 0.25, 0.00),
            (2, 1, 0.75, 0.25, 0.00),
            (3, 1, 0.70, 0.80, 1.00),
            (4, 1, 1.10, 0.80, 1.00),
            (5, 1, 1.50, 0.80, 1.00),
        ],
        atom_style="atomic",
        with_images=True,
    )

    success = _verify_hetero_layer_shift_application(
        material_names=["A", "B"],
        source_layer_paths=[src_a, src_b],
        stacked_path=stacked,
        dims={'xlo': 0.0, 'xhi': 2.0, 'ylo': 0.0, 'yhi': 2.0},
        layer_shifts_x=[0.0, 0.5],
        layer_shifts_y=[0.0, 0.5],
    )

    captured = caplog.text
    assert success is True
    assert "lattice=hetero" in captured
    assert "shift=successful" in captured


def test_verify_hetero_layer_shift_application_fails_when_unshifted(
    tmp_path: Path,
    caplog,
) -> None:
    src_a = tmp_path / "src_a_bad.lmp"
    src_b = tmp_path / "src_b_bad.lmp"
    stacked = tmp_path / "hetero_bad.lmp"

    caplog.set_level(logging.WARNING, logger="src.builders.components")

    _write_lammps_charge_file(
        src_a,
        xhi=2.0,
        yhi=2.0,
        atoms=[
            (1, 1, 0.25, 0.25, 0.0),
            (2, 1, 0.75, 0.25, 0.0),
        ],
        atom_style="atomic",
        with_images=True,
    )
    _write_lammps_charge_file(
        src_b,
        xhi=2.0,
        yhi=2.0,
        atoms=[
            (1, 1, 0.20, 0.30, 0.0),
            (2, 1, 0.60, 0.30, 0.0),
            (3, 1, 1.00, 0.30, 0.0),
        ],
        atom_style="atomic",
        with_images=True,
    )
    # Second layer is intentionally not shifted.
    _write_lammps_charge_file(
        stacked,
        xhi=2.0,
        yhi=2.0,
        atoms=[
            (1, 1, 0.25, 0.25, 0.00),
            (2, 1, 0.75, 0.25, 0.00),
            (3, 1, 0.20, 0.30, 1.00),
            (4, 1, 0.60, 0.30, 1.00),
            (5, 1, 1.00, 0.30, 1.00),
        ],
        atom_style="atomic",
        with_images=True,
    )

    success = _verify_hetero_layer_shift_application(
        material_names=["A", "B"],
        source_layer_paths=[src_a, src_b],
        stacked_path=stacked,
        dims={'xlo': 0.0, 'xhi': 2.0, 'ylo': 0.0, 'yhi': 2.0},
        layer_shifts_x=[0.0, 0.5],
        layer_shifts_y=[0.0, 0.5],
    )

    captured = caplog.text
    assert success is False
    assert "lattice=hetero" in captured
    assert "shift=failed" in captured


class _FakeTemplate:
    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path

    def render(self, _context) -> str:
        return "\n".join([
            "clear",
            "read_data base add append shift 0 0 0 group layer_1",
            "read_data base add append shift 0 0 1.0 group layer_2",
            "displace_atoms layer_2 move 0.0 0.5 0 units box",
            f"write_data {self.output_path}",
        ])


class _FakeEnvironment:
    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path

    def get_template(self, _name: str) -> _FakeTemplate:
        return _FakeTemplate(self.output_path)


class _FakeLammps:
    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path
        self.displaced = False

    def command(self, cmd: str) -> None:
        if cmd.startswith("displace_atoms layer_2"):
            self.displaced = True
        elif cmd.startswith("write_data "):
            self.output_path.write_text("LAMMPS data file\n", encoding="utf-8")

    def close(self) -> None:
        return None


def _run_live_shift_check_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog,
    after_layer_2: list[list[float]],
) -> str:
    caplog.set_level(logging.INFO, logger="src.builders.components")
    output_path = tmp_path / "stacked_live.lmp"
    base_layer_path = tmp_path / "base_live.lmp"
    base_layer_path.write_text("LAMMPS data file\n", encoding="utf-8")

    fake_lmp = _FakeLammps(output_path)
    fake_pm = MagicMock()
    fake_pm.types = [1]
    fake_pm.register_component.return_value = None
    fake_pm.add_self_interaction.return_value = None
    fake_pm.add_interlayer_interaction.return_value = None
    fake_pm.is_sheet_lj.return_value = False
    fake_pm.write_file.return_value = None

    before_layer_2 = [[0.25, 0.25], [0.75, 0.25]]

    def _fake_extract(_lmp, group_name: str):
        if group_name != "layer_2":
            raise AssertionError(f"Unexpected group {group_name}")
        if fake_lmp.displaced:
            return after_layer_2
        return before_layer_2

    monkeypatch.setattr("src.builders.components.PotentialManager", lambda _settings: fake_pm)
    monkeypatch.setattr("src.builders.components.Environment", lambda **_kwargs: _FakeEnvironment(output_path))
    monkeypatch.setattr("src.builders.components._create_lammps_instance", lambda: fake_lmp)
    monkeypatch.setattr("src.builders.components._extract_lammps_group_xy", _fake_extract)

    config = MagicMock()
    config.pot_type = "sw"
    config.mat = "live_shift_mat"

    settings = MagicMock()

    stack_multilayer_sheet(
        base_layer_path=base_layer_path,
        config=config,
        output_path=output_path,
        box_dims={'xlo': 0.0, 'xhi': 2.0, 'ylo': 0.0, 'yhi': 2.0},
        n_layers=2,
        types_per_layer=1,
        pot_counts={'X': 1},
        supercell_dims={'xlo': 0.0, 'xhi': 2.0, 'ylo': 0.0, 'yhi': 1.5},
        lat_c=1.0,
        settings=settings,
        lattice_system='hexagonal',
    )

    return caplog.text


def test_stack_multilayer_sheet_live_shift_check_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog,
) -> None:
    captured = _run_live_shift_check_test(
        tmp_path,
        monkeypatch,
        caplog,
        after_layer_2=[[0.25, 0.75], [0.75, 0.75]],
    )

    assert "live_shift_mat" in captured
    assert "shift=successful" in captured


def test_stack_multilayer_sheet_live_shift_check_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog,
) -> None:
    captured = _run_live_shift_check_test(
        tmp_path,
        monkeypatch,
        caplog,
        after_layer_2=[[0.25, 0.25], [0.75, 0.25]],
    )

    assert "live_shift_mat" in captured
    assert "shift=failed" in captured