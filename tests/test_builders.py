from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.builders import AFMSimulation as ExportedAFMSimulation
from src.builders.afm import AFMSimulation
from src.builders import SheetOnSheetSimulation as ExportedSheetOnSheetSimulation
from src.builders import components
from src.builders import components as exported_components
from src.core.config import SheetConfig
from src.core.config import AFMSimulationConfig, load_settings


@pytest.fixture
def temp_dir(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def mock_atomsk() -> MagicMock:
    return MagicMock(name="atomsk")


@pytest.fixture
def afm_config(temp_dir: Path) -> AFMSimulationConfig:
    pot_path = temp_dir / "dummy.sw"
    cif_path = temp_dir / "dummy.cif"
    pot_path.write_text("# dummy potential\n", encoding="utf-8")
    cif_path.write_text("# dummy cif\n", encoding="utf-8")

    data = {
        'general': {'temp': 300.0, 'force': 10.0, 'scan_speed': 2.0},
        'tip': {
            'mat': 'Si', 'pot_type': 'sw', 'pot_path': str(pot_path),
            'cif_path': str(cif_path), 'r': 10.0, 'dspring': 0.0, 's': 1.0,
        },
        'sub': {
            'mat': 'Si', 'pot_type': 'sw', 'pot_path': str(pot_path),
            'cif_path': str(cif_path), 'thickness': 10.0,
        },
        '2D': {
            'mat': 'h-MoS2', 'pot_type': 'sw', 'pot_path': str(pot_path),
            'cif_path': str(cif_path), 'x': 50.0, 'y': 50.0, 'layers': [1],
        },
        'lj_override': {},
        'settings': load_settings().model_dump(),
    }
    return AFMSimulationConfig(**data)


@patch("src.builders.components.run_lammps_commands")
def test_component_build_tip(mock_lmp, afm_config, mock_atomsk, temp_dir):
    """Tip builder returns expected path/radius and invokes LAMMPS commands."""
    settings = afm_config.settings

    def _mock_create_base_slab(*_args, **kwargs):
        kwargs['output_path'].write_text("# mock lammps data\n", encoding="utf-8")

    with patch("src.builders.components.get_material_path", return_value=Path("mock.cif")), \
         patch("src.builders.components._create_base_slab", side_effect=_mock_create_base_slab), \
         patch("src.builders.components.get_model_dimensions", return_value={'xhi': 20.0, 'xlo': 0.0, 'yhi': 20.0, 'ylo': 0.0}):
        path, radius = components.build_tip(afm_config.tip, temp_dir, settings)

    assert radius == 10.0
    assert path == temp_dir / "tip.lmp"
    mock_lmp.assert_called()


def test_build_sheet_copies_base_when_multilayer_stacking_disabled(tmp_path: Path) -> None:
    """build_sheet should return an existing file when stacking is disabled."""
    base_path = tmp_path / "base.lmp"
    base_path.write_text("atoms\n", encoding="utf-8")
    build_dir = tmp_path / "build"
    build_dir.mkdir(parents=True)

    fake_dims = {'xlo': 0.0, 'xhi': 10.0, 'ylo': 0.0, 'yhi': 10.0, 'zlo': 0.0, 'zhi': 5.0}
    fake_config = MagicMock()
    fake_config.mat = "MoS2"
    fake_config.layers = [1, 2]
    fake_config.lat_c = 3.0
    fake_config.x = 10.0
    fake_config.y = 10.0
    fake_config.cif_path = "dummy.cif"
    fake_config.pot_path = "dummy.sw"
    fake_config.pot_type = "sw"

    components._MONOLAYER_CACHE.clear()
    with patch("src.builders.components.get_material_path", side_effect=lambda p: Path(p)), \
         patch("src.builders.components.build_monolayer", return_value=(base_path, fake_dims, {}, 1, fake_dims)), \
         patch("src.builders.components.stack_multilayer_sheet") as mock_stack:
        out_path, out_dims, out_lat_c = components.build_sheet(
            fake_config,
            build_dir=build_dir,
            stack_if_multi=False,
        )

    assert not mock_stack.called
    assert out_path.exists()
    assert out_path.read_text(encoding="utf-8") == "atoms\n"
    assert out_dims == fake_dims
    assert out_lat_c == 3.0


def test_build_sheet_reuses_monolayer_for_layer_variants(tmp_path: Path) -> None:
    """L1/L2 variants with same material dimensions should reuse one monolayer build."""
    base_path = tmp_path / "base_cached.lmp"
    base_path.write_text("atoms\n", encoding="utf-8")
    build_dir = tmp_path / "build"
    build_dir.mkdir(parents=True)

    fake_dims = {'xlo': 0.0, 'xhi': 10.0, 'ylo': 0.0, 'yhi': 10.0, 'zlo': 0.0, 'zhi': 5.0}
    fake_cfg = MagicMock()
    fake_cfg.mat = "MoS2"
    fake_cfg.layers = [1, 2]
    fake_cfg.lat_c = 3.0
    fake_cfg.x = 10.0
    fake_cfg.y = 10.0
    fake_cfg.cif_path = "dummy.cif"
    fake_cfg.pot_path = "dummy.sw"
    fake_cfg.pot_type = "sw"

    components._MONOLAYER_CACHE.clear()
    with patch("src.builders.components.get_material_path", side_effect=lambda p: Path(p)), \
         patch("src.builders.components.build_monolayer", return_value=(base_path, fake_dims, {}, 1, fake_dims)) as mock_mono:
        components.build_sheet(fake_cfg, atomsk=MagicMock(), build_dir=build_dir, stack_if_multi=False, n_layers_override=1)
        components.build_sheet(fake_cfg, atomsk=MagicMock(), build_dir=build_dir, stack_if_multi=False, n_layers_override=2)

    assert mock_mono.call_count == 1


def test_builders_package_exports():
    """Package-level builder exports should preserve the public API."""
    assert ExportedAFMSimulation is AFMSimulation
    assert ExportedSheetOnSheetSimulation.__name__ == "SheetOnSheetSimulation"
    assert exported_components is components


def test_afm_builder_structure(afm_config, mock_atomsk, temp_dir):
    """AFM builder orchestrates component generation for one-layer config."""
    with patch("src.builders.components.build_tip", return_value=(Path("tip.lmp"), 10.0)), \
         patch("src.builders.components.build_substrate", return_value=Path("sub.lmp")), \
         patch("src.builders.components.build_sheet", return_value=(Path("sheet.lmp"), {'xlo': 0, 'xhi': 10, 'ylo': 0, 'yhi': 10, 'zlo': 0, 'zhi': 10}, 3.0)), \
            patch("src.builders.components.apply_langevin_regions"), \
         patch("src.builders.afm.AFMSimulation._init_provenance"), \
         patch("src.builders.afm.AFMSimulation._generate_potentials", return_value=MagicMock()), \
         patch("src.builders.afm.AFMSimulation._calculate_z_positions"), \
         patch("src.builders.afm.AFMSimulation.write_inputs"), \
         patch("src.builders.afm.AFMSimulation._generate_hpc_scripts"):

        builder = AFMSimulation(afm_config, output_dir=str(temp_dir))
        builder.atomsk = mock_atomsk
        builder.build()

        assert 1 in builder.output_dir_layer
        assert builder.output_dir_layer[1].exists()
        assert (builder.output_dir_layer[1] / "lammps").exists()


def test_build_multimaterial_stack_delegates_to_build_hetero_stack(tmp_path: Path) -> None:
    """Multi-material build_multimaterial_stack should route to build_hetero_stack."""
    settings = load_settings()
    build_dir = tmp_path / "build"
    build_dir.mkdir(parents=True)

    for file_name in ("h-MoS2.cif", "h-WS2.cif", "h-MoS2.sw", "h-WS2.sw"):
        (tmp_path / file_name).write_text("placeholder\n", encoding="utf-8")

    cfg1 = SheetConfig(
        mat="h-MoS2",
        cif_path=str(tmp_path / "h-MoS2.cif"),
        x=80, y=80, layers=[2],
        pot_path=str(tmp_path / "h-MoS2.sw"),
        pot_type="sw", stack_type="AB",
    )
    cfg2 = SheetConfig(
        mat="h-WS2",
        cif_path=str(tmp_path / "h-WS2.cif"),
        x=80, y=80, layers=[1],
        pot_path=str(tmp_path / "h-WS2.sw"),
        pot_type="sw", stack_type="AB",
    )

    output_path = build_dir / "h-MoS2_2_h-WS2_1_stacked_3.lmp"
    output_path.write_text("# stacked\n", encoding="utf-8")
    fake_dims = {'xlo': 0.0, 'xhi': 80.0, 'ylo': 0.0, 'yhi': 80.0, 'zlo': -10.0, 'zhi': 25.0}
    fake_specs = [
        {'name': 'sheet_1', 'n_layers': 1, 'n_types': 12, 'lat_c': 6.5, 'config': cfg1},
        {'name': 'sheet_2', 'n_layers': 1, 'n_types': 12, 'lat_c': 6.5, 'config': cfg1},
        {'name': 'sheet_3', 'n_layers': 1, 'n_types': 12, 'lat_c': 6.5, 'config': cfg2},
    ]

    with patch("src.builders.components.build_hetero_stack",
               return_value=(output_path, fake_dims, fake_specs)) as mock_hetero:
        merged, dims, layer_specs = components.build_multimaterial_stack(
            [cfg1, cfg2],
            atomsk=MagicMock(),
            build_dir=build_dir,
            settings=settings,
            stacking="AB",
        )

    mock_hetero.assert_called_once()
    assert merged == output_path
    assert dims == fake_dims
    assert [s['n_layers'] for s in layer_specs] == [1, 1, 1]


def test_build_hetero_stack_layer_specs_per_physical_layer(tmp_path: Path) -> None:
    """build_hetero_stack must return one layer_spec per physical layer."""
    settings = load_settings()
    build_dir = tmp_path / "build"
    build_dir.mkdir(parents=True)

    for fn in ("h-MoS2.cif", "h-WS2.cif", "h-MoS2.sw", "h-WS2.sw"):
        (tmp_path / fn).write_text("placeholder\n", encoding="utf-8")

    cfg1 = SheetConfig(
        mat="h-MoS2", cif_path=str(tmp_path / "h-MoS2.cif"),
        x=80, y=80, layers=[2],
        pot_path=str(tmp_path / "h-MoS2.sw"), pot_type="sw",
    )
    cfg2 = SheetConfig(
        mat="h-WS2", cif_path=str(tmp_path / "h-WS2.cif"),
        x=80, y=80, layers=[1],
        pot_path=str(tmp_path / "h-WS2.sw"), pot_type="sw",
    )

    mono_content = (
        "LAMMPS data file\n\n  12  atoms\n  12  atom types\n\n"
        "  0.0 80.0 xlo xhi\n  0.0 80.0 ylo yhi\n  0.0 20.0 zlo zhi\n\n"
        "Masses\n\n"
        + "".join(f"{i} {95.95 if i <= 4 else 32.06}  #{'Mo' if i <= 4 else 'S'}\n" for i in range(1, 13))
        + "\nAtoms # atomic\n\n"
        + "".join(f"{i} {(i-1)%4+1} {(i-1)*2.0:.1f} {(i-1)*2.0:.1f} 10.0\n" for i in range(1, 13))
    )
    # Use distinct temp paths so the second material's mock doesn't hit a deleted file
    mono_path_a = tmp_path / "mono_a.lmp"
    mono_path_b = tmp_path / "mono_b.lmp"
    mono_path_a.write_text(mono_content, encoding="utf-8")
    mono_path_b.write_text(mono_content, encoding="utf-8")

    output_path = build_dir / "h-MoS2_2_h-WS2_1_stacked_3.lmp"
    output_path.write_text("# stacked\n", encoding="utf-8")
    fake_dims_out = {'xlo': 0.0, 'xhi': 80.0, 'ylo': 0.0, 'yhi': 80.0, 'zlo': -10.0, 'zhi': 30.0}
    fake_dims = {'xlo': 0.0, 'xhi': 80.0, 'ylo': 0.0, 'yhi': 80.0, 'zlo': 0.0, 'zhi': 20.0}

    with patch("src.builders.components.build_monolayer",
               side_effect=[
                   (mono_path_a, fake_dims, {'Mo': 4, 'S': 8}, 12, {}),
                   (mono_path_b, fake_dims, {'W': 4, 'S': 8}, 12, {}),
               ]), \
         patch("src.builders.components.get_num_atom_types", return_value=12), \
         patch("src.builders.components._get_lmp_atom_extents",
               return_value={'xlo': 0, 'xhi': 80, 'ylo': 0, 'yhi': 80, 'zlo': 8.0, 'zhi': 12.0}), \
         patch("src.builders.components._scan_hetero_registry_shift",
               return_value=np.array([1.0, 2.0])), \
         patch("src.builders.components.run_lammps_commands"), \
         patch("src.builders.components.get_model_dimensions", return_value=fake_dims_out), \
         patch("src.builders.components.cifread",
               return_value={'elements': ['Mo', 'S'], 'lattice_system_2d': 'hexagonal',
                             'lat_a': 3.18, 'lat_b': 3.18, 'ang_g': 90.0, 'elem_comp': {'Mo': 1, 'S': 2}}), \
         patch("src.core.lattice_matching.find_coincidence_lattice_from_cif", return_value=None):        merged, dims, layer_specs = components.build_hetero_stack(
            [cfg1, cfg2],
            atomsk=MagicMock(),
            build_dir=build_dir,
            settings=settings,
        )

    assert len(layer_specs) == 3
    assert [s['n_layers'] for s in layer_specs] == [1, 1, 1]
    assert [s['n_types'] for s in layer_specs] == [12, 12, 12]
    assert [s['source_material'] for s in layer_specs] == ['h-MoS2', 'h-MoS2', 'h-WS2']
    assert [s['source_layer'] for s in layer_specs] == [1, 2, 1]
    assert merged == output_path


def test_build_hetero_stack_strips_pair_coeffs_from_output(tmp_path: Path) -> None:
    """Hetero stack output should be geometry-only (no Pair Coeffs section)."""
    settings = load_settings()
    build_dir = tmp_path / "build"
    build_dir.mkdir(parents=True)

    for fn in ("h-MoS2.cif", "h-WS2.cif", "h-MoS2.sw", "h-WS2.sw"):
        (tmp_path / fn).write_text("placeholder\n", encoding="utf-8")

    cfg1 = SheetConfig(
        mat="h-MoS2", cif_path=str(tmp_path / "h-MoS2.cif"),
        x=80, y=80, layers=[1],
        pot_path=str(tmp_path / "h-MoS2.sw"), pot_type="sw",
    )
    cfg2 = SheetConfig(
        mat="h-WS2", cif_path=str(tmp_path / "h-WS2.cif"),
        x=80, y=80, layers=[1],
        pot_path=str(tmp_path / "h-WS2.sw"), pot_type="sw",
    )

    mono_content = (
        "LAMMPS data file\n\n"
        "2 atoms\n"
        "2 atom types\n\n"
        "0.0 10.0 xlo xhi\n"
        "0.0 10.0 ylo yhi\n"
        "0.0 10.0 zlo zhi\n\n"
        "Masses\n\n"
        "1 95.95\n"
        "2 32.06\n\n"
        "Atoms # atomic\n\n"
        "1 1 1.0 1.0 1.0\n"
        "2 2 2.0 2.0 1.0\n"
    )
    mono_path_a = tmp_path / "mono_a.lmp"
    mono_path_b = tmp_path / "mono_b.lmp"
    mono_path_a.write_text(mono_content, encoding="utf-8")
    mono_path_b.write_text(mono_content, encoding="utf-8")

    output_path = build_dir / "h-MoS2_1_h-WS2_1_stacked_2.lmp"
    # Simulate LAMMPS output containing Pair Coeffs.
    output_path.write_text(
        "LAMMPS data file\n\n"
        "4 atoms\n"
        "4 atom types\n\n"
        "0.0 10.0 xlo xhi\n"
        "0.0 10.0 ylo yhi\n"
        "0.0 20.0 zlo zhi\n\n"
        "Pair Coeffs\n\n"
        "1 0.0 3.0\n"
        "2 0.0 3.0\n\n"
        "Masses\n\n"
        "1 95.95\n"
        "2 32.06\n"
        "3 183.84\n"
        "4 32.06\n\n"
        "Atoms # atomic\n\n"
        "1 1 1.0 1.0 1.0\n"
        "2 2 2.0 2.0 1.0\n"
        "3 3 1.0 1.0 7.0\n"
        "4 4 2.0 2.0 7.0\n",
        encoding="utf-8",
    )

    fake_dims_out = {'xlo': 0.0, 'xhi': 10.0, 'ylo': 0.0, 'yhi': 10.0, 'zlo': 0.0, 'zhi': 20.0}
    fake_dims = {'xlo': 0.0, 'xhi': 10.0, 'ylo': 0.0, 'yhi': 10.0, 'zlo': 0.0, 'zhi': 10.0}

    with patch("src.builders.components.build_monolayer",
               side_effect=[
                   (mono_path_a, fake_dims, {'Mo': 1, 'S': 1}, 2, {}),
                   (mono_path_b, fake_dims, {'W': 1, 'S': 1}, 2, {}),
               ]), \
         patch("src.builders.components.get_num_atom_types", return_value=2), \
         patch("src.builders.components._get_lmp_atom_extents",
               return_value={'xlo': 0, 'xhi': 10, 'ylo': 0, 'yhi': 10, 'zlo': 1.0, 'zhi': 2.0}), \
         patch("src.builders.components._scan_hetero_registry_shift",
               return_value=np.array([0.0, 0.0])), \
         patch("src.builders.components.run_lammps_commands"), \
         patch("src.builders.components.get_model_dimensions", return_value=fake_dims_out), \
         patch("src.builders.components.cifread",
               return_value={'elements': ['Mo', 'S'], 'lattice_system_2d': 'hexagonal',
                             'lat_a': 3.18, 'lat_b': 3.18, 'ang_g': 90.0, 'elem_comp': {'Mo': 1, 'S': 2}}), \
         patch("src.core.lattice_matching.find_coincidence_lattice_from_cif", return_value=None):
        components.build_hetero_stack([cfg1, cfg2], atomsk=MagicMock(), build_dir=build_dir, settings=settings)

    contents = output_path.read_text(encoding="utf-8")
    assert "Pair Coeffs" not in contents





def test_build_monolayer_avoids_atomsk_convert_orthogonalize_duplicate(tmp_path: Path) -> None:
    """build_monolayer should not call Atomsk for convert/orthogonalize/duplicate."""
    cif_path = tmp_path / "sheet.cif"
    pot_path = tmp_path / "sheet.sw"
    cif_path.write_text("data", encoding="utf-8")
    pot_path.write_text("data", encoding="utf-8")

    config = MagicMock()
    config.mat = "h-MoS2"
    config.cif_path = str(cif_path)
    config.pot_path = str(pot_path)
    config.pot_type = "sw"
    config.x = 50.0
    config.y = 50.0

    dims = {'xlo': 0.0, 'xhi': 10.0, 'ylo': 0.0, 'yhi': 10.0, 'zlo': 0.0, 'zhi': 5.0}
    def _touch_output(*args, **kwargs):
        out = Path(args[1])
        out.write_text("LAMMPS\n", encoding="utf-8")

    with patch("src.builders.components.get_material_path", side_effect=[cif_path, pot_path]), \
         patch("src.builders.components.cifread", return_value={'elements': ['Mo', 'S']}), \
         patch("src.builders.components.get_potential_element_order", return_value=(['Mo', 'S'], {'Mo': 1, 'S': 1})), \
         patch("src.builders.components.check_potential_cif_compatibility", return_value=1), \
         patch("src.builders.components.get_num_atom_types", return_value=2), \
         patch("src.builders.components._write_cif_as_lammps_atomic", side_effect=_touch_output) as mock_convert, \
         patch("src.builders.components._orthogonalize_lammps_data", side_effect=_touch_output) as mock_ortho, \
         patch("src.builders.components._duplicate_lammps_data", side_effect=_touch_output) as mock_dup, \
         patch("src.builders.components.get_model_dimensions", return_value=dims), \
         patch("src.builders.components.shift_atoms_to_z_zero"), \
         patch("src.builders.components.shutil.copy", side_effect=lambda src, dst: Path(dst).write_text(Path(src).read_text(encoding="utf-8"), encoding="utf-8")):
        out_path, out_dims, _, _, _ = components.build_monolayer(config)
        assert out_dims == dims
        mock_convert.assert_called_once()
        mock_ortho.assert_called_once()
        assert mock_dup.call_count == 1


def test_create_orthogonal_slab_avoids_atomsk_cli(tmp_path: Path) -> None:
    """create_orthogonal_slab should use helper path without Atomsk CLI calls."""
    cif_path = tmp_path / "cell.cif"
    out_path = tmp_path / "out.lmp"
    cif_path.write_text("data", encoding="utf-8")

    dims = {'xlo': 0.0, 'xhi': 20.0, 'ylo': 0.0, 'yhi': 20.0, 'zlo': 0.0, 'zhi': 5.0}
    atomsk = MagicMock()

    def _touch_output(*args, **kwargs):
        out = Path(args[1])
        out.write_text("LAMMPS\n", encoding="utf-8")

    with patch("src.builders.components.cifread", return_value={'elements': ['Mo', 'S']}), \
         patch("src.builders.components._write_cif_as_lammps_atomic", side_effect=_touch_output) as mock_convert, \
         patch("src.builders.components._duplicate_lammps_data", side_effect=_touch_output) as mock_dup, \
         patch("src.builders.components._orthogonalize_lammps_data", side_effect=_touch_output) as mock_ortho, \
         patch("src.builders.components.get_model_dimensions", return_value=dims), \
         patch("src.builders.components.shutil.copy", side_effect=lambda src, dst: Path(dst).write_text(Path(src).read_text(encoding="utf-8"), encoding="utf-8")):
        _, out_dims, duplication = components.create_orthogonal_slab(
            cif_path=cif_path,
            output_path=out_path,
            target_x=20.0,
            target_y=20.0,
            target_z=5.0,
            atomsk=atomsk,
        )

    assert out_path.exists()
    assert out_dims == dims
    assert duplication == [1, 1, 1]
    mock_convert.assert_called_once()
    mock_ortho.assert_called_once()
    assert mock_dup.call_count == 1
    atomsk.create_slab.assert_not_called()
    atomsk.duplicate.assert_not_called()