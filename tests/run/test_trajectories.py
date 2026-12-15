"""Finding a run's trajectories and mapping their atom types (run/trajectories.py)."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from frictionsim2d.run.trajectories import (
    assign_layers_by_position, discover_trajectories, find_simulation_roots,
    run_trajectories, type_map)

SNAPSHOT = Path(__file__).resolve().parents[1] / 'fixtures' / 'deck_snapshot'
AFM_RUN = 'afm/MoS2/100x_100y/sub_amorph-Si_tip_Si_r25/K300/pot_sw-mod_mos2_jiang3'
FLAKE_RUN = 'sheetonsheet/h-MoS2+flake-h-MoS2/24x_24y/K300/pot_sw-mod_mos2_jiang3'
HETERO_RUN = 'sheetonsheet/h-MoS2+h-WS2/12x_12y/K300/pot_sw-mod_mos2_jiang3'


def _package(tmp_path: Path, case: str, name: str = 'pkg') -> Path:
    """A copy of one snapshot case's simulation root, as a generated package."""
    root = tmp_path / name
    shutil.copytree(SNAPSHOT / case / 'sim', root)
    return root


def _dump(level: Path, name: str) -> Path:
    visuals = level / 'visuals'
    visuals.mkdir(parents=True, exist_ok=True)
    path = visuals / name
    path.write_text('ITEM: TIMESTEP\n0\n', encoding='utf-8')
    return path


# ------------------------------------------------------------------ listing

def test_afm_level_lists_system_first_then_by_load_angle_speed(tmp_path):
    level = _package(tmp_path, 'afm_config') / AFM_RUN / 'L1'
    for name in ('slide_f20_a0_s2.lammpstrj', 'slide_f10_a-30_s2.5.lammpstrj',
                 'slide_f10_a0_s2.lammpstrj', 'system.lammpstrj'):
        _dump(level, name)
    found = run_trajectories(level)
    assert [t.path.name for t in found] == [
        'system.lammpstrj', 'slide_f10_a-30_s2.5.lammpstrj',
        'slide_f10_a0_s2.lammpstrj', 'slide_f20_a0_s2.lammpstrj']
    negative = found[1]
    assert (negative.kind, negative.load_kind, negative.load, negative.angle,
            negative.speed) == ('slide', 'force', 10.0, -30.0, 2.5)
    assert negative.label == '10 nN, -30°, 2.5 m/s'
    assert found[0].kind == 'system' and found[0].load is None


def test_sheet_names_parse_as_pressure(tmp_path):
    run = _package(tmp_path, 'flake_slide_sw') / FLAKE_RUN
    _dump(run, 'slide_p1.5_a0_s2.lammpstrj')
    (traj,) = run_trajectories(run)
    assert (traj.load_kind, traj.load) == ('pressure', 1.5)
    assert traj.label == '1.5 GPa, 0°, 2 m/s'


def test_token_spelling_and_unknown_names(tmp_path):
    level = tmp_path / 'run'
    _dump(level, 'slide_f1p5_am30_s2.lammpstrj')
    _dump(level, 'custom.lammpstrj')
    by_name = {t.path.name: t for t in run_trajectories(level)}
    token = by_name['slide_f1p5_am30_s2.lammpstrj']
    assert (token.load, token.angle) == (1.5, -30.0)
    assert by_name['custom.lammpstrj'].kind == 'other'


def test_no_visuals_folder_means_no_trajectories(tmp_path):
    assert run_trajectories(tmp_path) == []


def test_simulation_roots_found_below_a_workspace(tmp_path):
    first = _package(tmp_path / 'ws', 'afm_config', 'gen_1')
    second = _package(tmp_path / 'ws', 'flake_slide_sw', 'gen_2')
    shutil.copytree(first, tmp_path / 'ws' / '.preview' / 'p1')   # hidden: skipped
    assert find_simulation_roots(tmp_path / 'ws') == [first, second]
    assert find_simulation_roots(first) == [first]


def test_discover_lists_only_runs_with_trajectories_unless_asked(tmp_path):
    root = _package(tmp_path / 'ws', 'afm_config')
    _dump(root / AFM_RUN / 'L2', 'system.lammpstrj')
    found = discover_trajectories(tmp_path / 'ws')
    assert [r.label for r in found] == [f'{AFM_RUN}/L2']
    assert found[0].simulation_root == root
    everything = discover_trajectories(tmp_path / 'ws', include_empty=True)
    assert [r.label.rsplit('/', 1)[-1] for r in everything] == ['L1', 'L2', 'L3']


# ----------------------------------------------------------------- type map

def test_afm_type_map_names_components_elements_and_layers():
    tmap = type_map(SNAPSHOT / 'afm_config' / 'sim' / AFM_RUN / 'L2')
    assert tmap.components() == ['sub', 'tip', '2D']
    assert tmap.elements() == ['Si', 'Mo', 'S', 'Virtual atom']
    assert tmap.layers('2D') == [1, 2]
    assert tmap.types[7].component == '2D' and tmap.types[7].layer == 1
    assert tmap.types[10].element == 'S' and tmap.types[10].layer == 2
    assert tmap.types[1].layer is None and tmap.types[1].component == 'sub'
    assert tmap.types[11].component is None        # the virtual drive atom
    assert tmap.layers_by_position == ()


def test_flake_slide_flake_layers_come_from_position():
    tmap = type_map(SNAPSHOT / 'flake_slide_sw' / 'sim' / FLAKE_RUN)
    assert tmap.components() == ['2D', 'flake']
    assert tmap.layers('2D') == [1, 2]
    assert tmap.layers_by_position == ('flake',)


def test_hetero_sheets_layers_come_from_position():
    tmap = type_map(SNAPSHOT / 'sheet_hetero_twist' / 'sim' / HETERO_RUN)
    assert tmap.components() == ['sheet_1', 'sheet_2']
    assert tmap.elements() == ['Mo', 'S', 'W', 'Virtual atom']
    assert tmap.layers_by_position == ('sheet_1', 'sheet_2')


def test_missing_settings_gives_an_empty_map(tmp_path):
    tmap = type_map(tmp_path)
    assert tmap.types == {} and tmap.components() == []


# ------------------------------------------------------- layers by position

def test_layers_by_position_split_on_the_vdw_gap():
    # Two MoS2 layers: S-Mo-S at 1.56 A spacing, S-S gap ~3.0 A between layers.
    z = [3.12, 0.0, 1.56, 6.18, 7.74, 9.30]
    assert assign_layers_by_position(z).tolist() == [1, 1, 1, 2, 2, 2]


@pytest.mark.parametrize('z, expected', [
    ([], []),
    ([5.0], [1]),
    ([0.0, 3.35, 6.7], [1, 2, 3]),            # graphite
])
def test_layers_by_position_edge_cases(z, expected):
    assert assign_layers_by_position(np.array(z)).tolist() == expected


# ------------------------------------------------------------- dump reader

from frictionsim2d.run.trajectories import DumpFormatError, DumpReader  # noqa: E402


def _frame_text(step, rows, columns='id type xs ys zs', bounds=('0 10', '0 20', '-5 15'),
                box='pp pp ff'):
    return '\n'.join(['ITEM: TIMESTEP', str(step), 'ITEM: NUMBER OF ATOMS', str(len(rows)),
                      f'ITEM: BOX BOUNDS {box}', *bounds, f'ITEM: ATOMS {columns}',
                      *rows]) + '\n'


def _reader(tmp_path, text, name='d.lammpstrj'):
    path = tmp_path / name
    path.write_text(text, encoding='utf-8')
    reader = DumpReader(path)
    reader.index()
    return reader


def test_reader_scaled_columns_and_unsorted_ids(tmp_path):
    rows = ['3 2 0.5 0.5 0.5', '1 1 0.1 0.1 0.25']
    reader = _reader(tmp_path, _frame_text(0, rows) + _frame_text(100, rows))
    assert reader.num_frames == 2
    frame = reader.read(1)
    assert frame.timestep == 100
    assert frame.ids.tolist() == [3, 1] and frame.types.tolist() == [2, 1]
    assert np.allclose(frame.positions, [[5, 10, 5], [1, 2, 0]])
    assert frame.cell == (0.0, 10.0, 0.0, 20.0, -5.0, 15.0)


def test_reader_unscaled_and_triclinic(tmp_path):
    plain = _reader(tmp_path, _frame_text(0, ['1 1 1.5 2.5 3.5'], columns='id type x y z'))
    assert np.allclose(plain.read(0).positions, [[1.5, 2.5, 3.5]])
    # xy tilt 2: bounds hold xlo_bound/xhi_bound; x = xlo + xs*lx + ys*xy.
    tri = _reader(tmp_path, _frame_text(0, ['1 1 0.5 0.5 0.5'],
                                        bounds=('0 12 2', '0 10 0', '0 10 0'),
                                        box='xy xz yz pp pp pp'), 'tri.lammpstrj')
    frame = tri.read(0)
    assert frame.cell[:2] == (0.0, 10.0)
    assert np.allclose(frame.positions, [[0 + 5 + 1, 5, 5]])


def test_reader_drops_a_cut_short_last_frame(tmp_path):
    rows = ['1 1 0.1 0.1 0.1', '2 1 0.2 0.2 0.2']
    text = _frame_text(0, rows) + _frame_text(10, rows)
    reader = _reader(tmp_path, text + _frame_text(20, rows)[:-20])
    assert reader.num_frames == 2
    assert _reader(tmp_path, '', 'empty.lammpstrj').num_frames == 0


def test_reader_rejects_dumps_without_positions(tmp_path):
    reader = DumpReader(tmp_path / 'v.lammpstrj')
    (tmp_path / 'v.lammpstrj').write_text(
        _frame_text(0, ['1 1 0.1'], columns='id type vx'), encoding='utf-8')
    reader.offsets = [0]
    with pytest.raises(DumpFormatError, match='no position columns'):
        reader.read(0)


def test_reader_reports_progress_and_can_be_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(DumpReader, 'PROGRESS_STEP', 10)
    rows = ['1 1 0.1 0.1 0.1']
    path = tmp_path / 'p.lammpstrj'
    path.write_text(''.join(_frame_text(s, rows) for s in range(5)), encoding='utf-8')
    seen = []
    assert DumpReader(path).index(progress=lambda done, total: seen.append((done, total))) == 5
    assert seen[-1][0] == seen[-1][1] == path.stat().st_size
    assert DumpReader(path).index(should_stop=lambda: True) == 0


def test_reader_matches_ovito(tmp_path):
    ovito_io = pytest.importorskip('ovito.io')
    rows = ['2 1 0.3 0.6 0.9', '1 2 0.1 0.2 0.25']
    reader = _reader(tmp_path, _frame_text(0, rows) + _frame_text(5, rows))
    data = ovito_io.import_file(str(reader.path)).compute(1)
    order = np.argsort(np.asarray(data.particles['Particle Identifier']))
    ours = reader.read(1)
    assert np.allclose(np.asarray(data.particles['Position'])[order],
                       ours.positions[np.argsort(ours.ids)])


def test_simulation_root_of_a_run_folder(tmp_path):
    from frictionsim2d.run.trajectories import simulation_root_of  # pylint: disable=import-outside-toplevel
    root = _package(tmp_path / 'ws', 'afm_config')
    assert simulation_root_of(root / AFM_RUN / 'L2') == root
    assert simulation_root_of(root / AFM_RUN / 'L2' / 'visuals' / 'x.lammpstrj') == root
    assert simulation_root_of(tmp_path / 'ws') is None
