"""The Runs tab and its trajectory player, with real ovito and offscreen Qt."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

pytest.importorskip('ovito')
pytest.importorskip('PySide6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from frictionsim2d.gui.trajectory.pane import RunsPane  # noqa: E402
from frictionsim2d.gui.trajectory.viewer import TrajectoryViewer  # noqa: E402
from frictionsim2d.run.trajectories import run_trajectories, type_map  # noqa: E402

SNAPSHOT = Path(__file__).resolve().parents[1] / 'fixtures' / 'deck_snapshot'
AFM_RUN = 'afm/MoS2/100x_100y/sub_amorph-Si_tip_Si_r25/K300/pot_sw-mod_mos2_jiang3'

#: One atom per AFM bilayer type (afm_config L2): 1-3 sub, 4-6 tip,
#: 7/9 layer 1 Mo/S, 8/10 layer 2 Mo/S. Heights in Å inside a 0..100 box.
_TYPES = [1, 2, 3, 4, 5, 6, 7, 9, 8, 10]
_Z = [2.0, 4.0, 6.0, 40.0, 42.0, 44.0, 15.0, 16.5, 21.0, 22.5]


@pytest.fixture(scope='module', name='qt_app')
def _qt_app():
    yield QApplication.instance() or QApplication([])


def _write_dump(path: Path, frames: int = 3, truncate_last: bool = False) -> Path:
    """An ``atom``-style dump of the ten atoms above; ids written in reverse order."""
    lines = []
    for frame in range(frames):
        lines += ['ITEM: TIMESTEP', str(frame * 1000), 'ITEM: NUMBER OF ATOMS', str(len(_TYPES)),
                  'ITEM: BOX BOUNDS pp pp ff', '0 100', '0 100', '0 100',
                  'ITEM: ATOMS id type xs ys zs']
        rows = [f"{i + 1} {t} {0.1 + 0.01 * frame} 0.5 {z / 100}"
                for i, (t, z) in enumerate(zip(_TYPES, _Z))]
        lines += list(reversed(rows))
    if truncate_last:
        lines = lines[:-4]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def _workspace(tmp_path: Path) -> Path:
    """A workspace with one generated AFM package and dumps in L2 and L3."""
    pkg = tmp_path / 'ws' / 'gen_1'
    shutil.copytree(SNAPSHOT / 'afm_config' / 'sim', pkg)
    _write_dump(pkg / AFM_RUN / 'L2' / 'visuals' / 'system.lammpstrj')
    _write_dump(pkg / AFM_RUN / 'L2' / 'visuals' / 'slide_f10_a0_s2.lammpstrj')
    _write_dump(pkg / AFM_RUN / 'L3' / 'visuals' / 'system.lammpstrj')
    return tmp_path / 'ws'


def _wait(pane: RunsPane, timeout_s: float = 20.0) -> None:
    """Let a background open finish and deliver its result."""
    import time  # pylint: disable=import-outside-toplevel
    deadline = time.monotonic() + timeout_s
    while pane.loading and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    assert not pane.loading, 'background open did not finish'


def _play(pane: RunsPane, trajectory) -> None:
    pane.open(trajectory)
    _wait(pane)


def _shown_types(viewer: TrajectoryViewer):
    return sorted(viewer.visible_system().type_ids.tolist())


def test_pane_lists_runs_and_plays_a_trajectory(qt_app, tmp_path):
    pane = RunsPane(_workspace(tmp_path))
    pane.refresh()
    rows = [item.text(0) for item in pane.trajectory_items()]
    assert rows == ['system (approach and indent)', '10 nN, 0°, 2 m/s',
                    'system (approach and indent)']
    assert '3 trajectories in 2 runs' in pane.summary.text()

    first = next(pane.trajectory_items())
    pane.run_tree.setCurrentItem(first)                 # selecting plays it
    assert pane.loading and 'Opening system.lammpstrj' in pane.viewer.placeholder.text()
    _wait(pane)
    viewer = pane.viewer
    assert viewer.trajectory is first.data(0, Qt.UserRole)
    assert viewer.slider.maximum() == 2
    assert viewer.frame_label.text() == 'frame 1/3  ·  step 0'
    viewer.step(1)
    assert viewer.frame_label.text() == 'frame 2/3  ·  step 1,000'
    assert _shown_types(viewer) == sorted(_TYPES)
    assert '10 atoms shown' in viewer.legend.text()


def test_component_layer_and_element_boxes_hide_atoms(qt_app, tmp_path):
    pane = RunsPane(_workspace(tmp_path))
    pane.refresh()
    _play(pane, next(pane.trajectory_items()).data(0, Qt.UserRole))
    viewer = pane.viewer

    viewer.set_visible('component', 'tip', False)
    assert not {4, 5, 6} & set(_shown_types(viewer))
    viewer.set_visible('layer', ('2D', 2), False)
    viewer.set_visible('element', 'S', False)
    assert _shown_types(viewer) == [1, 2, 3, 7]

    viewer.apply_preset('All')
    assert _shown_types(viewer) == sorted(_TYPES)
    viewer.apply_preset('Interface')           # tip + top sheet layer
    assert _shown_types(viewer) == [4, 5, 6, 8, 10]
    tip_box = next(i for i in viewer._tree_items()  # pylint: disable=protected-access
                   if i.text(0) == 'tip')
    sub_box = next(i for i in viewer._tree_items()  # pylint: disable=protected-access
                   if i.text(0) == 'sub')
    assert tip_box.checkState(0) == Qt.Checked and sub_box.checkState(0) == Qt.Unchecked


def test_hidden_parts_carry_over_within_a_run_but_not_to_another(qt_app, tmp_path):
    pane = RunsPane(_workspace(tmp_path))
    pane.refresh()
    system_l2, slide_l2, system_l3 = (i.data(0, Qt.UserRole) for i in pane.trajectory_items())
    _play(pane, system_l2)
    pane.viewer.set_visible('component', 'sub', False)
    _play(pane, slide_l2)
    assert pane.viewer.filter.hidden_components == {'sub'}
    _play(pane, system_l3)
    assert pane.viewer.filter.hidden_components == set()


def test_colour_modes_and_the_private_scene(qt_app, tmp_path):
    import ovito  # pylint: disable=import-outside-toplevel
    before = len(ovito.scene.pipelines)
    pane = RunsPane(_workspace(tmp_path))
    pane.refresh()
    _play(pane, next(pane.trajectory_items()).data(0, Qt.UserRole))
    viewer = pane.viewer
    colours = {}
    for mode in ('Element', 'Component', 'LAMMPS type'):
        viewer.colour_mode.setCurrentText(mode)
        colours[mode] = viewer.colour_map(viewer.visible_system().legend)
    assert colours['Element'][7] != colours['Element'][9]          # Mo vs S
    assert colours['Component'][7] == colours['Component'][9]      # both 2D
    # The trajectory is drawn in the viewer's own scene, never the global one
    # the build preview draws.
    assert len(ovito.scene.pipelines) == before
    assert viewer._pipeline is not None  # pylint: disable=protected-access


def test_a_truncated_last_frame_is_dropped(qt_app, tmp_path):
    """A run still writing its dump: ovito keeps only the complete frames."""
    level = tmp_path / 'run'
    _write_dump(level / 'visuals' / 'slide_f10_a0_s2.lammpstrj', frames=3, truncate_last=True)
    (traj,) = run_trajectories(level)
    viewer = TrajectoryViewer()
    assert viewer.load(traj, type_map(level))
    assert viewer.slider.maximum() == 1
    viewer.show_frame(1)
    assert viewer.status.isHidden()


def test_unreadable_files_and_frames_report_instead_of_crashing(qt_app, tmp_path):
    level = tmp_path / 'run'
    path = _write_dump(level / 'visuals' / 'system.lammpstrj')
    (traj,) = run_trajectories(level)
    path.unlink()
    viewer = TrajectoryViewer()
    assert viewer.load(traj, type_map(level)) is False
    assert 'Could not read system.lammpstrj' in viewer.placeholder.text()

    class _FailsOnFrameTwo:            # a read error after opening, e.g. a corrupt frame
        def __init__(self, path):
            from frictionsim2d.gui.trajectory.viewer import OvitoFrameSource  # pylint: disable=import-outside-toplevel
            self._real = OvitoFrameSource(path)
            self.num_frames = self._real.num_frames

        def read(self, index):
            if index == 2:
                raise OSError('bad frame')
            return self._real.read(index)

    _write_dump(path)
    viewer = TrajectoryViewer(source_factory=_FailsOnFrameTwo)
    assert viewer.load(traj, type_map(level))
    viewer.set_playing(True)
    viewer.show_frame(2)
    assert 'Could not read frame 2: bad frame' in viewer.status.text()
    assert not viewer.play_button.isChecked()
    assert viewer.frame_index == 0                  # still showing the last good frame


def test_workspace_switch_points_the_pane_at_the_new_root(qt_app, tmp_path):
    pane = RunsPane(tmp_path / 'empty')
    pane.refresh()
    assert 'No trajectories' in pane.summary.text()
    pane.set_root(_workspace(tmp_path))
    assert len(list(pane.trajectory_items())) == 3


def test_a_later_choice_supersedes_a_pending_open(qt_app, tmp_path):
    pane = RunsPane(_workspace(tmp_path))
    pane.refresh()
    first, second, _ = (i.data(0, Qt.UserRole) for i in pane.trajectory_items())
    pane.open(first)
    pane.open(second)          # chosen before the first finished indexing
    _wait(pane)
    assert pane.viewer.trajectory is second


def test_background_open_reports_an_unreadable_file(qt_app, tmp_path):
    pane = RunsPane(_workspace(tmp_path))
    pane.refresh()
    traj = next(pane.trajectory_items()).data(0, Qt.UserRole)
    traj.path.write_text('not a dump\n', encoding='utf-8')
    _play(pane, traj)
    assert 'Could not read system.lammpstrj' in pane.viewer.placeholder.text()
    assert pane.viewer.trajectory is None
