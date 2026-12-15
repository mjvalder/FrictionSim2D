"""Ways into the Runs tab: the Builder's Show runs, the Database's Show trajectories."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip('ovito')
pytest.importorskip('PySide6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from frictionsim2d.gui.db_worker import _run_dir  # noqa: E402
from frictionsim2d.gui.trajectory.pane import RunsPane  # noqa: E402
from frictionsim2d.gui.widgets.database.pane import DatabasePane  # noqa: E402
from frictionsim2d.gui.workspace import Workspace  # noqa: E402
from tests.gui.test_gui_trajectory_viewer import _wait, _write_dump  # noqa: E402

SNAPSHOT = Path(__file__).resolve().parents[1] / 'fixtures' / 'deck_snapshot'
AFM_RUN = 'afm/MoS2/100x_100y/sub_amorph-Si_tip_Si_r25/K300/pot_sw-mod_mos2_jiang3'


@pytest.fixture(scope='module', name='qt_app')
def _qt_app():
    yield QApplication.instance() or QApplication([])


def _package(parent: Path, name: str = 'gen_1', dumps: bool = True) -> Path:
    root = parent / name
    shutil.copytree(SNAPSHOT / 'afm_config' / 'sim', root)
    if dumps:
        _write_dump(root / AFM_RUN / 'L2' / 'visuals' / 'system.lammpstrj')
    return root


# ------------------------------------------------------------------ Runs pane

def test_show_run_plays_that_runs_first_trajectory(qt_app, tmp_path):
    package = _package(tmp_path / 'elsewhere')
    pane = RunsPane(tmp_path / 'ws')                 # the run is outside this root
    assert pane.show_run(package / AFM_RUN / 'L2')
    assert pane.root == package
    _wait(pane)
    assert pane.viewer.trajectory.path.name == 'system.lammpstrj'

    assert not pane.show_run(package / AFM_RUN / 'L1')
    assert 'has no trajectories' in pane.summary.text()


def test_show_package_lists_it_or_says_it_has_not_run(qt_app, tmp_path):
    ws = tmp_path / 'ws'
    ran = _package(ws, 'gen_1')
    fresh = _package(ws, 'gen_2', dumps=False)
    pane = RunsPane(ws)
    assert pane.show_package(ran) == 1
    assert pane.root == ws                            # inside the root: kept
    assert pane.show_package(fresh) == 0
    assert 'No trajectories in gen_2 yet' in pane.summary.text()


# ------------------------------------------------------------- Database pane

def test_run_dir_comes_from_the_calcjobs_remote_folder():
    remote = SimpleNamespace(get_remote_path=lambda: '/data/runs/afm/x/L1')
    point = SimpleNamespace(creator=SimpleNamespace(inputs=SimpleNamespace(remote_folder=remote)))
    assert _run_dir(point) == '/data/runs/afm/x/L1'
    assert _run_dir(SimpleNamespace(creator=None)) is None


def test_database_button_needs_the_run_folder_on_this_machine(qt_app, tmp_path):
    pane = DatabasePane()
    assert not pane.trajectories_button.isEnabled()
    pane.show_detail({'run_dir': str(tmp_path / 'gone')})
    assert not pane.trajectories_button.isEnabled()
    assert 'not on this machine' in pane.trajectories_button.toolTip()

    asked = []
    pane.trajectories_requested.connect(asked.append)
    pane.show_detail({'run_dir': str(tmp_path)})
    assert pane.trajectories_button.isEnabled()
    assert ('imported from', str(tmp_path)) in pane.detail.rows()
    pane.trajectories_button.click()
    assert asked == [tmp_path]


# --------------------------------------------------------------- MainWindow

@pytest.fixture(name='window')
def _window(qt_app, tmp_path):
    del qt_app
    from frictionsim2d.gui.app import MainWindow  # pylint: disable=import-outside-toplevel
    window = MainWindow(Workspace.open(tmp_path / 'ws'))
    yield window
    window.document.dirty = False
    window.settings_document.dirty = False
    window.close()


def test_show_runs_opens_the_last_generated_package(window, tmp_path, monkeypatch):
    assert not window.show_runs_button.isEnabled()
    package = _package(tmp_path / 'ws')
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: None)
    window._on_generated({'created': ['a'], 'simulation_root': str(package)})  # pylint: disable=protected-access
    assert window.show_runs_button.isEnabled()
    window.show_runs_button.click()
    assert window.top_tabs.currentWidget() is window.runs_page
    assert len(list(window.runs_pane.trajectory_items())) == 1


def test_database_show_trajectories_switches_to_the_runs_tab(window, tmp_path):
    package = _package(tmp_path / 'ws')
    window.database_pane.trajectories_requested.emit(package / AFM_RUN / 'L2')
    assert window.top_tabs.currentWidget() is window.runs_page
    _wait(window.runs_pane)
    assert window.runs_pane.viewer.trajectory is not None
