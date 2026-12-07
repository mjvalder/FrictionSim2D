"""The Runs tab: every run's trajectories under a folder, and a player for them.

Finding runs and naming their trajectories is :mod:`frictionsim2d.run.trajectories`
(shared with ``FrictionSim2D postprocess trajectories``); this pane only lists
what it returns and hands the chosen file to :class:`TrajectoryViewer`.

The tree is filled on first show and on Refresh, never at construction, so the
app starts without walking the workspace. A chosen file is indexed on a worker
thread (:func:`open_frames` is a byte search plus no Qt or ovito), so a large dump
does not freeze the window; choosing another file meanwhile abandons the scan.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QSplitter, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from ...run.trajectories import (Trajectory, TypeMap, discover_trajectories,
                                 simulation_root_of, type_map)
from ..style import CAPTION
from .viewer import OPEN_WITH_OVITO, TrajectoryViewer, open_frames

__all__ = ['RunsPane']

_ROLE = Qt.UserRole


class _OpenSignals(QObject):
    """Carries a background open's result back to the GUI thread."""

    progress = Signal(object, float)        # trajectory, fraction indexed
    done = Signal(object, object, object)   # trajectory, source, error text or None


class _OpenJob(QRunnable):
    """Index one dump off the GUI thread."""

    def __init__(self, trajectory: Trajectory, signals: _OpenSignals, is_current) -> None:
        super().__init__()
        self.trajectory = trajectory
        self.signals = signals
        self.is_current = is_current

    def run(self) -> None:  # pylint: disable=missing-function-docstring
        traj = self.trajectory
        try:
            source = open_frames(
                traj.path,
                progress=lambda done, total: self.signals.progress.emit(
                    traj, done / total if total else 1.0),
                should_stop=lambda: not self.is_current(traj))
        except Exception as exc:  # pylint: disable=broad-except
            self.signals.done.emit(traj, None, str(exc))
            return
        self.signals.done.emit(traj, OPEN_WITH_OVITO if source is None else source, None)


class RunsPane(QWidget):
    """Browse runs below a root folder and play their trajectories."""

    def __init__(self, root: Path, parent: Optional[QWidget] = None,
                 viewer: Optional[TrajectoryViewer] = None) -> None:
        super().__init__(parent)
        self.root = Path(root)
        self._listed = False
        self._type_maps: Dict[Path, TypeMap] = {}
        self._pending: Optional[Trajectory] = None
        self._signals = _OpenSignals(self)
        self._signals.progress.connect(self._on_open_progress)
        self._signals.done.connect(self._on_opened)

        self.root_edit = QLineEdit(str(self.root), self)
        self.root_edit.setReadOnly(True)
        self.root_edit.setToolTip('Runs are found in every simulation package below this folder')
        choose = QPushButton('Choose…', self)
        choose.clicked.connect(self._choose_root)
        self.refresh_button = QPushButton('Refresh', self)
        self.refresh_button.clicked.connect(self.refresh)
        root_row = QHBoxLayout()
        root_row.addWidget(QLabel('Folder:', self))
        root_row.addWidget(self.root_edit, 1)
        root_row.addWidget(choose)
        root_row.addWidget(self.refresh_button)

        self.run_tree = QTreeWidget(self)
        self.run_tree.setHeaderLabels(['Run / trajectory', 'Size'])
        self.run_tree.itemSelectionChanged.connect(self._on_selection)
        self.summary = QLabel('', self)
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet(CAPTION)

        left = QWidget(self)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.run_tree, 1)
        left_layout.addWidget(self.summary)

        self.viewer = viewer or TrajectoryViewer(self)
        splitter = QSplitter(Qt.Horizontal, self)
        splitter.addWidget(left)
        splitter.addWidget(self.viewer)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)

        layout = QVBoxLayout(self)
        layout.addLayout(root_row)
        layout.addWidget(splitter, 1)

    # --------------------------------------------------------------- root

    def set_root(self, root: Path) -> None:
        """Look for runs under ``root`` instead; re-listed now if already shown."""
        self.root = Path(root)
        self.root_edit.setText(str(self.root))
        self._type_maps.clear()
        self.viewer.clear()
        if self._listed:
            self.refresh()

    def _choose_root(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, 'Folder with simulation runs',
                                                  str(self.root))
        if chosen:
            self.set_root(Path(chosen))
            self.refresh()

    def showEvent(self, event) -> None:  # pylint: disable=invalid-name  # Qt override
        super().showEvent(event)
        if not self._listed:
            self.refresh()

    # ------------------------------------------------------------ listing

    def refresh(self) -> None:
        """Re-walk the root folder."""
        self._listed = True
        self.run_tree.clear()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            runs = discover_trajectories(self.root) if self.root.is_dir() else []
        finally:
            QApplication.restoreOverrideCursor()
        for run in runs:
            item = QTreeWidgetItem(self.run_tree, [f"{run.simulation_root.name}/{run.label}", ''])
            item.setToolTip(0, str(run.locator.run_dir))
            item.setData(0, _ROLE, run.locator.run_dir)
            for traj in run.trajectories:
                child = QTreeWidgetItem(item, [traj.label, f"{traj.size / 1e6:,.1f} MB"])
                child.setData(0, _ROLE, traj)
                child.setToolTip(0, str(traj.path))
                child.setTextAlignment(1, Qt.AlignRight)
        self.run_tree.expandAll()
        self.run_tree.resizeColumnToContents(1)
        count = sum(len(r.trajectories) for r in runs)
        self.summary.setText(
            f"{count} trajectories in {len(runs)} runs." if runs else
            "No trajectories under this folder. Runs write them to visuals/ when the "
            "output dump settings are on (Settings › Output).")

    # ------------------------------------------------------- jump to a run

    def _point_at(self, folder: Path) -> None:
        """Make sure ``folder`` is listed: keep the root if it is inside it,
        else list its simulation root."""
        folder = Path(folder).resolve()
        root = self.root.resolve()
        if folder != root and root not in folder.parents:
            self.set_root(simulation_root_of(folder) or folder)
        self.refresh()

    def show_run(self, run_dir: Path) -> bool:
        """List and play ``run_dir``'s first trajectory (the Database tab's link).

        Returns False, with the reason in the summary line, when the run has none.
        """
        run_dir = Path(run_dir)
        self._point_at(run_dir)
        for i in range(self.run_tree.topLevelItemCount()):
            item = self.run_tree.topLevelItem(i)
            listed = item.data(0, _ROLE)
            if listed is not None and Path(listed).resolve() == run_dir.resolve():
                self.run_tree.scrollToItem(item)
                if item.childCount():
                    self.run_tree.setCurrentItem(item.child(0))
                    return True
        self.summary.setText(
            f"{run_dir} has no trajectories: it has not been run on this machine, or "
            "visuals/ was not copied back. Copy them back, then press Refresh.")
        return False

    def show_package(self, simulation_root: Path) -> int:
        """List one generated package's runs (the Builder tab's link).

        Returns how many of its runs have trajectories.
        """
        simulation_root = Path(simulation_root).resolve()
        self._point_at(simulation_root)
        found = 0
        first = None
        for i in range(self.run_tree.topLevelItemCount()):
            item = self.run_tree.topLevelItem(i)
            listed = item.data(0, _ROLE)
            if listed is not None and simulation_root in Path(listed).resolve().parents:
                found += 1
                first = first or item
        if first is not None:
            self.run_tree.scrollToItem(first)
        else:
            self.summary.setText(
                f"No trajectories in {simulation_root.name} yet. Run it (or copy visuals/ "
                "back from the HPC), then press Refresh.")
        return found

    def trajectory_items(self):
        """Every trajectory row, in tree order."""
        for i in range(self.run_tree.topLevelItemCount()):
            run = self.run_tree.topLevelItem(i)
            for j in range(run.childCount()):
                yield run.child(j)

    # ------------------------------------------------------------ playing

    def _on_selection(self) -> None:
        items = self.run_tree.selectedItems()
        traj = items[0].data(0, _ROLE) if items else None
        if isinstance(traj, Trajectory):
            self.open(traj)

    @property
    def loading(self) -> bool:
        """True while a chosen file is still being indexed."""
        return self._pending is not None

    def _type_map(self, level: Path) -> TypeMap:
        if level not in self._type_maps:
            self._type_maps[level] = type_map(level)
        return self._type_maps[level]

    def open(self, trajectory: Trajectory, wait: bool = False) -> bool:
        """Play ``trajectory`` in the viewer.

        Indexes the file on a worker thread and returns at once (True), unless
        ``wait``, which opens it here and returns whether it could be read.
        """
        self._pending = trajectory
        if wait:
            self._pending = None
            return self.viewer.load(trajectory, self._type_map(trajectory.level_dir))
        self.viewer.show_loading(trajectory.path.name)
        QThreadPool.globalInstance().start(
            _OpenJob(trajectory, self._signals, lambda traj: traj is self._pending))
        return True

    def _on_open_progress(self, trajectory: Trajectory, fraction: float) -> None:
        if trajectory is self._pending:
            self.viewer.show_loading(trajectory.path.name, fraction)

    def _on_opened(self, trajectory: Trajectory, source, error) -> None:
        if trajectory is not self._pending:
            return                       # superseded by a later choice
        self._pending = None
        if error is not None:
            self.viewer.show_error(f"Could not read {trajectory.path.name}: {error}")
            return
        self.viewer.load(trajectory, self._type_map(trajectory.level_dir), source=source)
