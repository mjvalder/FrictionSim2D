"""Playing one trajectory: an ovito viewport, a frame bar and visibility filters.

Frames are read on demand from the dump file by
:class:`~frictionsim2d.run.trajectories.DumpReader` (ovito only for layouts it
does not parse), filtered by :class:`TrajectoryFilter`, and handed to a display
pipeline through a :class:`StaticSource`, the same update path the build
preview uses -- replacing the source is what makes ovito re-render, and it
keeps the camera where the user put it.

The viewport draws a **private** ``ovito.Scene``. ``Pipeline.add_to_scene`` would
put the trajectory into the global scene, which the build preview's viewport
also draws.

ovito is imported inside functions only, so importing this module never loads it.
"""
# pylint: disable=import-outside-toplevel  # ovito is imported lazily

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton,
                               QSizePolicy, QSlider, QSpinBox, QSplitter, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from ...run.trajectories import DumpFormatError, DumpFrame, DumpReader, Trajectory, TypeMap
from ..preview.assemble import AssembledSystem, build_data_collection
from ..preview.viewport import (COLOUR_BY_COMPONENT, COLOUR_BY_TYPE, COLOUR_MODES,
                                _COMPONENT_COLOURS, _ELEMENT_COLOURS, _install_data,
                                distinct_colour)
from ..style import CAPTION, WARNING
from .model import LayerKey, TrajectoryFilter

logger = logging.getLogger(__name__)

__all__ = ['OvitoFrameSource', 'TrajectoryViewer', 'open_frames']

_ROLE = Qt.UserRole


class OvitoFrameSource:
    """Frames of a dump, read by ovito: the fallback for dump layouts
    :class:`DumpReader` does not parse. ovito scans the whole file on open."""

    def __init__(self, path: Path) -> None:
        from ovito.io import import_file
        self.path = Path(path)
        self._pipeline = import_file(str(path))

    @property
    def num_frames(self) -> int:
        return int(self._pipeline.source.num_frames)

    def read(self, index: int) -> DumpFrame:
        data = self._pipeline.compute(index)
        particles = data.particles
        positions = np.asarray(particles['Position'], dtype=float).copy()
        count = len(positions)
        types = (np.asarray(particles['Particle Type'], dtype=int).copy()
                 if 'Particle Type' in particles else np.ones(count, dtype=int))
        ids = (np.asarray(particles['Particle Identifier'], dtype=int).copy()
               if 'Particle Identifier' in particles else np.arange(1, count + 1))
        cell = None
        if data.cell is not None:
            matrix = np.asarray(data.cell[...], dtype=float)
            lo = matrix[:, 3]
            hi = lo + np.diag(matrix[:, :3])
            cell = (float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]),
                    float(lo[2]), float(hi[2]))
        timestep = data.attributes.get('Timestep')
        return DumpFrame(types=types, ids=ids, positions=positions, cell=cell,
                         timestep=int(timestep) if timestep is not None else None)


def open_frames(path: Path, progress=None, should_stop=None):
    """A frame source for ``path``: :class:`DumpReader`, indexed, or ovito when
    the reader cannot parse the layout. Safe to call off the GUI thread as long
    as it returns a :class:`DumpReader` (the ovito fallback is not).

    Raises:
        DumpFormatError: The file holds no complete frame.
        OSError: The file cannot be read.
    """
    reader = DumpReader(path)
    reader.index(progress=progress, should_stop=should_stop)
    if reader.num_frames == 0:
        raise DumpFormatError(f"{Path(path).name} holds no complete frame")
    try:
        reader.read(0)
    except DumpFormatError:
        return None          # the caller falls back to OvitoFrameSource on its own thread
    return reader


def _open_on_this_thread(path: Path):
    source = open_frames(path)
    return source if source is not None else OvitoFrameSource(path)


SourceFactory = Callable[[Path], object]

#: Passed as ``source`` when the background open found a layout only ovito reads.
OPEN_WITH_OVITO = object()


class TrajectoryViewer(QWidget):  # pylint: disable=too-many-instance-attributes
    """Play one trajectory and hide parts of it."""

    def __init__(self, parent: Optional[QWidget] = None,
                 source_factory: SourceFactory = _open_on_this_thread) -> None:
        super().__init__(parent)
        self._source_factory = source_factory
        self._source = None
        self.trajectory: Optional[Trajectory] = None
        self.filter: Optional[TrajectoryFilter] = None
        self.frame: Optional[DumpFrame] = None
        self.frame_index = 0
        self._scene = None
        self._viewport = None
        self._widget: Optional[QWidget] = None
        self._pipeline = None
        self._frame_on_next_display = True
        self._syncing_tree = False

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._advance)

        # ---- the view and the frame bar --------------------------------
        view_column = QWidget(self)
        view_layout = QVBoxLayout(view_column)
        view_layout.setContentsMargins(0, 0, 0, 0)
        self._view_container = QVBoxLayout()
        view_layout.addLayout(self._view_container, 1)
        self.placeholder = QLabel('Pick a trajectory on the left to play it.', self)
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder.setStyleSheet(CAPTION + ' padding: 40px;')
        self._view_container.addWidget(self.placeholder, 1)
        view_layout.addLayout(self._build_frame_bar())
        self.status = QLabel('', self)
        self.status.setWordWrap(True)
        self.status.setStyleSheet(WARNING)
        self.status.hide()
        view_layout.addWidget(self.status)
        self.legend = QLabel('', self)
        self.legend.setWordWrap(True)
        self.legend.setTextFormat(Qt.RichText)
        view_layout.addWidget(self.legend)

        # ---- the controls ----------------------------------------------
        controls = QWidget(self)
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        colour_row = QHBoxLayout()
        colour_row.addWidget(QLabel('Colour:', self))
        self.colour_mode = QComboBox(self)
        self.colour_mode.addItems(COLOUR_MODES)
        self.colour_mode.currentTextChanged.connect(lambda _: self.redraw())
        colour_row.addWidget(self.colour_mode, 1)
        controls_layout.addLayout(colour_row)
        self.show_box = QCheckBox('Show the simulation box', self)
        self.show_box.setChecked(True)
        self.show_box.toggled.connect(lambda _: self.redraw())
        controls_layout.addWidget(self.show_box)
        camera_row = QHBoxLayout()
        for label, direction in (('Top', 'top'), ('Front', 'front'), ('Side', 'side'),
                                 ('Persp.', 'perspective')):
            button = QPushButton(label, self)
            button.setToolTip(f'{label} view, fitted')
            button.clicked.connect(lambda _=False, d=direction: self.set_camera(d))
            camera_row.addWidget(button)
        controls_layout.addLayout(camera_row)

        controls_layout.addWidget(QLabel('Show:', self))
        presets = QHBoxLayout()
        self.preset_buttons: Dict[str, QPushButton] = {}
        for label, tip in (('All', 'Show every atom'),
                           ('Sheet only', 'Hide the tip and the substrate'),
                           ('Hide tip', 'Hide the tip'),
                           ('Interface', 'Only the two bodies either side of the sliding '
                                         'interface: tip and top sheet layer, or the two '
                                         'highest sheet layers')):
            button = QPushButton(label, self)
            button.setToolTip(tip)
            button.clicked.connect(lambda _=False, name=label: self.apply_preset(name))
            presets.addWidget(button)
            self.preset_buttons[label] = button
        controls_layout.addLayout(presets)

        self.tree = QTreeWidget(self)
        self.tree.setHeaderHidden(True)
        self.tree.itemChanged.connect(self._on_item_changed)
        controls_layout.addWidget(self.tree, 1)

        splitter = QSplitter(Qt.Horizontal, self)
        splitter.addWidget(view_column)
        splitter.addWidget(controls)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)

        self._set_frame_controls_enabled(False)
        # Eager, as in the preview: adding a GL widget to an already-shown
        # window makes X11 unmap and remap it.
        try:
            self._ensure_widget()
        except Exception:  # pylint: disable=broad-except
            logger.exception("Could not create the trajectory viewport; using the placeholder")

    def _build_frame_bar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.back_button = QPushButton('◀', self)
        self.back_button.setToolTip('Previous frame')
        self.back_button.clicked.connect(lambda: self.step(-1))
        self.play_button = QPushButton('Play', self)
        self.play_button.setCheckable(True)
        self.play_button.toggled.connect(self.set_playing)
        self.forward_button = QPushButton('▶', self)
        self.forward_button.setToolTip('Next frame')
        self.forward_button.clicked.connect(lambda: self.step(1))
        self.slider = QSlider(Qt.Horizontal, self)
        self.slider.valueChanged.connect(self.show_frame)
        self.fps = QSpinBox(self)
        self.fps.setRange(1, 30)
        self.fps.setValue(5)
        self.fps.setSuffix(' fps')
        self.fps.setToolTip('Playback speed')
        self.fps.valueChanged.connect(self._apply_fps)
        self.frame_label = QLabel('', self)
        for widget in (self.back_button, self.play_button, self.forward_button):
            row.addWidget(widget)
        row.addWidget(self.slider, 1)
        row.addWidget(self.fps)
        row.addWidget(self.frame_label)
        return row

    # ------------------------------------------------------------- loading

    def load(self, trajectory: Trajectory, tmap: TypeMap, source=None) -> bool:
        """Open a trajectory. Returns False, with the reason shown, if it cannot be read.

        Args:
            trajectory: What to play.
            tmap: Its run level's type map.
            source: A frame source already opened (e.g. indexed in the
                background); without one the viewer opens the file itself.

        Within one run level the hidden components, layers and elements carry
        over to the next trajectory; a different run starts with everything shown.
        """
        self.set_playing(False)
        same_run = (self.trajectory is not None
                    and self.trajectory.level_dir == trajectory.level_dir)
        try:
            if source is None:
                source = self._source_factory(trajectory.path)
            elif source is OPEN_WITH_OVITO:
                source = OvitoFrameSource(trajectory.path)
            frame0 = source.read(0)
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Could not open %s", trajectory.path)
            self.show_error(f"Could not read {trajectory.path.name}: {exc}")
            return False

        previous = self.filter
        self._source = source
        self.trajectory = trajectory
        self.filter = TrajectoryFilter(tmap, frame0.types, frame0.ids, frame0.positions)
        if same_run and previous is not None:
            self.filter.hidden_components = set(previous.hidden_components)
            self.filter.hidden_elements = set(previous.hidden_elements)
            self.filter.hidden_layers = set(previous.hidden_layers)
        else:
            self._frame_on_next_display = True
        self.frame = frame0
        self.frame_index = 0
        self.status.hide()
        self._rebuild_tree()

        count = max(int(getattr(source, 'num_frames', 1)), 1)
        self.slider.blockSignals(True)
        self.slider.setRange(0, count - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._set_frame_controls_enabled(count > 1)
        self.redraw()
        return True

    def clear(self) -> None:
        """Show nothing."""
        self.set_playing(False)
        self._source = None
        self.trajectory = None
        self.filter = None
        self.frame = None
        self.tree.clear()
        self.legend.setText('')
        self.frame_label.setText('')
        self._set_frame_controls_enabled(False)
        self._teardown_pipeline()
        if self._widget is not None:
            self._widget.hide()
        self.placeholder.setText('Pick a trajectory on the left to play it.')
        self.placeholder.show()

    # -------------------------------------------------------------- frames

    def show_frame(self, index: int) -> None:
        """Read and display frame ``index``."""
        if self._source is None:
            return
        try:
            self.frame = self._source.read(int(index))
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Could not read frame %s of %s", index,
                             self.trajectory.path if self.trajectory else '?')
            self.set_playing(False)
            self.status.setText(f"Could not read frame {index}: {exc}. The file may be "
                                "truncated, e.g. by a run still writing it.")
            self.status.show()
            return
        self.frame_index = int(index)
        if self.slider.value() != index:
            self.slider.blockSignals(True)
            self.slider.setValue(int(index))
            self.slider.blockSignals(False)
        self.redraw()

    def step(self, delta: int) -> None:
        if self._source is None:
            return
        target = self.frame_index + delta
        if self.slider.minimum() <= target <= self.slider.maximum():
            self.show_frame(target)

    def set_playing(self, playing: bool) -> None:
        if playing and self._source is not None and self.slider.maximum() > 0:
            self._apply_fps()
            self._timer.start()
        else:
            self._timer.stop()
            playing = False
        if self.play_button.isChecked() != playing:
            self.play_button.blockSignals(True)
            self.play_button.setChecked(playing)
            self.play_button.blockSignals(False)
        self.play_button.setText('Pause' if playing else 'Play')

    def _advance(self) -> None:
        nxt = self.frame_index + 1
        self.show_frame(0 if nxt > self.slider.maximum() else nxt)

    def _apply_fps(self) -> None:
        self._timer.setInterval(int(1000 / max(self.fps.value(), 1)))

    def _set_frame_controls_enabled(self, enabled: bool) -> None:
        for widget in (self.back_button, self.play_button, self.forward_button,
                       self.slider, self.fps):
            widget.setEnabled(enabled)

    # ----------------------------------------------------------- filtering

    def apply_preset(self, name: str) -> None:
        """``All``, ``Sheet only``, ``Hide tip`` or ``Interface``."""
        if self.filter is None:
            return
        {'All': self.filter.show_all, 'Sheet only': self.filter.sheet_only,
         'Hide tip': self.filter.hide_tip,
         'Interface': self.filter.interface_only}[name]()
        self._sync_tree()
        self.redraw()

    def _rebuild_tree(self) -> None:
        self._syncing_tree = True
        try:
            self.tree.clear()
            flt = self.filter
            if flt is None:
                return
            components = QTreeWidgetItem(self.tree, ['Components'])
            for component in flt.components:
                item = QTreeWidgetItem(components, [component])
                item.setData(0, _ROLE, ('component', component))
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                for number in flt.layers.get(component, []):
                    child = QTreeWidgetItem(item, [f'Layer {number}'])
                    child.setData(0, _ROLE, ('layer', (component, number)))
                    child.setFlags(child.flags() | Qt.ItemIsUserCheckable)
            elements = QTreeWidgetItem(self.tree, ['Elements'])
            for element in flt.elements:
                item = QTreeWidgetItem(elements, [element])
                item.setData(0, _ROLE, ('element', element))
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            self.tree.expandAll()
        finally:
            self._syncing_tree = False
        self._sync_tree()

    def _tree_items(self):
        stack = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while stack:
            item = stack.pop()
            yield item
            stack.extend(item.child(i) for i in range(item.childCount()))

    def _sync_tree(self) -> None:
        """Set every check box from the filter."""
        flt = self.filter
        if flt is None:
            return
        self._syncing_tree = True
        try:
            for item in self._tree_items():
                role = item.data(0, _ROLE)
                if not role:
                    continue
                kind, value = role
                hidden = {'component': flt.hidden_components,
                          'element': flt.hidden_elements,
                          'layer': flt.hidden_layers}[kind]
                key = tuple(value) if kind == 'layer' else value
                item.setCheckState(0, Qt.Unchecked if key in hidden else Qt.Checked)
        finally:
            self._syncing_tree = False

    def _on_item_changed(self, item: QTreeWidgetItem, _column: int) -> None:
        if self._syncing_tree or self.filter is None:
            return
        role = item.data(0, _ROLE)
        if not role:
            return
        kind, value = role
        visible = item.checkState(0) == Qt.Checked
        if kind == 'component':
            self.filter.set_component(value, visible)
        elif kind == 'element':
            self.filter.set_element(value, visible)
        else:
            key: LayerKey = tuple(value)  # type: ignore[assignment]
            self.filter.set_layer(key, visible)
        self.redraw()

    def set_visible(self, kind: str, value, visible: bool) -> None:
        """Tick or untick one filter box, as a click would."""
        for item in self._tree_items():
            role = item.data(0, _ROLE)
            if not role or role[0] != kind:
                continue
            if (tuple(role[1]) if kind == 'layer' else role[1]) == value:
                item.setCheckState(0, Qt.Checked if visible else Qt.Unchecked)
                return
        raise KeyError(f"no {kind} {value!r}")

    # ------------------------------------------------------------- display

    def visible_system(self) -> Optional[AssembledSystem]:
        """The current frame's shown atoms, as the display receives them."""
        if self.frame is None or self.filter is None:
            return None
        frame = self.frame
        mask = self.filter.visible_mask(frame.types, frame.ids)
        legend = self._legend_names(np.unique(frame.types))
        return AssembledSystem(
            positions=frame.positions[mask], type_ids=frame.types[mask],
            group_ids=np.zeros(int(mask.sum()), dtype=int),
            cell=frame.cell if self.show_box.isChecked() else None,
            legend=legend)

    def _legend_names(self, present) -> Dict[int, str]:
        flt = self.filter
        assert flt is not None
        names = {}
        for type_id in sorted({int(t) for t in present} | set(flt.tmap.types)):
            info = flt.tmap.types.get(type_id)
            names[type_id] = info.element if info is not None else str(type_id)
        return names

    def colour_map(self, legend: Dict[int, str]) -> Dict[int, tuple]:
        """Colour per type for the selected mode."""
        mode = self.colour_mode.currentText()
        flt = self.filter
        colours = {}
        for index, type_id in enumerate(sorted(legend)):
            if mode == COLOUR_BY_COMPONENT and flt is not None:
                info = flt.tmap.types.get(type_id)
                position = (flt.components.index(info.component)
                            if info is not None and info.component in flt.components
                            else len(flt.components))
                colours[type_id] = _COMPONENT_COLOURS[position % len(_COMPONENT_COLOURS)]
            elif mode == COLOUR_BY_TYPE:
                colours[type_id] = distinct_colour(index)
            else:
                colours[type_id] = _ELEMENT_COLOURS.get(
                    legend[type_id], _COMPONENT_COLOURS[type_id % len(_COMPONENT_COLOURS)])
        return colours

    def redraw(self) -> None:
        """Re-filter and re-display the current frame (camera kept)."""
        system = self.visible_system()
        if system is None:
            return
        self._update_labels(system)
        try:
            self._display(system)
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Failed to display the trajectory frame")
            self.show_error(f"Could not display the trajectory: {exc}")

    def _display(self, system: AssembledSystem) -> None:
        self._ensure_widget()
        data = build_data_collection(system, colours=self.colour_map(system.legend))
        if self._pipeline is None:
            from ovito.pipeline import Pipeline, StaticSource
            self._pipeline = Pipeline(source=StaticSource(data=data))
            self._scene.pipelines.append(self._pipeline)
        else:
            _install_data(self._pipeline, data)
        self.placeholder.hide()
        self._widget.show()
        if self._frame_on_next_display:
            self._frame_on_next_display = False
            self._viewport.zoom_all()
        self._widget.update()

    def _ensure_widget(self) -> None:
        if self._widget is not None:
            return
        import ovito
        import ovito.vis
        self._scene = ovito.Scene()
        self._viewport = ovito.vis.Viewport(type=ovito.vis.Viewport.Type.Perspective)
        self._viewport.scene = self._scene.scene_root
        self._viewport.camera_dir = (-2.0, 1.0, -0.6)
        self._widget = self._viewport.create_qt_widget(parent=self)
        self._widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._view_container.addWidget(self._widget, 1)
        self._widget.hide()

    def _teardown_pipeline(self) -> None:
        if self._pipeline is not None and self._scene is not None:
            try:
                self._scene.pipelines.remove(self._pipeline)
            except Exception:  # pylint: disable=broad-except
                logger.debug("pipeline already gone", exc_info=True)
        self._pipeline = None
        self._frame_on_next_display = True

    def set_camera(self, direction: str) -> None:
        """``top``, ``front``, ``side`` or ``perspective``, then fit."""
        if self._viewport is None:
            return
        import ovito.vis
        kinds = {'top': ovito.vis.Viewport.Type.Top, 'front': ovito.vis.Viewport.Type.Front,
                 'side': ovito.vis.Viewport.Type.Left}
        self._viewport.type = kinds.get(direction, ovito.vis.Viewport.Type.Perspective)
        if direction == 'perspective':
            self._viewport.camera_dir = (-2.0, 1.0, -0.6)
        self._viewport.zoom_all()
        if self._widget is not None:
            self._widget.update()

    # ----------------------------------------------------------- reporting

    def _update_labels(self, system: AssembledSystem) -> None:
        total = self._source.num_frames if self._source is not None else 1
        step = '' if self.frame is None or self.frame.timestep is None \
            else f"  ·  step {self.frame.timestep:,}"
        self.frame_label.setText(f"frame {self.frame_index + 1}/{total}{step}")

        counts: Dict[str, int] = {}
        for type_id in system.type_ids:
            element = system.legend.get(int(type_id), str(int(type_id)))
            counts[element] = counts.get(element, 0) + 1
        colours = self.colour_map(system.legend)
        by_element = {}
        for type_id, element in system.legend.items():
            by_element.setdefault(element, colours.get(type_id, (0, 0, 0)))
        parts = []
        for element, count in counts.items():
            r, g, b = by_element.get(element, (0, 0, 0))
            parts.append(f'<span style="color:#{int(r * 255):02x}{int(g * 255):02x}'
                         f'{int(b * 255):02x}">■</span>&nbsp;{element}&nbsp;({count:,})')
        self.legend.setText(f"{system.count:,} atoms shown  —  " + '  '.join(parts))

    def show_loading(self, name: str, fraction: Optional[float] = None) -> None:
        """Say a file is being opened; ``fraction`` is how far the indexing got."""
        self.set_playing(False)
        if self._widget is not None:
            self._widget.hide()
        done = '' if fraction is None else f" {int(round(fraction * 100))} %"
        self.placeholder.setText(f"Opening {name}…{done}")
        self.placeholder.show()

    def show_error(self, message: str) -> None:
        """Replace the view by ``message``."""
        self.set_playing(False)
        if self._widget is not None:
            self._widget.hide()
        self.placeholder.setText(message)
        self.placeholder.show()
