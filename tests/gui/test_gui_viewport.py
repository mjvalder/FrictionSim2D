"""The viewport must update in place, not tear down and rebuild.

Rebuilding on every Render lost the camera and any component visibility ticks
the user had set. These tests exercise the state logic in isolation -- the
pipeline layer (``_update_pipeline``, ``_ensure_widget``) is monkeypatched to a
no-op, so no GL widget is ever created.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip('PySide6')

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication  # noqa: E402

from frictionsim2d.gui.preview.assemble import AssembledSystem, ComponentSlice  # noqa: E402


@pytest.fixture(scope='module', name='qt_app')
def _qt_app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def two_component_system():
    return AssembledSystem(
        positions=np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]]),
        type_ids=np.array([1, 1, 2, 2]),
        group_ids=np.array([0, 0, 1, 1]),
        cell=(0., 10., 0., 10., 0., 10.),
        components=[ComponentSlice('tip', 0, 0, 2, [1]),
                    ComponentSlice('sub', 1, 2, 2, [2])],
        legend={1: 'Si', 2: 'Mo'},
    )


@pytest.fixture
def panel(qt_app, monkeypatch):
    from frictionsim2d.gui.preview import viewport as vp
    monkeypatch.setattr(vp.ViewportPanel, '_update_pipeline', lambda self: None)
    monkeypatch.setattr(vp.ViewportPanel, '_ensure_widget', lambda self: None)
    return vp.ViewportPanel()


class _StubSource:
    """Stands in for ``ovito.pipeline.StaticSource``: only needs a settable
    ``data`` attribute for ``_update_pipeline``'s in-place-update branch."""

    def __init__(self):
        self.data = None


class _StubPipeline:
    """Stands in for ``ovito.pipeline.Pipeline``: only ``.source.data`` is
    ever touched once a pipeline already exists."""

    def __init__(self):
        self.source = _StubSource()


@pytest.fixture
def live_panel(qt_app, monkeypatch):
    """A panel whose real ``_update_pipeline`` runs.

    Unlike ``panel`` above, this does *not* stub ``_update_pipeline`` itself
    -- the framing decision and ``_last_cell`` bookkeeping under test live
    inside it, so a test using this fixture must exercise the real method.
    Only what would touch real OVITO/GL objects is stubbed: ``_ensure_widget``
    (never creates a viewport widget), ``build_data_collection`` (returns a
    sentinel instead of a real ``DataCollection``) and ``_install_data``
    (assigns the sentinel onto the stub source instead of constructing a real
    ``StaticSource``, which validates its ``data`` argument and would reject
    the sentinel). A stub pipeline is preloaded so ``_update_pipeline`` always
    takes the "pipeline already exists" branch -- the one this test cares
    about -- rather than the pipeline-construction branch, which imports real
    ``ovito.pipeline`` classes.
    """
    from frictionsim2d.gui.preview import viewport as vp
    monkeypatch.setattr(vp.ViewportPanel, '_ensure_widget', lambda self: None)
    monkeypatch.setattr(vp, 'build_data_collection',
                        lambda subset, colours=None, radii=None: object())
    monkeypatch.setattr(vp, '_install_data',
                        lambda pipeline, data: setattr(pipeline.source, 'data', data))
    instance = vp.ViewportPanel()
    instance._pipeline = _StubPipeline()
    return instance


@pytest.fixture(name='reframes')
def _reframes(live_panel, monkeypatch):
    """Counts the camera re-frames the panel performs (the real method still runs)."""
    from frictionsim2d.gui.preview import viewport as vp
    seen = []
    original = vp.ViewportPanel._frame_and_refresh

    def counting(self):
        seen.append(1)
        original(self)

    monkeypatch.setattr(vp.ViewportPanel, '_frame_and_refresh', counting)
    return seen


def _cell_less(system):
    return AssembledSystem(
        positions=system.positions, type_ids=system.type_ids,
        group_ids=system.group_ids, cell=None,
        components=system.components, legend=system.legend)


def test_visibility_survives_rerender(live_panel, two_component_system, monkeypatch):
    from PySide6.QtWidgets import QCheckBox

    from frictionsim2d.gui.preview import viewport as vp

    shown = []
    monkeypatch.setattr(vp, 'build_data_collection',
                        lambda subset, colours=None, radii=None: shown.append(subset.count))
    live_panel.show_system(two_component_system)
    tip_box = next(b for b in live_panel.findChildren(QCheckBox) if b.text() == 'tip')
    tip_box.setChecked(False)                    # as the user would
    live_panel.show_system(two_component_system)

    assert shown[0] == 4
    assert shown[-1] == 2                        # the tip's two atoms stay hidden
    assert not tip_box.isChecked()


def test_framing_only_needed_once(live_panel, two_component_system, reframes):
    live_panel.show_system(two_component_system)
    live_panel.show_system(two_component_system)
    live_panel.show_system(two_component_system)
    assert reframes == [1]


def test_a_cleared_panel_owes_a_reframe(live_panel, two_component_system, reframes):
    """After `clear()` nothing is framed any more (the `_UNFRAMED` state): the
    next system must be framed again rather than trusted as already framed."""
    live_panel.show_system(two_component_system)
    live_panel.clear()
    live_panel._pipeline = _StubPipeline()     # clear() tore the stub down
    live_panel.show_system(two_component_system)
    assert reframes == [1, 1]


def test_unknown_last_cell_owes_a_reframe_even_if_marked_framed(panel, two_component_system):
    """Characterisation: no public path leaves `_framed` True with the
    `_UNFRAMED` sentinel in `_last_cell` (`clear()` resets both), so the guard
    is only reachable by setting the state directly. An unknown state must not
    be silently trusted as "already correctly framed"."""
    from frictionsim2d.gui.preview.viewport import _UNFRAMED

    panel.show_system(two_component_system)
    panel._framed = True
    panel._last_cell = _UNFRAMED
    assert panel._needs_framing()


def test_cell_less_system_is_not_reframed_forever(live_panel, two_component_system,
                                                  reframes):
    """A cell-less system (a multi-placement build with no explicit box)
    followed by another must not force a re-frame: reading `None` as
    "unknown" would reinstate the camera-reset bug."""
    system = _cell_less(two_component_system)
    live_panel.show_system(system)
    live_panel.show_system(system)
    live_panel.show_system(system)
    assert reframes == [1]


def test_gaining_or_losing_a_cell_reframes(live_panel, two_component_system, reframes):
    live_panel.show_system(_cell_less(two_component_system))
    live_panel.show_system(two_component_system)        # no cell -> cell
    assert reframes == [1, 1]
    live_panel.show_system(_cell_less(two_component_system))   # cell -> no cell
    assert reframes == [1, 1, 1]


def test_cumulative_drift_from_the_last_framed_cell_triggers_a_reframe(
        live_panel, two_component_system):
    """The 10% threshold must be measured from the last cell that was
    actually *framed* (`_last_cell`, anchored in `_frame_and_refresh`), not
    from whatever cell happened to be displayed on the previous render --
    otherwise a handful of individually-small drifts (~4% each) could
    accumulate past 10% of the framed baseline without ever triggering a
    reframe.

    Drives the real ``_update_pipeline`` (via ``show_system``) across several
    renders, rather than poking ``_needs_framing()`` directly: the bug this
    guards against lived entirely inside ``_update_pipeline``'s old
    unconditional ``_last_cell`` overwrite, which a direct
    ``_needs_framing()`` check cannot see.
    """
    panel = live_panel

    def _with_extent(extent):
        return AssembledSystem(
            positions=two_component_system.positions,
            type_ids=two_component_system.type_ids,
            group_ids=two_component_system.group_ids,
            cell=(0., extent, 0., extent, 0., extent),
            components=two_component_system.components,
            legend=two_component_system.legend,
        )

    # First real render: nothing has been framed yet, so this frames and
    # anchors _last_cell to the extent-10.0 baseline.
    panel.show_system(two_component_system)
    framed_cell = panel._last_cell
    assert framed_cell == two_component_system.cell

    # Two ~4% steps relative to the framed baseline: individually under the
    # 10% threshold, so no reframe should occur and _last_cell must stay at
    # the original baseline -- not creep forward render by render.
    for extent in (10.4, 10.8):
        panel.show_system(_with_extent(extent))
        assert panel._last_cell == framed_cell

    # A third step brings cumulative drift from the framed baseline to 12%,
    # which does trigger a reframe -- _last_cell moves to the new cell.
    panel.show_system(_with_extent(11.2))
    assert panel._last_cell != framed_cell


def test_cell_less_system_does_not_reframe_on_recolour(live_panel, monkeypatch):
    """Drives the real `_update_pipeline` (via `_apply_colours`, what the
    colour-mode combo box calls) rather than poking `_needs_framing`
    directly: the regression this guards against -- re-framing on every
    recolour, component toggle and Box toggle for a cell-less system -- lived
    in the interaction between `_update_pipeline` and `_needs_framing`, which
    a direct predicate check cannot see."""
    panel = live_panel
    system = AssembledSystem(
        positions=np.array([[0., 0., 0.], [1., 0., 0.]]),
        type_ids=np.array([1, 2]),
        group_ids=np.array([0, 0]),
        cell=None,
        components=[ComponentSlice('2D', 0, 0, 2, [1, 2])],
        legend={1: 'Si', 2: 'Mo'},
    )
    panel.show_system(system)
    assert panel._framed

    reframes = []
    from frictionsim2d.gui.preview import viewport as vp
    monkeypatch.setattr(vp.ViewportPanel, '_frame_and_refresh',
                        lambda self: reframes.append(1))
    panel._apply_colours()
    assert reframes == []


def test_lammps_type_mode_gives_distinct_colours(panel):
    system = AssembledSystem(
        positions=np.zeros((18, 3)), type_ids=np.arange(1, 19),
        group_ids=np.zeros(18, dtype=int), cell=None,
        components=[ComponentSlice('2D', 0, 0, 18, list(range(1, 19)))],
        legend={i: f'T{i}' for i in range(1, 19)},
    )
    panel.system = system
    panel.colour_mode.setCurrentText('LAMMPS type')
    assert len(set(panel._colour_map().values())) == 18


def test_legend_carries_swatches(panel, two_component_system):
    panel.show_system(two_component_system)
    assert '■' in panel.legend.text()


# --- layer and element hiding in the build preview --------------------------

def _layered_system():
    """A tip (Si, no layers) over a bilayer 2D (Mo/S, layers 1 and 2)."""
    return AssembledSystem(
        positions=np.array([[0., 0., 30.], [0., 0., 31.],
                            [0., 0., 0.], [0., 0., 1.5], [0., 0., 6.], [0., 0., 7.5]]),
        type_ids=np.array([1, 1, 2, 3, 4, 5]),
        group_ids=np.array([0, 0, 1, 1, 1, 1]),
        cell=(0., 10., 0., 10., 0., 40.),
        components=[ComponentSlice('tip', 0, 0, 2, [1]),
                    ComponentSlice('2D', 1, 2, 4, [2, 3, 4, 5])],
        legend={1: 'Si', 2: 'Mo', 3: 'S', 4: 'Mo', 5: 'S'},
        layers=np.array([0, 0, 1, 1, 2, 2]),
    )


def test_preview_hides_layers_and_elements(panel):
    panel.show_system(_layered_system())
    assert panel.system.layer_keys() == [('2D', 1), ('2D', 2)]
    assert [a.text() for a in panel.layers_button.menu().actions()] == ['2D layer 1',
                                                                       '2D layer 2']
    assert [a.text() for a in panel.elements_button.menu().actions()] == ['Si', 'Mo', 'S']

    panel.layers_button.menu().actions()[1].setChecked(False)      # hide 2D layer 2
    assert panel._visible_mask().tolist() == [True, True, True, True, False, False]
    panel.elements_button.menu().actions()[2].setChecked(False)    # and every S
    assert panel._visible_mask().tolist() == [True, True, True, False, False, False]
    panel._set_visible('2D', False)                 # the component box hides it all
    assert panel._visible_mask().tolist() == [True, True, False, False, False, False]


def test_preview_filters_survive_a_rerender_of_the_same_structure(panel):
    panel.show_system(_layered_system())
    panel.set_layer_visible(('2D', 1), False)
    panel.set_element_visible('Si', False)
    panel.show_system(_layered_system())
    assert panel._hidden_layers == {('2D', 1)} and panel._hidden_elements == {'Si'}
    assert not panel.layers_button.menu().actions()[0].isChecked()

    monolayer = _layered_system()
    monolayer.layers = np.array([0, 0, 1, 1, 1, 1])
    monolayer.legend = {1: 'Si', 2: 'Mo', 3: 'S', 4: 'Mo', 5: 'S'}
    panel.set_layer_visible(('2D', 1), True)
    panel.set_layer_visible(('2D', 2), False)
    panel.show_system(monolayer)                        # layer 2 is gone: forgotten
    assert panel._hidden_layers == set()
    assert len(panel.layers_button.menu().actions()) == 1


def test_component_layers_by_type_or_by_height():
    from frictionsim2d.gui.preview.assemble import component_layers
    from frictionsim2d.run.type_identity import Identity
    identity = Identity(groups={'layer_1': [2, 3], 'layer_2': [4, 5]})
    system = _layered_system()
    layers = component_layers(system.positions, system.type_ids, system.components, identity)
    assert layers.tolist() == [0, 0, 1, 1, 2, 2]

    # A heterostructure stack: one 'all_atoms' component, types shared by layers.
    stack = [ComponentSlice('all_atoms', 0, 0, 6, [1, 2])]
    z = np.array([0., 1.5, 3.0, 6.1, 7.6, 9.1])
    positions = np.column_stack([np.zeros(6), np.zeros(6), z])
    layers = component_layers(positions, np.array([1, 2, 1, 1, 2, 1]), stack, Identity())
    assert layers.tolist() == [1, 1, 1, 2, 2, 2]


def test_component_layers_types_first_then_the_rest_by_height():
    """A flake slide's stack: a typed bilayer substrate (with a wide S-Mo gap
    that would fool clustering) and an untyped flake on top."""
    from frictionsim2d.gui.preview.assemble import component_layers
    from frictionsim2d.run.type_identity import Identity
    identity = Identity(groups={'layer_1': [1, 3], 'layer_2': [2, 4]})
    types = np.array([3, 1, 3, 4, 2, 4, 8, 6, 8])
    z = np.array([0.0, 3.46, 5.59, 9.72, 11.85, 15.31, 19.84, 21.41, 22.97])
    positions = np.column_stack([np.zeros(9), np.zeros(9), z])
    stack = [ComponentSlice('all_atoms', 0, 0, 9, [1, 2, 3, 4, 6, 8])]
    assert component_layers(positions, types, stack, identity).tolist() == [
        1, 1, 1, 2, 2, 2, 3, 3, 3]
