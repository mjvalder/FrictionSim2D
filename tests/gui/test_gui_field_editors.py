"""Editors must return exactly what they were given.

Every widget here replaces a line of raw JSON or a free-text box. The risk they
all share is silent narrowing: dropping a key the widget does not display, or
snapping an unrecognised value to a legal one before validation ever sees it.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip('PySide6')

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication  # noqa: E402

from frictionsim2d.gui.schema.introspect import FieldKind, FieldSpec  # noqa: E402


@pytest.fixture(scope='module', name='qt_app')
def _qt_app():
    yield QApplication.instance() or QApplication([])


def _spec(key='stack_type', kind=FieldKind.STR, **kwargs):
    return FieldSpec(name=key, key=key, kind=kind, required=False, **kwargs)


class TestStringChoices:
    """stack_type is typed `str` on the model, but the builders only act on AA
    versus not-AA. A combo is honest about that without changing the model."""

    def test_a_string_field_with_choices_becomes_a_combo(self, qt_app):
        from frictionsim2d.gui.widgets.fields import build_editor

        editor = build_editor(_spec(), choices=('AA', 'AB'))
        assert hasattr(editor, 'box')

    def test_the_declared_choices_are_offered(self, qt_app):
        from frictionsim2d.gui.widgets.fields import build_editor

        editor = build_editor(_spec(), choices=('AA', 'AB'))
        offered = {editor.box.itemData(i) for i in range(editor.box.count())}
        assert {'AA', 'AB'} <= offered

    def test_an_unrecognised_value_is_preserved_not_snapped(self, qt_app):
        """The regression: opening a hand-written `stack_type = ABC` and saving
        used to write AA, silently changing the simulation."""
        from frictionsim2d.gui.widgets.fields import build_editor

        editor = build_editor(_spec(), choices=('AA', 'AB'))
        editor.set_value('ABC')
        assert editor.value() == 'ABC'

    def test_an_unrecognised_value_is_flagged(self, qt_app):
        from frictionsim2d.gui.widgets.fields import build_editor

        editor = build_editor(_spec(), choices=('AA', 'AB'))
        editor.set_value('ABC')
        assert editor.warning() is not None
        assert 'ABC' in editor.warning()

    def test_a_recognised_value_is_not_flagged(self, qt_app):
        from frictionsim2d.gui.widgets.fields import build_editor

        editor = build_editor(_spec(), choices=('AA', 'AB'))
        editor.set_value('AB')
        assert editor.warning() is None

    def test_the_warning_survives_the_value_being_revisited(self, qt_app):
        """load() reuses long-lived editors, so the same widget sees many
        configs. A stale synthetic item made findData succeed on the second
        visit, so the value was no longer recognised as unrecognised."""
        from frictionsim2d.gui.widgets.fields import build_editor

        editor = build_editor(_spec(), choices=('AA', 'AB'))
        editor.set_value('ABC')
        editor.set_value('AB')
        editor.set_value('ABC')
        assert editor.value() == 'ABC'
        assert editor.warning() is not None

    def test_synthetic_entries_do_not_accumulate(self, qt_app):
        from frictionsim2d.gui.widgets.fields import build_editor

        editor = build_editor(_spec(), choices=('AA', 'AB'))
        before = editor.box.count()
        for value in ('ABC', 'ABD', 'ABC', 'AA'):
            editor.set_value(value)
        assert editor.box.count() == before

    def test_picking_a_real_value_retires_the_synthetic_entry(self, qt_app):
        """The user correcting a flagged field is the normal path. Clearing the
        flag without removing the item leaves it for findData to match later,
        which silently un-flags the value on the next load()."""
        from frictionsim2d.gui.widgets.fields import build_editor

        editor = build_editor(_spec(), choices=('AA', 'AB'))
        before = editor.box.count()
        editor.set_value('ABC')

        editor.box.setCurrentIndex(editor.box.findData('AB'))   # as the user would
        assert editor.value() == 'AB'
        assert editor.warning() is None
        assert editor.box.count() == before

        editor.set_value('ABC')          # another config, same odd value
        assert editor.value() == 'ABC'
        assert editor.warning() is not None


class TestRegistry:

    def test_an_unknown_slug_falls_back_to_the_kind(self, qt_app):
        from frictionsim2d.gui.widgets.fields import build_editor

        editor = build_editor(_spec(kind=FieldKind.STR), editor='no_such_slug')
        assert hasattr(editor, 'edit')


class TestStackingOverride:

    def test_stacking_offers_the_fixed_and_registry_choices(self):
        from frictionsim2d.gui.schema.overrides import section_override

        assert section_override('2D').fields['stack_type'].choices == (
            'AA', 'AB', 'ri_min', 'ri_max')

    def test_stacking_explains_itself(self):
        from frictionsim2d.gui.schema.overrides import section_override

        override = section_override('2D').fields['stack_type']
        assert override.help


DEFAULT_BANDS = {
    'tip': {'fix': [3.0, 0.0], 'thermo': [6.0, 3.0]},
    'sub': {'fix': [0.0, 0.3], 'thermo': [0.3, 0.6]},
}


class TestLangevinBands:
    """One line of JSON, replaced by a table that names its own units."""

    @pytest.fixture(name='editor')
    def _editor(self, qt_app):
        from frictionsim2d.gui.widgets.bands import LangevinBoundaryEditor

        return LangevinBoundaryEditor(_spec(key='langevin_boundaries',
                                            kind=FieldKind.DICT))

    def test_the_default_round_trips(self, editor):
        editor.set_value(DEFAULT_BANDS)
        assert editor.value() == DEFAULT_BANDS

    def test_the_settings_default_round_trips(self, editor):
        """Against the model, not a copy of it."""
        from frictionsim2d.core.config import ThermostatSettings

        bands = ThermostatSettings().langevin_boundaries
        editor.set_value(bands)
        assert editor.value() == bands

    def test_an_undisplayed_component_is_preserved(self, editor):
        """The widget shows tip and sub. A third component must survive it."""
        extra = dict(DEFAULT_BANDS, flake={'fix': [1.0, 0.0]})
        editor.set_value(extra)
        assert editor.value()['flake'] == {'fix': [1.0, 0.0]}

    def test_editing_one_cell_changes_only_that_number(self, editor):
        editor.set_value(DEFAULT_BANDS)
        editor._cells[('tip', 'fix', 0)].setText('4.5')  # pylint: disable=protected-access
        result = editor.value()
        assert result['tip']['fix'] == [4.5, 0.0]
        assert result['sub'] == DEFAULT_BANDS['sub']

    def test_the_two_unit_systems_are_stated(self, editor):
        """Tip bands are absolute Angstrom from the top; substrate bands are a
        fraction of thickness from the bottom. Nothing said so before."""
        from PySide6.QtWidgets import QLabel
        text = ' '.join(label.text() for label in editor.findChildren(QLabel))
        assert 'Å' in text
        assert 'fraction' in text.lower()

    def test_an_emptied_table_is_flagged(self, editor):
        editor.set_value(DEFAULT_BANDS)
        for band in ('fix', 'thermo'):
            for index in (0, 1):
                for component in ('tip', 'sub'):
                    editor._cells[(component, band, index)].clear()  # pylint: disable=protected-access
        assert editor.value() is None
        assert editor.warning() is not None

    def test_a_half_filled_table_names_what_is_missing(self, editor):
        """The builders index both keys, so one is as fatal as none."""
        editor.set_value({'tip': DEFAULT_BANDS['tip']})
        assert 'sub' in editor.warning()

    def test_a_complete_table_is_not_flagged(self, editor):
        editor.set_value(DEFAULT_BANDS)
        assert editor.warning() is None


class TestKeyValueGrid:

    @pytest.fixture(name='editor')
    def _editor(self, qt_app):
        """output.dump: Dict[str, bool]."""
        from frictionsim2d.gui.widgets.keyvalue import KeyValueGridEditor

        return KeyValueGridEditor(
            _spec(key='dump', kind=FieldKind.DICT, item_kind=FieldKind.BOOL))

    @pytest.fixture(name='int_editor')
    def _int_editor(self, qt_app):
        """output.dump_frequency: Dict[str, int]."""
        from frictionsim2d.gui.widgets.keyvalue import KeyValueGridEditor

        return KeyValueGridEditor(
            _spec(key='dump_frequency', kind=FieldKind.DICT, item_kind=FieldKind.INT))

    def test_bools_round_trip(self, editor):
        value = {'system_init': True, 'slide': False}
        editor.set_value(value)
        assert editor.value() == value

    def test_ints_round_trip(self, int_editor):
        value = {'system_init': 1000, 'slide': 10000}
        int_editor.set_value(value)
        assert int_editor.value() == value

    def test_a_row_can_be_added(self, editor):
        editor.set_value({'slide': True})
        editor.add_row('minimise', True)
        assert editor.value() == {'slide': True, 'minimise': True}

    def test_a_row_can_be_removed(self, editor):
        editor.set_value({'slide': True, 'minimise': False})
        editor.remove_row('minimise')
        assert editor.value() == {'slide': True}

    def test_empty_is_none(self, editor):
        editor.set_value({})
        assert editor.value() is None

    def test_a_dump_phase_key_is_captioned_without_its_underscore(self, editor):
        """`system_init` is a dump-phase key, so it reaches the form verbatim
        and read as an identifier rather than a label. Only the caption
        changes -- value() still returns the stored key."""
        from PySide6.QtWidgets import QLabel

        editor.set_value({'system_init': True})
        row, _control = editor._rows['system_init']
        assert row.findChild(QLabel).text() == 'system init'
        assert editor.value() == {'system_init': True}

    def test_an_added_row_matches_the_declared_item_kind(self, qt_app):
        """add_row used to choose a checkbox from the runtime type of the
        value it was handed, and _on_add_clicked always passes '' -- so a row
        added by hand to a Dict[str, bool] field like output.dump got a text
        box instead of a checkbox."""
        from PySide6.QtWidgets import QCheckBox

        from frictionsim2d.gui.widgets.keyvalue import KeyValueGridEditor

        editor = KeyValueGridEditor(
            _spec(key='dump', kind=FieldKind.DICT, item_kind=FieldKind.BOOL))
        editor.add_row('minimise', '')
        _row, control = editor._rows['minimise']
        assert isinstance(control, QCheckBox)


class TestFixedList:

    @pytest.fixture(name='editor')
    def _editor(self, qt_app):
        from frictionsim2d.gui.widgets.keyvalue import FixedListEditor

        return FixedListEditor(_spec(key='quench_slab_dims', kind=FieldKind.LIST,
                                     item_kind=FieldKind.INT))

    def test_three_dimensions_round_trip(self, editor):
        editor.set_value([200, 200, 50])
        assert editor.value() == [200, 200, 50]

    def test_a_wrong_length_list_is_kept_and_flagged(self, editor):
        """Truncating to fit the cells would silently change the quench box."""
        editor.set_value([200, 200])
        assert editor.value() == [200, 200]
        assert editor.warning() is not None


class TestPathEditorBrowse:
    """_browse's comment: setText() alone does not fire editingFinished, so a
    browse selection has to raise it explicitly, or the [2D] section's
    material-sweep rescan wiring (which listens on editingFinished, not
    `changed` -- see SectionForm._wire_material_sweep) never refreshes the
    listing after a browse pick."""

    @pytest.mark.parametrize('directory', [False, True], ids=['file', 'dir'])
    def test_a_browse_selection_raises_editing_finished_and_changed(
            self, qt_app, monkeypatch, directory):
        from PySide6.QtWidgets import QFileDialog

        from frictionsim2d.gui.widgets.fields import build_editor

        ed = build_editor(FieldSpec(name='cif_path', key='cif_path',
                                    kind=FieldKind.PATH, required=True))
        from frictionsim2d.gui.widgets import fields
        asked = {}
        if directory:
            ed.set_directory_mode(True)

        def pick(*_a, **kwargs):
            asked.update(kwargs)
            return '/some/chosen/path'
        monkeypatch.setattr(fields, 'choose_path', pick)

        fired, changed = [], []
        ed.edit.editingFinished.connect(lambda: fired.append(1))
        ed.changed.connect(lambda *a: changed.append(1))
        ed._browse()

        assert fired
        assert changed
        assert ed.edit.text() == '/some/chosen/path'
        assert asked['directory'] is directory and asked['library'] == 'materials'

    def test_a_cancelled_browse_does_not_raise_editing_finished(self, qt_app,
                                                                 monkeypatch):
        """No path chosen -- nothing changed, nothing to rescan."""
        from PySide6.QtWidgets import QFileDialog

        from frictionsim2d.gui.widgets.fields import build_editor

        ed = build_editor(FieldSpec(name='cif_path', key='cif_path',
                                    kind=FieldKind.PATH, required=True))
        from frictionsim2d.gui.widgets import fields
        monkeypatch.setattr(fields, 'choose_path', lambda *a, **k: '')

        fired = []
        ed.edit.editingFinished.connect(lambda: fired.append(1))
        changed = []
        ed.changed.connect(lambda *a: changed.append(1))
        ed._browse()

        assert not fired
        assert not changed


class TestSetErrorIdempotence:
    """set_error should not restyle the field when repeating the same state."""

    def test_set_error_is_idempotent(self, qt_app):
        from frictionsim2d.gui.widgets.fields import build_editor

        ed = build_editor(FieldSpec(name='x', key='x', kind=FieldKind.FLOAT, required=False))
        calls = []
        ed._apply_error_style = lambda invalid: calls.append(invalid)
        ed.set_error(None); ed.set_error(None)
        assert calls == []
        ed.set_error('bad'); ed.set_error('bad')
        assert calls == [True]


class TestDefaultGhosting:
    """A default should be visible even when the field is empty, so a blank
    box reads as "unset, will fall back to X" rather than "unset, no idea"."""

    def test_optional_field_ghosts_its_default(self, qt_app):
        from frictionsim2d.gui.schema.introspect import FieldSpec, FieldKind
        from frictionsim2d.gui.widgets.fields import build_editor
        ed = build_editor(FieldSpec(name='x', key='x', kind=FieldKind.FLOAT,
                                    required=False, default=80.0))
        assert ed.edit.placeholderText() == 'default: 80.0'


class TestEmptyListRoundTrip:
    """An empty list must come back as an empty list, not as None.

    `_ListEditor.set_value([])` writes an empty box, and reading that back as
    None made `settings_form.commit()` change `output.optional_channels` from
    [] to None on a form nobody had touched. That dirtied a fresh
    SettingsDocument, so pressing Generate wrote a settings.yaml the user never
    asked for, carrying `optional_channels: null`.
    """

    def _editor(self, qt_app, default):
        del qt_app
        from frictionsim2d.gui.widgets.fields import _ListEditor

        return _ListEditor(_spec(key='optional_channels',
                                 kind=FieldKind.LIST,
                                 item_kind=FieldKind.STR, default=default))

    def test_an_empty_list_survives_set_then_get(self, qt_app):
        editor = self._editor(qt_app, default=[])

        editor.set_value([])

        assert editor.value() == []

    def test_a_cleared_box_is_still_empty_for_an_empty_list_default(
            self, qt_app):
        editor = self._editor(qt_app, default=[])
        editor.set_value(['gap_min'])

        editor.set_value([])

        assert editor.value() == []

    def test_a_non_empty_default_still_reads_an_empty_box_as_unset(
            self, qt_app):
        """`quench_slab_dims` has a real default and `[2D] layers` is
        required. Clearing either genuinely means "not set" -- returning []
        there would invent a zero-layer sheet."""
        editor = self._editor(qt_app, default=[200, 200, 50])

        editor.set_value(None)

        assert editor.value() is None

    def test_a_none_default_still_reads_an_empty_box_as_none(self, qt_app):
        """`hpc.modules` is Optional[List[str]] -- None is a legal value."""
        editor = self._editor(qt_app, default=None)

        editor.set_value(None)

        assert editor.value() is None

    def test_a_populated_list_is_unaffected(self, qt_app):
        editor = self._editor(qt_app, default=[])

        editor.set_value(['gap_min', 'deflect_max'])

        assert editor.value() == ['gap_min', 'deflect_max']


class TestAssistantHighlight:
    """A field the assistant set is marked yellow, with what it was before;
    an error decoration on the same field must still show."""

    def test_highlight_sets_tooltip_and_background(self, qt_app):
        from frictionsim2d.gui.widgets.fields import HIGHLIGHT_COLOR, build_editor

        ed = build_editor(FieldSpec(name='x', key='x', kind=FieldKind.FLOAT, required=False))
        ed.set_base_tooltip('help text')
        ed.set_highlight('None → 5.0')
        assert ed._highlight == 'None → 5.0'
        assert ed.toolTip().startswith('Set by assistant: None → 5.0')
        assert 'help text' in ed.toolTip()
        assert HIGHLIGHT_COLOR in ed.edit.styleSheet()
        ed.set_highlight(None)
        assert ed._highlight is None and ed.toolTip() == 'help text'
        assert HIGHLIGHT_COLOR not in ed.edit.styleSheet()

    def test_error_and_highlight_combine(self, qt_app):
        from frictionsim2d.gui.widgets.fields import HIGHLIGHT_COLOR, build_editor

        ed = build_editor(FieldSpec(name='x', key='x', kind=FieldKind.FLOAT, required=False))
        ed.set_highlight('1 → 2')
        ed.set_error('too big')
        assert 'border' in ed.edit.styleSheet() and HIGHLIGHT_COLOR in ed.edit.styleSheet()
        assert ed.toolTip() == 'too big'
        ed.set_error(None)
        assert ed.toolTip().startswith('Set by assistant: 1 → 2')
        assert 'border' not in ed.edit.styleSheet()
        assert HIGHLIGHT_COLOR in ed.edit.styleSheet()

    def test_non_text_editor_fills_its_background(self, qt_app):
        from frictionsim2d.gui.widgets.fields import build_editor

        ed = build_editor(FieldSpec(name='b', key='b', kind=FieldKind.BOOL, required=False))
        ed.set_highlight('False → True')
        assert ed.autoFillBackground()
        ed.set_highlight(None)
        assert not ed.autoFillBackground()

    def test_palette_only_changes_with_the_highlight(self, qt_app):
        from frictionsim2d.gui.widgets.fields import build_editor

        ed = build_editor(FieldSpec(name='b', key='b', kind=FieldKind.BOOL, required=False))
        calls = []
        ed.setPalette = calls.append
        ed.set_error('bad')
        ed.set_error(None)
        assert calls == []
        ed.set_highlight('False → True')
        ed.set_error('bad')
        ed.set_highlight('False → True ')
        assert len(calls) == 1
        ed.set_highlight(None)
        assert len(calls) == 2


class TestPotTypeEditor:
    """pot_type: the known types in a combo, anything else via Custom…."""

    def _editor(self):
        from frictionsim2d.gui.widgets.fields import build_editor

        return build_editor(_spec('pot_type'), editor='pot_type')

    def test_pot_type_editor_custom_roundtrip(self, qt_app):
        from frictionsim2d.potentials.utils import KNOWN_TYPES

        editor = self._editor()
        offered = [editor.box.itemData(i) for i in range(editor.box.count())]
        assert [o for o in offered if isinstance(o, str)] == sorted(KNOWN_TYPES)
        assert editor.box.itemText(editor.box.count() - 1) == 'Custom…'

        editor.set_value('sw')
        assert editor.value() == 'sw'
        assert not editor.is_custom() and editor.custom_edit.isHidden()

        # A loaded unknown value shows as Custom with the text filled in.
        editor.set_value('lj/mdf')
        assert editor.is_custom() and not editor.custom_edit.isHidden()
        assert editor.custom_edit.text() == 'lj/mdf'
        assert editor.value() == 'lj/mdf'

        # Choosing Custom… and typing gives the plain string back.
        editor.set_value('sw')
        editor.box.setCurrentIndex(editor.box.count() - 1)
        assert not editor.custom_edit.isHidden()
        editor.custom_edit.setText('my/style')
        assert editor.value() == 'my/style'

    def test_blank_value_selects_unset_not_the_first_type(self, qt_app):
        editor = self._editor()
        editor.set_value(None)
        assert editor.value() is None

    def test_a_type_the_file_decides_is_shown_read_only(self, qt_app):
        editor = self._editor()
        editor.set_value(None)
        editor.set_inferred('sw/mod', 'mos2_jiang3.sw says it uses sw/mod')
        assert editor.is_read_only()
        assert editor.box.isHidden() and not editor.detected.isHidden()
        assert 'sw/mod' in editor.detected.text()
        assert editor.detected.toolTip() == 'mos2_jiang3.sw says it uses sw/mod'
        assert editor.value() is None             # blank: the build reads the file too

    def test_the_choice_returns_when_the_file_decides_nothing(self, qt_app):
        editor = self._editor()
        editor.set_value(None)
        editor.set_inferred('sw')
        editor.set_inferred(None)                 # e.g. an MLIP model
        assert not editor.is_read_only()
        assert not editor.box.isHidden() and editor.detected.isHidden()

    def test_a_stated_type_still_shows_and_round_trips(self, qt_app):
        editor = self._editor()
        editor.set_value('sw/mod')
        editor.set_inferred('sw/mod')
        assert not editor.is_read_only() and not editor.box.isHidden()
        assert editor.value() == 'sw/mod'
        editor.box.setCurrentIndex(0)              # cleared: the file decides
        assert editor.is_read_only() and editor.value() is None


class TestPlainEditorsRoundTrip:
    """The generic list, scalar-or-list and JSON dict editors return what they
    were given -- including the arity of a scalar-or-list value."""

    @pytest.mark.parametrize('value', [5, 2.5, [1, 2, 3], [7]])
    def test_scalar_or_list_keeps_its_arity(self, qt_app, value):
        from frictionsim2d.gui.widgets.fields import build_editor

        kind = FieldKind.INT if isinstance(value, int) or (
            isinstance(value, list) and isinstance(value[0], int)) else FieldKind.FLOAT
        editor = build_editor(_spec(key='force', kind=FieldKind.SCALAR_OR_LIST,
                                    item_kind=kind))
        editor.set_value(value)
        assert editor.value() == value

    @pytest.mark.parametrize('kind,extra,value', [
        (FieldKind.STR, {}, 'WS2'),
        (FieldKind.FLOAT, {}, 25.0),
        (FieldKind.FLOAT, {}, None),          # empty is None, never ''
        (FieldKind.ENUM, {'choices': ('a', 'c')}, 'a'),
        (FieldKind.BOOL, {}, True),
        (FieldKind.SCALAR_OR_LIST, {'item_kind': FieldKind.FLOAT}, 5.0),
        (FieldKind.SCALAR_OR_LIST, {'item_kind': FieldKind.FLOAT}, [5.0, 10.0, 20.0]),
    ])
    def test_editor_round_trip(self, qt_app, kind, extra, value):
        from frictionsim2d.gui.widgets.fields import build_editor

        editor = build_editor(_spec(key='k', kind=kind, **extra))
        editor.set_value(value)
        assert editor.value() == value
        assert type(editor.value()) is type(value)  # 5.0 stays a float, [..] a list

    def test_scalar_or_list_empty_is_none(self, qt_app):
        from frictionsim2d.gui.widgets.fields import build_editor

        editor = build_editor(_spec(key='force', kind=FieldKind.SCALAR_OR_LIST))
        editor.set_value(None)
        assert editor.value() is None

    @pytest.mark.parametrize('value', [{'a': 1, 'b': [1, 2]}, {'k': 'v'}])
    def test_dict_round_trips(self, qt_app, value):
        from frictionsim2d.gui.widgets.fields import build_editor

        editor = build_editor(_spec(key='d', kind=FieldKind.DICT))
        editor.set_value(value)
        assert editor.value() == value

    def test_dict_with_dict_default_empties_to_empty_dict(self, qt_app):
        from frictionsim2d.gui.widgets.fields import build_editor

        editor = build_editor(_spec(key='d', kind=FieldKind.DICT, default={}))
        editor.set_value({})
        assert editor.value() == {}

    def test_list_round_trips(self, qt_app):
        from frictionsim2d.gui.widgets.fields import build_editor

        editor = build_editor(_spec(key='layers', kind=FieldKind.LIST,
                                    item_kind=FieldKind.INT))
        editor.set_value([1, 2])
        assert editor.value() == [1, 2]


def test_a_picked_library_file_is_stored_by_its_library_name(qt_app, monkeypatch):
    """Configs stay portable: a packaged CIF is written as materials/<name>."""
    from frictionsim2d.core.utils.paths import packaged_dir
    from frictionsim2d.gui.widgets import fields
    ed = fields.build_editor(FieldSpec(name='cif_path', key='cif_path',
                                       kind=FieldKind.PATH, required=True))
    picked = packaged_dir('materials') / 'h-MoS2.cif'
    monkeypatch.setattr(fields, 'choose_path', lambda *a, **k: str(picked))
    ed._browse()
    assert ed.edit.text() == 'materials/h-MoS2.cif'


def test_a_path_list_round_trips_as_a_list(qt_app):
    """A pot_path sweep loaded from an .ini is shown comma-separated and read
    back as a list -- not saved as the text of a Python list."""
    from frictionsim2d.gui.widgets.fields import build_editor
    ed = build_editor(FieldSpec(name='pot_path', key='pot_path',
                                kind=FieldKind.PATH, required=True))
    files = ['potentials/sw/mos2_jiang3.sw', 'potentials/tersoff/C.tersoff']
    ed.set_value(files)
    assert ed.edit.text() == 'potentials/sw/mos2_jiang3.sw, potentials/tersoff/C.tersoff'
    assert ed.value() == files
    ed.set_value('potentials/sw/mos2_jiang3.sw')
    assert ed.value() == 'potentials/sw/mos2_jiang3.sw'


@pytest.mark.parametrize('ini, section, ok, fragment', [
    ('examples/sheetonsheet/basic.ini', '2D', True, None),
    ('examples/sheetonsheet/flake_slide.ini', '2D', False, 'single homogeneous sheet'),
    ('examples/sheetonsheet/flake_slide.ini', 'Flake', False, 'must name one file'),
])
def test_a_potential_list_is_validated_as_the_cli_runs_it(ini, section, ok, fragment):
    """A pot_path list on a plain sheet is a sweep the GUI accepts; elsewhere
    the CLI's reason lands on the field, not "Input should be a valid string"."""
    from pathlib import Path
    from frictionsim2d.gui.controllers.document import ConfigDocument
    repo = Path(__file__).resolve().parents[2]
    doc = ConfigDocument.from_file(repo / ini, 'sheetonsheet')
    doc.set(section, 'pot_path', ['potentials/sw/mos2_jiang3.sw', 'potentials/sw/MoS2_sevik.sw'])
    result = doc.validate()
    assert result.ok is ok
    if fragment:
        assert any(i.section == section and i.key == 'pot_path' and fragment in i.message
                   for i in result.issues)
        assert not any('valid string' in i.message for i in result.issues)
