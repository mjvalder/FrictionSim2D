"""Folds inside a section: rarely changed fields under a closed "Advanced"."""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip('PySide6')

from PySide6.QtWidgets import QApplication  # noqa: E402

from frictionsim2d.gui.config_validation import ConfigIssue  # noqa: E402
from frictionsim2d.gui.controllers.document import ConfigDocument  # noqa: E402
from frictionsim2d.gui.controllers.settings_document import SettingsDocument  # noqa: E402
from frictionsim2d.gui.schema.overrides import ADVANCED  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / 'examples'


@pytest.fixture(scope='module', name='qt_app')
def _qt_app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture(name='flake_form')
def _flake_form(qt_app, monkeypatch):
    del qt_app
    from frictionsim2d.gui.widgets.form import ConfigForm  # pylint: disable=import-outside-toplevel
    monkeypatch.chdir(REPO)
    document = ConfigDocument.from_file(EXAMPLES / 'afm' / 'flake.ini', 'afm')
    form = ConfigForm(document)
    yield form
    form.deleteLater()


def _shown(section, key):
    label, _cell = section._rows[key]  # pylint: disable=protected-access
    row, _role = section.form.getWidgetPosition(label)
    return section.form.isRowVisible(row)


def test_a_fold_starts_closed_and_keeps_its_values(flake_form):
    flake = flake_form.sections['flake']
    assert flake.is_folded(ADVANCED)
    assert not _shown(flake, 'center_x') and _shown(flake, 'size')
    assert flake.is_row_visible('center_x')        # folded, but still applies
    flake.editors['center_x'].set_value(5.0)
    flake.commit()
    assert flake.document.get('flake', 'center_x') == 5.0   # a folded value commits
    flake.toggle_fold(ADVANCED)
    assert _shown(flake, 'center_x')


def test_the_header_counts_changed_settings(flake_form):
    flake = flake_form.sections['flake']
    button = flake._fold_buttons[ADVANCED]  # pylint: disable=protected-access
    assert button.text() == f'{ADVANCED} (4 settings)'
    flake.editors['center_y'].set_value(3.0)
    flake._on_field_changed()  # pylint: disable=protected-access
    assert button.text() == f'{ADVANCED} (4 settings, 1 changed)'


def test_an_error_opens_its_fold(flake_form):
    flake = flake_form.sections['flake']
    flake.show_errors([ConfigIssue(section='flake', key='x', message='too small')])
    assert not flake.is_folded(ADVANCED) and _shown(flake, 'x')


def test_fold_state_survives_a_rebuild(flake_form):
    flake_form.sections['flake'].toggle_fold(ADVANCED)
    flake_form.rebuild()
    assert not flake_form.sections['flake'].is_folded(ADVANCED)


def test_settings_groups_fold_their_rare_fields(qt_app, monkeypatch):
    del qt_app
    from frictionsim2d.gui.widgets.form import ConfigForm  # pylint: disable=import-outside-toplevel
    monkeypatch.chdir(REPO)
    form = ConfigForm(SettingsDocument.defaults())
    simulation = form.sections['simulation']
    assert _shown(simulation, 'timestep')
    assert not _shown(simulation, 'neigh_modify_command')
    assert simulation.is_folded(ADVANCED)
    form.deleteLater()


def test_a_blank_tick_box_shows_the_default_and_stays_blank(flake_form):
    """An AFM flake holds its corners by default: the box says so, and an
    untouched box writes nothing back."""
    editor = flake_form.sections['flake'].editors['corner_hold']
    assert editor.box.isChecked()
    assert editor.value() is None
    editor.box.setChecked(False)
    assert editor.value() is False
