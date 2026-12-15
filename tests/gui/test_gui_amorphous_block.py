"""[tip]/[sub] block: a dropdown of the material's amorphous library blocks."""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip('PySide6')

from PySide6.QtWidgets import QApplication  # noqa: E402

from frictionsim2d.gui.controllers.document import ConfigDocument  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope='module', name='qt_app')
def _qt_app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture(name='form')
def _form(qt_app, monkeypatch, tmp_path):
    del qt_app
    from frictionsim2d.gui.widgets.form import ConfigForm  # pylint: disable=import-outside-toplevel
    monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path / 'xdg'))
    monkeypatch.chdir(REPO)
    document = ConfigDocument.from_file(REPO / 'examples' / 'afm' / 'basic.ini', 'afm')
    form = ConfigForm(document)
    yield form
    form.deleteLater()


def _shown(section, key):
    label, _cell = section._rows[key]  # pylint: disable=protected-access
    row, _role = section.form.getWidgetPosition(label)
    return section.form.isRowVisible(row)


def test_the_substrate_dropdown_lists_the_packaged_block(form):
    editor = form.sections['sub'].editors['block']
    texts = [editor.box.itemText(i) for i in range(editor.box.count())]
    assert texts[0] == editor.LOOKUP_TEXT
    assert any(t.startswith('Si-1 — ') and 'packaged' in t for t in texts)
    assert editor.value() is None


def test_picking_a_block_writes_its_name(form):
    section = form.sections['sub']
    editor = section.editors['block']
    editor.box.setCurrentIndex(editor.box.findData('Si-1'))
    assert form.document.get('sub', 'block') == 'Si-1'


def test_a_crystalline_tip_hides_its_block(form):
    assert not _shown(form.sections['tip'], 'block')       # basic.ini: crystalline tip
    assert _shown(form.sections['sub'], 'block')           # amorphous substrate


def test_an_unknown_name_round_trips_marked(form):
    editor = form.sections['sub'].editors['block']
    editor.set_value('Si-42')
    assert editor.value() == 'Si-42'
    assert 'not in the library' in editor.box.currentText()
