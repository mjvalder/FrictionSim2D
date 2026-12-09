"""Sheet-on-sheet offers [Flake] (the flake slide), and shows a hetero flake's [Flake-N]."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip('PySide6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication  # noqa: E402

from frictionsim2d.gui.controllers.document import ConfigDocument  # noqa: E402
from frictionsim2d.gui.schema.overrides import override_for_section, overrides_for  # noqa: E402
from frictionsim2d.run.simulate import _select_sheet_builder_cls  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[2] / 'examples' / 'sheetonsheet'


@pytest.fixture(scope='module', name='qt_app')
def _qt_app():
    yield QApplication.instance() or QApplication([])


def _keys(document):
    return [s.key for s in document.sections()]


def test_only_the_dynamic_sheet_mode_offers_a_flake():
    assert 'Flake' in _keys(ConfigDocument.blank('sheetonsheet'))
    assert 'Flake' not in _keys(ConfigDocument.blank('pes_sheet'))
    assert 'Flake' not in _keys(ConfigDocument.blank('afm'))
    flake = ConfigDocument.blank('sheetonsheet').section('Flake')
    assert flake.optional
    assert 'corner_hold' in [f.key for f in flake.fields]


def test_ticking_flake_builds_a_flake_slide():
    document = ConfigDocument.from_file(EXAMPLES / 'flake_slide.ini', 'sheetonsheet')
    del document.values['Flake']
    validation = document.validate()
    assert validation.ok
    assert _select_sheet_builder_cls('sheetonsheet', validation.config).__name__ == \
        'SheetOnSheetSimulation'

    document.enable_section('Flake', True)
    document.set('Flake', 'edge_length', 5.0)
    validation = document.validate()
    assert validation.ok, [i.message for i in validation.issues]
    assert _select_sheet_builder_cls('sheetonsheet', validation.config).__name__ == \
        'FlakeSlideSimulation'


def test_hetero_flake_materials_get_their_own_sections(qt_app):
    from frictionsim2d.gui.widgets.form import ConfigForm  # pylint: disable=import-outside-toplevel
    del qt_app
    document = ConfigDocument.from_file(EXAMPLES / 'flake_slide_hetero.ini', 'sheetonsheet')
    assert document.flake_material_keys() == ['Flake-1', 'Flake-2']
    form = ConfigForm(document)
    try:
        order = list(form.sections)
        assert order.index('Flake') + 1 == order.index('Flake-1')
        assert order.index('Flake-1') + 1 == order.index('Flake-2')
        assert form.sections['Flake-2'].editors['mat'].value() == 'h-WS2'
        assert 'materials_list' not in form.sections['Flake-1'].editors
    finally:
        form.deleteLater()
    assert override_for_section('sheetonsheet', 'Flake-1').label == 'Flake material 1'
    assert 'flake slide' in override_for_section('sheetonsheet', 'Flake').help
    assert 'flake' not in overrides_for('sheetonsheet')      # AFM's spelling
