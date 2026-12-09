"""The Settings tab's document: aliased fields load, show and save under their alias."""
from __future__ import annotations

import os

import pytest
import yaml

pytest.importorskip('PySide6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication  # noqa: E402

from frictionsim2d.core.config import load_settings  # noqa: E402
from frictionsim2d.gui.controllers.settings_document import SettingsDocument  # noqa: E402

#: (section, alias, non-default value) for every settings field whose alias is not its name.
ALIASED = [
    ('quench', 'quench_melt_temp', 3100.0),
    ('quench', 'quench_target_temp', 350.0),
    ('potential', 'LJ_cutoff', 12.5),
    ('potential', 'LJ_type', 'LJ_custom'),
    ('thermostat', 'time_int_type', 'verlet'),
]


@pytest.fixture(scope='module', name='qt_app')
def _qt_app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture(name='settings_file')
def _settings_file(tmp_path):
    path = tmp_path / 'settings.yaml'
    values = {}
    for section, alias, value in ALIASED:
        values.setdefault(section, {})[alias] = value
    path.write_text(yaml.safe_dump(values), encoding='utf-8')
    return path


def test_every_aliased_settings_field_is_listed():
    """A new alias must join ALIASED, or its editor may silently show blank."""
    from frictionsim2d.core.config import GlobalSettings  # pylint: disable=import-outside-toplevel
    found = set()
    for section, info in GlobalSettings.model_fields.items():
        model = info.annotation
        for name, field in getattr(model, 'model_fields', {}).items():
            if field.alias and field.alias != name:
                found.add((section, field.alias))
    assert found == {(s, a) for s, a, _ in ALIASED}


def test_editors_show_aliased_values(qt_app, settings_file):
    from frictionsim2d.gui.widgets.form import ConfigForm  # pylint: disable=import-outside-toplevel
    del qt_app
    form = ConfigForm(SettingsDocument.load(settings_file))
    try:
        for section, alias, value in ALIASED:
            assert form.sections[section].editors[alias].value() == value, alias
    finally:
        form.deleteLater()


def test_defaults_are_keyed_by_alias():
    document = SettingsDocument.defaults()
    assert document.get('quench', 'quench_melt_temp') == 2500.0
    assert document.get('potential', 'LJ_cutoff') == 11.0
    assert 'melt_temp' not in document.values['quench']


def test_save_round_trips_and_writes_the_documented_keys(settings_file, tmp_path):
    document = SettingsDocument.load(settings_file)
    assert document.validate().ok
    document.set('potential', 'LJ_cutoff', 13.0)
    out = document.save(tmp_path / 'out.yaml')
    written = yaml.safe_load(out.read_text(encoding='utf-8'))
    assert written['potential']['LJ_cutoff'] == 13.0
    assert 'lj_cutoff' not in written['potential']
    reloaded = load_settings(settings_file=out)
    assert reloaded.potential.lj_cutoff == 13.0
    assert reloaded.quench.melt_temp == 3100.0
    assert SettingsDocument.load(out).differs_from_defaults()['potential'] == ['LJ_cutoff', 'LJ_type']
