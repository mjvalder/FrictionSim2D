"""The Builder offers only what the run reads (core/applicability.py, plan Task B2)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip('PySide6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication  # noqa: E402

from frictionsim2d.gui.controllers.document import ConfigDocument  # noqa: E402
from frictionsim2d.gui.controllers.settings_document import SettingsDocument  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[2] / 'examples'


@pytest.fixture(scope='module', name='qt_app')
def _qt_app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture(name='make_form')
def _make_form(qt_app, monkeypatch):
    del qt_app
    from frictionsim2d.gui.widgets.form import ConfigForm  # pylint: disable=import-outside-toplevel
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    made = []

    def make(document, **kwargs):
        form = ConfigForm(document, **kwargs)
        made.append(form)
        return form
    yield make
    for form in made:
        form.deleteLater()


def test_lattice_matching_needs_an_aligned_second_material(make_form):
    document = ConfigDocument.from_file(EXAMPLES / 'sheetonsheet' / 'basic.ini',
                                        'sheetonsheet')
    form = make_form(document)
    assert form.sections['lattice_match'].isHidden()

    document.add_second_material()
    form.rebuild()
    assert not form.sections['lattice_match'].isHidden()
    form.sections['lattice_match'].setChecked(True)
    assert document.has_section('lattice_match')

    document.set('general', 'twist_angle', 5.0)        # a twisted stack is never matched
    form.refresh_visibility()
    assert form.sections['lattice_match'].isHidden()
    assert not document.has_section('lattice_match')
    assert not form.sections['lattice_match'].isChecked()


def test_mlip_options_show_only_for_an_mlip_sheet(make_form):
    document = ConfigDocument.from_file(EXAMPLES / 'sheetonsheet' / 'basic.ini',
                                        'sheetonsheet')
    form = make_form(document)
    sheet = form.sections['2D']
    assert not sheet.is_row_visible('dispersion')
    assert not sheet.is_row_visible('allow_unbound')
    assert sheet.is_row_visible('stack_type')

    document.set('2D', 'pot_type', 'mace')
    form.refresh_visibility()
    assert sheet.is_row_visible('dispersion')
    assert not sheet.is_row_visible('allow_unbound')   # MACE binds layers itself


@pytest.mark.parametrize('pot_type, dispersion, layers, shown', [
    ('deepmd', 'none', [2], True),
    ('deepmd', 'none', [1], False),     # one layer: nothing to bind
    ('deepmd', 'd3', [2], False),       # D3 binds the layers
    ('mace', 'none', [2], False),       # MACE binds a bare bilayer
])
def test_allow_unbound_shows_only_where_the_stack_could_be_unbound(
        make_form, pot_type, dispersion, layers, shown):
    document = ConfigDocument.from_file(EXAMPLES / 'sheetonsheet' / 'basic.ini',
                                        'sheetonsheet')
    form = make_form(document)
    for key, value in (('pot_type', pot_type), ('dispersion', dispersion), ('layers', layers)):
        document.set('2D', key, value)
    form.refresh_visibility()
    assert form.sections['2D'].is_row_visible('allow_unbound') is shown


def test_a_hidden_value_leaves_the_config_but_a_default_stays(make_form):
    document = ConfigDocument.from_file(EXAMPLES / 'sheetonsheet' / 'basic.ini',
                                        'sheetonsheet')
    document.set('2D', 'dispersion', 'd3')                 # on an SW sheet
    document.set('2D', 'precision', 'float64')             # its default
    form = make_form(document)
    form.commit()
    assert 'dispersion' not in document.values['2D']
    assert document.values['2D']['precision'] == 'float64'


def test_twist_tolerances_appear_with_a_twist(make_form):
    document = ConfigDocument.from_file(EXAMPLES / 'sheetonsheet' / 'basic.ini',
                                        'sheetonsheet')
    form = make_form(document)
    general = form.sections['general']
    assert not general.is_row_visible('twist_angle_tol')
    assert general.is_row_visible('twist_angle')
    document.set('general', 'twist_angle', 2.0)
    form.refresh_visibility()
    assert general.is_row_visible('twist_angle_tol')


def test_finite_sheet_is_offered_in_afm_only(make_form):
    afm = make_form(ConfigDocument.blank('afm'))
    sheet = make_form(ConfigDocument.blank('sheetonsheet'))
    assert afm.sections['general'].is_row_visible('finite_sheet')
    assert not sheet.sections['general'].is_row_visible('finite_sheet')


def test_each_pes_scan_shows_its_own_fields(make_form):
    tip = make_form(ConfigDocument.blank('pes_tip'))
    sheet = make_form(ConfigDocument.blank('pes_sheet'))
    assert tip.sections['pes'].is_row_visible('tip_load')
    assert not tip.sections['pes'].is_row_visible('grid_n_refine')
    assert sheet.sections['pes'].is_row_visible('grid_n_refine')
    assert not sheet.sections['pes'].is_row_visible('tip_load')


def test_settings_follow_the_run_but_are_never_dropped(make_form):
    afm = ConfigDocument.blank('afm')
    afm.set('tip', 'amorph', 'a')                                 # needs a quenched block
    config = {'model': 'afm', 'values': afm.values}
    settings = SettingsDocument.defaults()
    settings.set('geometry', 'tip_reduction_factor', 3.0)
    form = make_form(settings, start_collapsed=True)
    form.run_context = lambda: (config['values'], config['model'])
    form.refresh_visibility()
    assert form.sections['geometry'].is_row_visible('tip_reduction_factor')
    assert not form.sections['quench'].isHidden()

    config.update(model='sheetonsheet',
                  values=ConfigDocument.blank('sheetonsheet').values)
    form.refresh_visibility()
    assert not form.sections['geometry'].is_row_visible('tip_reduction_factor')
    assert form.sections['simulation'].is_row_visible('sheet_hold_steps')
    assert form.sections['quench'].isHidden()
    form.commit()
    assert settings.get('geometry', 'tip_reduction_factor') == 3.0


def test_the_settings_tab_follows_the_builder(qt_app, tmp_path):
    del qt_app
    from frictionsim2d.gui.app import MainWindow  # pylint: disable=import-outside-toplevel
    from frictionsim2d.gui.workspace import Workspace  # pylint: disable=import-outside-toplevel
    window = MainWindow(Workspace.open(tmp_path / 'ws'))
    try:
        geometry = window.settings_form.sections['geometry']
        assert window.document.model == 'afm'
        assert geometry.is_row_visible('rigid_tip')
        window.family_box.setCurrentIndex(window.family_box.findData('sheetonsheet'))
        assert window.document.model == 'sheetonsheet'
        assert not geometry.is_row_visible('rigid_tip')
    finally:
        window.document.dirty = False
        window.settings_document.dirty = False
        window.close()


@pytest.mark.parametrize('model', ['afm', 'sheetonsheet'])
def test_static_family_hiding_agrees_with_the_map(model):
    """`unsupported_general` is kept (it trims the override table too), but it
    must never hide a field the map says this run reads, nor show one it does not."""
    from frictionsim2d.core.applicability import field_objection, run_view  # pylint: disable=import-outside-toplevel
    from frictionsim2d.gui.schema.simulation_types import MODES  # pylint: disable=import-outside-toplevel
    family, _mode = MODES[model]
    view = run_view(ConfigDocument.blank(model).values, model)
    for key in family.unsupported_general:
        assert field_objection(view, 'general', key, {}) is not None, key
    for key in ('force', 'pressure', 'bond_spring', 'driving_spring'):
        if field_objection(view, 'general', key, {}) is not None:
            assert key in family.unsupported_general, key


# ------------------------------------------------------------------ quench (B3)

def test_quench_mode_is_the_quench_section_alone():
    assert [s.key for s in ConfigDocument.blank('quench').sections()] == ['quench']


def test_quench_settings_show_only_what_the_deck_reads(make_form):
    form = make_form(SettingsDocument.defaults(), start_collapsed=True)
    form.run_context = lambda: (ConfigDocument.blank('quench').values, 'quench')
    form.refresh_visibility()
    shown = {key for key, section in form.sections.items() if not section.isHidden()}
    assert shown == {'simulation', 'hpc', 'aiida'}
    simulation = form.sections['simulation']
    assert {k for k in simulation.editors if simulation.is_row_visible(k)} == {
        'min_style', 'minimization_command', 'neighbor_list', 'neigh_modify_command'}


def test_a_reaxff_quench_shows_the_reaxff_settings(make_form):
    quench = ConfigDocument.blank('quench')
    quench.set('quench', 'pot_type', 'reaxff')
    form = make_form(SettingsDocument.defaults(), start_collapsed=True)
    form.run_context = lambda: (quench.values, 'quench')
    form.refresh_visibility()
    potential = form.sections['potential']
    assert not potential.isHidden()
    assert potential.is_row_visible('reaxff_safezone')
    assert not potential.is_row_visible('lj_cutoff')


def test_empty_quench_conditions_show_their_settings_fallback(make_form):
    from PySide6.QtWidgets import QLineEdit  # pylint: disable=import-outside-toplevel
    from frictionsim2d.core.config import GlobalSettings  # pylint: disable=import-outside-toplevel
    settings = GlobalSettings()
    form = make_form(ConfigDocument.blank('quench'), settings=settings)
    quench = form.sections['quench']
    melt = quench.editors['melt_temp'].findChildren(QLineEdit)[0]
    assert melt.placeholderText() == f'{settings.quench.melt_temp:g} (Settings › Quench)'
    slab = [e.placeholderText() for e in quench.editors['slab'].findChildren(QLineEdit)]
    assert slab == [f'{v:g} (Settings › Quench)' for v in settings.quench.quench_slab_dims]


def test_interlayer_style_follows_the_type_the_file_decides(make_form):
    """A blank pot_type on a rebomos file hides the interlayer style, as a
    stated rebomos does: the potential carries its own interlayer term."""
    document = ConfigDocument.from_file(EXAMPLES / 'sheetonsheet' / 'basic.ini',
                                        'sheetonsheet')
    form = make_form(document)
    general = form.sections['general']
    assert general.is_row_visible('interlayer_style')
    document.set('2D', 'pot_path', 'potentials/rebo/MoS.rebomos')
    form.refresh_visibility()
    assert 'pot_type' not in document.values['2D'] or not document.values['2D']['pot_type']
    assert not general.is_row_visible('interlayer_style')


def test_mlip_options_show_for_a_model_folder_with_no_stated_type(make_form, tmp_path):
    """pot_path = a folder holding a DeePMD model: the sheet is an MLIP sheet,
    so its MLIP rows show without a stated pot_type."""
    import zipfile
    with zipfile.ZipFile(tmp_path / 'dpa.pth', 'w') as archive:
        archive.writestr('model/data.pkl', b'x')
    document = ConfigDocument.from_file(EXAMPLES / 'sheetonsheet' / 'basic.ini',
                                        'sheetonsheet')
    form = make_form(document)
    document.set('2D', 'pot_path', str(tmp_path))
    form.refresh_visibility()
    assert form.sections['2D'].is_row_visible('dispersion')
    editor = form.sections['2D'].editors['pot_type']
    form.sections['2D']._show_inferred_pot_type()  # pylint: disable=protected-access
    assert editor.is_read_only() and 'deepmd' in editor.detected.text()
