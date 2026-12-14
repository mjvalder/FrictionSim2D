"""`core.references`: one setting named for the CLI or the GUI."""
import pytest

from frictionsim2d.core.references import SETTINGS_GROUPS, render_refs, setting_ref


def test_settings_groups_are_the_global_settings_fields():
    from frictionsim2d.core.config import GlobalSettings
    assert SETTINGS_GROUPS == frozenset(GlobalSettings.model_fields)


@pytest.mark.parametrize('section, field, value, cli, gui', [
    ('simulation', 'constraint_mode', 'none',
     'settings.yaml simulation.constraint_mode = none',
     'Settings › Simulation › Constraint mode = none'),
    ('general', 'outer_loop', None, '[general] outer_loop', 'General › Outer loop'),
    ('2D', 'interlayer_g', None, '[2D] interlayer_g', '2D › Interlayer g'),
])
def test_setting_ref_for_each_audience(section, field, value, cli, gui):
    assert setting_ref(section, field, value) == cli
    assert setting_ref(section, field, value, audience='gui') == gui


def test_render_refs_uses_the_labels_given():
    text = 'Needs {ref:simulation.constraint_mode=none}; see {ref:general.outer_loop}.'
    labels = {('general', 'outer_loop'): ('Run parameters', 'Split run phase by')}.get
    assert render_refs(text, audience='gui', labels=lambda s, f: labels((s, f))) == (
        'Needs Settings › Simulation › Constraint mode = none; '
        'see Run parameters › Split run phase by.')
    assert render_refs(text) == ('Needs settings.yaml simulation.constraint_mode = none; '
                                 'see [general] outer_loop.')
    assert render_refs(None) is None and render_refs('plain') == 'plain'


def test_the_gui_names_settings_with_its_own_labels():
    pytest.importorskip('PySide6')
    from frictionsim2d.gui.schema.overrides import gui_text
    assert gui_text('{ref:general.outer_loop=scan_speed}') == (
        'Run parameters › Split run phase by = scan_speed')
    assert gui_text('{ref:simulation.constraint_mode}') == 'Settings › Simulation › Constraint mode'
