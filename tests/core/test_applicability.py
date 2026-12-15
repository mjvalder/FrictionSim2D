"""Which settings apply to which run (core/applicability.py)."""
from __future__ import annotations

from pathlib import Path

import pytest

from frictionsim2d.core.applicability import (
    CONFIG_RULES, SECTION_MODELS, SETTINGS_RULES, ignored_settings)
from frictionsim2d.core.config import GlobalSettings, parse_config

REPO = Path(__file__).resolve().parents[2]

SHEET = {'mat': 'h-MoS2', 'pot_type': 'sw'}
AFM = {'2D': dict(SHEET), 'tip': {'mat': 'Si', 'amorph': 'a'},
       'sub': {'mat': 'Si', 'amorph': 'a'}, 'general': {'force': 10}}
SHEETS = {'2D': dict(SHEET), 'general': {'pressure': 1.0}}
HETERO = {'2D-1': dict(SHEET), '2D-2': {'mat': 'h-WS2', 'pot_type': 'sw'},
          'general': {'pressure': 1.0}}


def _with(base, **sections):
    config = {k: dict(v) for k, v in base.items()}
    for name, values in sections.items():
        config.setdefault(name.replace('__', '-'), {}).update(values)
    return config


def _found(config, model, settings=None):
    return {(n.section, n.key, n.kind) for n in ignored_settings(config, model, settings)}


# --------------------------------------------------------------- coverage

@pytest.mark.parametrize('section', sorted(SECTION_MODELS))
def test_every_config_field_has_a_decision(section):
    """A new field fails here until it is given a rule or ALWAYS."""
    assert set(CONFIG_RULES[section].fields) == set(SECTION_MODELS[section].model_fields)


def test_every_settings_field_has_a_decision():
    assert set(SETTINGS_RULES) == set(GlobalSettings.model_fields)
    for group, rules in SETTINGS_RULES.items():
        model = GlobalSettings.model_fields[group].annotation
        assert set(rules.fields) == set(model.model_fields), group


# ------------------------------------------------------- config, both ways

CONFIG_CASES = [
    # (id, config, model, notice expected, notice not expected in the other case)
    ('force in a sheet run', _with(SHEETS, general={'force': 5}), 'sheetonsheet',
     ('general', 'force', 'not_applicable')),
    ('pressure in AFM', _with(AFM, general={'pressure': 1}), 'afm',
     ('general', 'pressure', 'not_applicable')),
    ('bond_spring in AFM', _with(AFM, general={'bond_spring': 5}), 'afm',
     ('general', 'bond_spring', 'not_applicable')),
    ('finite sheet in sheet-on-sheet', _with(SHEETS, general={'finite_sheet': True}),
     'sheetonsheet', ('general', 'finite_sheet', 'not_built')),
    ('hetero_stacking on one material',
     _with(SHEETS, general={'hetero_stacking': 'interleaved'}), 'sheetonsheet',
     ('general', 'hetero_stacking', 'not_applicable')),
    ('twist tolerance without a twist', _with(SHEETS, general={'twist_angle_tol': 0.5}),
     'sheetonsheet', ('general', 'twist_angle_tol', 'not_applicable')),
    ('dispersion on an SW sheet', _with(SHEETS, **{'2D': {'dispersion': 'd3'}}),
     'sheetonsheet', ('2D', 'dispersion', 'not_applicable')),
    ('substrate match on an amorphous substrate', _with(AFM, sub={'match': True}),
     'afm', ('sub', 'match', 'not_applicable')),
    ('substrate match under a finite sheet',
     _with(AFM, sub={'amorph': 'c', 'match': True}, general={'finite_sheet': True}),
     'afm', ('sub', 'match', 'not_applicable')),
    ('a tip in a sheet run', _with(SHEETS, tip={'mat': 'Si'}), 'sheetonsheet',
     ('tip', None, 'not_applicable')),
    ('a flake in the sheet PES scan', _with(SHEETS, Flake={'size': 10}), 'pes_sheet',
     ('Flake', None, 'not_applicable')),
    ('[pes] in a dynamic AFM run', _with(AFM, pes={'grid_n': 5}), 'afm',
     ('pes', None, 'not_applicable')),
    ('tip_load in the sheet scan', _with(SHEETS, pes={'tip_load': 2.0}), 'pes_sheet',
     ('pes', 'tip_load', 'not_applicable')),
    ('grid_n_refine in the tip scan', _with(AFM, pes={'grid_n_refine': 20}), 'pes_tip',
     ('pes', 'grid_n_refine', 'not_applicable')),
    ('[indent] in a dynamic AFM run', _with(AFM, indent={'n_steps': 5}), 'afm',
     ('indent', None, 'not_applicable')),
    ('lattice matching on a one-material flake',
     _with(SHEETS, Flake={'size': 10}, lattice_match={'strain_tol': 0.05}),
     'sheetonsheet', ('lattice_match', None, 'wrong_run')),
    ('lattice matching on one material', _with(SHEETS, lattice_match={'strain_tol': 0.05}),
     'sheetonsheet', ('lattice_match', None, 'wrong_run')),
    ('lattice matching on a twisted stack',
     _with(HETERO, lattice_match={'strain_tol': 0.05}, general={'twist_angle': 5}),
     'sheetonsheet', ('lattice_match', None, 'wrong_run')),
]

APPLIES_CASES = [
    ('force in AFM', _with(AFM, general={'force': 5}), 'afm'),
    ('substrate match under one periodic material',
     _with(AFM, sub={'amorph': 'c', 'match': True}), 'afm'),
    ('pressure in sheet-on-sheet', _with(SHEETS, general={'pressure': 2}), 'sheetonsheet'),
    ('driving spring in AFM', _with(AFM, general={'driving_spring': 20}), 'afm'),
    ('finite sheet in AFM', _with(AFM, general={'finite_sheet': True}), 'afm'),
    ('hetero_stacking on two materials',
     _with(HETERO, general={'hetero_stacking': 'interleaved'}), 'sheetonsheet'),
    ('twist tolerance with a twist',
     _with(SHEETS, general={'twist_angle': 5, 'twist_angle_tol': 0.5}), 'sheetonsheet'),
    ('dispersion on an MLIP sheet',
     _with(SHEETS, **{'2D': {'pot_type': 'mace', 'dispersion': 'd3'}}), 'sheetonsheet'),
    # One material too: the validator reads it (the hetero-only build is an open question).
    ('substrate match on a crystalline substrate',
     _with(AFM, sub={'amorph': 'c', 'match': True}), 'afm'),
    ('a flake in the flake slide', _with(SHEETS, Flake={'size': 10}), 'sheetonsheet'),
    ('[pes] in the tip scan', _with(AFM, pes={'grid_n': 5, 'tip_load': 2.0}), 'pes_tip'),
    ('grid_n_refine in the sheet scan', _with(SHEETS, pes={'grid_n_refine': 20}), 'pes_sheet'),
    ('[indent] in the indent run', _with(AFM, indent={'n_steps': 5}), 'indent'),
    ('lattice matching on an aligned pair',
     _with(HETERO, lattice_match={'strain_tol': 0.05}), 'sheetonsheet'),
    ('lattice matching on a two-material flake',
     _with(SHEETS, Flake={'size': 10}, **{'Flake-1': dict(SHEET), 'Flake-2': dict(SHEET)},
           lattice_match={'strain_tol': 0.05}), 'sheetonsheet'),
    # The GUI holds a pair as [2D] + [2D-2], not [2D-1] + [2D-2].
    ('lattice matching on the GUI\'s pair',
     _with(SHEETS, **{'2D__2': SHEET}, lattice_match={'strain_tol': 0.05}), 'sheetonsheet'),
]


@pytest.mark.parametrize('config, model, expected',
                         [c[1:] for c in CONFIG_CASES], ids=[c[0] for c in CONFIG_CASES])
def test_a_field_where_it_does_not_apply_is_reported(config, model, expected):
    assert expected in _found(config, model)


@pytest.mark.parametrize('config, model',
                         [c[1:] for c in APPLIES_CASES], ids=[c[0] for c in APPLIES_CASES])
def test_a_field_where_it_applies_is_not(config, model):
    assert _found(config, model) == set()


def test_defaults_are_never_reported():
    """A value equal to the default says nothing, wherever it is written."""
    config = _with(SHEETS, general={'force': None, 'bond_spring': ''},
                   **{'2D': {'dispersion': 'none', 'precision': 'float64'}})
    assert _found(config, 'sheetonsheet') == set()


def test_only_wrong_runs_are_errors():
    notices = ignored_settings(_with(SHEETS, lattice_match={}, general={'force': 3}),
                               'sheetonsheet')
    assert {(n.section, n.is_error) for n in notices} == {('lattice_match', True),
                                                          ('general', False)}


# -------------------------------------------------------------- settings

def _settings(**groups):
    settings = GlobalSettings()
    for group, values in groups.items():
        for key, value in values.items():
            setattr(getattr(settings, group), key, value)
    return settings


SETTINGS_CASES = [
    ('AFM geometry in a sheet run', SHEETS, 'sheetonsheet',
     {'geometry': {'tip_reduction_factor': 3.0}},
     ('settings.geometry', 'tip_reduction_factor', 'not_applicable')),
    ('Langevin bands in a sheet run', SHEETS, 'sheetonsheet',
     {'thermostat': {'langevin_boundaries': {}}},
     ('settings.thermostat', 'langevin_boundaries', 'not_applicable')),
    ('sheet hold in AFM', AFM, 'afm', {'simulation': {'sheet_hold_steps': 5}},
     ('settings.simulation', 'sheet_hold_steps', 'not_applicable')),
    ('constraint mode in AFM', AFM, 'afm', {'simulation': {'constraint_mode': 'com_spring'}},
     ('settings.simulation', 'constraint_mode', 'not_applicable')),
    ('quench settings with no amorphous part', _with(AFM, sub={'amorph': 'c'},
                                                     tip={'amorph': 'c'}), 'afm',
     {'quench': {'quench_rate': 1e13}}, ('settings.quench', None, 'not_applicable')),
    ('ReaxFF settings without ReaxFF', AFM, 'afm', {'potential': {'reaxff_safezone': 2.0}},
     ('settings.potential', 'reaxff_safezone', 'not_applicable')),
    ('D3 settings without D3', SHEETS, 'sheetonsheet', {'potential': {'d3_cutoff': 20.0}},
     ('settings.potential', 'd3_cutoff', 'not_applicable')),
    ('edge width without a finite sheet', AFM, 'afm',
     {'geometry': {'finite_sheet_edge_width': 6.0}},
     ('settings.geometry', 'finite_sheet_edge_width', 'not_applicable')),
    ('rigid edges in sheet-on-sheet', SHEETS, 'sheetonsheet',
     {'geometry': {'finite_sheet_sheetonsheet_edge_mode': 'rigid'}},
     ('settings.geometry', 'finite_sheet_sheetonsheet_edge_mode', 'not_built')),
    ('sheet edge mode in AFM', AFM, 'afm',
     {'geometry': {'finite_sheet_sheetonsheet_edge_mode': 'rigid'}},
     ('settings.geometry', 'finite_sheet_sheetonsheet_edge_mode', 'not_applicable')),
]


@pytest.mark.parametrize('config, model, groups, expected',
                         [c[1:] for c in SETTINGS_CASES], ids=[c[0] for c in SETTINGS_CASES])
def test_a_setting_where_it_does_not_apply_is_reported(config, model, groups, expected):
    assert expected in _found(config, model, _settings(**groups))


@pytest.mark.parametrize('config, model, groups', [
    (AFM, 'afm', {'geometry': {'tip_reduction_factor': 3.0}}),
    (SHEETS, 'sheetonsheet', {'simulation': {'sheet_hold_steps': 5}}),
    (AFM, 'afm', {'quench': {'quench_rate': 1e13}}),                    # amorphous tip
    (_with(AFM, general={'finite_sheet': True}), 'afm',
     {'geometry': {'finite_sheet_edge_width': 6.0, 'finite_sheet_afm_edge_mode': 'spring',
                   'finite_sheet_edge_spring_k': 5.0}}),
    (_with(SHEETS, **{'2D': {'pot_type': 'mace', 'dispersion': 'd3'}}), 'sheetonsheet',
     {'potential': {'d3_cutoff': 20.0}}),
], ids=['AFM geometry', 'sheet hold', 'quench', 'finite AFM edges', 'D3'])
def test_a_setting_where_it_applies_is_not(config, model, groups):
    assert _found(config, model, _settings(**groups)) == set()


def test_default_settings_say_nothing():
    assert _found(SHEETS, 'sheetonsheet', GlobalSettings()) == set()
    assert _found(AFM, 'afm', GlobalSettings()) == set()


# --------------------------------------------------------------- examples

EXAMPLE_MODELS = {'afm': 'afm', 'sheetonsheet': 'sheetonsheet', 'pes-tip': 'pes_tip',
                  'pes-sheet': 'pes_sheet', 'indent': 'indent'}


@pytest.mark.parametrize('path', sorted(
    p for p in (REPO / 'examples').glob('*/*.ini') if p.parent.name in EXAMPLE_MODELS),
    ids=lambda p: f'{p.parent.name}/{p.name}')
def test_no_example_is_refused(path):
    model = EXAMPLE_MODELS[path.parent.name]
    errors = [n.render() for n in ignored_settings(parse_config(path), model) if n.is_error]
    assert errors == []


# ------------------------------------------------------- where it is asked

def test_preflight_refuses_a_wrong_run_and_warns_once_per_sweep(caplog):
    from frictionsim2d.run.simulate import _report_ignored_settings  # pylint: disable=import-outside-toplevel
    sweep = [_with(SHEETS, general={'force': 5, 'temp': t}) for t in (300, 400)]
    with caplog.at_level('WARNING'):
        _report_ignored_settings(sweep, 'sheetonsheet', GlobalSettings())
    assert sum('[general] force' in r.message for r in caplog.records) == 1

    with pytest.raises(ValueError, match=r'\[lattice_match\]: no lattice matching'):
        _report_ignored_settings([_with(SHEETS, lattice_match={})], 'sheetonsheet',
                                 GlobalSettings())


def test_the_gui_refuses_what_the_cli_refuses():
    pytest.importorskip('PySide6')
    from frictionsim2d.gui.controllers.document import ConfigDocument  # pylint: disable=import-outside-toplevel
    document = ConfigDocument.from_file(REPO / 'examples' / 'sheetonsheet' / 'basic.ini',
                                        'sheetonsheet')
    assert not [i for i in document.validate().issues if i.kind == 'applicability']
    document.values['lattice_match'] = {'strain_tol': 0.05}
    issues = [i for i in document.validate().issues if i.kind == 'applicability']
    assert [(i.section, i.key) for i in issues] == [('lattice_match', None)]
