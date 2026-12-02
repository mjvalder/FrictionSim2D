"""The composable integrity panel: legacy layout, rows, angles, sheet stacks."""
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use('Agg')

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from frictionsim2d.postprocessing.plot_config import (IntegrityPanelPlot,  # noqa: E402
                                                      PlotDocument)
from frictionsim2d.postprocessing.plot_data import Plotter, PlotDataError  # noqa: E402
from tests.helpers import integrity_panel as ip  # noqa: E402

GOLDEN = Path(__file__).resolve().parents[1] / 'fixtures' / 'golden' / 'integrity_panel_legacy.png'
#: The matplotlib the golden image was rendered with; another version may
#: rasterise text differently, so the pixel check runs only under this one.
GOLDEN_MPL = '3.9.1'

SHEET_ROWS = [
    {'kind': 'side', 'groups': ['layer_3', 'layer_2'], 'context': ['layer_1', 'layer_4']},
    {'kind': 'top', 'layer': 3, 'show_T': True},
    {'kind': 'top', 'layer': 2},
    {'kind': 'trace', 'channels': ['temp_center_3d'], 'ref': 300, 'band': 'heating_sigma'},
    {'kind': 'energy_balance'},
    {'kind': 'gap', 'pairs': [[2, 1], [3, 2], [4, 3]], 'relative': True},
    {'kind': 'trace', 'channels': ['lfx', 'lfy']},
]


@pytest.fixture
def stored(monkeypatch):
    """``select_result_node`` serving ``tables[name]`` for any dataset."""
    from frictionsim2d.analysis import store  # pylint: disable=import-outside-toplevel
    tables = {}

    def select(name, dataset, params=None, version=None):  # pylint: disable=unused-argument
        table = tables.get(name)
        if table is None:
            return None
        content = store._to_csv(table)  # pylint: disable=protected-access
        return SimpleNamespace(get_content=lambda mode='rb': content)

    monkeypatch.setattr(store, 'select_result_node', select)
    return tables


def _render(tmp_path, spec):
    plotter = Plotter(data_dirs=[], labels=[], output_dir=str(tmp_path))
    plotter.generate_plot(spec)
    return plotter


def _titles(monkeypatch):
    import matplotlib.axes  # pylint: disable=import-outside-toplevel
    titles = []
    original = matplotlib.axes.Axes.set_title
    monkeypatch.setattr(matplotlib.axes.Axes, 'set_title',
                        lambda self, label, *a, **k: (titles.append(label),
                                                      original(self, label, *a, **k))[1])
    return titles


def _sheet_spec(**extra):
    return {'plot_type': 'integrity_panel', 'filename': 'sheet.png', 'material': 'M',
            'dataset': 'paper', 'layer': 4, 'rows': SHEET_ROWS,
            'traces_file': {'analysis': 'integrity_traces', 'dataset': 'paper',
                            'params': {'channels': 'all'}}, **extra}


# --- the legacy layout ---------------------------------------------------------

def test_the_legacy_layout_draws_as_before(tmp_path, monkeypatch, stored):
    if matplotlib.__version__ != GOLDEN_MPL:
        pytest.skip(f'golden image rendered with matplotlib {GOLDEN_MPL}')
    from matplotlib.testing.compare import compare_images  # pylint: disable=import-outside-toplevel
    stored['integrity_traces'] = ip.traces('afm')
    fetch = ip.install(monkeypatch, tmp_path, 'afm')
    _render(tmp_path, dict(ip.LEGACY_SPEC))
    assert compare_images(str(GOLDEN), str(tmp_path / 'legacy.png'), tol=0) is None
    assert [k for k, *_ in fetch.asked] == ['final', 'final']


def test_a_sheet_panel_needs_rows(tmp_path, monkeypatch, stored):
    stored['integrity_traces'] = ip.traces('sheet')
    ip.install(monkeypatch, tmp_path, 'sheet')
    spec = _sheet_spec()
    del spec['rows']
    with pytest.raises(PlotDataError, match='sheetonsheet panel needs rows'):
        _render(tmp_path, spec)


# --- columns and figures ------------------------------------------------------

def test_a_load_sweep_is_one_figure_per_angle(tmp_path, monkeypatch, stored):
    stored['integrity_traces'] = ip.traces('sheet')
    ip.install(monkeypatch, tmp_path, 'sheet')
    titles = _titles(monkeypatch)
    plotter = _render(tmp_path, _sheet_spec())
    assert [p.name for p in plotter.written] == ['sheet_a0.png', 'sheet_a90.png']
    assert titles[:2] == ['1 GPa', '20 GPa\nhalted (T guard)']
    assert titles[2:4] == ['1 GPa', '20 GPa\nnot reached']


def test_an_angle_sweep_is_one_figure_per_load(tmp_path, monkeypatch, stored):
    stored['integrity_traces'] = ip.traces('sheet')
    ip.install(monkeypatch, tmp_path, 'sheet')
    titles = _titles(monkeypatch)
    plotter = _render(tmp_path, _sheet_spec(columns='angle', loads=[1],
                                            filename='p{load}.png'))
    assert [p.name for p in plotter.written] == ['p1.png']
    assert titles[:2] == ['0°', '90°']


def test_one_figure_keeps_its_filename(tmp_path, monkeypatch, stored):
    stored['integrity_traces'] = ip.traces('sheet')
    ip.install(monkeypatch, tmp_path, 'sheet')
    plotter = _render(tmp_path, _sheet_spec(angles=[90]))
    assert [p.name for p in plotter.written] == ['sheet.png']


def test_status_title_can_be_off(tmp_path, monkeypatch, stored):
    stored['integrity_traces'] = ip.traces('sheet')
    ip.install(monkeypatch, tmp_path, 'sheet')
    titles = _titles(monkeypatch)
    _render(tmp_path, _sheet_spec(angles=[0], status_title=False))
    assert titles[:2] == ['1 GPa', '20 GPa']


# --- rows ---------------------------------------------------------------------

def test_the_side_view_runs_along_the_sliding_direction(tmp_path, monkeypatch, stored):
    import matplotlib.axes  # pylint: disable=import-outside-toplevel
    stored['integrity_traces'] = ip.traces('sheet')
    ip.install(monkeypatch, tmp_path, 'sheet')
    xs = []
    original = matplotlib.axes.Axes.scatter
    monkeypatch.setattr(matplotlib.axes.Axes, 'scatter',
                        lambda self, x, *a, **k: (xs.append(np.asarray(x)),
                                                  original(self, x, *a, **k))[1])
    _render(tmp_path, _sheet_spec(loads=[1], rows=[{'kind': 'side'}]))
    # every layer sits on the same 20 x 20 grid of 2 A: along x at 0 degrees the
    # positions are x; at 90 degrees, y -- the same set either way, so check one
    # point: the first atom is at x=0, y=0, the second at x=2, y=0.
    at0, at90 = xs[0], xs[4]
    assert at0[1] == pytest.approx(2.0) and at90[1] == pytest.approx(0.0, abs=1e-9)


def test_top_rows_print_the_layer_temperature(tmp_path, monkeypatch, stored):
    import matplotlib.axes  # pylint: disable=import-outside-toplevel
    stored['integrity_traces'] = ip.traces('sheet')
    ip.install(monkeypatch, tmp_path, 'sheet', velocities=True)
    texts = []
    original = matplotlib.axes.Axes.text
    monkeypatch.setattr(matplotlib.axes.Axes, 'text',
                        lambda self, x, y, s, *a, **k: (texts.append(s),
                                                        original(self, x, y, s, *a, **k))[1])
    _render(tmp_path, _sheet_spec(angles=[0]))
    temps = [t for t in texts if t.startswith('T_end')]
    assert len(temps) == 1 and temps[0].endswith(' K'), 'one show_T row, one snapshot'
    assert any(t.startswith('Q/W = ') for t in texts)


def test_a_row_naming_a_missing_layer_says_which(tmp_path, monkeypatch, stored):
    stored['integrity_traces'] = ip.traces('sheet')
    ip.install(monkeypatch, tmp_path, 'sheet')
    with pytest.raises(PlotDataError, match=r'row 1 \(top\): layer 7 is not one of 1..4'):
        _render(tmp_path, _sheet_spec(rows=[{'kind': 'top', 'layer': 7}]))
    with pytest.raises(PlotDataError, match=r"row 1 \(side\): no group 'tip_all'"):
        _render(tmp_path, _sheet_spec(rows=[{'kind': 'side', 'context': ['tip_all']}]))
    with pytest.raises(PlotDataError, match='band needs ref'):
        _render(tmp_path, _sheet_spec(rows=[{'kind': 'trace', 'channels': ['lfx'],
                                             'band': 'heating_sigma'}]))


def test_a_channel_the_stored_traces_lack_names_the_param(tmp_path, monkeypatch, stored):
    stored['integrity_traces'] = ip.traces('sheet').drop(columns=['lfx'])
    ip.install(monkeypatch, tmp_path, 'sheet')
    with pytest.raises(PlotDataError, match=r"no column\(s\) \['lfx'\].*channels=all"):
        _render(tmp_path, _sheet_spec())


def test_an_energy_row_without_a_tally_says_so(tmp_path, monkeypatch, stored):
    import matplotlib.axes  # pylint: disable=import-outside-toplevel
    stored['integrity_traces'] = ip.traces('sheet').drop(columns=['w_thermostat_center'])
    ip.install(monkeypatch, tmp_path, 'sheet')
    texts = []
    original = matplotlib.axes.Axes.text
    monkeypatch.setattr(matplotlib.axes.Axes, 'text',
                        lambda self, x, y, s, *a, **k: (texts.append(s),
                                                        original(self, x, y, s, *a, **k))[1])
    _render(tmp_path, _sheet_spec(angles=[0], rows=[{'kind': 'energy_balance'}]))
    assert 'no thermostat tally' in texts


def test_shared_passing_scale_tags_the_failed_point(tmp_path, monkeypatch, stored):
    import matplotlib.axes  # pylint: disable=import-outside-toplevel
    stored['integrity_traces'] = ip.traces('sheet')
    ip.install(monkeypatch, tmp_path, 'sheet')
    texts = []
    original = matplotlib.axes.Axes.text
    monkeypatch.setattr(matplotlib.axes.Axes, 'text',
                        lambda self, x, y, s, *a, **k: (texts.append(s),
                                                        original(self, x, y, s, *a, **k))[1])
    _render(tmp_path, _sheet_spec(angles=[0], scale='shared_passing', end_marker=True,
                                  rows=[{'kind': 'gap', 'pairs': [[3, 2]]}]))
    assert [t for t in texts if t.startswith('off scale')] == ['off scale: |max| 25']


def test_an_afm_panel_can_be_composed_too(tmp_path, monkeypatch, stored):
    stored['integrity_traces'] = ip.traces('afm')
    ip.install(monkeypatch, tmp_path, 'afm')
    plotter = _render(tmp_path, {
        **ip.LEGACY_SPEC, 'loads': [10, 20],
        'rows': [{'kind': 'side', 'context': ['tip_all']},
                 {'kind': 'energy_balance'},
                 {'kind': 'trace', 'channels': ['temp_sheet_3d'], 'ref': 300,
                  'band': 'heating_sigma'}]})
    assert [p.name for p in plotter.written] == ['legacy.png']


# --- schema -------------------------------------------------------------------

def test_rows_keep_their_kind_through_an_exclude_unset_dump():
    plot = IntegrityPanelPlot.model_validate(_sheet_spec())
    rows = plot.model_dump(exclude_unset=True)['rows']
    assert [r['kind'] for r in rows] == ['side', 'top', 'top', 'trace', 'energy_balance',
                                         'gap', 'trace']
    doc = PlotDocument.model_validate({'plots': [_sheet_spec()]})
    assert doc.plots[0].rows[4].kind == 'energy_balance'


def test_an_unknown_row_option_is_refused():
    with pytest.raises(ValueError):
        IntegrityPanelPlot.model_validate(_sheet_spec(rows=[{'kind': 'top', 'colour': 'r'}]))
