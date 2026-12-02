"""The integrity panel: rows of snapshot views and window traces, a column per load or angle.

A panel is a list of rows (``plot_config.PanelRow``: ``side``, ``top``,
``trace``, ``gap``, ``energy_balance``) drawn for each point of one material
and stack in a stored dataset. ``columns`` picks what the columns sweep (load
or angle); the other one gives one figure per value. Without ``rows`` the
panel is the legacy AFM layout of the published figures (side view, a top view
per layer, sheet T, the bilayer gap), drawn call for call as before.

Snapshots and settings groups come from :class:`.plot_tables._DatasetRunFiles`;
traces from the stored ``integrity_traces`` analysis, keyed by its ``run_id``
(``<material>/l<layers>/<f|p><load>/a<angle>``).
"""
# pylint: disable=too-many-locals,too-many-arguments,too-many-branches

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pydantic import TypeAdapter, ValidationError

from ..core.config import IntegritySettings
from ..core.observables import AFM_LIKE, EV_A_TO_NN
from .plot_config import (EnergyBalanceRow, GapRow, PanelRow, SideRow, TopRow,
                          TraceRow)
from .plot_mixin_base import PlotDataError
from .plot_style import GEM24_COLORS
from .snapshot_geometry import kinetic_temperature

logger = logging.getLogger(__name__)

__all__ = ['LEGACY_LOADS', 'draw_integrity_panel', 'legacy_rows']

#: The loads of the legacy layout when a spec names none (nN).
LEGACY_LOADS = [2, 5, 10, 20, 30, 50, 70, 85, 100]

STATUS_TEXT = {"halted": "halted (T guard)", "truncated": "truncated", "no_output": "crashed",
               "not_reached": "not reached", "unreadable": "unreadable"}

_HEIGHT = {'side': 1.6, 'top': 2.3, 'trace': 0.9, 'gap': 0.9, 'energy_balance': 0.9}
#: Layer i's colour (tab10 order, so layer_1 blue and layer_2 orange as published).
_LAYER_COLOURS = ('tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple',
                  'tab:brown', 'tab:pink', 'tab:olive', 'tab:cyan')
_CONTEXT_GREYS = ('0.75', '0.4', '0.55')
_LINE_COLOURS = ('k', '0.55', 'tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple')
_SCALED = ('trace', 'gap', 'energy_balance')
_SNAPSHOT_ROWS = ('side', 'top')
#: nN * A in eV.
_NNA_TO_EV = 1.0 / EV_A_TO_NN

_ROWS = TypeAdapter(List[PanelRow])


def layer_colour(name: str, order: int = 0) -> str:
    """Colour of a group: ``layer_<i>`` the i-th tab10 colour, other groups the palette."""
    if name.startswith('layer_') and name[6:].isdigit():
        return _LAYER_COLOURS[(int(name[6:]) - 1) % len(_LAYER_COLOURS)]
    return GEM24_COLORS[order % len(GEM24_COLORS)]


def legacy_rows(groups: Dict[str, Any], layer: int) -> List[Any]:
    """The published AFM layout as rows: side view, a top view per layer (upper
    first), sheet T on 270-400 K and, for a bilayer, the L2 - L1 gap."""
    layers = [n for n in ('layer_2', 'layer_1') if n in groups]
    rows: List[Any] = [SideRow(groups=layers, context=['tip_all'] if 'tip_all' in groups else [],
                               colors={'tip_all': '0.75'}, axis='x', zlim=[25.0, 40.0],
                               label='side: z (Å)')]
    for n in layers:
        if layer == 2:
            text = ("top view, upper layer" if n == 'layer_2' else "top view, lower layer")
            text += "\ny (Å)"
        else:
            text = "top view\ny (Å)"
        rows.append(TopRow(layer=int(n[6:]), label=text))
    rows.append(TraceRow(channels=['temp_sheet_3d'], ref=300.0, ylim=[270.0, 400.0],
                         label='sheet T (K)'))
    if layer == 2:
        rows.append(GapRow(pairs=[[2, 1]], label='gap (Å)'))
    return rows


def _layer_names(groups: Dict[str, Any]) -> List[str]:
    """``layer_<i>`` groups, upper first."""
    found = [n for n in groups if n.startswith('layer_') and n[6:].isdigit()]
    return sorted(found, key=lambda n: -int(n[6:]))


def _interior(groups: Dict[str, Any], layer: int, family: str) -> List[str]:
    """The layers the heating verdict counts: every one (AFM), else all but the
    first and the last (the sheet's thermostatted centre)."""
    names = _layer_names(groups)
    if family in AFM_LIKE or layer <= 2:
        return names
    return [n for n in names if n not in ('layer_1', f'layer_{layer}')]


def _slip_pair(row: EnergyBalanceRow, layer: int) -> List[int]:
    return list(row.slip_pair) if row.slip_pair else [layer // 2 + 1, layer // 2]


@dataclass
class _Plan:
    """What one panel draws: the rows, and the channels they read."""
    rows: List[Any]
    family: str
    layer: int
    needed: List[str] = field(default_factory=list)
    optional: List[str] = field(default_factory=list)


def _energy_channels(row: EnergyBalanceRow, family: str, layer: int
                     ) -> Tuple[List[str], List[str], List[str], float]:
    """Heat, force and ``[x, y]`` displacement channels of an energy row, and its sign.

    A slip displacement is named ``comx_L<hi>-comx_L<lo>`` and resolved by
    :func:`_displacement`."""
    sheet = family not in AFM_LIKE
    heat = row.heat or (['w_thermostat_center'] if sheet
                        else ['w_thermostat_tip', 'w_thermostat_sub'])
    force = row.force or ['lfx', 'lfy']
    if row.displacement:
        return heat, force, list(row.displacement), 1.0 if row.sign is None else row.sign
    if row.slip_pair or sheet:
        hi, lo = _slip_pair(row, layer)
        disp = [f'comx_L{hi}-comx_L{lo}', f'comy_L{hi}-comy_L{lo}']
        return heat, force, disp, -1.0 if row.sign is None else row.sign
    return heat, force, ['tipx', 'tipy'], 1.0 if row.sign is None else row.sign


def _plan(plot_config: dict, groups: Dict[str, Any], family: str, layer: int) -> _Plan:
    """The rows of the panel, checked against the stack, and the channels they read."""
    raw = plot_config.get('rows')
    if not raw:
        if family not in AFM_LIKE:
            raise PlotDataError(f"integrity_panel: a {family} panel needs rows "
                                f"(only an AFM run has a default layout)")
        rows = legacy_rows(groups, layer)
    else:
        try:
            rows = _ROWS.validate_python(
                [r.model_dump(exclude_unset=True) if hasattr(r, 'model_dump') else r
                 for r in raw])
        except ValidationError as exc:
            raise PlotDataError(f"integrity_panel rows: {exc}") from exc
    plan = _Plan(rows, family, layer)

    def bad(i: int, row: Any, text: str) -> PlotDataError:
        return PlotDataError(f"integrity_panel row {i + 1} ({row.kind}): {text}")

    def check_layer(i: int, row: Any, n: Any) -> None:
        if not isinstance(n, int) or not 1 <= n <= layer:
            raise bad(i, row, f"layer {n} is not one of 1..{layer}")

    for i, row in enumerate(rows):
        if isinstance(row, SideRow):
            for g in (row.groups or []) + (row.context or []):
                if g not in groups:
                    raise bad(i, row, f"no group {g!r} in the run (has {sorted(groups)})")
        elif isinstance(row, TopRow):
            if row.layer is None:
                raise bad(i, row, "needs layer")
            check_layer(i, row, row.layer)
            if f'layer_{row.layer}' not in groups:
                raise bad(i, row, f"no group layer_{row.layer} in the run")
        elif isinstance(row, TraceRow):
            if not row.channels:
                raise bad(i, row, "needs channels")
            if row.band and row.ref is None:
                raise bad(i, row, "band needs ref")
            for g in row.band_groups or []:
                if g not in groups:
                    raise bad(i, row, f"no group {g!r} in the run")
            plan.needed += row.channels
        elif isinstance(row, GapRow):
            for pair in row.pairs or []:
                if len(pair) != 2:
                    raise bad(i, row, f"pair {pair} is not [upper, lower]")
                for n in pair:
                    check_layer(i, row, n)
            plan.needed += [f'comz_L{n}' for pair in _pairs(row, layer) for n in pair]
        elif isinstance(row, EnergyBalanceRow):
            if row.slip_pair:
                for n in row.slip_pair:
                    check_layer(i, row, n)
            heat, force, disp, _ = _energy_channels(row, family, layer)
            plan.optional += heat
            plan.needed += force + [c for d in disp for c in d.split('-')]
    return plan


def _pairs(row: GapRow, layer: int) -> List[List[int]]:
    return [list(p) for p in row.pairs] if row.pairs else \
        [[i + 1, i] for i in range(layer - 1, 0, -1)]


def _traces(plotter: Any, plot_config: dict, prefix: str, plan: _Plan
            ) -> Dict[str, pd.DataFrame]:
    """``run_id -> its samples in step order`` for the points of ``prefix``."""
    source = plot_config['traces_file']
    table = plotter._table(source, ['run_id', 'step'])  # pylint: disable=protected-access
    missing = sorted({c for c in plan.needed if c not in table.columns})
    if missing:
        dataset = source.get('dataset') if isinstance(source, dict) else source.dataset
        raise PlotDataError(
            f"integrity_panel: the stored integrity_traces over {dataset} has no "
            f"column(s) {missing}; run FrictionSim2D analyse run integrity_traces "
            f"{dataset} --param channels=all and give traces_file "
            f"params {{\"channels\": \"all\"}}")
    table = table[table['run_id'].str.startswith(prefix)].sort_values(['run_id', 'step'])
    return dict(list(table.groupby('run_id')))


def _status(plotter: Any, plot_config: dict, run: Any, prefix: str
            ) -> Tuple[Dict[Tuple[float, float], str], Dict[Tuple[float, float], bool]]:
    """``(load, angle) -> status`` for the titles, and ``-> passed`` for the scale."""
    if plot_config.get('status_file'):
        st = plotter._table(plot_config['status_file'],  # pylint: disable=protected-access
                            ['run_id', 'force', 'status'])
        st = st[st['run_id'].str.startswith(prefix)]
        angles = st['angle'].astype(float) if 'angle' in st else [0.0] * len(st)
        status = {(float(f), float(a)): s
                  for f, a, s in zip(st['force'].astype(float), angles, st['status'])}
        return status, {k: v == 'complete' for k, v in status.items()}
    status = run.statuses(plot_config.get('title_status') or 'completion')
    return status, {k: v == 'complete' for k, v in run.statuses('verdict').items()}


@dataclass
class _Figure:
    """One figure: its ``(load, angle)`` columns and the value the figure holds fixed."""
    columns: List[Tuple[float, float]]
    fixed: float


def _figures(plot_config: dict, run: Any, legacy: bool) -> Tuple[str, List[_Figure]]:
    by = plot_config.get('columns') or 'load'
    loads = plot_config.get('loads')
    angles = plot_config.get('angles')
    if legacy and loads is None:
        loads = LEGACY_LOADS
    loads = [float(v) for v in (loads if loads else run.loads())]
    if angles:
        angles = [float(v) for v in angles]
    else:
        angles = [0.0] if legacy and by == 'load' else run.angles()
    if by == 'load':
        return by, [_Figure([(load, a) for load in loads], a) for a in angles]
    return by, [_Figure([(load, a) for a in angles], load) for load in loads]


def _figure_name(filename: str, by: str, fixed: float, many: bool, pressure: bool) -> str:
    key, tag = ('{angle}', f'a{fixed:g}') if by == 'load' else \
        ('{load}', f"{'p' if pressure else 'f'}{fixed:g}")
    name = filename.replace(key, f'{fixed:g}')
    if many and name == filename:
        stem, dot, ext = filename.rpartition('.')
        name = f'{stem}_{tag}.{ext}' if dot else f'{filename}_{tag}'
    return name


def _side(a: Any, row: SideRow, typ: np.ndarray, xyz: np.ndarray, groups: Dict[str, Any],
          angle: float) -> None:
    colors = row.colors or {}
    context = row.context or []
    names = row.groups if row.groups is not None else \
        [n for n in _layer_names(groups) if n not in context]
    if row.axis == 'x':
        h = xyz[:, 0]
    elif row.axis == 'y':
        h = xyz[:, 1]
    else:
        rad = np.deg2rad(angle)
        h = xyz[:, 0] * np.cos(rad) + xyz[:, 1] * np.sin(rad)
    drawn = np.zeros(len(typ), dtype=bool)
    for k, g in enumerate(context):
        m = np.isin(typ, list(groups[g]))
        drawn |= m
        a.scatter(h[m], xyz[m, 2], s=0.3, c=colors.get(g, _CONTEXT_GREYS[k % 3]), lw=0,
                  rasterized=True)
    coloured = np.zeros(len(typ), dtype=bool)
    for k, g in enumerate(names):
        m = np.isin(typ, list(groups[g]))
        coloured |= m
        a.scatter(h[m], xyz[m, 2], s=0.5, c=colors.get(g, layer_colour(g, k)), lw=0,
                  rasterized=True)
    if row.zlim and coloured.any():
        zc = np.median(xyz[coloured, 2])
        a.set_ylim(zc - row.zlim[0], zc + row.zlim[1])
    elif (drawn | coloured).any():
        z = xyz[drawn | coloured, 2]
        a.set_ylim(z.min() - 4.0, z.max() + 4.0)
    a.tick_params(labelsize=7)


def _top(a: Any, row: TopRow, typ: np.ndarray, xyz: np.ndarray, box: Dict[str, Any],
         groups: Dict[str, Any], kinetics: Optional[Tuple[np.ndarray, np.ndarray]]) -> None:
    name = f'layer_{row.layer}'
    m = np.isin(typ, list(groups[name]))
    lx, ly = box["x"][1] - box["x"][0], box["y"][1] - box["y"][0]
    a.scatter((xyz[m, 0] - box["x"][0]) % lx, (xyz[m, 1] - box["y"][0]) % ly,
              s=1.2, c=row.color or layer_colour(name), lw=0, rasterized=True)
    a.set_xlim(0, lx)
    a.set_ylim(0, ly)
    a.set_aspect("equal")
    a.tick_params(labelsize=6)
    if row.show_T:
        text = "T_end: no velocities"
        if kinetics is not None:
            text = f"T_end = {kinetic_temperature(kinetics[0][m], kinetics[1][m]):.0f} K"
        a.text(0.03, 0.95, text, transform=a.transAxes, va='top', fontsize=7,
               bbox={'fc': 'w', 'ec': 'none', 'alpha': 0.8, 'pad': 1})


def _column(data: pd.DataFrame, name: str) -> np.ndarray:
    """A channel, or ``A-B`` for the difference of two."""
    if '-' in name:
        left, right = name.split('-', 1)
        return data[left].to_numpy(float) - data[right].to_numpy(float)
    return data[name].to_numpy(float)


class _Ranges:  # pylint: disable=too-few-public-methods
    """The y range each axes' data spans, for the shared scales."""

    def __init__(self) -> None:
        self.span: Dict[Tuple[int, int], Tuple[float, float]] = {}

    def add(self, key: Tuple[int, int], y: np.ndarray) -> None:
        y = np.asarray(y, dtype=float)
        y = y[np.isfinite(y)]
        if not y.size:
            return
        lo, hi = self.span.get(key, (np.inf, -np.inf))
        self.span[key] = (min(lo, float(y.min())), max(hi, float(y.max())))


def _trace(a: Any, row: TraceRow, data: Optional[pd.DataFrame], sigma_t: Optional[float],
           ranges: _Ranges, key: Tuple[int, int]) -> None:
    if row.band and sigma_t is not None:
        k = row.band_sigma if row.band_sigma is not None else IntegritySettings().heating_sigma
        a.axhspan(row.ref - k * sigma_t, row.ref + k * sigma_t, color='0.9', lw=0)
    if data is not None:
        for k, ch in enumerate(row.channels):
            y = data[ch].to_numpy(float)
            a.plot(y, lw=0.7, c=_LINE_COLOURS[k % len(_LINE_COLOURS)], label=ch)
            ranges.add(key, y)
    if row.ref is not None:
        a.axhline(row.ref, c="0.6", lw=0.5, ls="--")
    if row.ylim:
        a.set_ylim(*row.ylim)
    a.tick_params(labelsize=7)


def _gap(a: Any, row: GapRow, data: Optional[pd.DataFrame], layer: int,
         ranges: _Ranges, key: Tuple[int, int]) -> None:
    if data is not None:
        start = IntegritySettings().gap_start_samples
        for k, (hi, lo) in enumerate(_pairs(row, layer)):
            g = data[f'comz_L{hi}'].to_numpy(float) - data[f'comz_L{lo}'].to_numpy(float)
            if row.relative:
                g = g - np.median(g[:start])
            a.plot(g, lw=0.7, c=_LINE_COLOURS[k % len(_LINE_COLOURS)], label=f'L{hi}-L{lo}')
            ranges.add(key, g)
    a.tick_params(labelsize=7)


def _energy(a: Any, row: EnergyBalanceRow, data: Optional[pd.DataFrame], plan: _Plan,
            ranges: _Ranges, key: Tuple[int, int]) -> None:
    a.tick_params(labelsize=7)
    if data is None:
        return
    heat, force, disp, sign = _energy_channels(row, plan.family, plan.layer)
    dx = [np.diff(_column(data, d), prepend=_column(data, d)[:1]) for d in disp]
    work = sign * np.cumsum(sum(data[f].to_numpy(float) * d for f, d in zip(force, dx)))
    work = np.nan_to_num(work) * _NNA_TO_EV
    a.plot(work, lw=0.8, c='tab:red', label='W friction')
    ranges.add(key, work)
    present = [h for h in heat if h in data and data[h].notna().any()]
    if not present:
        a.text(0.03, 0.95, 'no thermostat tally', transform=a.transAxes, va='top', fontsize=7)
        return
    q = sum(data[h].to_numpy(float) - data[h].to_numpy(float)[0] for h in present)
    a.plot(q, lw=0.8, c='tab:green', label='Q thermostat')
    ranges.add(key, q)
    ratio = q[-1] / work[-1] if work[-1] else np.nan
    a.text(0.03, 0.95, f'Q/W = {ratio:.3g}', transform=a.transAxes, va='top', fontsize=7)


def _sigma_t(rows: Sequence[Any], snaps: Dict[Tuple[float, float], Any],
             groups: Dict[str, Any], plan: _Plan) -> Dict[int, float]:
    """sigma_T / T (= sqrt(2 / 3N)) of each banded trace row, N from any snapshot."""
    first = next((s for s in snaps.values() if s is not None), None)
    out: Dict[int, float] = {}
    if first is None:
        return out
    typ = first[0]
    for i, row in enumerate(rows):
        if isinstance(row, TraceRow) and row.band:
            names = row.band_groups or _interior(groups, plan.layer, plan.family)
            n = int(np.isin(typ, list(set().union(*(groups[g] for g in names)))).sum())
            if n:
                out[i] = row.ref * np.sqrt(2.0 / (3.0 * n))
    return out


def _default_label(row: Any) -> str:
    if isinstance(row, SideRow):
        return 'side: z (Å)'
    if isinstance(row, TopRow):
        return f'top view, L{row.layer}\ny (Å)'
    if isinstance(row, TraceRow):
        return ', '.join(row.channels)
    if isinstance(row, GapRow):
        return 'Δgap (Å)' if row.relative else 'gap (Å)'
    return 'energy (eV)'


def _legend(row: Any, layer: int) -> bool:
    if isinstance(row, TraceRow):
        return len(row.channels) > 1
    if isinstance(row, GapRow):
        return len(_pairs(row, layer)) > 1
    return isinstance(row, EnergyBalanceRow)


def _scale(ax: Any, rows: Sequence[Any], policy: Optional[str], ranges: _Ranges,
           passed: Sequence[bool]) -> None:
    """Apply ``scale`` to the trace, gap and energy rows (row by row)."""
    ncols = ax.shape[1]
    for i, row in enumerate(rows):
        if row.kind not in _SCALED or (isinstance(row, TraceRow) and row.ylim):
            continue
        with_data = [j for j in range(ncols) if (i, j) in ranges.span]
        if policy is None:
            source = with_data if isinstance(row, GapRow) else []
        elif policy == 'shared':
            source = with_data
        elif policy == 'shared_passing':
            source = [j for j in with_data if passed[j]]
        else:
            source = []
        if not source:
            continue
        lims = [ax[i, j].get_ylim() for j in source]
        lo, hi = min(v[0] for v in lims), max(v[1] for v in lims)
        for j in range(ncols):
            ax[i, j].set_ylim(lo, hi)
            span = ranges.span.get((i, j))
            if policy == 'shared_passing' and j not in source and span is not None \
                    and (span[0] < lo or span[1] > hi):
                peak = max(abs(span[0]), abs(span[1]))
                ax[i, j].text(0.97, 0.06, f'off scale: |max| {peak:.3g}',
                              transform=ax[i, j].transAxes, ha='right', va='bottom', fontsize=7,
                              color='firebrick',
                              bbox={'fc': 'w', 'ec': 'firebrick', 'lw': 0.5, 'pad': 1})


def draw_integrity_panel(plotter: Any, plot_config: dict, run: Any, layer: int) -> None:
    """Every figure of one integrity-panel spec over an open ``_DatasetRunFiles``."""
    import matplotlib.pyplot as plt  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    from .integrity import read_snapshot, read_velocities  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    material = plotter._required(plot_config, 'material')  # pylint: disable=protected-access
    filename = plotter._required(plot_config, 'filename')  # pylint: disable=protected-access
    legacy = not plot_config.get('rows')
    all_groups = run.groups()
    groups = ({n: v for n, v in all_groups.items() if n in ("layer_1", "layer_2", "tip_all")}
              if legacy else all_groups)
    plan = _plan(plot_config, groups, run.family, layer)
    prefix = f"{material.replace('-', '_')}/l{layer}/"
    pressure = run.load_kind == 'pressure'
    traces = _traces(plotter, plot_config, prefix, plan)
    status, passed = _status(plotter, plot_config, run, prefix)
    by, figures = _figures(plot_config, run, legacy)
    show_status = plot_config.get('status_title') is not False
    want_velocities = any(isinstance(r, TopRow) and r.show_T for r in plan.rows)
    unit = 'GPa' if pressure else 'nN'

    for figure in figures:
        rows = plan.rows
        heights = [r.height or _HEIGHT[r.kind] for r in rows]
        ncols = len(figure.columns)
        fig, ax = plt.subplots(len(rows), ncols,
                               figsize=(2.5 * ncols, 0.4 + sum(heights)),
                               gridspec_kw={'height_ratios': heights}, squeeze=False)
        snaps: Dict[Tuple[float, float], Any] = {}
        for load, angle in figure.columns:
            path = run.snapshot(load, 'final', angle)
            snaps[(load, angle)] = None if path is None else (
                *read_snapshot(path), read_velocities(path) if want_velocities else None)
        sigma_t = _sigma_t(rows, snaps, groups, plan)
        ranges = _Ranges()
        lengths: Dict[int, int] = {}
        for j, (load, angle) in enumerate(figure.columns):
            st = status.get((load, angle), "complete" if not status else "not_reached")
            label = f"{load:g} {unit}" if by == 'load' else f"{angle:g}°"
            failing = st != "complete" and show_status
            ax[0, j].set_title(label + (f"\n{STATUS_TEXT.get(st, st)}" if failing else ""),
                               fontsize=10, color="firebrick" if failing else "k")
            snap = snaps[(load, angle)]
            rid = f"{prefix}{'p' if pressure else 'f'}{load:g}/a{angle:g}"
            data = traces.get(rid)
            if data is not None:
                lengths[j] = len(data)
            for i, row in enumerate(rows):
                a = ax[i, j]
                if row.kind in _SNAPSHOT_ROWS:
                    if snap is None:
                        a.text(0.5, 0.5, "no snapshot", ha="center", va="center",
                               transform=a.transAxes)
                        a.set_axis_off()
                    elif isinstance(row, SideRow):
                        _side(a, row, snap[0], snap[1], groups, angle)
                    else:
                        _top(a, row, snap[0], snap[1], snap[2], groups, snap[3])
                elif isinstance(row, TraceRow):
                    _trace(a, row, data, sigma_t.get(i), ranges, (i, j))
                elif isinstance(row, GapRow):
                    _gap(a, row, data, layer, ranges, (i, j))
                else:
                    _energy(a, row, data, plan, ranges, (i, j))
                if j == 0:
                    a.set_ylabel(row.label or _default_label(row), fontsize=8)
                    if _legend(row, layer) and a.lines:
                        a.legend(fontsize=6, frameon=False)
        if plot_config.get('end_marker') and lengths:
            longest = max(lengths.values())
            for i, row in enumerate(rows):
                if row.kind not in _SCALED:
                    continue
                for j in range(ncols):
                    ax[i, j].set_xlim(0, longest - 1)
                    if lengths.get(j, longest) < longest:
                        ax[i, j].axvline(lengths[j] - 1, c='firebrick', lw=0.8, ls=':')
        _scale(ax, rows, plot_config.get('scale'), ranges,
               [passed.get(c, False) for c in figure.columns])
        fig.suptitle(_title(plot_config, material, layer, run.family, legacy, by,
                            figure.fixed, unit), fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        name = _figure_name(filename, by, figure.fixed, len(figures) > 1, pressure)
        output_path = plotter.output_dir / name
        fig.savefig(output_path, dpi=plot_config.get('dpi', 100))
        plt.close(fig)
        plotter.written.append(output_path)
        logger.info("Generated plot: %s", output_path)


def _title(plot_config: dict, material: str, layer: int, family: str, legacy: bool,
           by: str, fixed: float, unit: str) -> str:
    title = plot_config.get('title')
    if title:
        return title.replace('{angle}', f'{fixed:g}').replace('{load}', f'{fixed:g}')
    if legacy:
        kind = "bilayer" if layer == 2 else "monolayer"
        return (f"{material} {kind} (L{layer}): end of slide; "
                "grey tip, blue lower, orange upper layer")
    held = f"angle {fixed:g}°" if by == 'load' else f"{fixed:g} {unit}"
    return f"{material}, {layer} layers ({family}), {held}: end of slide"
