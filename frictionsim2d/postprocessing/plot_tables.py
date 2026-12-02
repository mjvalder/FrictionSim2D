"""Analysis-figure plot types: they read tables and snapshots, not run exports.

Four plot types ported from the publication plotter, which reproduced figures
first drawn by ``ML_taxonomy`` (``scripts/figs/fig_fs2d_article.py``: the period
histogram, contact scatters and sheet profile; ``build_round13_integrity_audit.py``:
the integrity panels). The drawing follows the originals line for line so the
images reproduce. Tables and snapshots come from the store only (stored analysis
results and stored datasets); frozen ``ML_taxonomy`` tables are not read.
"""
# pylint: disable=too-many-locals

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .plot_config import TableSource
from .plot_integrity_panel import draw_integrity_panel
from .plot_mixin_base import PlotDataError, PlotterMixinBase
from .plot_style import GEM24_COLORS
from .run_status import completion_status
from .snapshot_geometry import parse_type_groups, radial_profile

logger = logging.getLogger(__name__)


def _as_source(source: Any) -> TableSource:
    """A ``TableSource`` given as a model or its dump."""
    if isinstance(source, TableSource):
        return source
    if not source:
        raise PlotDataError('table source names no analysis')
    try:
        return TableSource.model_validate(source)
    except ValueError as exc:
        raise PlotDataError(f'table source {source!r}: {exc}') from exc


def _load_aiida_profile(what: str) -> None:
    """The AiiDA profile in effect, or a PlotDataError naming ``what``."""
    try:
        from ..aiida import load_aiida_profile  # pylint: disable=import-outside-toplevel
    except ImportError as exc:  # pragma: no cover - aiida extra absent
        raise PlotDataError(f"{what} needs aiida-core: pip install -e '.[aiida]'") from exc
    load_aiida_profile()


def analysis_table(name: str, dataset: str, version: Any = None,
                   params: Optional[Mapping[str, Any]] = None) -> pd.DataFrame:
    """The newest stored table of analysis ``name`` over ``dataset`` under
    exactly ``params`` (none: the analysis' defaults), as ``analyse run``
    hashes them.

    Never computed here: a missing result raises naming the command that
    computes it; results stored only under other params raise naming them.
    """
    _load_aiida_profile(f'analysis {name}')
    # pylint: disable=import-outside-toplevel
    from ..analysis import catalogue  # noqa: F401  # pylint: disable=unused-import  # registers the analyses in ANALYSES
    from ..analysis import store
    try:
        node = store.select_result_node(name, dataset, params, version=version)
    except (LookupError, ValueError) as exc:
        raise PlotDataError(str(exc.args[0] if exc.args else exc)) from exc
    if node is None:
        at = '' if version is None else f' (version {version})'
        flags = ''.join(f' --param {k}={_param_text(v)}' for k, v in sorted((params or {}).items()))
        raise PlotDataError(f"no stored {name} over {dataset}{at}; run: "
                            f"FrictionSim2D analyse run {name} {dataset}{flags}")
    return store.table_from_csv(node.get_content(mode='rb'))


def _param_text(value: Any) -> str:
    """A param value as ``--param`` takes it: JSON for a list or dict."""
    return json.dumps(value) if isinstance(value, (list, dict)) else str(value)


def load_table(source: Any, required: Sequence[str] = ()) -> pd.DataFrame:
    """Read a stored analysis table (:func:`analysis_table`); raise naming the
    table and any missing column."""
    source = _as_source(source)
    table = analysis_table(source.analysis, source.dataset, source.version, source.params)
    name = f'{source.analysis} over {source.dataset}'
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise PlotDataError(f"{name}: missing column(s) {missing}")
    return table


class _DatasetRunFiles:
    """The settings groups and snapshots of one run, read from a stored dataset through
    :class:`~frictionsim2d.analysis.source.RunSource`: the points of ``material`` at
    ``layer`` layers, every verdict (a failed load is what an integrity
    panel shows), one run only. ``material`` matches the stack as stored
    (``h-MoS2``) or as plots spell it (``h_MoS2``)."""

    def __init__(self, dataset: str, material: str, layer: int) -> None:
        _load_aiida_profile(f'dataset {dataset!r}')
        from ..analysis.source import RunSource  # pylint: disable=import-outside-toplevel
        try:
            self.source = RunSource.from_dataset(dataset)
        except (LookupError, ValueError) as exc:
            raise PlotDataError(str(exc)) from exc
        rows = self.source.all_rows
        names = ['+'.join([m] if isinstance(m, str) else list(m or ()))
                 for m in rows['materials']]
        wanted = material.replace('-', '_')
        keep = (np.array([n.replace('-', '_') == wanted for n in names], dtype=bool)
                & (rows['layers'] == layer).to_numpy())
        self.rows = rows[keep]
        if self.rows.empty:
            self.close()
            raise PlotDataError(f"no point of {material} at layer {layer} "
                                f"in dataset {dataset!r}")
        runs = sorted(set(self.rows['run_uuid']))
        if len(runs) > 1:
            self.close()
            raise PlotDataError(f"{material} at layer {layer} in dataset {dataset!r} "
                                f"is {len(runs)} runs ({runs}); expected one")

    def __enter__(self) -> '_DatasetRunFiles':
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        """Remove the snapshot copies."""
        self.source.close()

    def groups(self) -> dict:
        """``{group: atom types}`` of the run's stored settings."""
        text = self.source.settings_text(next(self.rows.itertuples()))
        return parse_type_groups(text)

    @property
    def family(self) -> str:
        """The run's family (``afm``, ``sheetonsheet``, ...)."""
        return self.source.family

    @property
    def load_kind(self) -> str:
        """``pressure`` when the run's points are pressure loads, else ``force``."""
        kinds = set(self.rows['load_kind'].dropna()) if 'load_kind' in self.rows else set()
        return 'pressure' if kinds == {'pressure'} else 'force'

    def loads(self) -> list:
        """The run's loads, ascending."""
        return sorted({float(v) for v in self.rows['load']})

    def angles(self) -> list:
        """The run's angles, ascending (0 when the rows carry none)."""
        if 'angle' not in self.rows:
            return [0.0]
        return sorted({float(v) for v in self.rows['angle']})

    def statuses(self, kind: str = 'completion') -> dict:
        """``{(load, angle): status}`` of the run's points: the run's completion
        status (a failed-integrity run finished) or, for ``kind='verdict'``,
        the stored integrity verdict."""
        rows = self.rows
        angles = rows['angle'].astype(float) if 'angle' in rows else [0.0] * len(rows)
        pick = str if kind == 'verdict' else (lambda v: str(completion_status(v)))
        return {(float(load), float(angle)): pick(status) for load, angle, status
                in zip(rows['load'].astype(float), angles, rows['verdict_status'])}

    def snapshot(self, load: float, kind: str, angle: float = 0.0) -> Path | None:
        """The stored snapshot of the point at ``load`` (and ``angle``, for a
        ``final`` one), or None."""
        rows = self.rows[np.isclose(self.rows['load'].astype(float), float(load))]
        if kind == 'final' and 'angle' in rows:
            rows = rows[np.isclose(rows['angle'].astype(float), float(angle))]
        if rows.empty:
            return None
        return self.source.snapshot(next(rows.itertuples()), kind)


class PlotTablesMixin(PlotterMixinBase):  # pylint: disable=too-few-public-methods
    """stickslip_period_histogram, contact_cof_scatter, sheet_profile, integrity_panel."""

    @staticmethod
    def _required(plot_config: dict, key: str) -> Any:
        """``plot_config[key]``, or a PlotDataError naming the plot type and key
        (a document being edited may leave them empty; one being rendered may not)."""
        value = plot_config.get(key)
        if value in (None, '', {}):
            raise PlotDataError(f"{plot_config.get('plot_type')} needs {key}")
        return value

    def _require_all(self, plot_config: dict, *keys: str) -> None:
        """:meth:`_required` for each key, before any file is opened."""
        for key in keys:
            self._required(plot_config, key)

    def _table(self, source: Any, required: Sequence[str] = ()) -> pd.DataFrame:
        return load_table(source, required)

    def _run_files(self, plot_config: dict, layer: int):
        """The run a snapshot plot reads: the points of ``material`` at
        ``layer`` in ``dataset``."""
        if not plot_config.get('dataset'):
            raise PlotDataError(f"{plot_config.get('plot_type')} needs dataset")
        return _DatasetRunFiles(plot_config['dataset'],
                                self._required(plot_config, 'material'), layer)

    @staticmethod
    def _load_colors(loads, plot_config: dict) -> list:
        """One colour per load: ``load_colors`` from the spec, else the palette in order."""
        colors = plot_config.get('load_colors') or GEM24_COLORS
        return [colors[i % len(colors)] for i in range(len(loads))]

    def _run_table(self, source: Any, required: Sequence[str],
                   layer: Any = None) -> pd.DataFrame:
        """A per-run table with a ``load_nN`` column and, with ``layer``, only
        the rows of that many layers.

        A stored analysis (``contact``, ``stick_slip``) names the load
        ``force``, as a summary row does, and holds every layer.
        """
        table = self._table(source, [c for c in required if c != 'load_nN'])
        if 'load_nN' not in table.columns and 'force' in table.columns:
            table = table.assign(load_nN=table['force'])
        source = _as_source(source)
        name = f'{source.analysis} over {source.dataset}'
        if 'load_nN' in required and 'load_nN' not in table.columns:
            raise PlotDataError(f"{name}: missing column(s) ['load_nN'] (or 'force')")
        if layer is not None:
            if 'layer' not in table.columns:
                raise PlotDataError(f"{name}: filter_layer needs a 'layer' column")
            table = table[table['layer'] == int(layer)]
        return table

    def _eligible_materials(self, ranking_source: Any) -> pd.DataFrame:
        """Rows of the COF ranking whose ``eligible`` flag is set, indexed by material."""
        r = self._table(ranking_source, ['material', 'eligible'])
        return r[r['eligible'].astype(bool)].set_index('material')

    def _generate_stickslip_period_histogram(self, plot_config: dict) -> None:
        """Lateral-force period / lattice period, one step line per load."""
        self._require_all(plot_config, 'stickslip_file', 'ranking_file')
        s = self._run_table(self._required(plot_config, 'stickslip_file'),
                            ['material', 'load_nN', 'lf_period_A', 'a_x_A', 'lf_period_clear'],
                            plot_config.get('filter_layer'))
        eligible = self._eligible_materials(self._required(plot_config, 'ranking_file'))
        s = s[s['material'].isin(eligible.index) & s['lf_period_clear'].astype(bool)]
        loads = plot_config.get('loads', [10, 20, 30, 50])
        colors = self._load_colors(loads, plot_config)
        bins = np.arange(*plot_config.get('bins_arange', [0.4, 2.6, 0.1]))

        fig, ax = self.new_figure()
        for load, color in zip(loads, colors):
            g = s[s['load_nN'] == load]
            ax.hist(g['lf_period_A'] / g['a_x_A'], bins=bins, histtype='step',
                    lw=plot_config.get('line_width', 2.0), color=color,
                    label=f"{load:g} nN")
        ref = plot_config.get('reference_line', 1)
        if ref is not None:
            ax.axvline(ref, color='k', ls='--', lw=1.2)
        self._finalize_plot(ax, plot_config, 'period_ratio', 'runs')
        self._save_plot(fig, plot_config.get('filename'))

    def _generate_contact_cof_scatter(self, plot_config: dict) -> None:
        """COF vs a tip-contact measure at one state, one colour per load."""
        self._require_all(plot_config, 'contact_file', 'ranking_file', 'x_column')
        from matplotlib import ticker  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

        x_col = self._required(plot_config, 'x_column')
        c = self._run_table(self._required(plot_config, 'contact_file'),
                            ['material', 'load_nN', 'state', x_col],
                            plot_config.get('filter_layer'))
        eligible = self._eligible_materials(self._required(plot_config, 'ranking_file'))
        c = c[(c['state'] == plot_config.get('state', 'load'))
              & c['material'].isin(eligible.index)].copy()
        c['cof'] = [eligible.loc[m, f"cof_{load:g}nN"]
                    for m, load in zip(c['material'], c['load_nN'])]
        loads = plot_config.get('loads', [10, 20, 30, 50])
        colors = self._load_colors(loads, plot_config)
        marker_area = self.settings["markers"]["size"] ** 2 * plot_config.get('marker_scale', 0.8)

        fig, ax = self.new_figure()
        for load, color in zip(loads, colors):
            g = c[c['load_nN'] == load]
            ax.scatter(g[x_col], g['cof'], s=marker_area, color=color,
                       alpha=plot_config.get('alpha', 0.75), edgecolor='none',
                       label=f"{load:g} nN")
        if plot_config.get('y_scale', 'log') == 'log':
            ax.set_yscale('log')
            ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
            ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        if plot_config.get('y_ticks'):
            ax.set_yticks(plot_config['y_ticks'])
        self._finalize_plot(ax, plot_config, x_col, 'cof')
        self._save_plot(fig, plot_config.get('filename'))

    def _generate_sheet_profile(self, plot_config: dict) -> None:
        """Height of the top surface and bottom layer vs distance from the tip axis.

        Reads the stored ``data/load_<L>N.data`` (the loaded state before
        sliding) and the groups of ``lammps/system.in.settings`` of ``material``
        at ``layer`` in ``dataset``. For each layer only its upper sublayer is
        profiled (types whose far-field median z is within ``sublayer_dz`` of the
        highest), relative to that sublayer's far-field median.
        """
        from .integrity import read_snapshot  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

        with self._run_files(plot_config, int(plot_config.get('layer') or 2)) as run:
            self._draw_sheet_profile(plot_config, run, read_snapshot)

    def _draw_sheet_profile(self, plot_config: dict, run: Any, read_snapshot: Any) -> None:
        """:meth:`_generate_sheet_profile` over an open :class:`_DatasetRunFiles`."""
        groups = run.groups()
        top = groups.get('layer_2') or groups.get('layer_1', set())
        bottom = groups.get('layer_1', set()) - top
        loads = plot_config.get('loads', [10, 20, 30, 50])
        colors = self._load_colors(loads, plot_config)
        edges = np.arange(*plot_config.get('radial_bins_arange', [0, 42, 1.5]))
        tip_types = plot_config.get('tip_types', [4, 5, 6])
        apex_depth = plot_config.get('tip_apex_depth', 2.0)
        far_radius = plot_config.get('far_field_radius', 30)
        sublayer_dz = plot_config.get('sublayer_dz', 0.5)
        lw = plot_config.get('line_width', 2.0)

        fig, ax = self.new_figure()
        for load, color in zip(loads, colors):
            snap = run.snapshot(load, 'load')
            if snap is None:
                raise PlotDataError(f"sheet_profile: no loaded snapshot at {load:g} nN")
            typ, xyz, _ = read_snapshot(snap)
            tip = xyz[np.isin(typ, tip_types)]
            axis = tip[tip[:, 2] < tip[:, 2].min() + apex_depth][:, :2].mean(axis=0)
            for group, ls in ((top, "-"), (bottom, "--")):
                m = np.isin(typ, list(group))
                pts, pt = xyz[m], typ[m]
                far = np.linalg.norm(pts[:, :2] - axis, axis=1) > far_radius
                zt = {t: np.median(pts[far & (pt == t), 2])
                      for t in np.unique(pt) if (far & (pt == t)).any()}
                up = np.isin(pt, [t for t, z in zt.items() if z >= max(zt.values()) - sublayer_dz])
                zf = np.median(pts[up & far, 2])
                x, y = radial_profile(pts[up, :2], pts[up, 2], axis, zf, edges)
                ax.plot(x, y, ls, color=color, lw=lw,
                        label=f"{load:g} nN" if ls == "-" else None)
        ax.axhline(0, color="k", lw=0.8)
        ax.plot([], [], "k-", label=plot_config.get('top_label', 'top surface'))
        ax.plot([], [], "k--", label=plot_config.get('bottom_label', 'bottom layer'))
        self._finalize_plot(ax, plot_config, 'r', 'dz')
        self._save_plot(fig, plot_config.get('filename'))

    def _generate_integrity_panel(self, plot_config: dict) -> None:
        """End-of-slide integrity panel of one material and stack.

        A column per load (or, with ``columns: angle``, per angle) and one figure
        per value of the other; rows as ``rows`` lists them, or without ``rows``
        the legacy AFM layout (side view: grey tip, blue lower, orange upper
        layer; a top view per layer; sheet T; for bilayers the interlayer gap on
        one y scale across loads). Snapshots and groups are the stored ones of
        ``material`` at ``layer`` in ``dataset``, failed points included; run
        ids are ``<material>/l<layer>/<f|p><load>/a<angle>``. Drawn in plain
        matplotlib at its own size and dpi, not the shared figure settings
        (:mod:`.plot_integrity_panel`).
        """
        self._require_all(plot_config, 'material', 'traces_file', 'filename')
        layer = int(plot_config.get('layer') or 2)
        with self._run_files(plot_config, layer) as run:
            draw_integrity_panel(self, plot_config, run, layer)
