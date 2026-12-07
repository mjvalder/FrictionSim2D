# Postprocessing

A simulation root goes in, `outputs/` comes out. `postprocess read` walks every run
under a root, reads its results files, and writes two machine-readable exports plus the
completeness reports. `postprocess plot` reads those exports — never the raw tree — and
draws figures from a validated plot document.

A "run" is one `provenance.json`. The walk is `frictionsim2d.run.tree.discover_runs`, and the
directory is parsed by `frictionsim2d.run.naming.parse_run_path`, so the potential, the
temperature, the twist and every other sweep axis reach the export as typed fields
rather than as directory names nobody parsed.

---

## The output tree

```
<simulation root>/
  afm/ sheetonsheet/ indent/ pes_tip/ pes_sheet/     the runs
  outputs/
    output_full_<size>.json          every run's time series, schema 3
    summary_<size>.csv               one row per load point
    incomplete_files_<size>.txt      every load point whose status is not complete,
                                     one line each with a [status] suffix
    incomplete_materials_<size>.txt  the materials those points belong to
```

A *size* is the `100x100y` token built from the run's `size_x`/`size_y` (the run
directory itself is spelled `100x_100y`). One export file
per size, because a size is the one axis along which two runs are rarely compared
directly.

An incomplete run is **flagged, not dropped**: it stays in both exports and is listed in
the reports. Flagging a run and discarding it are different decisions, and only the
first belongs to the reader.

Every field of the two exports — the `output_full_<size>.json` document and the
`summary_<size>.csv` columns — is specified in [output-schema.md](../reference/output-schema.md).

---

## Migration

**Figures drawn before the schema-3 rework used a different COF.** `mean_cof` is now
`ratio_of_means` — `mean(LF)/mean(NF)` after dropping the first `skip_fraction` — where
the old plot stack averaged an element-wise `cof` column. Any figure already in a paper
or a talk must be regenerated and re-read; `metadata.summary_definition` in the export
records which definition produced its numbers. The full note, with the two smaller
changes made alongside, is in the [changelog](../../CHANGELOG.md).

---

## Analyses

An analysis turns one AiiDA dataset (`FrictionSim2D aiida dataset`, see
[aiida.md](aiida.md#6-postprocessing-datasets-and-queries)) into one table. The code is
`frictionsim2d/analysis/`; every analysis is registered in `frictionsim2d/analysis/catalogue.py`.

- **Integrity-pass rule.** Every analysis reads only the dataset's points whose integrity
  verdict is `pass`. Each point it leaves out is recorded as `(point_uuid, reason)` in the
  result's `dropped` attribute (`n_dropped` extra). Two exceptions read every point,
  failed ones included: `run_status` and `integrity_traces`.
- **Stored and reused.** A result is a CSV (`SinglefileData`) made by the calcfunction
  `record_analysis` from the dataset's table `Dict` and a params `Dict`, in the Group
  `friction2d/analyses/<dataset>`. `analyse run` with the same name, version, params
  and dataset (and the same stored results it reads) returns the stored table instead of
  computing again; `--force` recomputes.
- **Reuse is keyed on the dataset name**, not on its content: a dataset deleted and
  rebuilt under the same name with other points reuses the old results. Rerun with
  `--force` after rebuilding a dataset. Deleting a dataset
  (`frictionsim2d.aiida.steps.delete_dataset`) deletes every analysis result computed from it,
  with a warning and their count in its return value.
- **Read results.** The period analyses (below) read a stored `sheet_geometry` result,
  and `sliding_physics` the newest stored `contact` result. Each is linked as an input of
  the result and is part of its reuse key: a new `sheet_geometry` result (or version)
  makes them compute again.
- **Archives.** `FrictionSim2D aiida export <set>` carries the stored results of every
  dataset built from that set, with their `record_analysis` nodes and the dataset table
  `Dict`s they read. On `import-archive`, an analysis Group whose label already exists in
  the profile is imported as `<label>_<n>` (aiida-core's collision rule). Its results are
  then not found under `friction2d/analyses/<dataset>`: rerun them with `analyse run`.
- **Families.** An analysis refuses a dataset of a family it does not read; no analysis
  joins across simulation types, and only `pes_landscape` has PES columns.
- **Identity columns.** `run` and `run_state` tables carry `run_uuid, material, layer,
  load, load_kind, angle`; `material` tables carry `material, layer`. Two exceptions,
  keyed by `run_id` (`<material>/l<layers>/f<load>/a<angle>`, the frozen tables' id):
  `integrity_traces` and `run_status`. `analyse run` refuses a non-empty table without
  its identity columns.

### Catalogue

| Name | Level | Families | Computes |
|---|---|---|---|
| `run_status` | run_state | afm, sheetonsheet | The verdict status of every point, failed ones included. |
| `integrity_traces` | run_state | afm, sheetonsheet | Window-tier traces and the stored integrity measures of every point with a trace, failed points included. |
| `sheet_geometry` | material | afm, sheetonsheet | Lattice period (`period_x_top`) and surface geometry of each material's built sheet. |
| `period_summary` | run | afm, sheetonsheet | Per run: COF, LF and NF over its whole lattice periods after the spring-loading transient; summary-shaped (`cof`, `lf`, `nf`), so plots read it as summaries. |
| `cof_ranking` | material | afm | Each material's whole-period COF over the load window, and its rank. |
| `contact` | run_state | afm | Tip-sheet contact, interlocking and LJ energy of the load and final snapshots. |
| `stick_slip` | run | afm | Ring period, lateral-force period, slips and energy oscillation of the tip trajectory. |
| `sliding_physics` | run | afm, sheetonsheet | Per-run scales and sliding descriptors (taxlib port), plus the shear strength joined from the newest stored `contact` result (left out, with a note, when none is stored). |
| `pes_landscape` | run | pes_sheet, pes_tip | Barrier, corrugation, curvature and Prandtl-Tomlinson eta of each PES grid. |

`FrictionSim2D analyse list` prints the name, version, level and families.

### Parameters

Pass each as `--param NAME=VALUE` (repeatable); a dict or list value is JSON text.

- **Period source** (`period_summary`, `cof_ranking`, `contact`, `stick_slip`,
  `sliding_physics`): where the lattice period `a_x` comes from.
  - `period_x` (default none): material -> `period_x_top` (Å), used as given.
  - `geometry_dataset` (default none): the dataset whose stored `sheet_geometry`
    supplies it (run or reused). With neither, the analysed dataset's own stored
    `sheet_geometry` supplies it (run or reused).
  - `lattice` (default `{}`): material -> Å, the fallback for a material with no
    geometry row. A run with neither is dropped: it has no whole periods.
- `loads` (default `(10, 20, 30, 50)` nN): the load window of `cof_ranking`, `contact`,
  `stick_slip`.
- `angle` (default `0.0`): the scan angle read by `cof_ranking`, `contact`, `stick_slip`,
  `sliding_physics`. Only 0° runs are cut into periods (`a_x` is along x).
- `layer` (default `2`): the layer `cof_ranking` ranks.
- `trib_index` (default none): `cof_ranking`'s tribology-index JSON (`materials`,
  `tribIndex`, `dev`), given as content so the params hash covers it.
- `taxlib_a` (default `{}`): material -> the lattice `a` taxlib scales by
  (`stick_slip`, `sliding_physics`); a material not in it takes `a_x`.
- `k`, `a` (no defaults): `pes_landscape`'s spring (eV/Å²) and lattice period (Å, one
  number or material -> Å) of the eta; either missing leaves `pt_eta` NaN.
- `materials`, `layer` (default none: every point): the points `integrity_traces`
  traces. `materials` is a list (JSON text or comma-separated on the command line), in
  either spelling (`h-MoS2` or `h_MoS2`). The full table of a 156-material campaign is
  about 1.4 million rows; select what a figure needs.
- `run_status`, `sheet_geometry`: no parameters.

### `analyse` commands

```bash
FrictionSim2D analyse list
FrictionSim2D analyse run NAME DATASET [--param NAME=VALUE ...] [--force] [--profile TEXT]
FrictionSim2D analyse show NAME DATASET [--rows INT] [--param NAME=VALUE ...] [--profile TEXT]
FrictionSim2D analyse export NAME DATASET OUT.csv [--param NAME=VALUE ...] [--profile TEXT]
```

- `run` prints the row count, the dropped count and the result's uuid.
- `show` prints the stored result's extras and its first `--rows` (default 10) rows.
- `export` writes the stored result's CSV.
- `show` and `export` read the newest result under exactly the `--param`s given, the
  others at their defaults (hashed as `run` hashes them). With no `--param`, that is
  the default-params result. When there is none but results under other params are
  stored, they refuse and name those params.

---

## Plot documents

A minimal document:

```json
{
  "data_dirs": ["/data/campaign_a"],
  "labels": ["campaign A"],
  "plots": [
    {
      "plot_type": "summary",
      "x_axis": "force",
      "y_axis": "lf",
      "filter_size": "100x100y",
      "filename": "lf_vs_load.png",
      "add_linear_fit": true
    }
  ]
}
```

`data_dirs` holds directories containing an `outputs/`, and must name at least one — a
document with none can draw nothing. `labels` has one entry per `data_dir`. Start one
with:

```bash
FrictionSim2D postprocess plot --init plots.json --data-dir /data/campaign_a
```

### Reading the AiiDA store

A `data_dir` can name the local AiiDA store directly: `aiida://dataset/<name>` (a dataset
made by `FrictionSim2D aiida dataset`, see
[aiida.md](aiida.md#6-postprocessing-datasets-and-queries)). A `db://` URI raises
`PlotDataError` (see the [changelog](../../CHANGELOG.md)).

---|---|
| `side` | the final snapshot along the sliding direction (`axis`: `slide`, `x`, `y`) against z; `groups` in colour, `context` grey |
| `top` | one layer, wrapped into the box; `show_T` prints its end-of-slide temperature from the snapshot velocities, its sliding drift removed |
| `trace` | any `integrity_traces` column; `ref` + `band: heating_sigma` shades the heating threshold of the integrity verdict |
| `gap` | `comz_L<upper> - comz_L<lower>` per pair, `relative` to its start |
| `energy_balance` | heat the thermostat removed (Q) against frictional work (W), eV; Q/W at the end of the slide |

`scale: shared_passing` puts a row's columns on the y range of the points that passed and
tags the others "off scale"; `end_marker` marks where a halted point's traces stop.

A row reading more than `temp_sheet_3d` / `comz_L1` / `comz_L2` needs those channels in
the stored traces: run `FrictionSim2D analyse run integrity_traces <dataset> --param
channels=all` and give `traces_file` the same params. Example, a 4-layer sheet stack:

```json
{"plot_type": "integrity_panel", "filename": "pSnS_{angle}.png", "material": "p_SnS",
 "dataset": "<dataset>", "layer": 4, "scale": "shared_passing", "end_marker": true,
 "traces_file": {"analysis": "integrity_traces", "dataset": "<dataset>",
                 "params": {"channels": "all"}},
 "rows": [
   {"kind": "side", "groups": ["layer_3", "layer_2"], "context": ["layer_1", "layer_4"]},
   {"kind": "top", "layer": 3, "show_T": true},
   {"kind": "top", "layer": 2, "show_T": true},
   {"kind": "trace", "channels": ["temp_center_3d"], "ref": 300, "band": "heating_sigma",
    "label": "centre T (K)"},
   {"kind": "energy_balance"},
   {"kind": "gap", "pairs": [[2, 1], [3, 2], [4, 3]], "relative": true},
   {"kind": "trace", "channels": ["lfx", "lfy"], "label": "force (nN)"}]}
```

Without `rows`, an AFM panel is the published layout (side view, a top view per layer,
sheet T, the bilayer gap) at angle 0; a sheet panel needs `rows`.

The sheet's interior layers are thermostatted, so their temperature stays near the
target and hides frictional heating; the `energy_balance` row shows where the heat goes.
A Q/W far above 1 means the thermostat removes energy that is not friction work: in
`atom_bonds` runs the layer bonded to the driven one slides with it while still in the
thermostatted `center` group, so the thermostat drags a moving layer.

### External series from a dataset

An `external_series` entry (`summary`, `cof_histogram`) reads either a JSON `file` (+
`path`) or a `dataset`: a `data_dirs` label read from the store. With `dataset`, the
series is the mean of `x_key` and `y_key` over that label's summary rows at each load,
by increasing load; none of the plot's filters apply. Example (the MLIP bars of the
publication histogram):

```json
{"dataset": "deepmd", "x_key": "nf", "y_key": "lf_sx_sy", "label": "DeePMD + D3", "solid": true}
```

Every field of every plot type is listed in [plot-schema.md](../reference/plot-schema.md), generated
from the models by `postprocess plot --schema`.

---

## Settings and presets

Plot style is a `PlotSettings` document. Every section is optional; what you set is
merged over the defaults.

```jsonc
{
  "figure":      {"size": [10, 7], "dpi": 150},
  "fonts":       {"family": "sans-serif", "title": 26, "axis_label": 24,
                  "tick_label": 22, "legend": 16},
  "colors":      {"palette": "gem12"},
  "markers":     {"style": "o", "size": 12},
  "lines":       {"width": 1.3, "fit_style": "--", "fit_alpha": 0.8},
  "grid":        {"show": true, "which": "both", "major_style": "-",
                  "minor_style": ":", "major_alpha": 0.5, "minor_alpha": 0.3},
  "error_bands": {"alpha": 0.2},
  "legend":      {"location": "best"},
  "layout":      {"constrained_layout": false},
  "axes":        {"use_scientific_notation": true, "scilimits": [-3, 4]},
  "export":      {"formats": ["png"], "transparent": false}
}
```

### The `publication` preset

Sized for a single journal column (3.4 in, the APS/Elsevier width), vector-first, with
type that sits correctly against a 9–10 pt body:

```json
{
  "figure": {"size": [3.4, 2.6], "dpi": 600},
  "fonts": {"family": "sans-serif", "title": 9, "axis_label": 9, "tick_label": 8, "legend": 7},
  "colors": {"palette": "gem12"},
  "markers": {"style": "o", "size": 4},
  "lines": {"width": 1.0, "fit_style": "--", "fit_alpha": 0.9},
  "grid": {"show": false, "which": "major", "major_style": "-", "minor_style": ":", "major_alpha": 0.25, "minor_alpha": 0.15},
  "error_bands": {"alpha": 0.18},
  "legend": {"location": "best"},
  "layout": {"constrained_layout": true},
  "axes": {"use_scientific_notation": true, "scilimits": [-3, 4]},
  "export": {"formats": ["pdf", "svg", "png"], "transparent": false}
}
```

```bash
FrictionSim2D postprocess plot plots.json --preset publication
```

**Precedence**, lowest to highest: the defaults, then `--preset`, then `--settings`.

**A list in an override REPLACES the default list; it never extends it.**
`--settings '{"figure": {"size": [8, 6]}}'` gives `[8, 6]`, not `[10, 7, 8, 6]`. There is
no setting for which appending is the right answer.

### Axis labels

An axis with no `x_label`/`y_label` on the plot spec is labelled from the observable
registry: `label_for('nf', 'afm')` is `Normal Load (nN)`, `label_for('comz_L4', ...)` is
`Layer 4 COM z (A)`. An explicit label on the spec still wins — a paper figure sometimes
needs a shorter axis than the honest one.

---

## Commands

`postprocess read`, `postprocess plot`, `postprocess pes-scan`, `postprocess indent` and
`postprocess trajectories` — with every option, including `--export`, `--validate`, `--preset` and `--schema` — are
in [commands.md](../reference/commands.md#postprocess).
