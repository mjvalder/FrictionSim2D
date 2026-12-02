# Output schema

The two machine-readable exports `postprocess read --export` writes into a simulation
root's `outputs/`. How they are produced, and what reads them, is in
[postprocessing.md](../guides/postprocessing.md).

---

## `output_full_<size>.json` (schema 3)

```jsonc
{
  "schema": 3,                       // int, always 3
  "size": "100x100y",                // str, the export key
  "generated_by": "FrictionSim2D",   // str, constant
  "units": {                         // {column: unit}, from the observable registry
    "time": "step",                  //   'time' is always 'step'
    "nf": "nN", "lfx": "nN", "lfy": "nN",
    "comz_L3": "A",
    "lateral_force": "nN",           //   derived
    "cof": "1"                       //   derived, dimensionless
  },
  "metadata": {
    "families": ["afm"],                       // [str], sorted
    "models": ["afm"],                         // [str], sorted
    "materials": ["h_MoS2"],                   // [str], sorted, underscored
    "material_types": {                        // {str: [str]}, five fixed keys
      "b_type": [], "h_type": ["h_MoS2"], "t_type": [], "p_type": [], "other": []
    },
    "potentials": ["pot_sw_h-MoS2"],           // [str], sorted
    "temperatures": [300.0],                   // [float], sorted
    "sizes": ["100x100y"],                     // [str], sorted
    "layers": [1, 2],                          // [int], sorted; [] for sheet-like
    "speeds": [2.0],                           // [float], sorted
    "substrates": ["Si"],                      // [str], sorted; [] for sheet-like
    "tip_materials": ["Si"],                   // [str], sorted; [] for sheet-like
    "tip_radii": [25.0],                       // [float], sorted; [] for sheet-like
    "loads_by_kind": {                         // {kind: {load: [angles]}}
      "force": {"30.0": [0.0, 90.0]},
      "pressure": {}
    },
    "tiers": ["peratom", "raw", "window"],     // [str], sorted
    "ntimestep": 500,                          // int, longest window frame
    "time_series": [1000, 2000, 3000],         // [int], the first complete frame
    "summary_definition": {                    // which COF made the summary numbers
      "cof": "ratio_of_means: mean(LF)/mean(NF)",
      "skip_fraction": 0.2,
      "source": "frictionsim2d.data.models.summarise_run"
    }
  },
  "runs": [                                    // sorted by
                                               // (rel_path, load_kind, load, angle, speed)
    {
      "model": "afm",                          // str, the top directory
      "family": "afm",                         // str, from provenance.json
      "material": "h_MoS2",                    // str, underscored join key
      "materials": ["h-MoS2"],                 // [str], as written on disk
      "flake_material": null,                  // str | null
      "size": "100x100y",                      // str
      "size_x": 100.0, "size_y": 100.0,        // float
      "substrate": "Si",                       // str | null
      "substrate_amorphous": true,             // bool | null
      "tip_material": "Si",                    // str | null
      "tip_radius": 25.0,                      // float | null
      "temperature": 300.0,                    // float
      "layers": 2,                             // int | null (the L{n} path level)
      "potential": "pot_sw_h-MoS2",            // str | null
      "rel_path": "afm/h-MoS2/100x_100y/sub_aSi_tip_Si_r25/K300/pot_sw_h-MoS2/L2",
      "load_kind": "force",                    // 'force' | 'pressure' | 'none' (PES)
      "load": 30.0,                            // float
      "angle": 0.0,                            // float, SIGNED
      "speed": 2.0,                            // float
      "n_layers": 2,                           // int, the resolved layer count
      "tiers": {                               // absent tiers are absent keys
        "window": {
          "columns": ["time", "nf", "lfx", "lfy", "lateral_force", "cof"],
          "data": [[1000, 30.0, 3.0, 0.0, 3.0, 0.1]],
          "attrs": {"lf_schema": 2, "lf_corrected": false}
        },
        "raw":     {"columns": ["time", "raw_nf", "raw_lfx"],
                    "data": [[100, 30.1, 2.9]],
                    "attrs": {"lf_schema": 2, "lf_corrected": false}},
        "peratom": {"columns": ["time", "n_contact"],
                    "data": [[1000, 12.0]],
                    "attrs": {"lf_schema": 2, "lf_corrected": false}}
      },
      "post": {"gap_min": 3.1, "deflect_max": 0.4},  // {} when no data/final_*.data
      "status": "complete",          // schema 3: complete | truncated | no_output | unreadable | not_reached
      "status_detail": "",           //   why, e.g. "window 20/50 rows"
      "n_rows": {"window": 50},      //   rows actually read, per tier
      "expected_rows": {"window": 50},  // rows the config says, per tier ({} if unknown)
      "provenance": {...}            // schema 3: the run's record, physics config, geometry, this load's ramp
    }
  ]
}
```

Four rules the JSON cannot state:

1. **One file per size.** `runs` holds every load point of every run at that size.
2. **`time` is kept in every tier.** The v1 export dropped it and reconstructed one
   global axis from the metadata, so two runs of different lengths could not be drawn
   together.
3. **`lateral_force` and `cof` are derived onto the window tier only.** No other tier
   carries them.
4. **`post` is `{}`** when the run has no `data/final_*.data`, and for the two PES
   families, whose load point has no matching file.

A **PES run** has `"load_kind": "none"`, `"load": 0.0`, and exactly one `window` tier
parsed from `results/pes_scan.csv`. Calling its absent load a force of 0.0 nN would put
a fictitious point on every load axis.

### Schema 3 additions

Schema 3 is schema 2 plus new keys only; nothing from schema 2 is renamed, removed or
changes meaning. The plot stack reads schema 2 and schema 3 files, and **draws only
`complete` points**: `truncated`, `no_output`, `unreadable` and `not_reached` entries are
skipped (a schema 2 record has no `status` and counts as complete).

- **Four status keys per `runs[]` entry**: `status`, `status_detail`, `n_rows`,
  `expected_rows`. Every load point the run's config expects is exported, so a load
  that wrote nothing appears as `no_output` (or `not_reached` after an earlier failure
  of the same chained script) with empty `tiers`, instead of vanishing.
- **`provenance` block per `runs[]` entry**: the run's `provenance.json` record, the
  physics slice of `provenance/config.json`, the built geometry, and this load's
  `ramp` / `load_achieved`. An unreadable record yields only `error`,
  `provenance_sha256` and `config`.
- **`metadata.provenance`**: every provenance leaf pooled over runs (not load points),
  as `{"value": v}` when all runs agree or `{"values": {v: n_runs}}` when they differ;
  plus `config_hashes`, `seeds_unique` and `seeds_shared_across_runs`. Seeds, the file
  hash, `execution` and the per-load ramp fields are never pooled.
- **`metadata.status_counts`**: `{status: n}` over every load point of the size, zeros
  included. Without `--complete-only` that is exactly the `runs[]` entries; with it the
  counts still cover every point, including the non-complete ones left out of `runs[]`.
- **The v2 `metadata` keys** (`loads_by_kind`, `speeds`, `materials`, ...) cover only
  points that have data (`complete`/`truncated`), as before.
- `--complete-only` on `postprocess read` restricts the export and the summary CSV to
  `complete` points.
- **Legacy truncation rule.** A slide-family point whose config gives no expected row
  count (no `settings` in `provenance/config.json`) is `truncated` when its window is
  more than three rows shorter than the longest window of the same family and size.
  PES and indent points are never judged this way: their row counts follow the scan
  grid and the indent protocol.

A **v1 file has no `"schema"` key at all**, and the plot stack refuses it with a
`PlotDataError` naming the command that replaces it:

```bash
FrictionSim2D postprocess read <root> --export
```

---

## `summary_<size>.csv`

One row per load point. Column order:

1. **Identity** — `model, family, material, materials, flake_material, size, size_x,
   size_y, substrate, substrate_amorphous, tip_material, tip_radius, temperature,
   layers, potential, rel_path, load_kind, load, angle, speed, tiers, status,
   status_detail`.
   `materials` is `'+'.join(...)`, `tiers` is `';'.join(sorted(...))`, and `layers` is
   the **resolved** count — the `L{n}` path level for the AFM-like models, and
   `provenance.json`'s `layer_type_map` for the sheet-like ones, which emit no `L{n}`
   level at all.
2. **The fourteen `RunSummary` scalars** — `mean_cof, std_cof, mean_lf, std_lf, mean_nf,
   std_nf, mean_lfx, std_lfx, mean_lfy, std_lfy, skip_fraction, ntimesteps,
   time_series_hash, is_complete`. Here `is_complete` is `status == "complete"` **and**
   `summarise_run`'s own check (non-empty window, role columns resolved), so a point
   tagged `complete` can still read `False`.
3. **Family-specific extras** — `pes_*` for a PES
   run, the retract features for `indent`, the slide distance and driven-COM drift for a
   slide family. The header therefore differs between families *by design*; the frame
   does not. Two campaigns of the same family concatenate directly, and two of different
   families concatenate through `pd.concat`, which fills the missing extras with `NaN`.
4. **`mean_lf_sx_sy, mean_lf_fx_fy`** — the two alternative lateral-force definitions,
   `NaN` where the frame carries no `react_x`/`react_y` or `drive_fx`/`drive_fy`.
5. **`gap_min, deflect_max, gap_min_il, corrugation_max`** — the post-stream channels,
   `NaN` where the family has none.

**Every number in this file comes from `frictionsim2d.data.models.summarise_run`**, the single COF
on the store path — the same function the AiiDA node reads. In
particular `mean_cof` is `mean(LF)/mean(NF)`, computed after discarding the first
`skip_fraction` (0.2 by default) of the run as transient.

`cof_slope` is a **different quantity**: the slope of a linear fit of lateral force
against normal load across a load sweep. Both are legitimate; they have different names
because calling them by one name is how a single run reported two COFs. The COF
histogram plots `cof_slope`, and its axis says so.

---

