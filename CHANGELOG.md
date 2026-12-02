# Changelog

Behaviour changes a user of older results or settings needs to know about. Current
behaviour is documented in [documentation/](documentation/README.md).

## Postprocessing: schema-3 exports and the COF definition

**Figures drawn before this rework used a different COF.** The plot stack averaged an
element-wise `cof` column over *all* samples (`df.mean()`); it now reads
`summary_<size>.csv`, whose `mean_cof` is `ratio_of_means` — `mean(LF)/mean(NF)` after
dropping the first `skip_fraction`. The new definition is the tribology convention and
is the one the store keeps, but the two disagree by more than
rounding wherever a run has a load ramp or a slow start.

**Any figure already in a paper or a talk must be regenerated and re-read, not assumed
unchanged.** The export records which definition produced its numbers, under
`metadata.summary_definition`, so a reader can tell from the file rather than from its
date.

Two smaller changes in the same direction:

- A **potential or temperature sweep** used to collapse: the v1 nested tree had no level
  for either, so two runs differing only in those landed on one leaf and the last one
  walked won. A v1 figure over such a sweep is missing an arm.
- **Per-layer columns beyond `L2`** (`comz_L3`, `pe_sum_L4`, …) reached v1 exports under
  their native `v_comz_L3` names and were invisible to every consumer keyed on channel
  names.

## Removed: central database, REST API and `db`/`api` commands

The `db` and `api` command groups, the central PostgreSQL summary database and its
REST API were removed. Share results as AiiDA archives instead (`FrictionSim2D aiida
export` / `aiida import-archive`, see [documentation/guides/aiida.md](documentation/guides/aiida.md)).

The `database` section of `settings.yaml` is gone with them; the local AiiDA store is
the only database. An old settings file with a `database:` block still
loads: the block is ignored, with one warning.

- The GUI's former *Central* source (the shared summary database over its REST API)
  is gone; a workspace that remembered it falls back to the Local store.
- `db://` data directories in plot documents were removed with it; a `data_dir` that
  starts with `db://` raises `PlotDataError`. Use `aiida://dataset/<name>`, or export
  a tree with `FrictionSim2D aiida export-results <label> <dir>` and use that directory.

## Removed: AiiDA submission and AiiDA settings

There is no AiiDA submission: `aiida submit`, `run --aiida` and `run_with_aiida` were
removed. In `settings.yaml`:

- `enabled` and `lammps_code_label` are removed (AiiDA is import-only); an
  old settings file naming them loads with one warning.

Several fields that used to live here are gone: the settings that named a
second CalcJob for postprocessing on the HPC (never built — postprocessing
always runs locally), a provenance on/off switch (provenance is always
written now), a results-import on/off switch (an AiiDA WorkChain step that
ran unconditionally regardless of the switch), a mode enum consolidating
three flags that already agreed with each other, and the whole SSH-transport
block (host/workdir/user/port/key file) for the SSH-connected remote mode,
which is removed (see [documentation/guides/aiida.md](documentation/guides/aiida.md) for the two supported remote
workflows). See `docs/superpowers/specs/TO-DO/future-works.md`
§15.3/§15.4/§15.6 for the closed triage of each.

## Removed (2026-11): quench run settings

`quench.run_local`, `quench.n_procs` and `quench.allow_generate` were removed. An old
settings file that names them still loads, with one `DeprecationWarning`; they
are ignored. Use `FrictionSim2D run quench … --local` to quench on this machine.

## Moved: `frictionsim2d/core/` split

`frictionsim2d/core/` was split into `core/` + `run/` + `potentials/` + `lattice/`. The old
`frictionsim2d.core.run` / `frictionsim2d.core.potential_manager` paths no longer exist — import from
the canonical modules (`run/simulate.py`, `potentials/manager.py`,
`lattice/matching.py`, `builders/simulation_base.py`). There are no compatibility shims.
