# Settings

Every `settings.yaml` section and its defaults.

Settings are global to a run and loaded through `load_settings()` in `frictionsim2d/core/config.py`. Per-run parameters live in `.ini` files instead — see [configuration.md](../guides/configuration.md).

## Where settings come from

`load_settings()` takes the **first readable** of these, and nothing else:

1. An explicit path, passed as `--settings-file` to `run`, `hpc generate`,
   `settings show` and the `aiida` commands that read settings (`import`,
   `recheck`, `postprocess`, `dataset`).
2. `$XDG_CONFIG_HOME/FrictionSim2D/settings.yaml` — in practice
   `~/.config/FrictionSim2D/settings.yaml`.

With neither present, the `GlobalSettings` defaults defined in code are used unchanged.

**A `settings.yaml` in your project root or working directory is not read.** This is the
one thing to know about this file, because `FrictionSim2D settings init` (without
`--global`) writes exactly such a file — deliberately, as a per-run template you then
pass with `--settings-file`. It has no effect on its own.

```bash
FrictionSim2D settings init            # -> ./settings.yaml, for use with --settings-file
FrictionSim2D settings init --global   # -> ~/.config/FrictionSim2D/settings.yaml, machine-wide
FrictionSim2D settings show --origin   # which file is actually in effect
```

Use `--global` for machine-level values (HPC host, queue names, AiiDA profile) and
a per-run file for anything that belongs to one campaign.

For reproducibility, keep a copy of the exact settings file used in your simulation root.

## CLI helpers

```bash
FrictionSim2D settings show [--settings-file PATH] [--origin]
FrictionSim2D settings init [--global] [--force]
FrictionSim2D settings reset [--global] [--yes]
```

See [commands.md](commands.md#settings).

## Top-level sections

- `simulation`
- `thermostat`
- `geometry`
- `output`
- `potential`
- `quench`
- `hpc`
- `aiida`
- `integrity`

## simulation

Defaults:

```yaml
simulation:
  timestep: 0.001
  thermo: 100000
  min_style: cg
  minimization_command: minimize 1e-4 1e-8 1000000 1000000
  neighbor_list: 0.3
  neigh_modify_command: neigh_modify every 1 delay 0 check yes
  slide_run_steps: 500000
  drive_method: virtual_atom
  constraint_mode: none
  sheet_hold_steps: 20000
  halt_temperature_factor: 10.0
  ramp_max_iterations: 40
```

`sheet_hold_steps` is the constant-pressure compression hold before a sheet
slide, the sheet's analogue of tip penetration. `ramp_max_iterations` caps the
AFM settle loop after the load ramp; on exhaustion the run records
`RAMP_STATUS converged=0` and continues.

`halt_temperature_factor` is a physics guard, not a thermostat setting: every
template that integrates in time emits a `fix halt` that ends the run the first
time the global temperature crosses `factor x max([general] temp, 300 K)`.
LAMMPS already aborts on lost atoms; this catches the blow-up that keeps all its
atoms and would otherwise spend the whole step budget. The halt costs only the
point that blew up, since a blow-up is often specific to one load or pressure:

- **Slide** — that point writes no final state, and the script moves on to the
  next load, angle or speed.
- **AFM `system.in` ramp** — the ramp stops at the halted load, since every
  later load would ramp from the blown-up state. The loads already written
  still slide; `slide.in` skips any load with no `load_*.data`.
- Each halt appends a `# HALT stage=… load=… T=… step=…` line to the run's
  `results/halted.txt`. Postprocessing reads it and exports the point with
  status `halted`, with its partial frames dropped.

The HPC jobs run `slide.in` even when `system.in` failed (the two-phase
submission uses `afterany`), so a hard LAMMPS error mid-ramp also keeps the
loads written before it.

The 300 K floor is not cosmetic: a 1 K-target run legitimately reaches tens of
K once minimisation strain energy is released, so a bare `factor x 1 K`
threshold would abort healthy runs.
Set the factor to `0` to disable the guard.

`constraint_mode` options:

- `atom_bonds`
- `com_spring`
- `none`

For sheet-on-sheet with potentials that include internal interlayer interactions, use `constraint_mode: none`.

## thermostat

Defaults:

```yaml
thermostat:
  type: langevin
  time_int_type: nve     # also accepted: time_integration; verlet | respa | nvt | nve
  langevin_boundaries:
    tip:
      fix: [3.0, 0.0]
      thermo: [6.0, 3.0]
    sub:
      fix: [0.0, 0.3]
      thermo: [0.3, 0.6]
```

## geometry

Defaults:

```yaml
geometry:
  tip_reduction_factor: 2.25
  rigid_tip: false
  tip_start_clearance: 20.0
  lat_c_default: 6.0
  finite_sheet_edge_width: 4.0
  finite_sheet_afm_edge_mode: none          # none | spring
  finite_sheet_edge_spring_k: 10.0
  finite_sheet_sheetonsheet_edge_mode: none # none | rigid
  z_vacuum_margin: 8.0
```

`tip_start_clearance` (Å) is the extra height above the contact gap that keeps
the tip clear of the surface during equilibration. The `finite_sheet_*` keys
apply to `[general] finite_sheet = true` runs: the edge band width (Å), the
AFM edge restraint (`spring` tethers edge atoms with a
`finite_sheet_edge_spring_k` eV/Å² spring) and the sheet-on-sheet edge mode.

`z_vacuum_margin` (Å, ≥ 0): every run box is periodic in z, so the builder sets
the box z extent from the atoms it reads: `zlo = zmin - V/2`, `zhi = zmax + V/2`, with
`V = largest pair cutoff + simulation.neighbor_list + z_vacuum_margin`. The cutoff is
the `lj/cut` cutoff, the ILP/KC cutoff (16 Å) under `interlayer_style = ilp/kc`, or the
long-range part of a potential with its own LJ (ReaxFF taper/QEq, REBOMoS 2.5σ). The
indent retract distance is added on top, and sheet slides keep room for the drive's
virtual atom. A build whose deck would leave less than cutoff + skin of vacuum fails.

## output

Defaults:

```yaml
output:
  dump:
    system_init: true
    slide: true
  dump_frequency:
    system_init: 10000
    slide: 10000
  results_frequency: 1000
  channels:
    window: true
    raw: true
    peratom: true
  optional_channels: []
```

### `output.dump` / `output.dump_frequency`

Trajectories (`visuals/*.lammpstrj`), switched and paced per deck:

- `system_init`: the AFM `system.in` (approach and indent), written to
  `L{n}/visuals/system.lammpstrj`.
- `slide`: every sliding and indentation deck.

A settings file that leaves out `system_init` gets the `slide` values for it.

### `output.channels`

Gates which observable sampling tiers get a `fix ave/time` in the generated
LAMMPS input. All three default to `true`, preserving previous behaviour.

| channel | what it samples | cost |
|---|---|---|
| `window` | time-averaged over `results_frequency` — the COF source, and the only tier postprocessing currently ingests | cheap; leave on |
| `raw` | instantaneous samples every 100 fs | runtime + disk |
| `peratom` | per-atom computes, including the neighbour-list-rebuilding `group/group` | the most expensive of the three |

Turning `peratom` off also drops its `group/group` computes, not just the
output file. Turn `raw` and `peratom` off when you are not analysing them —
they cost runtime and disk on every run. See `tests/builders/test_output_channels.py`.

### `output.optional_channels`

Names of opt-in observable channels to enable, beyond the default set.
Channels declared `opt_in=True` in the registry cost measurable runtime and
are emitted only when named here. A name that matches no registry channel is
a build error, not a silent no-op. Empty by default.

## potential

Defaults:

```yaml
potential:
  LJ_type: LJ_base       # also accepted: lj_type
  LJ_cutoff: 11.0        # also accepted: lj_cutoff
  reaxff_safezone: 1.2
  reaxff_mincap: 50
  d3_functional: pbe     # MLIP `dispersion = d3` only (pair_style dispersion/d3)
  d3_damping: bj         # original | bj | zerom | bjm
  d3_cutoff: 16.0        # Angstrom; the periodic box must exceed d3_cutoff + skin
  d3_cn_cutoff: 8.0      # Angstrom
```

The `d3_*` keys only matter for an MLIP sheet with `dispersion = d3`; see
[mlip.md](../simulations/mlip.md) §2.

## quench

Defaults:

```yaml
quench:
  quench_slab_dims: [200, 200, 50]
  quench_rate: 1e12
  quench_melt_temp: 2500.0
  quench_target_temp: 300.0
  timestep: 0.002
  melt_steps: 20000
  equilibrate_steps: 10000
```

Implementation note: model fields also support aliases such as `melt_temp` and `quench_temp`.

These are the conditions an amorphous block is made under, and the key it is
found by. A friction run with an `amorph = a` tip or substrate reuses a block only
if its material, potential file (by sha256) and all six conditions above match,
and it is at least as large as the component; it never melt-quenches. With no
match the run stops before writing anything and prints the
`FrictionSim2D run quench --for CONFIG` line that creates the job (see
[tutorial.md](../start/tutorial.md) §11). The defaults are the conditions of the shipped
amorphous Si block, so the examples find it.

`quench_rate` is in K/s; the quench runs `(melt_temp - quench_temp) / (quench_rate * timestep * 1e-12)` steps (default: 1,100,000), so doubling the rate halves the run. Floats match to 6 significant digits (`1e12` and `1000000000000.0` are the same key).

An older settings file that records other quench conditions no longer finds the
shipped block for **new** runs. `Publication-data/settings.yaml`, for example, says
`timestep: 0.001` (and its trees record `melt_steps` 50000, `equilibrate_steps`
20000), yet those runs were built on the shipped block: the old lookup checked size
only. For a new run, set `quench` back to the shipped conditions above, or make a
block for yours with `run quench`. `aiida rebuild` alone falls back to the shipped
block (same material, potential and a large enough box), with a warning naming the
recorded-vs-actual conditions, so such sets still rebuild.

`quench_slab_dims` is the default crystal slab a quench melts; `run quench --for`
takes the axis-wise maximum of it and the size the run needs. It is not part of the
key.

## hpc

Defaults:

```yaml
hpc:
  scheduler_type: pbs
  queue: null
  partition: null
  account: ""
  hpc_host: null
  hpc_home: null
  log_dir: null          # scheduler -o/-e files; null: logs/ in the simulation root
  scratch_dir: $TMPDIR
  rescue_dir: null       # e.g. $EPHEMERAL -- where a failed copy-back saves the scratch
  copy_back_margin_minutes: 10   # LAMMPS stops this long before the walltime
  num_nodes: 1
  num_cpus: 32
  memory_gb: 62          # 0: leave memory out of the request
  walltime_hours: 20
  max_array_size: 300
  max_concurrent: null   # at most N array tasks at once (PBS max_run_subjobs, SLURM --array=...%N)
  extra_directives: []   # raw header lines without the prefix, e.g. ["--qos=standard"]
  modules: null
  conda_env: null        # e.g. $HOME/envs/lammps -- its bin/ and lib/ go on PATH
  mpi_command: mpirun
  use_tmpdir: true
  preflight: false       # also write hpc/preflight.sh + its submit wrapper
  lammps_scripts: [system.in, slide.in]
  env_lines: []          # extra shell lines, rendered after the environment setup
  lmp_binary: null       # LAMMPS binary (null: `lmp` on PATH)
  gpu: null              # e.g. {ngpus: 1, gpu_type: L40S} -- requested by MLIP job groups
  frameworks: {}         # per-MLIP overlay: {mace: {binary, backend, modules, env_lines, conda_env,
                         #   queue, partition, num_cpus, memory_gb, walltime_hours, max_array_size, gpu}, deepmd: {...}}
```

Job-script generation needs `modules`, `conda_env`, `env_lines`, or a
combination.

MLIP runs (`pot_type = mace | deepmd`) are grouped into their own GPU job
scripts (`run_gpu_mace.pbs`, ...). Each group gets `hpc.frameworks.<framework>`
layered over the base block: `binary` replaces `lmp_binary`, `conda_env`
replaces `conda_env`, `modules` and `env_lines` are appended, and each resource
set there (`queue`, `partition`, `num_cpus`, `memory_gb`, `walltime_hours`,
`max_array_size`, `gpu`) replaces the base value for that group only -- so the
base block describes the classical (CPU) jobs and each framework block only
what differs. There are no named
profiles; keep one settings file per cluster and pass it with
`--settings-file`. Details in [mlip.md](../simulations/mlip.md) §8.

`hpc.frameworks.mace.backend` is `device` (the default: Kokkos GPU, launch flags
`-k on g <hpc.gpu.ngpus> ... -sf kk`) or `host` (CPU, `-sf kk/host`, `hpc.gpu` dropped for that
group). A device-backend MACE group with `hpc.gpu` unset is an error at script
generation, not a silent CPU job. The backend does not change physics, so it is
not part of the run directory name. MACE runs one MPI rank per job, so `ngpus > 1` only helps if Kokkos actually uses the extra GPUs. `hpc.mlip_backend` is internal (set from the overlay) and is refused if written in settings.yaml. How a job fits a cluster (cores, GPUs,
threads) is yours to set in `hpc.num_cpus`, `hpc.gpu` and the overlay's
`env_lines`; nothing is cluster-specific in code. MACE's float32 style is not an
HPC setting: it changes results, so it is the sheet key `precision = float32`
(see [mlip.md](../simulations/mlip.md)).

Job scripts -- PBS and SLURM alike -- read their manifest line, load the
environment, copy the simulation to `scratch_dir` when `use_tmpdir` is on (and
link the campaign's `potentials/`, where MLIP models are staged), run LAMMPS
with `-log lammps/run_<deck>.log`, copy `results/`, `visuals/`, `data/` and the
run logs back, and remove scratch -- only if every file arrived whole. Use
`queue` for PBS and `partition` for SLURM; the other is ignored.

**Logs.** Submit from the simulation root (`qsub hpc/run.pbs`; the generated
`submit_jobs.sh` changes there itself). Scheduler directives expand no shell
variables -- PBS Pro takes `$PBS_O_WORKDIR/logs` literally -- so `log_dir` is a
path relative to the simulation root (default `logs`) or an absolute one; a
leading `$PBS_O_WORKDIR/` or `$SLURM_SUBMIT_DIR/` is dropped, any other variable
is refused at generation. Those scheduler files keep only what the scheduler
writes (e.g. walltime kills) and the copy-back report: everything the task
prints goes to its simulation's own `lammps/job.log`, which the download rsync
line brings home.

**Copy-back safety.** Each output in scratch must exist in the work directory
with the same size; a full or failing file system can let `cp` create a file it
cannot fill and still exit 0. On a mismatch the scratch is not removed, the job
exits 1, and the files that did not arrive are listed. Job-local scratch (PBS
Pro `$TMPDIR`) is wiped when the job ends regardless, so set `rescue_dir` to a
directory on another file system (e.g. `$EPHEMERAL`): the whole scratch is
copied there, checked the same way, and only then removed. With `use_tmpdir`,
LAMMPS is stopped `copy_back_margin_minutes` before the walltime (never earlier
than half of it), so a walltime kill cannot skip the copy-back.

**Site differences.** Clusters disagree on what a job header must carry, so
nothing site-specific is in code:

- `extra_directives` adds raw lines to every job and preflight header, prefixed
  with `#PBS`/`#SBATCH` unless they already start with `#`: `--qos=standard`,
  `--constraint=...`, `--exclusive`, `-l place=scatter`. Framework blocks can add
  their own (e.g. a GPU QoS).
- `memory_gb: 0` drops `--mem` / `mem=` for sites that allocate memory per core
  and reject an explicit request.
- `max_concurrent` throttles an array (`#SBATCH --array=1-N%M`, PBS Pro
  `#PBS -W max_run_subjobs=M`). It is also a framework-block resource, e.g. for a
  per-user GPU limit.
- `mpi_command: srun` also exports `SRUN_CPUS_PER_TASK` from
  `SLURM_CPUS_PER_TASK`, which `srun` stopped inheriting in Slurm 23.11.
- `scratch_dir` names the site's node-local scratch (`$TMPDIR`, `$SLURM_TMPDIR`,
  `/tmp`, ...); on sites without one set `use_tmpdir: false`.

A SLURM cluster in the ARCHER2 style, for example:

```yaml
hpc:
  scheduler_type: slurm
  partition: standard
  account: e123
  num_cpus: 128
  memory_gb: 0
  mpi_command: srun --distribution=block:block --hint=nomultithread
  use_tmpdir: false
  extra_directives: ["--qos=standard"]
  modules: [lammps]
```

With `preflight` (or `hpc generate --preflight`) you also get a check-only
`preflight.sh` (run locally: `bash hpc/preflight.sh`) and a submit wrapper that
runs it on a compute node -- `preflight.pbs` (`qsub hpc/preflight.pbs`) or
`preflight.slurm` (`sbatch hpc/preflight.slurm`), from the simulation root.
Both verify modules/conda, `lmp -h`, array ranges vs manifests, every deck and
the files it reads, pair styles, and log/scratch directories.

For sheet-on-sheet runs, script ordering is adjusted automatically to slide scripts only when needed.

## aiida

Settings of the AiiDA store, which is import-only: no simulation is submitted
through AiiDA, finished runs are imported afterwards. The supported remote
workflows are remote-manual (rsync out, `aiida import` on return) and
hpc-direct (AiiDA runs in the HPC's own conda env, archive brought home) — see
[aiida.md](../guides/aiida.md). None of these fields enters a run's parameter blocks.

`aiida import`, `aiida postprocess` and `aiida dataset` read this block (and
`integrity`) from `--settings-file` when given, else from the per-user
settings file.

Defaults:

```yaml
aiida:
  profile: null                     # null = AiiDA's own default profile
  computer_label: localhost
  max_stored_file_mb: 20
  skip_fraction: 0.2
  machine: null                     # null = resolved at ingest
```

- `profile` — the AiiDA profile every profile-taking function falls back to
  when its own `profile` argument (Python) or `--profile` option (CLI) is
  omitted. `null` means "AiiDA's own default profile."
- `computer_label` — not read by anything: the import names each run's
  Computer from `aiida import --machine`, then `machine`, then the run's
  `hpc.hpc_host`, else `localhost` (`aiida setup` registers no Computer).
- `max_stored_file_mb` — files larger than this are recorded by sha256 + path
  instead of being copied into the AiiDA repository.
- `skip_fraction` — leading fraction of each friction trace discarded as
  transient before the COF statistics. It is the summary option of
  `aiida postprocess` and `aiida dataset`: a new value makes new summaries
  beside the old ones, never edits them.
- `machine` — the machine label (Computer) a run tree was produced on; `null`
  lets the import fall back to each run's `hpc.hpc_host`, else `localhost`.
## Credentials in run trees

Any mapping key named like a credential (`password`, `api_key`, `token`, ...),
anywhere in a settings or config document, is blanked in the copy written into
every run tree (`provenance/settings.yaml` and the `settings` block of
`provenance/config.json`): those files are stored in the AiiDA repository and
travel in archives and export bundles. This happens twice: once when the tree
is written (`redact_secrets`), and again -- independently, and by the same
rule -- the moment any settings/config document is staged into the AiiDA store
(see [aiida.md](../guides/aiida.md#23-credentials-never-enter-the-store) for the precise
guarantee), so a tree built before the first gate existed, or a hand-edited
settings file with credentials still in it, cannot leak them either.

## integrity

Thresholds of the post-run integrity check (stage 3 of `postprocess read`). Every threshold is
optional; `null` turns that rule off. The rules, statuses and quarantine are described in
[integrity.md](../guides/integrity.md).

Defaults:

```yaml
integrity:
  hole_bonds: 1.5               # largest atom-free disk, in bond lengths
  isolated_radius_bonds: 1.5    # neighbour radius for "isolated"
  isolated_atoms: 2             # atoms with no neighbour
  ejected_atoms: 2              # atoms off the layer's median plane
  ejected_bonds: 8.0            # distance that counts as ejected
  heating_sigma: 8.0            # peak sheet temperature, in sigma_T
  gap_rise: 0.05                # interlayer gap change, fraction of its start
  sheet_hole_bonds: 1.2         # hole_bonds for the sheet-on-sheet family
  sheet_heating_sigma: 30.0     # heating_sigma for the sheet-on-sheet family
  sheet_gap_rise: 0.10          # gap_rise for the sheet-on-sheet family
  broken_bond_stretch: 1.5      # a bond longer than this x its built length is broken
  broken_bonds: 0.01            # broken fraction that fails (scattered swaps, damage)
  broken_bonds_shift: 0.02      # ... for an ordered shift
  broken_bonds_slip: 0.001      # ... for an intralayer slip
  collapse: true                # fail when layers pass through each other
  frozen_std: 1.0e-6            # a channel with a smaller standard deviation is frozen
  gap_start_samples: 25         # samples averaged for the starting gap
  sheet_heating_skip_samples: 5 # leading samples skipped (sheet-on-sheet heating peak)
  sheet_gap_end_samples: 50     # samples averaged for the end-of-slide gap (sheet-on-sheet)
  margins: {}                   # rule name -> fraction of its threshold; empty = none
  version: "1.1.0"              # version of the rule set, stamped into exports
```

`margins` is empty by default. A rule with margin `m` quarantines a passing point whose value
is in `[m * threshold, threshold)`. `postprocess read --integrity-settings <file>` replaces this
block for one read; `--no-integrity` skips the check. Verdicts already in the AiiDA store keep
the settings they were checked with until `aiida recheck LABEL` re-checks them
([aiida.md](../guides/aiida.md#51-a-verdict-for-every-point-at-import)).

## Related docs

- [configuration.md](../guides/configuration.md)
- [commands.md](commands.md)
- [aiida.md](../guides/aiida.md)
- [integrity.md](../guides/integrity.md)
