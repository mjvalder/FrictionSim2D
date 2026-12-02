# HPC jobs

Scheduler script generation and the two-phase submission model.

## Why two phases exist

AFM workflows usually need initialization before sliding:

1. `system.in` phase
2. `slide*.in` phase

Generated scripts separate these phases so slide jobs start only after successful initialization.

## Generated files

In `hpc/` you can expect files such as:

- `manifest_system.txt` (AFM)
- `manifest_slide.txt`
- `run_system.pbs` or `run_system.sh` (AFM)
- `run_slide.pbs` or `run_slide.sh`
- `submit_jobs.sh`

Exact names can vary with scheduler and script selection.

### MLIP (GPU) job groups

A campaign that mixes classical and MLIP runs (`pot_type = mace | deepmd`) is
split into one job group per `(needs_gpu, framework)`, read back from each
run's `pot_<framework>[-d3]_<stem>` path segment. Each group gets its own script
and manifest with a group suffix (`run_cpu.pbs`, `run_gpu_mace.pbs`,
`manifest_combined_gpu_deepmd.txt`, two-phase `run_system_cpu.sh`, ...); a
single-group campaign keeps the plain names. MLIP groups request one MPI rank
plus `hpc.gpu`, use the framework's binary and launcher flags from
`hpc.frameworks`, and MACE groups export `OMP_NUM_THREADS` = the requested
cores. See [mlip.md](../simulations/mlip.md) §8.

MACE specifics:

- `hpc.frameworks.mace.backend` is `device` (default: GPU, needs `hpc.gpu`,
  generation fails without it) or `host` (OpenMP on the CPU, no GPU requested).
- `precision = float32` (a sheet key in the `.ini`) selects the float32 style
  and adds `-f32` to the `pot_` directory token (`pot_mace-f32_<stem>`), so it
  forms its own job group and its results never mix with float64 ones.

### The manifest is a script list

`JobManifest` (`frictionsim2d/hpc/manifest.py`) is built in memory from the tree, one
entry per LAMMPS script: which simulation it belongs to and which script within it
(`system`/`slide`, material, layers, force, angle, speed, MLIP group). It is not
written to disk and tracks no job status: FrictionSim2D is not installed on the
cluster in the normal workflow, so nothing local could update one. The per-group
`manifest*.txt` files in `hpc/` are what the job scripts read: one line per array
task, `<root>TAB<case>TAB<path>` -- the simulation root the task runs from
(relative to the submit directory; `.` for the submit directory itself), the case
directory it copies to scratch and the simulation directory or deck, both relative
to that root.

## Submission model

AFM:

- Submit system phase first.
- Submit slide phase with scheduler dependency on system completion.

Sheet-on-sheet:

- Usually slide-only phase.

## Generate scripts

From a generated simulation root:

```bash
FrictionSim2D hpc generate ./simulation_output/simulation_YYYYMMDD_HHMMSS --scheduler pbs
```

Options: `-s/--scheduler pbs|slurm`, `-o/--output-dir` (default
`<simulation root>/hpc`), `--settings-file`, and `--preflight` (also write
`preflight.sh` and its submit wrapper; same as `hpc.preflight` in settings).

### Combining several roots into one array

Each `run` writes its own `simulation_<timestamp>/` root. Point `hpc generate` at
a parent directory holding several roots and it writes one `hpc/` there, with one
array over all of them:

```bash
FrictionSim2D run afm tip_r25.ini -o ./campaign
FrictionSim2D run afm tip_dspring_2e-6.ini -o ./campaign
FrictionSim2D hpc generate ./campaign --scheduler pbs
cd campaign && qsub hpc/run.pbs
```

Decks name their files relative to the root they were built in, so each task
`cd`s into its own root (the manifest's first column); the root is found from
the deck text, which always names its own simulation directory. Logs go to
`campaign/logs/` and to each simulation's `lammps/job.log`.

Or produce scripts during generation:

```bash
FrictionSim2D run afm afm_config.ini --hpc-scripts
```

## Checks before submission

1. Confirm scheduler type (`pbs` or `slurm`).
2. Confirm module list and MPI launcher in settings (for MLIP groups also
   `hpc.gpu` and the `hpc.frameworks.<framework>.binary`).
3. Confirm walltime/resources match queue policies.
4. Confirm script discovery includes expected `system.in`/`slide*.in` files.

## Getting results back into AiiDA: remote-manual

The supported "remote" workflow when the cluster blocks direct AiiDA
connections (which is the normal case — see [aiida.md](aiida.md)) is
**remote-manual**: rsync out, run on the cluster with the generated scripts,
rsync the results back, optionally fold the run logs into the provenance
(`FrictionSim2D hpc enrich-provenance -r ./simulation_YYYYMMDD_HHMMSS`), then
ingest locally with a plain import — no AiiDA
component ever runs on the cluster itself:

```bash
# 1. generate + hpc scripts, then transfer out
FrictionSim2D run afm afm_config.ini --hpc-scripts -o ./simulation_output
rsync -avzhP ./simulation_output/simulation_YYYYMMDD_HHMMSS HPC_HOST:HPC_HOME/

# 2. submit on the cluster (qsub/sbatch the generated scripts), then bring results home
rsync -avzhP --include="*/" --include="results/***" --include="data/***" \
      --include="visuals/***" --include="run*.log" --exclude="*" \
      HPC_HOST:HPC_HOME/simulation_YYYYMMDD_HHMMSS ./

# 3. ingest the finished tree
FrictionSim2D aiida import ./simulation_YYYYMMDD_HHMMSS --label 251113-afm
```

If AiiDA itself is installed in a conda environment on the HPC instead, use
hpc-direct mode: run and `aiida import` there, `aiida export` to build a
portable archive, and `aiida import-archive` it on your workstation. See
[aiida.md](aiida.md) for both modes.

### Folding run logs into provenance

`FrictionSim2D hpc enrich-provenance` folds a finished run's LAMMPS log into its `provenance.json`: the AFM settle
loop's `# RAMP_STATUS converged=... r=... iterations=...` and
`# UNLOADED_REF layer=... z=...` lines become the record's
`ramp_converged`/`ramp_r`/`ramp_iterations` and `unloaded_reference_z` fields,
plus `lammps_version`. Without this step a tip that never settled leaves no
trace anywhere you would look.

**The recursive sweep is the expected workflow today.** Simulations are built
on the workstation, transferred to the cluster, and run there; `FrictionSim2D`
itself is *not* installed on the cluster, so the guarded call the generated job
scripts carry never fires. The merge therefore happens here, after the results
come back:

```bash
# 1. results back from the cluster (the submit helper's own download line --
#    it includes run*.log, which is where RAMP_STATUS lives)
rsync -avzhP --include="*/" --include="results/***" --include="visuals/***" \
      --include="run*.log" --exclude="*" HPC_HOST:HPC_HOME/simulation_20260908_101500 ./

# 2. one sweep over the whole tree
FrictionSim2D hpc enrich-provenance -r ./simulation_20260908_101500
```

That prints one line per run directory and a closing tally:

```
enriched afm/h_MoS2/L1: from run_system.log
enriched afm/h_MoS2/L2: from run_slide.log
skipped afm/t_CoTe2/L1: no run log in .../lammps
2 enriched, 0 unchanged, 1 skipped.
```

A run whose only log is a slide log still reports `enriched`: every LAMMPS run
opens with a `LAMMPS (<version>)` banner, so the record gains a
`lammps_version` even when no settle-loop line is present. It gains nothing
else — the merge only writes fields the log actually supplied, so a slide log
can never invent, or overwrite, a settle result. `unchanged` is what a repeat
pass over an already-swept tree reports.

Run directories are found with the same discovery helper `hpc generate` uses,
but the sweep is deliberately broader: `hpc generate` filters by the script
names configured in `settings.yaml`, while the sweep accepts any directory with
a `lammps/` holding an `.in` file. That is the right breadth after a run —
directories the generator would have filtered out simply report `skipped`, at
no cost. Re-running the sweep is safe: it re-reads the same logs and writes the
same values.

**Single-run mode.** `SIM_DIR` is the directory holding `provenance.json` (the
parent of `lammps/`). `LOG_PATH` is optional — omitted, it defaults to
`SIM_DIR/lammps/run_system.log`, falling back to the sole `run*.log` when that
name is absent. Several logs with none named `run_system.log` are reported and
skipped rather than guessed at. Pointing it at a slide log is harmless: it can
only re-record `lammps_version`, never touch the settle fields. (If the two
phases ran against different LAMMPS builds, the last log passed wins that one
field; both phases belong to the same run, so this is accepted rather than
worked around.)

The job scripts name each log after its input script (`run_system.log`,
`run_slide.log`, and one per split for per-load/per-angle slide scripts), so
the system phase's log is never overwritten by a later phase.

It always exits 0 on missing data — a missing log, a missing or unreadable
record, a log with no settle-loop lines, and a tree with no runs in it are all
reported and ignored. A completed simulation is never reported as failed over
a provenance nicety. (Passing `-r` together with a `LOG_PATH` is a usage error,
since one log cannot describe a whole tree.)

If `FrictionSim2D` is later installed in a conda env on the cluster, the job
scripts' own call starts working by itself and this step becomes optional; the
templates already carry it, guarded by `command -v`.

## Troubleshooting

No simulation directories found:

- Ensure generated folders contain `lammps/` and at least one `.in` script.

Unexpected script ordering:

- Review `hpc.lammps_scripts` in settings and generated manifests.

Dependency errors at submit time:

- Check scheduler syntax and whether wrapper script captured the first job ID correctly.

## Related docs

- [commands.md](../reference/commands.md)
- [settings.md](../reference/settings.md)
- [aiida.md](aiida.md)
- [overview.md](../start/overview.md)
