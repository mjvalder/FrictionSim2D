# Machine-learned interatomic potentials (DeePMD and MACE)

FrictionSim2D can generate LAMMPS decks that drive a 2D sheet with a
machine-learned interatomic potential (**MLIP**) instead of a classical potential.
Two frameworks are supported, as foundation models: **DeePMD** (DPA family) and
**MACE** (MACE-MP family, run through
[symmetrix](https://github.com/wcwitt/symmetrix)). Training and fine-tuning are
out of scope.

Before you report a number from an AFM, `pes-tip` or `indent` MLIP run, read
[§11](#11-limitations).

---

## 1. What you can run

**One MLIP covers the whole cell.** Every atom type in the cell — sheet, tip,
substrate, flake, every hetero sheet — is handled by a single MLIP instance with a
full element list. The generator refuses anything else, with a message naming the
rule:

- **No mixing with classical potentials.** A cell where one component uses an MLIP
  and another uses SW, Tersoff, ReaxFF, … is refused. Make the whole cell one
  MLIP, or the whole cell classical.
- **Every component uses the same MLIP** — same framework, same model file.
- **No amorphous components** (`amorph = a`): amorphisation is a melt-quench run at
  generation time and cannot use the model. For an AFM substrate use a
  lattice-matched crystalline one, `amorph = c` with `match = true`.
- **The model must cover every element in the cell.** For MACE this is checked at
  generation time. For DeePMD it cannot be checked (the type map is inside the
  `.pth`), and a missing element does **not** error at run time — it gives a
  wrong energy. Check the model's elements yourself.
- **`constraint_mode` must be `none`.** `atom_bonds` and `com_spring` are refused.

**Interlayer interactions come from the model, plus optional D3.** LJ has no role
in an MLIP cell: `[general] interlayer_style` other than `lj` is refused whenever a component is an MLIP. Add van der
Waals with `dispersion = d3` (§2).

**Drive.** `drive_method = virtual_atom` works with an MLIP. Under DeePMD the
virtual atom adds a constant to the total energy (zero under D3), so absolute
`E_pair` from a `virtual_atom` run is not comparable to an `smd` / `fix_move` run
until you subtract it. Forces and every friction observable are unaffected.

---

## 2. Config

Three keys in `[2D]` (or each `[2D-N]` / `[Flake-N]` section), plus a mandatory
`lat_c`:

```ini
[2D]
pot_type = deepmd          ; or mace
pot_path = ../models/dpa3_alex2d.pth
dispersion = d3            ; 'none' | 'd3'
lat_c = 6.112              ; MANDATORY for MLIPs -- the INTERLAYER distance
```

| Key | Meaning |
|---|---|
| `pot_type` | `deepmd` or `mace` |
| `pot_path` | The model file: `.pth`/`.pb` for DeePMD, a symmetrix `.json` for MACE (§3), or a folder of them (§3, "A folder of models"). Other extensions are refused. |
| `dispersion` | `none` or `d3`. Only valid with an MLIP `pot_type`. |
| `lat_c` | Required with an MLIP (see below) |
| `precision` | MACE only: `float32` selects the faster single-precision style (§3) |

`dispersion`, `precision` and `allow_unbound` are properties of the whole cell: in
a hetero or flake config set them identically in every sheet section.

**Which `dispersion` to use.**

- **DeePMD:** use `dispersion = d3` for every multilayer run. Without it the
  foundation model does not bind the layers, so interlayer friction, adhesion and
  corrugation from a `none` run are meaningless. `none` is for single layers, or
  for isolating the intralayer contribution.
- **MACE:** both are usable. The bare model binds the layers; D3 adds to it.

### `lat_c` is the interlayer distance

In FrictionSim2D `lat_c` is the **layer-to-layer distance**, not the in-plane
lattice constant. For MoS2 it is ≈ 6.1 Å, not 3.16 Å; the in-plane value starts
the stack with interpenetrating layers.

It is mandatory for an MLIP because the stack cannot be relaxed at generation
time. Get it for **your** model and `dispersion` setting from the bilayer
benchmark (§9 step 3): use `equilibrium_separation_A` from its JSON, **not**
`lat_c_in_plane_A`. Re-run it after changing the model, the D3 setting or the
material.

### D3 settings

In `settings.yaml`:

```yaml
potential:
  d3_functional: pbe    # DFT functional whose D3 parameters are used
  d3_damping: bj        # original | bj | zerom | bjm
  d3_cutoff: 16.0       # Angstrom -- D3 pair cutoff
  d3_cn_cutoff: 8.0     # Angstrom -- coordination-number cutoff
```

- The cutoffs are defaults, not converged values. If a D3 comparison matters to
  you, converge `d3_cutoff` first.
- **`d3_cutoff` sets a minimum box size**: the periodic cell must be at least
  `d3_cutoff` + skin (~16.3 Å with the default) in x and y. A smaller cell is
  refused at generation time; grow the sheet or lower the cutoff.

### `mlip_interlayer` is an error

An old config with `mlip_interlayer` is refused by name. Delete the line. If it
said `lj`, the setup it asked for (an MLIP sheet beside an LJ interlayer) is not
available — see §1.

### Output directories

An MLIP run gets the usual potential segment below `K<temp>`:

```
<...>/K<temp>/pot_<framework>_<stem>          dispersion = none
<...>/K<temp>/pot_<framework>-d3_<stem>       dispersion = d3
<...>/K<temp>/pot_mace[-d3]-f32_<stem>        precision = float32
```

`<stem>` is the model filename without its extension. For example
`sheetonsheet/h-MoS2/30x_30y/K0/pot_deepmd-d3_dpa3_alex2d`. `hpc generate` reads
this segment to decide which runs need a GPU and which framework's build to use.

---

## 3. Getting a model

Neither model ships with the package. Download and convert each **once** (no GPU
needed), put the file somewhere shared — the examples assume `../models/`
relative to the simulation root — and point `pot_path` at it.

```bash
scripts/fetch_mlip_models.sh deepmd                       # DPA-3.1-3M, Alex2D head
scripts/fetch_mlip_models.sh mace --elements Mo S         # MACE, one element set
scripts/fetch_mlip_models.sh deepmd --list-heads          # a checkpoint's heads
```

Models land in `$MODELS_DIR` (default `$HOME/opt/models`).

| | DeePMD `.pth` | MACE `.json` |
|---|---|---|
| Elements | All — one file serves every material | Only those you extract for |
| Per material | nothing | re-extract per element set |
| Size | ~18 MB | ~120 MB |

### DeePMD

DeePMD needs a **frozen** model; a training checkpoint will not load.

```bash
dp pretrained download DPA-3.1-3M
dp --pt freeze -c DPA-3.1-3M.pt -o dpa3_alex2d.pth --head Alex2D
```

- DPA models are multitask: `--head` is required. `Alex2D` is the 2D-materials
  head; it is not suitable for a cell with a Si tip or substrate (use an
  OMat24/MPtrj head there, as `examples/afm/mlip_full.ini` does).
- Install deepmd-kit with `DP_ENABLE_PYTORCH=1`, or the freeze produces a model
  LAMMPS cannot run.
- Never write two model paths in `pair_style deepmd`: that switches DeePMD into
  model-deviation mode, where only the first model drives the forces.

### MACE

symmetrix reads a `.json` extracted for a fixed element set — not a `.model` or a
`.model-lammps.pt`:

```bash
source "$PREFIX/mace-venv/bin/activate"     # created by STAGE=model ./build_lammps_mace.sh
symmetrix_extract_mace -m mace-mpa-0-medium.model --chemical-symbols Mo S
```

- The element list is baked in; a cell with Si, Mo and S needs
  `--chemical-symbols Si Mo S`.
- Name each file after its elements (`mace-mpa-0-medium-Mo-S.json`): models are
  stored by filename, so two files called `mace.json` would collide.
- Only this step needs Python and `mace-torch`; the cluster needs only the `.json`.
- `precision = float32` (a sheet key) selects `symmetrix/mace/float32`: faster,
  but energies shift at the meV level. Compare it with float64 on your own cell
  before relying on it.

**Before trusting MACE results:**

1. **Build with the bundled patch.** Unpatched symmetrix on CUDA returns wrong
   energies with no error for any multi-layer cell. `build_lammps_mace.sh` applies
   `symmetrix-mace_types-overflow.patch` and refuses to build without it; a
   symmetrix built any other way is unsafe.
2. **Check your build reproduces the reference energy** for MACE-MPA-0-medium:
   −173.40779 eV for the 24-atom h-MoS2 bilayer, −5850.0183 eV for the 810-atom
   trilayer.
3. **Don't trust the exit code.** MACE runs can exit non-zero (`rc=134`) *after*
   writing their output. Check that the run completed instead.

### A folder of models

`pot_path` may name a folder instead of a file; `pot_type` can then be left
out. The folder's contents decide the framework, and the run takes one model
from it:

- **MACE**: one symmetrix export per element set (`mace-mpa-0-medium-Mo-S.json`,
  `...-Mo-S-Si.json`; the elements are read from the export's
  `atomic_numbers`). The run takes the export for exactly its elements: the
  union over every component naming the folder, since one model spans the
  cell. Without one it takes the smallest export that covers them, with a
  warning (extra elements cost time). With none it refuses, quoting the
  `symmetrix_extract_mace` command for the missing set.
- **DeePMD**: the one `.pth`/`.pb` in the folder (it serves every element).

A folder with models of both frameworks, or two DeePMD models, is refused.
`provenance.json` records the chosen file as `pot_path`, with its sha256. In
the GUI the potential picker's **Folder…** button picks a folder.

### How models are staged

A model is staged once per simulation root, under `potentials/`, not copied into
every run. Each run's `provenance/potentials/` holds a **hard link** to it. When
you move a tree, use `rsync -H` (or tell `tar` to keep hard links), or each link
becomes a full copy at the far end.

---

## 4. Example configs

All are validated on every test run.

| File | Command | Shows |
|---|---|---|
| [`sheetonsheet/mlip_full.ini`](../../examples/sheetonsheet/mlip_full.ini) | `run sheetonsheet` | DeePMD over a 3-layer stack, interlayer from the model + D3 |
| [`pes-sheet/mlip.ini`](../../examples/pes-sheet/mlip.ini) | `run pes-sheet` | DeePMD static corrugation scan; the cheapest MLIP run |
| [`afm/mlip_full.ini`](../../examples/afm/mlip_full.ini) | `run afm` | Si tip + crystalline matched Si substrate + MoS2 sheet on one DeePMD model. Read §11 first |

```bash
FrictionSim2D run sheetonsheet examples/sheetonsheet/mlip_full.ini -o ./out
```

The sheet examples expect `../models/dpa3_alex2d.pth` (§3). Sheet-on-sheet needs
at least 3 layers, the PES sheet scan exactly 2.

---

## 5. What the generator emits

Atom types are numbered **element-first**: a 3-layer MoS2 sheet is
`1-3 = Mo (layers 1-3)`, `4-6 = S (layers 1-3)`. Keep that in mind when reading
or editing a deck.

```
# DeePMD, no drive atom
pair_style deepmd <model>
pair_coeff * * Mo Mo Mo S S S

# MACE + D3 + a virtual drive atom (type 7)
pair_style hybrid/overlay symmetrix/mace dispersion/d3 bj pbe 16.0 8.0
pair_coeff * * symmetrix/mace <model> Mo Mo Mo S S S Mo
pair_coeff * * dispersion/d3 Mo Mo Mo S S S Mo
neigh_modify exclude type 7 1
...
neigh_modify exclude type 7 7
```

- DeePMD carries the model path in `pair_style`, MACE in `pair_coeff`.
- The virtual drive atom takes a placeholder element (`Mo`) and is excluded from
  every neighbour list, one `neigh_modify exclude` line per type (there is no
  wildcard form).
- Multilayer stacking at generation time uses `pair_style zero`, so no MLIP-enabled
  LAMMPS is needed on the machine that generates.
- No `NULL` ever appears in a type map.

---

## 6. Which simulation types support an MLIP

All of them, under the rules of §1.

| Simulation | Command | Notes |
|---|---|---|
| Sheet-on-sheet | `run sheetonsheet` | ≥ 3 layers; pressure-controlled (GPa) |
| Interlayer PES scan | `run pes-sheet` | exactly 2 layers |
| Hetero sheet-on-sheet | `run sheetonsheet` with `[2D-1]`/`[2D-2]` | one model covers both materials |
| Flake slide | `run sheetonsheet` with `[Flake]` | |
| AFM sliding | `run afm` | tip, sheet and substrate on one model; needs `[sub] amorph = c, match = true`; force-controlled (nN) |
| Hetero AFM | `run afm` with `[2D-1]`/`[2D-2]` | as AFM |
| Tip PES scan, freestanding scan | `run pes-tip`, `run afm` variants | as AFM |
| Indentation | `run indent` | as AFM |

Every refusal happens at generation time, not on the cluster.

---

## 7. Building LAMMPS

DeePMD and MACE need two different LAMMPS builds; the scripts are in
[`scripts/hpc/`](../../scripts/hpc/) (read its README for `TARGET`, `GPU_ARCH` and
cluster options).

| You need | Script | Binary |
|---|---|---|
| DeePMD, with or without D3 | `build_lammps_deepmd_d3.sh` | `$PREFIX/lammps-deepmd-d3/bin/lmp` |
| MACE, with or without D3 | `build_lammps_mace.sh` | `$PREFIX/lammps-mace/build/lmp` |
| standalone `dispersion/d3` only | `build_lammps_deepmd.sh` | `$PREFIX/lammps-deepmd/bin/lmp` (the deepmd plugin does **not** load here) |

```bash
cd scripts/hpc
PREFIX=$HOME/opt TARGET=workstation ./build_lammps_deepmd_d3.sh
PREFIX=$HOME/opt TARGET=workstation GPU_ARCH=AMPERE86 ./build_lammps_mace.sh
```

Use `build_lammps_deepmd_d3.sh` for any DeePMD campaign with `dispersion = d3`:
no upstream LAMMPS release has both `pair_style deepmd` and `dispersion/d3`, so
the script builds one. All scripts are idempotent; a re-run resumes.

DeePMD is a runtime plugin. Running the DeePMD binary by hand:

```bash
export LAMMPS_PLUGIN_PATH=<mlip-conda-env>/lib/deepmd_lmp   # pip: <site-packages>/deepmd/lib
export LD_LIBRARY_PATH=<mlip-conda-env>/lib
env -u PYTHONPATH $HOME/opt/lammps-deepmd-d3/bin/lmp -in deck.in
```

`Loaded 1 plugins` in the log is the only proof the plugin is live. Generated job
scripts set these variables for you.

---

## 8. HPC settings

The two frameworks use different binaries, so `settings.yaml` carries a
per-framework overlay under `hpc:`. To target another cluster, keep one
`settings.yaml` per cluster and pass it with `--settings-file`.

```yaml
hpc:
  scheduler_type: pbs
  queue: v1_medium72          # classical (CPU) jobs
  num_cpus: 32
  memory_gb: 62
  modules: [tools/prod]
  rescue_dir: $EPHEMERAL      # where a failed copy-back saves the scratch
  frameworks:
    deepmd:
      binary: "$HOME/opt/lammps-deepmd-d3/bin/lmp"
      queue: gpu72
      num_cpus: 8
      memory_gb: 64
      gpu: {ngpus: 1, gpu_type: L40S}
    mace:
      binary: "$HOME/opt/lammps-mace/build/lmp"
      queue: gpu72
      num_cpus: 8
      memory_gb: 64
      gpu: {ngpus: 1, gpu_type: L40S}
      # backend: host             # CPU (OpenMP) instead of the GPU default
```

```bash
FrictionSim2D hpc generate ./out --settings-file ~/clusters/cx3.yaml
```

- An overlay's `binary`, `conda_env` and resources (`queue`, `partition`,
  `num_cpus`, `memory_gb`, `walltime_hours`, `max_array_size`, `gpu`) replace
  the base values; its `modules` and `env_lines` are added to them. Classical
  jobs use the base block unchanged, so one campaign can mix CPU and GPU queues.
  A top-level `hpc.gpu` still works and applies to every MLIP group.
- Models are staged once per campaign under `<root>/potentials/`; with
  `use_tmpdir` the job links that directory into scratch.
- MLIP jobs run **one MPI rank with one GPU**; MACE uses OpenMP threads
  (`num_cpus`). A MACE GPU job needs `hpc.gpu`; generation fails without it.
- Jobs are grouped by framework: a mixed campaign gets `run_cpu.pbs`,
  `run_gpu_deepmd.pbs`, `run_gpu_mace.pbs` (and matching manifests). A campaign
  with one group keeps the plain `run.pbs`.
- **OpenMPI users:** `mpirun` may pin all of MACE's threads to one core. Check
  thread use on your first MACE job; add `--bind-to none` to `hpc.mpi_command` if
  needed.

### GPU sizing (Imperial RCS)

| Card | VRAM | Where |
|---|---|---|
| L40S | 48 GB | CX3 `gpu72` — start here |
| RTX6000 | 24 GB | CX3, smaller cells only |
| A100 | 40 GB | CX3, limited availability |
| A100 | 80 GB | HX1 — only when a cell does not fit in 48 GB |

- At most 12 concurrent GPUs per user on `gpu72`; larger arrays queue.
- Plan for one GPU per job at 10³–10⁴ atoms; multi-GPU is not supported.
- Memory grows with atoms × neighbours. Measure it with the benchmark script
  (§9) rather than guessing.

---

## 9. Local GPU quickstart

**1. Build** the LAMMPS you need (§7).

```bash
export LMP_DEEPMD_D3=$HOME/opt/lammps-deepmd-d3/bin/lmp
export LMP_MACE=$HOME/opt/lammps-mace/build/lmp
```

**2. Get a model** (§3).

**3. Run the bilayer benchmark** for your model, with and without D3. It scans
the interlayer separation and reports `equilibrium_separation_A` (your `lat_c`),
the binding energy and VRAM use. A model that binds the bilayer wrongly will get
friction wrong, so look at this before any production run.

```bash
python scripts/mlip_bilayer_benchmark.py --framework deepmd \
    --model $HOME/models/dpa3_alex2d.pth --lmp "$LMP_DEEPMD_D3" --d3 --out deepmd_d3.json
python scripts/mlip_bilayer_benchmark.py --framework sw \
    --pot frictionsim2d/data/potentials/sw/MoS2_wen.sw --lmp lmp --out sw_reference.json
```

`--dry-run` prints the decks without running LAMMPS.

**4. Generate and run.**

```bash
FrictionSim2D run sheetonsheet examples/sheetonsheet/mlip_full.ini -o ./out
./scripts/run_local.sh out/<sim_root>/sheetonsheet/h-MoS2/30x_30y/K0/pot_deepmd-d3_dpa3_alex2d deepmd
```

[`scripts/run_local.sh`](../../scripts/run_local.sh) finds the binary
(`hpc.frameworks.<framework>.binary` in your settings, then `$LMP_<FRAMEWORK>`,
then `hpc.lmp_binary`, then `lmp`), sets the framework's flags and environment,
and runs `system.in` then `slide.in`. `RUN_LOCAL_DRY_RUN=1` prints the commands
only.

---

## 10. Troubleshooting

**`Unrecognized pair style 'deepmd'` / `Loaded 0 plugins`.** The plugin did not
load: wrong `LAMMPS_PLUGIN_PATH`, missing `LD_LIBRARY_PATH`, or a LAMMPS built
with `BUILD_MPI=OFF`. All three look the same; check §7.

**`Unrecognized pair style 'dispersion/d3'`.** Your binary is too old or is the
plain DeePMD build. Use `build_lammps_deepmd_d3.sh`.

**`Pair hybrid sub-style deepmd is not used`.** A `NULL` in a DeePMD type map —
a hand-edited deck. An MLIP must cover the whole cell (§1).

**MACE segfaults at start.** A `NULL` in a MACE type map — also a hand-edited
deck.

**`pair_symmetrix_mace.cpp:172` abort.** The deck lacks `atom_modify map yes`.
Regenerate it; the generator always emits it.

**`undefined symbol: lammps_plugin_finalize`.** Another `liblammps.so` (e.g. the
one in the conda env) is found first. Put your build directory first on
`LD_LIBRARY_PATH`.

**`dp freeze`: "Head must be specified in multitask mode".** Pass `--head` (§3).

**Imports resolve to the wrong FrictionSim2D checkout.** `PYTHONPATH` points at
another checkout. Run with `env -u PYTHONPATH`.

**"Cannot mix '<framework>' with a classical potential in one cell"** /
**"every component must use the same MLIP"** /
**"amorph = 'a' is not available under an MLIP"** /
**"the model does not cover every element"** — see §1. For the last, re-extract
the MACE model with every element in the cell.

**The layers collapse or interpenetrate at step 0.** `lat_c` is wrong — usually
the in-plane constant, or a value from another model or D3 setting. Re-run the
benchmark (§9) and use its `equilibrium_separation_A`.

**Absolute energies differ between `virtual_atom` and `smd` runs.** Expected;
see §1.

**A box-size error mentioning D3.** The cell is smaller than `d3_cutoff` allows
(§2).

---

## 11. Limitations

- **Tip-bearing cells (AFM, `pes-tip`, `indent`).** These generate and run, but
  MACE and DeePMD give noticeably different forces on the reference AFM cell. Do
  not present an AFM MLIP friction number as framework-independent; state the
  model you used.
- **Compare on one model head.** Changing only the DeePMD head moves forces
  substantially, so compare sheet-on-sheet and AFM results only when both used
  the same head.
- **An MLIP cannot share a cell with a classical potential**, and amorphous
  components are not available (§1).
- **Local execution** is through `scripts/run_local.sh`; `FrictionSim2D run` only
  builds inputs.
