"""Pydantic schemas for every simulation parameter, validated before a build.

Also holds the ``.ini``/YAML/JSON reader and writer pair that feeds them.
"""
import configparser
import json
from functools import lru_cache
import logging
import os
import re
import warnings
from pathlib import Path
from typing import (List, Optional, Union, Dict, Any, ClassVar, Literal, Tuple, Mapping,
                    Sequence, cast)
import yaml
from pydantic import (BaseModel, Field, PrivateAttr, ValidationInfo, field_serializer,
                      field_validator, model_validator)

from .mlip import check_bound_stack, get_mlip, is_mlip
from .utils.paths import get_material_path, get_potential_path, library_name
from .utils.tokens import is_float

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = ('.ini', '.yaml', '.yml', '.json')

# --- Internal Settings ---

class GeometrySettings(BaseModel):
    """Geometry settings for tip and substrate positioning."""
    tip_reduction_factor: float = 2.25
    rigid_tip: bool = False
    tip_start_clearance: float = Field(
        default=20.0,
        description=(
            "Extra height (Å) above the contact gap, keeping the tip clear of the "
            "surface during equilibration; the indentation script then lowers its "
            "lowest atom onto the measured gap."
        ),
    )
    lat_c_default: float = 6.0
    finite_sheet_edge_width: float = Field(
        default=4.0,
        description="Edge band width (Å) for finite-sheet runs; typically 1-2 atoms.",
    )
    finite_sheet_afm_edge_mode: Literal['none', 'spring'] = 'none'
    finite_sheet_edge_spring_k: float = Field(
        default=10.0,
        description=(
            "Spring constant (eV/Å²) tethering finite-sheet edge atoms to their "
            "initial positions, when the edge mode ({ref:geometry.finite_sheet_afm_edge_mode} "
            "or {ref:geometry.finite_sheet_sheetonsheet_edge_mode}) is `spring`."
        ),
    )
    finite_sheet_sheetonsheet_edge_mode: Literal['none', 'rigid'] = 'none'
    flake_corner_radius: float = Field(
        default=5.0,
        gt=0.0,
        description="Capture radius (Å) around each flake vertex: the atoms inside "
                    "it are the flake's corner atoms.",
    )
    flake_corner_spring_k: float = Field(
        default=10.0,
        description=("xy spring constant (eV/Å²) tethering the flake's corner atoms: "
                     "during AFM indentation, and in the flake slide when "
                     "{ref:Flake.corner_hold} is on."),
    )
    z_vacuum_margin: float = Field(
        default=8.0,
        ge=0.0,
        description=(
            "Extra periodic-z vacuum (Å) on top of the largest pair cutoff plus "
            "the neighbor skin. Every box is periodic in z, so the vacuum between "
            "the top atoms and the image of the bottom atoms must exceed the "
            "cutoff or the stack interacts with itself; the margin absorbs the "
            "atoms' motion during the run (thermal, load, tip travel)."
        ),
    )

class ThermostatSettings(BaseModel):
    """Thermostat and time integration settings."""
    type: Literal['langevin', 'nose-hoover'] = 'langevin'
    time_integration: Literal['verlet', 'respa', 'nvt', 'nve'] = Field(
        default='nve', alias='time_int_type')
    langevin_boundaries: Dict[str, Dict[str, List[float]]] = Field(
        default_factory=lambda: {
            'tip': {'fix': [3.0, 0.0], 'thermo': [6.0, 3.0]},
            'sub': {'fix': [0.0, 0.3], 'thermo': [0.3, 0.6]}
        })
    model_config = {'validate_by_name': True}

class SimulationSettings(BaseModel):
    """Simulation run parameters."""
    timestep: float = Field(default=0.001, description="Timestep in picoseconds")
    thermo: int = Field(default=100000, description="Steps between thermo output lines.")
    min_style: str = 'cg'
    minimization_command: str = 'minimize 1e-4 1e-8 1000000 1000000'
    neighbor_list: float = Field(default=0.3, description="Neighbor-list skin distance (Å).")
    neigh_modify_command: str = 'neigh_modify every 1 delay 0 check yes'
    slide_run_steps: int = 500000
    drive_method: Literal['smd', 'fix_move', 'virtual_atom'] = 'virtual_atom'
    constraint_mode: Literal['atom_bonds', 'com_spring', 'none'] = 'none'
    sheet_hold_steps: int = Field(
        default=20000,
        description=(
            "Steps held at constant pressure before the sheet slides, the sheet "
            "counterpart of tip indentation. The interlayer separation at the "
            "sliding interface is logged during the hold."
        ),
    )
    halt_temperature_factor: float = Field(
        default=10.0,
        ge=0.0,
        description=(
            "Halt the current load point when the global temperature exceeds "
            "this multiple of the target temperature -- a blow-up that keeps "
            "all its atoms would otherwise spend the whole step budget. The "
            "rest of the sweep still runs. 0 disables the guard."
        ),
    )
    ramp_max_iterations: int = Field(
        default=40,
        description=(
            "Cap on the post-ramp settle loop of the approach deck (system.in), so a seized or "
            "punched-through contact cannot spin forever. On exhaustion the run "
            "records RAMP_STATUS converged=0 and continues."
        ),
    )


#: `QuenchSettings` keys removed by the quench rework (Task 7): `run_local` and
#: `allow_generate` were silent opt-ins to an inline melt-quench, `n_procs`
#: duplicated `settings.hpc` and was never honoured locally.
_REMOVED_QUENCH_KEYS = ('run_local', 'n_procs', 'allow_generate')


class QuenchSettings(BaseModel):
    """Melt-quench conditions for amorphous blocks (they key the block library).

    The defaults are the conditions of the shipped ``amor_Si`` block, so
    default settings reuse it.
    """
    quench_slab_dims: List[int] = Field(default_factory=lambda: [200, 200, 50])
    quench_rate: float = 1e12
    melt_temp: float = Field(default=2500.0, alias='quench_melt_temp')
    quench_temp: float = Field(default=300.0, alias='quench_target_temp')
    timestep: float = 0.002
    melt_steps: int = 20000
    equilibrate_steps: int = 10000
    model_config = {'validate_by_name': True}

    @model_validator(mode='before')
    @classmethod
    def drop_removed_keys(cls, data: Any) -> Any:
        """Drop ``run_local``/``n_procs``/``allow_generate`` with one DeprecationWarning."""
        if isinstance(data, dict):
            removed = [key for key in _REMOVED_QUENCH_KEYS if key in data]
            if removed:
                message = (f"settings.quench {', '.join(removed)} no longer exist and are "
                           f"ignored: a friction run never starts a melt-quench; use "
                           f"`FrictionSim2D run quench` (with --local to run it here).")
                # DeprecationWarning is hidden outside __main__ by default, so the
                # CLI user would never see it: log it as well.
                logger.warning("%s", message)
                warnings.warn(message, DeprecationWarning, stacklevel=2)
                data = {k: v for k, v in data.items() if k not in _REMOVED_QUENCH_KEYS}
        return data


class QuenchRunConfig(BaseModel):
    """The ``[quench]`` section of a quench config (``FrictionSim2D run quench``).

    ``material`` and the six condition fields may be lists; the members are
    their product. Unset conditions come from ``settings.quench``.
    """
    material: Union[str, List[str]]
    potential: str = Field(..., description="Potential file; '{mat}' is replaced per material")
    pot_type: str = Field(..., description="Pair style of the potential, e.g. 'sw'")
    cif: Optional[str] = Field(None, description="CIF file; default '<mat>.cif'")
    slab: Optional[List[float]] = Field(
        None, description=("Crystal slab to melt (x, y, z) A; blank: "
                           "{ref:quench.quench_slab_dims}"))
    melt_temp: Optional[Union[float, List[float]]] = None
    quench_temp: Optional[Union[float, List[float]]] = None
    quench_rate: Optional[Union[float, List[float]]] = None
    timestep: Optional[Union[float, List[float]]] = None
    melt_steps: Optional[Union[int, List[int]]] = None
    equilibrate_steps: Optional[Union[int, List[int]]] = None

    @field_validator('material', mode='before')
    @classmethod
    def material_not_empty(cls, v: Any) -> Any:
        """A quench needs a material."""
        if v in (None, '', []):
            raise ValueError("[quench] material is required")
        return v


class QuenchSimulationConfig(BaseModel):
    """Root model of a quench config (``FrictionSim2D run quench``): one ``[quench]`` section."""
    quench: QuenchRunConfig


class OutputSettings(BaseModel):
    """Output and dump settings."""
    dump: Dict[str, bool] = Field(
        default_factory=lambda: {'system_init': True, 'slide': True},
        description=(
            "Whether each deck writes a trajectory, keyed by deck: `system_init` is "
            "the AFM approach and indent (system.in), `slide` every sliding deck. "
            "Without a `system_init` entry it follows `slide`."))
    dump_frequency: Dict[str, int] = Field(
        default_factory=lambda: {'system_init': 10000, 'slide': 10000},
        description=(
            "Steps between trajectory frames, keyed by deck as in {ref:output.dump}. "
            "Without a `system_init` entry it follows `slide`."))
    results_frequency: int = 1000
    channels: Dict[str, bool] = Field(
        default_factory=lambda: {'window': True, 'raw': True, 'peratom': True},
        description=(
            "Which observable sampling tiers get a fix ave/time. 'window' is the COF "
            "source; 'raw' (100 fs samples) and 'peratom' (per-atom computes, including "
            "the neighbour-list-rebuilding group/group) cost runtime and disk. "
            "Postprocessing reads all three tiers: the raw tier feeds the slip "
            "statistics and the peratom tier is plottable by column name. All on by "
            "default."
        ),
    )
    optional_channels: List[str] = Field(
        default_factory=list,
        description=(
            "Names of opt-in observable channels to enable, beyond the default "
            "set. These channels cost measurable runtime, so they are written "
            "only when named here. A name that matches "
            "no registry channel is a build error, not a silent no-op."
        ),
    )

    @field_validator('optional_channels', mode='before')
    @classmethod
    def _coerce_optional_channels(cls, v: Any) -> Any:
        """Accept ``None``, an empty string, or a comma/whitespace-separated
        string (as a hand-edited ``.ini`` or an emptied GUI field produces),
        in addition to a real list/tuple, which passes through unchanged."""
        if v is None:
            return []
        if isinstance(v, str):
            if not v.strip():
                return []
            return [tok for tok in (t.strip() for t in v.replace(',', ' ').split()) if tok]
        return v

class PotentialSettings(BaseModel):
    """Settings for interatomic potentials."""
    lj_cutoff: float = Field(default=11.0, alias='LJ_cutoff')
    lj_type: str = Field(default='LJ_base', alias='LJ_type')
    reaxff_safezone: float = Field(
        default=1.2,
        description="Memory safety multiplier for ReaxFF neighbor lists"
    )
    reaxff_mincap: int = Field(
        default=50,
        description="Minimum array capacity for ReaxFF internals"
    )
    d3_functional: str = Field(
        default='pbe',
        description="DFT functional whose D3 parameters the D3 dispersion overlay uses."
    )
    d3_damping: Literal['original', 'bj', 'zerom', 'bjm'] = Field(
        default='bj',
        description=(
            "D3 damping, written to the LAMMPS deck as given; 'original' is "
            "zero-damping, 'bj' Becke-Johnson."
        )
    )
    d3_cutoff: float = Field(
        default=16.0,
        description="D3 pair cutoff in Angstrom."
    )
    d3_cn_cutoff: float = Field(
        default=8.0,
        description="D3 coordination-number cutoff in Angstrom."
    )
    model_config = {'validate_by_name': True}

class IntegritySettings(BaseModel):
    """Thresholds of the post-run integrity check (a faithful port of ML_taxonomy s48).

    Every threshold is ``Optional``; ``None`` turns that rule off. Bond lengths
    are each layer's median nearest-neighbour distance at the loaded state.
    """
    hole_bonds: Optional[float] = Field(
        default=1.5,
        description="Fail when the largest atom-free disk in either layer's xy "
                    "projection, end of the slide, is >= this many bond lengths")
    isolated_radius_bonds: Optional[float] = Field(
        default=1.5,
        description="Radius, in bond lengths, within which a sheet atom needs a "
                    "sheet neighbour to count as not isolated")
    isolated_atoms: Optional[int] = Field(
        default=2,
        description="Fail when >= this many sheet atoms have no neighbour within "
                    "{ref:integrity.isolated_radius_bonds} (end of the slide)")
    ejected_atoms: Optional[int] = Field(
        default=2,
        description="Fail when >= this many sheet atoms lie further than "
                    "{ref:integrity.ejected_bonds} bond lengths from their layer's "
                    "median plane")
    ejected_bonds: Optional[float] = Field(
        default=8.0,
        description="Distance, in bond lengths, from the layer's median plane "
                    "beyond which an atom counts as ejected")
    heating_sigma: Optional[float] = Field(
        default=8.0,
        description="Fail when the peak sheet temperature is >= this many sigma_T "
                    "above the target, sigma_T = T sqrt(2 / 3N), N = sheet atoms")
    gap_rise: Optional[float] = Field(
        default=0.05,
        description="Fail when the interlayer gap rises >= this fraction above "
                    "its own starting value (bilayers)")
    sheet_hole_bonds: Optional[float] = Field(
        default=1.2,
        description="{ref:integrity.hole_bonds} for the sheet-like families "
                    "(sheet-on-sheet, hetero, flake, PES sheet); calibrated on the "
                    "261107 sheet-on-sheet review")
    sheet_heating_sigma: Optional[float] = Field(
        default=30.0,
        description="{ref:integrity.heating_sigma} for the sheet-like families: "
                    "their centre layers warm by tens of sigma_T at high load "
                    "without damage")
    sheet_gap_rise: Optional[float] = Field(
        default=0.10,
        description="{ref:integrity.gap_rise} for the sheet-like families: the "
                    "shear gap of an intact pair can settle 5-10% away from its start")
    broken_bond_stretch: float = Field(
        default=1.5,
        description="A built same-layer bond counts as broken when it ends the slide "
                    "longer than this many times its built length (sheet-like only)")
    broken_bonds: Optional[float] = Field(
        default=0.01,
        description="Fail when >= this fraction of the built same-layer bonds is "
                    "broken (scattered swaps, damage; sheet-like only)")
    broken_bonds_shift: Optional[float] = Field(
        default=0.02,
        description="{ref:integrity.broken_bonds} for an ordered shift: most "
                    "broken bonds moved the same way, a block of a layer slid one site")
    broken_bonds_slip: Optional[float] = Field(
        default=0.001,
        description="{ref:integrity.broken_bonds} for an intralayer slip: the old "
                    "partners end more than 3 built lengths apart, part of a layer "
                    "slid away")
    collapse: bool = Field(
        default=True,
        description="Fail a run whose tip has collapsed into the sheet")
    frozen_std: Optional[float] = Field(
        default=1e-6,
        description="Fail when an output channel's standard deviation is below "
                    "this (a frozen channel)")
    gap_start_samples: int = Field(
        default=25, description="Samples averaged for the starting interlayer gap")
    sheet_heating_skip_samples: int = Field(
        default=5,
        description="Leading samples skipped before taking the peak sheet temperature")
    sheet_gap_end_samples: int = Field(
        default=50, description="Samples averaged for the end-of-slide sheet gap")
    margins: Dict[str, float] = Field(
        default_factory=dict,
        description="Rule name -> fraction of its threshold below which a "
                    "non-firing value quarantines the run")
    version: str = Field(
        default='1.1.0', description="Version of the integrity rule set")
    model_config = {'validate_by_name': True}


#: What a ``margins`` key may name: a rule or its measure key
#: (``postprocessing.integrity.MARGIN_KEYS`` is derived from the rules and pinned equal by a test).
_MARGIN_KEYS = frozenset({
    'non_finite', 'frozen', 'hole', 'isolated_atoms', 'isolated', 'ejected_atoms', 'ejected',
    'sheet_heating', 'T_sigma', 'gap_rise', 'collapse', 'gap_min_any', 'broken_bonds'})


def _integrity_fields() -> set:
    return set(IntegritySettings.model_fields)


def integrity_overrides(pairs: Sequence[str]) -> Dict[str, Any]:
    """``['hole_bonds=2', 'margins.hole=0.1']`` -> ``{'hole_bonds': 2, 'margins': {'hole': 0.1}}``.

    Values are YAML scalars; ``none`` turns a threshold off. ``margins.RULE`` sets one
    margin; every other key must be an :class:`IntegritySettings` field.

    Raises:
        ValueError: A pair without ``=``, or an unknown key.
    """
    out: Dict[str, Any] = {}
    for pair in pairs:
        key, sep, text = pair.partition('=')
        key = key.strip()
        if not sep or not key:
            raise ValueError(f'{pair!r} is not KEY=VALUE')
        value = None if text.strip().lower() == 'none' else yaml.safe_load(text)
        head, dot, rule = key.partition('.')
        if head == 'margins' and dot and rule:
            if rule not in _MARGIN_KEYS:
                raise ValueError(f'unknown integrity rule {rule!r} in {key!r}; known: '
                                 f'{", ".join(sorted(_MARGIN_KEYS))}')
            out.setdefault('margins', {})[rule] = value
        elif key != 'margins' and key in _integrity_fields():
            out[key] = value
        else:
            known = sorted(_integrity_fields() - {'margins'})
            raise ValueError(f'unknown integrity key {key!r}; known: {", ".join(known)}, '
                             'margins.RULE')
    return out


def merged_integrity(base: Mapping[str, Any], overrides: Optional[Mapping[str, Any]]
                     ) -> Dict[str, Any]:
    """``base`` (an ``IntegritySettings`` dump) with ``overrides`` applied
    (``margins`` merged key by key), re-validated.

    Raises:
        pydantic.ValidationError: An overridden value does not validate.
    """
    merged = {**base, **(overrides or {})}
    if overrides and 'margins' in overrides:
        merged['margins'] = {**(base.get('margins') or {}), **overrides['margins']}
    return IntegritySettings(**merged).model_dump(mode='json')


def checked_integrity_overrides(pairs: Sequence[str]) -> Optional[Dict[str, Any]]:
    """:func:`integrity_overrides` of ``pairs``, validated against the
    defaults; None when there are no pairs (``--integrity``).

    Raises:
        ValueError: A malformed pair, an unknown key, or a value that does not
            validate (pydantic's ``ValidationError`` is a ``ValueError``).
    """
    if not pairs:
        return None
    overrides = integrity_overrides(pairs)
    merged_integrity(IntegritySettings().model_dump(mode='json'), overrides)
    return overrides


class GPUSettings(BaseModel):
    """GPU resources requested for a job.

    Rendered into the PBS ``select`` line as ``ngpus``/``gpu_type``. ``None``
    ``gpu_type`` means "whatever the queue's default accelerator is" and the
    token is then omitted entirely rather than emitted empty.
    """
    ngpus: int = 1
    gpu_type: Optional[str] = None


class FrameworkOverlay(BaseModel):
    """Per-MLIP-framework HPC overrides.

    MACE (symmetrix + Kokkos) and DeePMD (pinned mainline + deepmd-kit plugin)
    are two *incompatible* LAMMPS builds, so a campaign that mixes them must
    resolve a different binary — and often different modules and environment
    exports — per framework. Keyed by framework name (``hpc.frameworks``).
    """
    binary: Optional[str] = None
    backend: Optional[Literal['device', 'host']] = Field(
        default=None,
        description=(
            "Kokkos backend of this framework's job group: 'device' (GPU, the "
            "default when unset) or 'host' (CPU/OpenMP, `-sf kk/host`). A "
            "launch-time choice that does not change physics, so it stays out "
            "of the run directory name. Only frameworks with a host backend "
            "(mace) accept 'host'."
        ),
    )
    modules: List[str] = Field(default_factory=list)
    env_lines: List[str] = Field(default_factory=list)
    conda_env: Optional[str] = Field(
        default=None,
        description=(
            "Conda prefix holding this framework's LAMMPS build. When set it "
            "replaces {ref:hpc.conda_env} for this framework's job group only."
        ),
    )
    # Resources: each one set here replaces the hpc.* value for this
    # framework's job group only, so a mixed campaign sends its classical
    # jobs to the CPU queue and its MLIP jobs to the GPU queue.
    queue: Optional[str] = None
    partition: Optional[str] = None
    num_cpus: Optional[int] = None
    memory_gb: Optional[int] = None
    walltime_hours: Optional[int] = None
    max_array_size: Optional[int] = None
    max_concurrent: Optional[int] = None
    gpu: Optional[GPUSettings] = None
    # Added to hpc.extra_directives for this group (e.g. a GPU --qos).
    extra_directives: List[str] = Field(default_factory=list)

    #: The overlay fields that replace the hpc.* field of the same name.
    RESOURCE_FIELDS: ClassVar[Tuple[str, ...]] = (
        'queue', 'partition', 'num_cpus', 'memory_gb', 'walltime_hours',
        'max_array_size', 'max_concurrent', 'gpu')


class HPCSettings(BaseModel):
    """HPC cluster and job submission settings."""
    scheduler_type: Literal['pbs', 'slurm'] = 'pbs'
    queue: Optional[str] = None
    partition: Optional[str] = None
    account: str = ''
    hpc_host: Optional[str] = None
    hpc_home: Optional[str] = None
    log_dir: Optional[str] = None
    scratch_dir: Optional[str] = "$TMPDIR"
    # Where a job copies its whole scratch when the copy-back fails verification,
    # on a file system other than the work directory's (e.g. $EPHEMERAL). Job-local
    # scratch ($TMPDIR on PBS Pro) is wiped when the job ends, so without it a
    # failed copy-back loses the run.
    rescue_dir: Optional[str] = None
    # LAMMPS is stopped this long before the walltime so the copy-back always runs.
    copy_back_margin_minutes: int = Field(default=10, ge=1)
    num_nodes: int = 1
    num_cpus: int = 32
    # 0 leaves memory out of the request (sites that allocate it per core).
    memory_gb: int = Field(default=62, ge=0)
    walltime_hours: int = 20
    max_array_size: int = 300
    # At most this many array tasks run at once (#PBS -W max_run_subjobs / #SBATCH --array=...%N).
    max_concurrent: Optional[int] = Field(default=None, ge=1)
    # Raw scheduler directives added to every job header, without the #PBS/#SBATCH
    # prefix: e.g. ['--qos=standard', '--exclusive'] or ['-l place=scatter'].
    extra_directives: List[str] = Field(default_factory=list)
    modules: Optional[List[str]] = Field(default_factory=lambda: None)
    # Conda prefix whose bin/ and lib/ the job puts on PATH (e.g. $HOME/envs/lammps).
    conda_env: Optional[str] = None
    mpi_command: str = "mpirun"
    use_tmpdir: bool = True
    # Also write hpc/preflight.sh + the scheduler's submit wrapper.
    preflight: bool = False
    lammps_scripts: List[str] = Field(default_factory=lambda: [
        'system.in',
        'slide.in'
    ])
    # --- MLIP additions (all default to "nothing configured" so an untouched
    # settings.yaml renders byte-identical scripts to before). Clusters are
    # switched with --settings-file; there are no named profiles. ---
    env_lines: List[str] = Field(default_factory=list)
    gpu: Optional[GPUSettings] = None
    frameworks: Dict[str, FrameworkOverlay] = Field(
        default_factory=dict,
        description=(
            "Per-MLIP-framework overrides keyed by framework name (mace, deepmd), "
            "applied to that framework's job group only."
        ),
    )
    mlip_backend: Literal['device', 'host'] = Field(
        default='device', exclude=True,
        description=(
            "Internal: Kokkos backend of this job group's MLIP launcher, taken from "
            "the framework's entry in {ref:hpc.frameworks}. Not user-settable and "
            "not written out."
        ),
    )

    @model_validator(mode='before')
    @classmethod
    def _reject_mlip_backend(cls, data):
        if isinstance(data, dict) and 'mlip_backend' in data:
            raise ValueError(
                "hpc.mlip_backend is not a setting; use "
                "hpc.frameworks.<framework>.backend (device | host).")
        return data
    lmp_binary: Optional[str] = Field(
        default=None,
        description=(
            "LAMMPS binary for this job group. Set directly, or taken from the "
            "framework's entry in {ref:hpc.frameworks}; blank means the plain "
            "`lmp` on PATH."
        ),
    )


def apply_framework_overlay(hpc: HPCSettings,
                            framework: Optional[str]) -> HPCSettings:
    """Return a copy of ``hpc`` with ``hpc.frameworks[framework]`` merged in.

    MACE and DeePMD are two incompatible LAMMPS builds, so one campaign can
    need a different binary, modules and environment per framework. Merge
    rules: the overlay's ``modules`` and ``env_lines`` are appended to the
    base ones (a framework needs the cluster's modules too); a set ``binary``
    replaces ``lmp_binary``; a set ``conda_env`` replaces ``conda_env``; a set
    ``backend`` becomes ``mlip_backend``; each set resource (``queue``,
    ``partition``, ``num_cpus``, ``memory_gb``, ``walltime_hours``,
    ``max_array_size``, ``gpu``) replaces its ``hpc.*`` value.

    Args:
        hpc: base settings, never mutated.
        framework: MLIP framework name of the job group, or ``None`` for a
            classical group. A framework with no overlay entry is a no-op.

    Returns:
        A deep copy of ``hpc``, merged when an overlay applies.
    """
    merged = hpc.model_copy(deep=True)
    overlay = merged.frameworks.get(framework) if framework else None
    if overlay is None:
        return merged
    if overlay.binary:
        merged.lmp_binary = overlay.binary
    if overlay.backend:
        merged.mlip_backend = overlay.backend
    if overlay.conda_env:
        merged.conda_env = overlay.conda_env
    for name in overlay.RESOURCE_FIELDS:
        value = getattr(overlay, name)
        if value is not None:
            setattr(merged, name, value.model_copy() if isinstance(value, BaseModel) else value)
    if overlay.modules:
        merged.modules = list(merged.modules or []) + list(overlay.modules)
    if overlay.env_lines:
        merged.env_lines = list(merged.env_lines or []) + list(overlay.env_lines)
    if overlay.extra_directives:
        merged.extra_directives = list(merged.extra_directives) + list(overlay.extra_directives)
    return merged


class AiidaSettings(BaseModel):
    """AiiDA import settings.

    AiiDA is import-only: simulations never touch it, results are ingested
    afterwards. `enabled` and `lammps_code_label` belonged to the old
    run-time submission path and are gone (an old settings.yaml that still
    names them loads, with a warning).
    """
    #: The profile every profile-taking function falls back to when its own
    #: `profile: Optional[str] = None` argument is omitted. `None` here means
    #: "AiiDA's own default profile".
    profile: Optional[str] = None
    #: Computer used when `machine` resolves to 'localhost'.
    computer_label: str = 'localhost'
    #: Files larger than this are recorded by sha256 + path instead of stored.
    max_stored_file_mb: int = 20
    #: Leading fraction of each run's friction trace discarded as transient
    #: before the COF statistics are taken.
    skip_fraction: float = 0.2
    #: The machine a run tree was produced on; `None` lets ingest resolve it.
    machine: Optional[str] = None


class GlobalSettings(BaseModel):
    """Represents the full structure of settings.yaml with hardcoded defaults."""
    geometry: GeometrySettings = Field(default_factory=GeometrySettings)
    thermostat: ThermostatSettings = Field(default_factory=ThermostatSettings)
    simulation: SimulationSettings = Field(default_factory=SimulationSettings)
    quench: QuenchSettings = Field(default_factory=QuenchSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)
    potential: PotentialSettings = Field(default_factory=PotentialSettings)
    hpc: HPCSettings = Field(default_factory=HPCSettings)
    aiida: AiidaSettings = Field(default_factory=AiidaSettings)
    integrity: IntegritySettings = Field(default_factory=IntegritySettings)

#: Credential-named keys, matched case-insensitively at any depth; rename a field
#: rather than carve it out.
_SECRET_KEY_NAMES = frozenset({
    'password', 'passwd', 'api_key', 'apikey', 'secret', 'token',
})
#: Suffixed forms of the same names, e.g. `db_password`, `remote_api_key`.
_SECRET_KEY_SUFFIXES = ('_password', '_secret', '_token', '_api_key')


def is_secret_key(key: Any) -> bool:
    """True when `key` (one mapping key of parsed YAML/JSON) names a
    credential, by exact name or suffix, case-insensitively."""
    if not isinstance(key, str):
        return False
    lowered = key.lower()
    return lowered in _SECRET_KEY_NAMES or lowered.endswith(_SECRET_KEY_SUFFIXES)


def redact_secrets_mapping(data: Any) -> Any:
    """A copy of a raw settings/config structure with every credential blanked.

    Copies every mapping and sequence, blanks the value of any key that
    :func:`is_secret_key` at any depth, and never mutates the input.
    """
    if isinstance(data, dict):
        return {key: ('' if is_secret_key(key) else redact_secrets_mapping(value))
                for key, value in data.items()}
    if isinstance(data, list):
        return [redact_secrets_mapping(item) for item in data]
    return data


def redact_secrets(settings: GlobalSettings) -> GlobalSettings:
    """A copy of `settings` with every credential blanked; `settings` is not mutated."""
    redacted = redact_secrets_mapping(settings.model_dump())
    return cast(GlobalSettings, GlobalSettings.model_validate(redacted))


# --- User Input Settings (From .ini files) ---

#: Sections whose ``mat`` may be left blank and taken from ``cif_path``.
_COMPONENT_SECTION = re.compile(r'^(2D|2D-\d+|tip|sub|flake|Flake|Flake-\d+)$')


def material_from_cif(cif_path: Any) -> Optional[str]:
    """The material name a ``cif_path`` implies: its file stem, or None.

    None for a blank path or a templated one (``{mat}.cif``: a material sweep
    sets the name per member).
    """
    if not isinstance(cif_path, str) or not cif_path.strip() or '{' in cif_path:
        return None
    return Path(cif_path.strip()).stem or None


def _blank_value(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _existing(name: Any) -> Optional[Path]:
    """``name`` resolved as a run resolves it (as given, then the library), or
    None for a blank, templated, listed or missing one."""
    if not isinstance(name, str) or not name.strip() or '{' in name:
        return None
    from .utils.paths import find_existing  # pylint: disable=import-outside-toplevel
    found = find_existing(name.strip(), None)
    return found if found is not None and found.is_file() else None


def _existing_folder(name: Any) -> Optional[Path]:
    """``name`` resolved like :func:`_existing`, when it is a folder."""
    if not isinstance(name, str) or not name.strip() or '{' in name:
        return None
    from .utils.paths import find_existing  # pylint: disable=import-outside-toplevel
    found = find_existing(name.strip(), None)
    return found if found is not None and found.is_dir() else None


def cif_elements(cif_path: Any) -> Optional[frozenset]:
    """The elements of a CIF (as a run resolves it), or None when unreadable."""
    cif = _existing(cif_path)
    if cif is None:
        return None
    return _cif_elements_cached(str(cif), cif.stat().st_mtime_ns)


@lru_cache(maxsize=256)
def _cif_elements_cached(cif: str, _mtime: int) -> Optional[frozenset]:
    from ase.io import read  # pylint: disable=import-outside-toplevel
    try:
        return frozenset(read(cif).get_chemical_symbols())
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def resolve_model_folders(config: Mapping[str, Any]) -> Dict[str, Any]:
    """``config`` with each component ``pot_path`` that names an MLIP folder
    replaced by the model in it the run uses
    (:func:`frictionsim2d.potentials.mlip_folder.choose_model`).

    Components naming the same folder share one model, chosen for all their
    elements together: one MLIP spans the whole cell. A blank ``pot_type`` is
    set to the model's framework; a stated one must match it.

    Raises:
        ValueError: a CIF that cannot be read, or no model fits.
    """
    groups: Dict[Path, List[str]] = {}
    for section, values in config.items():
        if _COMPONENT_SECTION.match(str(section)) and isinstance(values, Mapping):
            folder = _existing_folder(values.get('pot_path'))
            if folder is not None:
                groups.setdefault(folder, []).append(section)
    if not groups:
        return dict(config)
    from ..potentials.mlip_folder import choose_model  # pylint: disable=import-outside-toplevel
    resolved: Dict[str, Any] = dict(config)
    for folder, sections in groups.items():
        elements: set = set()
        for section in sections:
            found = cif_elements(config[section].get('cif_path'))
            if found is None:
                raise ValueError(
                    f"[{section}] pot_path {folder} is a model folder; the model is "
                    f"chosen by the run's elements, but cif_path "
                    f"{config[section].get('cif_path')!r} cannot be read.")
            elements |= found
        choice = choose_model(folder, elements)
        logger.info("%s: %s", ', '.join(f'[{s}]' for s in sections), choice.reason)
        for section in sections:
            values = config[section]
            stated = values.get('pot_type')
            if not _blank_value(stated) and str(stated).strip().lower() != choice.pot_type:
                raise ValueError(
                    f"[{section}] pot_type = {stated} does not match the model folder: "
                    f"{choice.reason}. Leave pot_type blank; the model decides it.")
            resolved[section] = {**values, 'pot_path': str(choice.path),
                                 'pot_type': choice.pot_type}
    return resolved


def section_pot_types(values: Mapping[str, Any]) -> List[Optional[str]]:
    """A component section's potential type(s): as stated, else as its model
    folder or potential file decides; ``[None]`` when nothing says yet (no
    file, a templated path, an unreadable file)."""
    stated = values.get('pot_type')
    listed = stated if isinstance(stated, list) else [stated]
    listed = [str(t) for t in listed if not _blank_value(t)]
    if listed:
        return listed
    pot_path = values.get('pot_path')
    folder = _existing_folder(pot_path)
    if folder is not None:
        from ..potentials.mlip_folder import folder_models  # pylint: disable=import-outside-toplevel
        frameworks = {fw for _p, fw in folder_models(folder)}
        return [frameworks.pop() if len(frameworks) == 1 else None]
    if not isinstance(pot_path, str) or not pot_path.strip() or '{' in pot_path:
        return [None]
    cif = values.get('cif_path')
    try:
        return [_detected(pot_path, cif if isinstance(cif, str) and '{' not in cif
                          else None).pot_type]
    except (ValueError, OSError):
        return [None]


def infer_pot_type(pot_path: str, cif_path: Any = None) -> str:
    """The pair style a potential file implies, read from the file itself
    (:func:`frictionsim2d.potentials.detect.detect_pot_type`); ``cif_path``,
    the material it is used for, decides ``sw`` from ``sw/mod``.

    Raises:
        ValueError: naming the file, when nothing decides it.
    """
    detected = _detected(pot_path, cif_path)
    logger.info("pot_type '%s' from %s (%s)", detected.pot_type, pot_path, detected.reason)
    return detected.pot_type


def detected_pot_type(pot_path: str, cif_path: Any = None):
    """The :class:`~frictionsim2d.potentials.detect.Detected` type of ``pot_path``
    (a path or library name), read once per file version.

    Raises:
        ValueError: nothing decides it.
    """
    return _detected(pot_path, cif_path)


def _detected(pot_path: str, cif_path: Any = None):
    # pylint: disable-next=import-outside-toplevel,cyclic-import
    from ..potentials.detect import detect_pot_type
    pot = _existing(pot_path)
    cif = _existing(cif_path)
    if pot is None:
        # Not found here (relative to a config elsewhere): the name alone.
        return detect_pot_type(pot_path.strip())
    return _detect_cached(str(pot), pot.stat().st_mtime_ns,
                          str(cif) if cif else None, cif.stat().st_mtime_ns if cif else 0)


@lru_cache(maxsize=256)
def _detect_cached(pot: str, _pot_mtime: int, cif: Optional[str], _cif_mtime: int):
    # pylint: disable-next=import-outside-toplevel,cyclic-import
    from ..potentials.detect import detect_pot_type
    return detect_pot_type(pot, cif)


#: Stated types that agree with a detected one: ``reax/c`` is ReaxFF's old
#: name. ``sw/mod`` is NOT one for ``sw``: with no keyword it smooths the
#: three-body term (maxdelcs 0.25 0.35) for every angle, which changes a plain
#: SW file's energies (rattled diamond Si: 601 eV under sw, 274 under sw/mod).
_COMPATIBLE = {('reax/c', 'reaxff')}


def check_stated_pot_type(stated: str, pot_path: Any, cif_path: Any = None,
                          section: str = '') -> None:
    """Refuse a stated ``pot_type`` the potential file contradicts.

    ``pot_type`` is no longer needed (the file decides); an old config that
    still states one is checked against the file. Nothing is checked when the
    file cannot be read here or says nothing (an MLIP model, a custom style).

    Raises:
        ValueError: the file decides another style; names both and why.
    """
    if not isinstance(pot_path, str) or _existing(pot_path) is None:
        return
    from ..potentials.utils import (  # pylint: disable=import-outside-toplevel,cyclic-import
        PotentialTypeError, validate_pot_type)
    where = f'[{section}] ' if section else ''
    # An unknown name is refused as such first: "does not match the file"
    # would hide that it is not a pair style at all.
    validate_pot_type(str(stated), source=f'{where}pot_type'.strip())
    try:
        detected = _detected(pot_path, cif_path)
    except (PotentialTypeError, ValueError, OSError):
        return
    if detected.route == 'extension' and detected.pot_type == 'sw':
        return              # a .sw name with no entries (a placeholder): nothing to read
    # Any other extension names one pair style (.airebo, .meam, .modc, ...):
    # a stated type from another family would be written into pair_style as is.
    said = str(stated).strip().lower()
    if said == detected.pot_type or (said, detected.pot_type) in _COMPATIBLE:
        return
    why = ''
    if said == 'sw/mod' and detected.pot_type == 'sw':
        why = (" sw/mod is not a synonym: it smooths the three-body term of "
               "every angle and changes a plain SW file's energies.")
    raise ValueError(
        f"{where}pot_type = {stated} does not match the potential file: "
        f"{detected.reason}.{why} Leave pot_type blank; the file decides it.")


def fill_material_names(config: Mapping[str, Any]) -> Dict[str, Any]:
    """``config`` with every blank component ``mat`` taken from its CIF stem.

    Run naming reads the raw dict before validation, so the name is filled
    here as well as in :class:`ComponentConfig`. An explicit ``mat`` always
    wins (it renames the material in directory names).
    """
    config = resolve_model_folders(config)
    filled: Dict[str, Any] = dict(config)
    for section, values in config.items():
        if not _COMPONENT_SECTION.match(str(section)) or not isinstance(values, Mapping):
            continue
        updates: Dict[str, Any] = {}
        if _blank_value(values.get('mat')):
            derived = material_from_cif(values.get('cif_path'))
            if derived:
                updates['mat'] = derived
        pot_path = values.get('pot_path')
        if _blank_value(values.get('pot_type')) and isinstance(pot_path, str) \
                and pot_path.strip():
            updates['pot_type'] = infer_pot_type(pot_path, values.get('cif_path'))
        elif isinstance(values.get('pot_type'), str):
            check_stated_pot_type(values['pot_type'], pot_path, values.get('cif_path'),
                                  str(section))
        if updates:
            filled[section] = {**values, **updates}
    return filled


#: Key :func:`_fold_sheet_sections` adds to a sheet's raw values to say which
#: section it was written in; :class:`ComponentConfig` takes it off again.
SECTION_KEY = '__section__'


class ComponentConfig(BaseModel):
    """Base configuration for any material component.

    Attributes:
        mat: Material identifier. Blank: the ``cif_path`` file stem.
        pot_type: Potential type ('sw', 'tersoff', ...).
        pot_path, cif_path: Potential and CIF structure files.
    """
    mat: str
    pot_type: str
    pot_path: str
    cif_path: str

    #: The ``.ini`` section this component was read from (``2D-2``, ``Flake-1``),
    #: so a message can name the section the user wrote. Set by
    #: :func:`_fold_sheet_sections` through ``SECTION_KEY``; None: the class's
    #: own section (:attr:`DEFAULT_SECTION`).
    _section: Optional[str] = PrivateAttr(default=None)
    DEFAULT_SECTION: ClassVar[str] = '2D'

    @property
    def section(self) -> str:
        """The ``.ini`` section this component came from."""
        return self._section or self.DEFAULT_SECTION

    @model_validator(mode='wrap')
    @classmethod
    def _remember_section(cls, data: Any, handler: Any) -> Any:
        section = None
        if isinstance(data, Mapping) and SECTION_KEY in data:
            data = dict(data)
            section = data.pop(SECTION_KEY)
        instance = handler(data)
        if section:
            instance._section = section  # pylint: disable=protected-access
        return instance

    @model_validator(mode='before')
    @classmethod
    def _mat_from_cif(cls, data: Any) -> Any:
        """A blank ``mat`` is the ``cif_path`` file stem (``h-MoS2.cif`` -> ``h-MoS2``);
        a blank ``pot_type`` is inferred from a single ``pot_path``."""
        if isinstance(data, Mapping):
            if _existing_folder(data.get('pot_path')) is not None:
                # Built directly (not through a whole config): its own elements.
                data = resolve_model_folders({'2D': data})['2D']
            mat = data.get('mat')
            if _blank_value(mat):
                derived = material_from_cif(data.get('cif_path'))
                if derived:
                    data = {**data, 'mat': derived}
            if _blank_value(data.get('pot_type')) and isinstance(data.get('pot_path'), str) \
                    and data['pot_path'].strip():
                data = {**data, 'pot_type': infer_pot_type(data['pot_path'],
                                                           data.get('cif_path'))}
            elif isinstance(data.get('pot_type'), str):
                check_stated_pot_type(data['pot_type'], data.get('pot_path'),
                                      data.get('cif_path'))
        return data

    @field_validator('pot_type', mode='after')
    @classmethod
    def check_pot_type(cls, v: Optional[str], info: ValidationInfo) -> Optional[str]:
        """Refuse a pair style LAMMPS will not recognise.

        ``None`` passes (a flake without its own pot_type). The import is deferred
        to keep ``core -> potentials`` one-way.
        """
        if v is None:
            return v
        from ..potentials.utils import validate_pot_type  # pylint: disable=import-outside-toplevel,cyclic-import
        return validate_pot_type(v, source=f'{info.field_name}')

    @field_validator('pot_path', 'cif_path', mode='after')
    @classmethod
    def resolve_path(cls, v: str, info: ValidationInfo) -> str:
        """Resolve a config path value against the materials/potentials library.

        A ``base_dir`` passed through the validation context
        (``model_validate(..., context={'base_dir': ...})``) resolves relative
        paths, and library names (``potentials/sw/...``, ``materials/...``) resolve
        through the packaged library from any working directory.
        Unresolvable values are returned unchanged.
        """
        if v is None:
            return v
        base_dir = None
        if isinstance(info.context, dict):
            base_dir = info.context.get('base_dir')

        path = Path(v)
        if path.exists():
            return str(path)

        resolver = get_potential_path if info.field_name == 'pot_path' else get_material_path
        resolved = resolver(v) if base_dir is None else resolver(v, base_dir)
        return str(resolved) if resolved.exists() else v

    @field_serializer('pot_path', 'cif_path', when_used='json')
    def portable_path(self, v: Optional[str]) -> Optional[str]:
        """A library file serialises as its library name (``materials/...``,
        ``potentials/...``), so ``config.json`` and ``config_hash`` do not carry
        the install location and a stored config rebuilds on any machine. The
        in-memory value stays the resolved path the builders open."""
        if not v:
            return v
        return library_name(v) or v

    @model_validator(mode='after')
    def validate_mlip_model_extension(self) -> 'ComponentConfig':
        """A MACE/DeePMD ``pot_path`` must carry that framework's extension.

        The two frameworks ship *incompatible* serialized formats and neither
        errors cleanly when handed the other's file — LAMMPS either segfaults
        or silently mis-loads. Catching the mismatch here is the only cheap
        place. Classical potentials are untouched.

        The accepted extensions live in ``MLIPSpec.file_extensions`` and are
        **not** restated here, because MACE's changed: it is driven through
        wcwitt/symmetrix, which consumes a ``.json`` extracted from a torch
        checkpoint by ``symmetrix_extract_mace``, not the ACEsuit fork's
        ``.model-lammps.pt``. DeePMD takes a frozen ``.pb``/``.pth``.
        """
        pot_type = self.pot_type
        if not pot_type or not is_mlip(pot_type) or not self.pot_path:
            return self

        spec = get_mlip(pot_type)
        if not str(self.pot_path).lower().endswith(
                tuple(ext.lower() for ext in spec.file_extensions)):
            raise ValueError(
                f"pot_type = '{spec.name}' needs a model file whose extension is "
                f"one of {', '.join(spec.file_extensions)}; got "
                f"'{self.pot_path}'. A model of the other framework will not "
                f"load."
            )
        return self


class _EmptyAmorphDefault(BaseModel):
    """Mixin: an empty ``amorph`` reads as the default ``'c'``; and which
    library block an amorphous component was cut from, once built."""

    _amorphous_block: Optional[Path] = PrivateAttr(default=None)

    @property
    def amorphous_block(self) -> Optional[Path]:
        """The library block the build copied (set by the slab builder)."""
        return self._amorphous_block

    @amorphous_block.setter
    def amorphous_block(self, path: Optional[Path]) -> None:
        self._amorphous_block = path

    @field_validator('block', mode='before', check_fields=False)
    @classmethod
    def blank_block(cls, v):
        """An empty ``block`` is no block: look it up by its conditions."""
        return None if v is None or not str(v).strip() else str(v).strip()

    @field_validator('amorph', mode='before', check_fields=False)
    @classmethod
    def handle_empty_amorph(cls, v):
        """Convert None to default 'c' value."""
        return 'c' if v is None else v


class TipConfig(_EmptyAmorphDefault, ComponentConfig):
    """Tip configuration parameters."""
    DEFAULT_SECTION: ClassVar[str] = 'tip'
    r: float = Field(..., description="Tip radius in Angstroms")
    amorph: Literal['c', 'a'] = Field('c', description="'c' for crystalline, 'a' for amorphous")
    block: Optional[str] = Field(
        None,
        description=(
            "The amorphous library block to cut this from, by name (e.g. Si-2), as "
            "`FrictionSim2D quench list` shows. Blank: the block quenched under the "
            "quench conditions of the settings (Settings › Quench), if exactly one "
            "matches. Same conditions do not give the same block, so name one to "
            "reuse it exactly."
        ),
    )
    dspring: Optional[float] = Field(
        None,
        description=(
            "Absolute viscous damping on the tip (passed to LAMMPS as "
            "dspring/0.016 eV): one fixed value, so runs can be ranked against "
            "each other. Set this or {ref:tip.damping_ratio}, not both; both "
            "blank means no damping."
        ),
    )
    damping_ratio: Optional[float] = Field(
        None,
        description=(
            "Tip damping as a fraction (zeta) of critical. LAMMPS derives the viscous "
            "coefficient from the driving spring constant and the real tip mass, so "
            "one ratio carries across tips, springs and setups. Set this or dspring, "
            "not both; both blank means no damping."
        ),
    )

    @model_validator(mode='after')
    def _one_damping(self) -> 'TipConfig':
        if self.dspring is not None and self.damping_ratio is not None:
            raise ValueError(
                "[tip] sets both dspring and damping_ratio: they are alternatives "
                "(an absolute damping, or a fraction of critical). Blank one.")
        return self
    tip_x: Optional[float] = Field(
        default=None,
        description="Optional absolute AFM tip x-position in box coordinates.",
    )
    tip_y: Optional[float] = Field(
        default=None,
        description="Optional absolute AFM tip y-position in box coordinates.",
    )
    tip_x_offset: float = Field(
        default=0.0,
        description="AFM tip x-offset from the centre; used only when {ref:tip.tip_x} is blank.",
    )
    tip_y_offset: float = Field(
        default=0.0,
        description="AFM tip y-offset from the centre; used only when {ref:tip.tip_y} is blank.",
    )

class SubstrateConfig(_EmptyAmorphDefault, ComponentConfig):
    """Substrate configuration parameters."""
    DEFAULT_SECTION: ClassVar[str] = 'sub'
    thickness: float
    x: Optional[float] = Field(
        default=None,
        description="Finite-sheet substrate size in x (same units as sheet x).",
    )
    y: Optional[float] = Field(
        default=None,
        description="Finite-sheet substrate size in y (same units as sheet y).",
    )
    amorph: Literal['c', 'a'] = Field('c', description="'c' for crystalline, 'a' for amorphous")
    block: Optional[str] = Field(
        None,
        description=(
            "The amorphous library block to cut this from, by name (e.g. Si-2), as "
            "`FrictionSim2D quench list` shows. Blank: the block quenched under the "
            "quench conditions of the settings (Settings › Quench), if exactly one "
            "matches. Same conditions do not give the same block, so name one to "
            "reuse it exactly."
        ),
    )
    match: bool = Field(
        False,
        description=(
            "With amorph='c', strain the substrate surface cell onto the periodic "
            "sheet box (one material or a hetero stack) so it tiles the cell with no "
            "seam. Not read for a finite sheet, whose substrate is sized by x/y."
        ),
    )
    match_strain_tol: float = Field(
        default=0.02, ge=0.0, le=1.0,
        description=(
            "Strain tolerance for matching the substrate to the sheet box. A match "
            "with up to twice this strain is accepted; beyond that the build stops "
            "and says so."
        ),
    )
#: Config keys struck by the MLIP redesign. Pydantic *ignores* unknown keys
#: by default, which for these would silently change a run's physics, so
#: :meth:`SheetConfig.reject_removed_mlip_keys` rejects them by name with a
#: pointer at documentation/simulations/mlip.md.
REMOVED_SHEET_KEYS = {
    'mlip_interlayer': (
        "It only ever selected between a partitioned cell ('lj') and full "
        "coverage ('native'), and the partition is unavailable for BOTH "
        "frameworks: pair_deepmd rejects NULL type maps ('Pair hybrid "
        "sub-style deepmd is not used') and refuses type-range pair_coeff "
        "('deepmd requires that the scale should be set to all atom types', "
        "pair_deepmd.cpp:816); pair_mace segfaults on NULL (ACEsuit #1314). "
        "Full-cell is now the ONLY topology, so the key carries no "
        "information -- delete the line. Interlayer coupling comes from the "
        "model itself; use 'dispersion = d3' for a vdW correction."
    ),
}


class SheetConfig(ComponentConfig):
    """Sheet configuration parameters."""
    x: Union[float, List[float]]
    y: Union[float, List[float]]
    layers: List[int]
    stack_type: str = Field(
        'AA',
        description=("How layers of one material stack: AA aligned, AB the material's "
                     "fixed shift, `ri_min` / `ri_max` the shift of lowest / highest "
                     "registry index (best / worst stacking; for identical layers "
                     "`ri_max` is AA)."))

    @field_validator('stack_type', mode='before')
    @classmethod
    def _stack_type(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        text = value.strip()
        if text.upper() in ('AA', 'AB'):
            return text.upper()
        if text.lower() in ('ri_min', 'ri_max'):
            return text.lower()
        raise ValueError(f"stack_type must be AA, AB, ri_min or ri_max, not {value!r}")
    lat_c: Optional[float] = None
    interlayer_g: Optional[float] = Field(
        default=None,
        description="Gaussian strength g (meV) when {ref:general.interlayer_style=lj_g}; "
                    "overrides the built-in table.",
    )
    materials_list: Optional[str] = Field(
        default=None,
        description=(
            "Path to a .txt of material names, one per line, each becoming its own "
            "simulation."
        ),
    )
    dispersion: Literal['none', 'd3'] = Field(
        default='none',
        description=(
            "Optional Grimme-D3 dispersion overlay (LAMMPS `dispersion/d3`). "
            "Full-cell MLIP coverage only: stock dispersion/d3 needs a real "
            "element for every atom type, so a partial cell would double-count "
            "dispersion over the SW/LJ pairs."
        ),
    )
    precision: Literal['float64', 'float32'] = Field(
        default='float64',
        description=(
            "Arithmetic of the MLIP evaluation. 'float32' selects symmetrix's "
            "float32 style (symmetrix/mace/float32): much faster on GPUs with "
            "weak fp64 (L40S), but energies shift at the meV level. It changes "
            "results, so it adds '-f32' to the pot_ directory token and never "
            "shares a directory with float64. MACE only."
        ),
    )
    allow_unbound: bool = Field(
        default=False,
        description=(
            "Escape hatch for running a deliberately unbound multilayer MLIP "
            "stack (dispersion = 'none' on a framework whose bare model has no "
            "interlayer binding). This is ONLY for no-D3 control arms, where "
            "demonstrating the failure is the point. The layers will drift "
            "apart and interlayer friction/adhesion numbers will be physically "
            "meaningless -- never set this on a production run."
        ),
    )

    @model_validator(mode='before')
    @classmethod
    def reject_removed_mlip_keys(cls, data):
        """Fail loudly on keys the MLIP redesign removed."""
        if not isinstance(data, dict):
            return data
        for key, reason in REMOVED_SHEET_KEYS.items():
            if key in data:
                raise ValueError(
                    f"'{key}' was removed and is no longer accepted (got "
                    f"{data[key]!r}). {reason} See "
                    f"documentation/simulations/mlip.md §2."
                )
        return data

    @model_validator(mode='after')
    def validate_mlip_capability_rules(self) -> 'SheetConfig':
        """Enforce the config-layer rules for MLIP sheets.

        These come straight from the binding capability matrix
        (documentation/simulations/mlip.md §1-§2);
        each message names the rule it enforces so a rejected config is
        self-diagnosing. Cell-level rules that need to see *sibling* components
        (no classical component alongside an MLIP; no multi-component full cell)
        cannot be decided here and live in ``mlip.validate_mlip_cell`` instead.
        """
        mlip = bool(self.pot_type) and is_mlip(self.pot_type)

        if not mlip:
            if self.dispersion != 'none':
                raise ValueError(
                    f"dispersion = '{self.dispersion}' requires an MLIP pot_type "
                    f"(mace or deepmd); got '{self.pot_type}'. The dispersion/d3 "
                    f"overlay is only defined for full-cell MLIP coverage."
                )
            if self.precision != 'float64':
                raise ValueError(
                    f"precision = '{self.precision}' requires an MLIP pot_type "
                    f"(mace); got '{self.pot_type}'.")
            return self

        if self.precision == 'float32' and not get_mlip(self.pot_type).float32_style_name:
            raise ValueError(
                f"precision = 'float32' is not available for pot_type "
                f"'{self.pot_type}' (no float32 style); only mace has one.")

        if self.lat_c is None:
            raise ValueError(
                f"pot_type = '{self.pot_type}' requires an explicit lat_c. The "
                f"interlayer distance is normally found by minimizing with the "
                f"sheet's own potential, but MLIP stacking runs under a "
                f"pair_style zero surrogate (no MLIP-enabled LAMMPS is assumed on "
                f"the generation machine), so no minimization can supply it. Use "
                f"the value from scripts/mlip_bilayer_benchmark.py."
            )

        layers = self.layers if isinstance(self.layers, list) else [self.layers]
        check_bound_stack(self.pot_type, self.dispersion, self.allow_unbound,
                          max(int(n) for n in layers) if layers else 1)
        return self


class FlakeConfig(ComponentConfig):
    """A finite patch of 2D material placed between tip and sheet.

    The flake is cut from a supercell of its own material into a triangle, square
    or hexagon. AFM indentation tethers its corner atoms in xy (free in z) to
    hold that shape, and releases them before sliding; ``corner_hold``
    defaults to on there (:class:`AFMFlakeConfig`). Which atoms are corner
    atoms, and the tether's stiffness, are settings
    (``geometry.flake_corner_radius``, ``geometry.flake_corner_spring_k``).
    A sheet-on-sheet flake slide (``FlakeSlideSimulation``) reads
    ``corner_hold`` to decide whether the same tether applies while the flake
    is driven; default off, since holding every corner in place stops the
    flake translating at all. Turn it on only for static/indent-like studies
    that need the flake kept rigid in-plane.

    Attributes:
        shape: Flake outline ('triangle', 'square', 'hexagon').
        size: Flake size (Å). Triangle/square: side length; hexagon:
            vertex-to-vertex diameter. ``edge_length`` (derived) is the
            carving's own measure: the side, or a hexagon's circumradius.
        rotation_deg: In-plane rotation of the shape (degrees, CCW).
        x, y: Supercell footprint (Å) to carve the flake from. Defaults to
            the shape's span plus a 10 Å margin, so the shape always fits.
        center_x, center_y: Where in the source patch the flake is cut (patch
            coords); it changes which atoms form the edge. Blank: the patch
            centre. The carved flake is always re-centred afterwards.
        corner_hold: Tether the flake's corner atoms in xy. In the flake
            slide (this model) it pins the flake while driven: default off.
            AFM uses :class:`AFMFlakeConfig`, where it holds the corners during
            indentation only: default on.
    """
    DEFAULT_SECTION: ClassVar[str] = 'Flake'
    # Optional because a hetero flake takes its two materials from
    # [Flake-1]/[Flake-2] (``flake_sheets``), leaving [Flake] a pure shape spec.
    mat: Optional[str] = None
    pot_type: Optional[str] = None
    pot_path: Optional[str] = None
    cif_path: Optional[str] = None
    shape: Literal['triangle', 'square', 'hexagon'] = 'hexagon'
    size: float = Field(
        ..., gt=0.0,
        description=("Flake size in Angstroms: the side of a triangle or square, the "
                     "vertex-to-vertex diameter of a hexagon."))
    rotation_deg: float = 0.0
    x: Optional[float] = None
    y: Optional[float] = None
    corner_hold: bool = Field(
        default=False,
        description=(
            "Tether the flake's corner atoms in xy while it is driven, pinning "
            "it in place. Off by default here, in the flake slide; an AFM "
            "[flake] holds them by default during indentation."
        ),
    )
    center_x: Optional[float] = None
    center_y: Optional[float] = None

    @model_validator(mode='before')
    @classmethod
    def _moved_fields(cls, data: Any) -> Any:
        """Name the new home of a field that left ``[Flake]``."""
        if not isinstance(data, Mapping):
            return data
        moved = {'edge_length': "[Flake] size (a hexagon's size is its "
                                "vertex-to-vertex diameter, twice the old edge_length)",
                 'corner_radius': 'settings.yaml geometry.flake_corner_radius',
                 'corner_spring_k': 'settings.yaml geometry.flake_corner_spring_k'}
        found = [f"{key} -> {where}" for key, where in moved.items() if key in data]
        if found:
            raise ValueError("[Flake] no longer takes: " + "; ".join(found))
        return data

    @property
    def edge_length(self) -> float:
        """The carving's measure (Å): a triangle's or square's side, a
        hexagon's circumradius (half its vertex-to-vertex ``size``)."""
        return self.size / 2.0 if self.shape == 'hexagon' else self.size

    @model_validator(mode='after')
    def default_supercell_size(self) -> 'FlakeConfig':
        """Size the carving supercell to comfortably contain the shape."""
        margin = 10.0
        # 2x is safe for every shape: a hexagon's circumradius is its
        # half-width, and a triangle or square fits inside twice its side.
        span = 2.0 * self.edge_length + margin
        if self.x is None:
            self.x = span
        if self.y is None:
            self.y = span
        return self


def _means_all_loads(value: Any) -> bool:
    """Whether a ``scan_angle_force`` value is the explicit ``'all'``."""
    return isinstance(value, str) and value.strip().lower() == 'all'


class AFMFlakeConfig(FlakeConfig):
    """An AFM ``[flake]``: as :class:`FlakeConfig`, but the corners are held by
    default. The hold lasts for the indentation only (``system.in``); the
    slide runs without it. Set ``corner_hold = false`` to indent a free flake."""

    DEFAULT_SECTION: ClassVar[str] = 'flake'
    corner_hold: bool = Field(
        default=True,
        description=(
            "Tether the flake's corner atoms in xy while the tip indents it, so "
            "it keeps its shape; released before sliding. On by default."
        ),
    )


class GeneralConfig(BaseModel):
    """General simulation parameters."""
    temp: float = 300.0
    force: Optional[Union[float, List[float]]] = None
    pressure: Optional[Union[float, List[float]]] = None
    scan_angle: Optional[Union[float, List[float]]] = 0.0
    scan_angle_force: Optional[Union[float, List[float]]] = Field(
        None,
        description=(
            "Which loads the {ref:general.scan_angle} list applies to; one value or a list. The "
            "load is the family's own: force in nN for AFM, pressure in GPa for "
            "sheet-on-sheet. Omitted or 'all': every angle is applied to every load."
        )
    )

    @field_validator('scan_angle_force', mode='before')
    @classmethod
    def _all_loads(cls, value: Any) -> Any:
        return None if _means_all_loads(value) else value

    scan_speed: Optional[Union[float, List[float]]] = 2.0
    outer_loop: Optional[Literal['pressure', 'scan_speed', 'force', 'scan_angle']] = Field(
        None,
        description=(
            "Swept parameter split into one run script (and HPC job) per value "
            "instead of one in-script loop; blank keeps the single script. "
            "`force` is AFM, `pressure` sheet-on-sheet, `scan_angle` either, and "
            "`scan_speed` every sliding run. The scripts share one approach phase."
        )
    )
    bond_spring: Optional[float] = Field(
        80.0, description="Spring constant for harmonically bonded sheets.")
    driving_spring: Optional[float] = Field(
        50, description="Driving spring constant for the virtual-atom method.")
    finite_sheet: bool = Field(
        default=False,
        description="Enable finite-sheet AFM geometry for this run.",
    )
    hetero_stacking: Literal['grouped', 'alternating'] = Field(
        default='grouped',
        description=(
            "Layer ordering in a multi-material stack: 'grouped' finishes one "
            "material before the next, 'alternating' interleaves them."
        ),
    )
    interlayer_style: Literal['lj', 'lj_g', 'ilp', 'kc'] = Field(
        default='lj',
        description=(
            "Interaction between the layers of the sheet stack: 'lj' (the run's "
            "normal LJ), `lj_g` (LJ + Jiang-Park Gaussian), `ilp` or `kc`. "
            "Tip-sheet and substrate-sheet always stay LJ."
        ),
    )
    interlayer_file: Optional[str] = Field(
        default=None,
        description="ILP/KC parameter file; blank picks the bundled one for these elements.",
    )
    twist_angle: Optional[float] = Field(
        default=None,
        description=(
            "Twist (deg) between the two stacked materials, building a commensurate "
            "moiré cell; blank: no twist. Range [0, 60). One material gives a "
            "same-material moiré, two a twisted heterostructure. Only some angles "
            "are commensurate, so the angle built is usually the nearest one."
        ),
    )
    twist_angle_tol: float = Field(
        default=2.0,
        description=(
            "Largest gap (deg) between the requested and the built twist; beyond it "
            "the build stops."
        ),
    )
    twist_strain_tol: float = Field(
        default=0.02,
        description=(
            "Largest strain each material may take to fit the shared twisted "
            "(moiré) cell."
        ),
    )
    twist_max_supercell: int = Field(
        default=12,
        description=(
            "Largest moiré supercell repeat per axis, which bounds the atom count. "
            "If the angle needs more, the build stops and names the nearest angle "
            "that fits and its atom count."
        ),
    )

    @model_validator(mode='after')
    def _validate_twist_angle(self) -> 'GeneralConfig':
        """Restrict twist_angle to the hexagonal irreducible wedge [0, 60)."""
        if self.twist_angle is not None and not 0.0 <= self.twist_angle < 60.0:
            raise ValueError(
                f"general.twist_angle must be in [0, 60) deg (the hexagonal "
                f"irreducible wedge); got {self.twist_angle}."
            )
        return self


class PESConfig(BaseModel):
    """Static lateral potential-energy-surface scan parameters.

    A PES scan replaces the dynamic sliding run with a cheap energy-vs-lateral-
    position map over one surface unit cell. Both flavours share this model, and
    each one's fields are inert for the other:

        - ``pes_sheet`` (``builders.sheetonsheet.pes_sheet``) grid-scans a frozen
          bilayer's top layer, relaxing only its out-of-plane coordinate.
        - ``pes_tip`` (``builders.afm.pes_tip``) grid-scans the AFM tip over a
          relaxing sheet + substrate, recording lateral force as well as energy.
    """
    grid_n: int = Field(
        default=12,
        ge=2,
        description="N for the N×N lateral grid over one surface unit cell.",
    )
    grid_n_refine: Optional[int] = Field(
        default=None,
        ge=2,
        description=(
            "Finer grid for a convergence check; emits a second scan script at this "
            "resolution alongside the {ref:pes.grid_n} one."
        ),
    )
    z_relax: bool = Field(
        default=True,
        description=(
            "Sheet scan only — relax top-layer z at each grid point (relaxed PES). "
            "False keeps the layers rigid (rigid PES)."
        ),
    )
    tip_load: Optional[float] = Field(
        default=5.0,
        description=(
            "Tip scan only — target grid-mean normal load (nN). The scan itself is "
            "constant-height, so the campaign runner calibrates each material's "
            "fz(gap) curve and scans at the gap whose grid-mean load hits this target. "
            "Bilayers are stable at about 2-12 nN, hence the 5 nN default. Blank or "
            "0: scan at the fixed contact gap instead (an adhesion measure)."
        ),
    )
    scan_cells: int = Field(
        default=1,
        ge=1,
        description=(
            "Tip scan only — the scan spans M×M surface unit cells at {ref:pes.grid_n} "
            "points *per cell*, so the emitted grid is M·N square over M·a × M·b. M=1 "
            "(default) changes nothing. M>1 is a representativeness diagnostic: over a "
            "disordered backing one cell is a random patch of a non-periodic PES, and "
            "only a multi-cell scan measures the cell-to-cell spread (the error bar) "
            "and tells real corrugation from substrate noise. Needs a sheet footprint "
            "wide enough that the tip clears its own periodic image over the M-cell "
            "travel; the builder warns if not."
        ),
    )
    eval_mode: Literal['minimize', 'md'] = Field(
        default='minimize',
        description=(
            "Tip freestanding scan only — how each grid point is evaluated. "
            "'minimize': static energy minimization (0 K, cheapest). 'md': a short "
            "NVE + Langevin run of {ref:pes.md_steps} steps against the second-layer "
            "thermostat band, "
            "time-averaging energy/force into a finite-T potential of mean force."
        ),
    )
    md_steps: int = Field(
        default=2000,
        ge=1,
        description="Steps per grid point when {ref:pes.eval_mode=md}; ignored otherwise.",
    )


class IndentConfig(BaseModel):
    """AFM indentation parameters — damped hold + pull-off retract, no sliding.

    After the usual AFM build and indentation ramp to each load in
    ``[general] force``, an indent run does one hold+retract per load (see
    :mod:`frictionsim2d.builders.afm.indent`):

        1. a short *damped* finite-T hold of the rigid, laterally-fixed tip at
           the target load. Its thermally-averaged penetration depth
           (``tip_z − sheet_com_z``) is the vertical-compliance descriptor a
           lateral PES scan cannot see.
        2. a quasi-static T=0 retract in small z-steps, through zero load and
           past the pull-off instability to full detachment. Its force–distance
           curve gives pull-off force, work of adhesion and contact stiffness.

    Subsumes the former separate poke (hold-only) and adhesion (retract-only)
    types. Sizing constraints, on top of the field descriptions:

        - ``z_step`` must resolve the pull-off instability, and
          ``n_steps × z_step`` must clear the adhesive tail;
        - **a fresh seed per run is mandatory**: reusing a campaign seed replays
          the campaign contact trajectory and re-imports the same-run optimism
          the verification exists to exclude.
    """
    hold_steps: int = Field(
        default=10000,
        ge=1000,
        description=(
            "Steps of damped hold at the target load; 10 000 steps = 10 ps, long "
            "enough for the penetration depth to settle."
        ),
    )
    z_step: float = Field(
        default=0.2,
        gt=0.0,
        description="Retract increment per step in Å (recipe: 0.1–0.2 Å).",
    )
    n_steps: int = Field(
        default=100,
        ge=1,
        description="Retract steps; steps × {ref:indent.z_step} is the total distance (20 Å).",
    )
    seed: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Base velocity seed. Each (material, layer) derives its own seed from it, "
            "recorded in the manifest. Omit to draw a fresh base at build time; never "
            "reuse a campaign seed."
        ),
    )


class LatticeMatchConfig(BaseModel):
    """Lattice-matching parameters for heterostructure interfaces.

    The coincidence supercell is always found by the Zur-McGill search; an old
    config's ``method = zur_mcgill`` is ignored like any unknown key.
    """
    strain_tol: float = Field(default=0.02, ge=0.0, le=1.0)
    max_supercell: int = Field(default=10, ge=1)
    area_tol: float = Field(default=0.10, ge=0.0, le=1.0)


def _numbered_keys(folded: Dict[str, Any], prefix: str) -> List[str]:
    """Keys ``<prefix>N`` of ``folded``, in numeric order of N."""
    return sorted(
        (k for k in folded if isinstance(k, str) and k.startswith(prefix)),
        key=lambda key: (
            int(key.split('-', maxsplit=1)[1])
            if key.split('-', maxsplit=1)[1].isdigit() else 10**9
        ),
    )


def _fold_sheet_sections(data: Any) -> Any:
    """Fold [2D-1], [2D-2], ... into ``sheets`` and [Flake-N] into ``flake_sheets``.

    A lone ``[2D]`` is wrapped as a one-element list, keeping the single-material
    path intact. ``2D`` stays required either way: given only numbered sections,
    the first is mirrored onto it. With no ``[Flake-N]`` the ``flake_sheets`` key
    is left alone.
    """
    if not isinstance(data, dict):
        return data

    folded = dict(data)

    def named(key: str) -> Any:
        values = folded[key]
        return {**values, SECTION_KEY: key} if isinstance(values, Mapping) else values

    two_d_keys = _numbered_keys(folded, '2D-')
    if two_d_keys:
        folded['sheets'] = [named(k) for k in two_d_keys]
        if '2D' in folded:
            folded['2D'] = named('2D')
        else:
            folded['2D'] = named(two_d_keys[0])
    elif '2D' in folded:
        folded['2D'] = named('2D')
        folded['sheets'] = [folded['2D']]

    flake_keys = _numbered_keys(folded, 'Flake-')
    if flake_keys:
        folded['flake_sheets'] = [named(k) for k in flake_keys]
    for key in ('flake', 'Flake'):
        if key in folded:
            folded[key] = named(key)
    return folded


def _first(value: Any) -> float:
    """A sheet ``x``/``y`` as a float; a list (a sweep) contributes its first entry."""
    return float(value[0] if isinstance(value, list) else value)


def _check_mlip_interlayer_choice(config: Any) -> None:
    """Refuse a non-``lj`` interlayer style under an MLIP.

    An MLIP cell is full-cell only (one instance spans every atom type), so
    there is no interlayer pair slot left for ILP/KC/LJ+Gaussian, and the only
    vdW lever is ``dispersion = d3`` (documentation/simulations/mlip.md). Accepting the
    choice would be a silent no-op or a broken deck.

    Raises:
        ValueError: If any component of ``config`` is an MLIP while
            ``general.interlayer_style != 'lj'``.
    """
    general = config.general
    style = general.interlayer_style
    if style == 'lj':
        return
    components = [getattr(config, name, None) for name in ('tip', 'sub', 'flake', 'sheet')]
    components += list(getattr(config, 'sheets', None) or [])
    components += list(getattr(config, 'flake_sheets', None) or [])
    mlip_types = sorted({c.pot_type for c in components
                         if c is not None and c.pot_type and is_mlip(c.pot_type)})
    if not mlip_types:
        return
    what = f"interlayer_style = '{style}'"
    raise ValueError(
        f"{what} cannot be combined with an MLIP component "
        f"(pot_type {', '.join(mlip_types)}): an MLIP cell is full-cell only, so "
        "there is no interlayer pair slot to replace. Use interlayer_style = lj "
        "and dispersion = d3 for the vdW term (documentation/simulations/mlip.md).")


def _check_sheet_sections_agree(config: Any, include_flake_sheets: bool) -> None:
    """Require the sheet sections of an MLIP hetero or flake cell to agree on D3.

    ``dispersion``, ``allow_unbound`` and ``precision`` are properties of the whole cell, but the
    builders read them from the first sheet only, so a disagreeing section would
    be silently ignored (or wrongly refused). Only MLIP cells are checked, since
    both settings are inert for classical potentials, and only the sheet lists
    the config's builders actually read (``flake_sheets`` is read by the flake
    slide only).

    Raises:
        ValueError: Naming the sections that disagree.
    """
    sheets = list(getattr(config, 'sheets', None) or [])
    flake_sheets = list(getattr(config, 'flake_sheets', None) or []) if include_flake_sheets else []
    if len(sheets) < 2 and not flake_sheets:
        return
    if len(sheets) >= 2:
        labelled = [(f"[2D-{i}]", sh) for i, sh in enumerate(sheets, 1)]
    else:
        labelled = [("[2D]/[2D-1]", config.sheet)]
    labelled += [(f"[Flake-{i}]", sh) for i, sh in enumerate(flake_sheets, 1)]
    if not any(sh.pot_type and is_mlip(sh.pot_type) for _, sh in labelled):
        return
    for field in ('dispersion', 'allow_unbound', 'precision'):
        values = {label: getattr(sh, field) for label, sh in labelled}
        if len(set(values.values())) > 1:
            listed = ', '.join(f"{label} {field} = {value}" for label, value in values.items())
            raise ValueError(
                f"{field} is a property of the whole cell, so every sheet section "
                f"must set it identically; got {listed}. See documentation/simulations/mlip.md.")


class _InterlayerChecked(BaseModel):
    """Mixin: reject interlayer settings that cannot produce a valid run."""

    #: Whether this config's builders read ``flake_sheets`` (the flake slide does).
    _READS_FLAKE_SHEETS: ClassVar[bool] = False

    @model_validator(mode='after')
    def _check_interlayer(self, info: ValidationInfo):
        """Refuse a non-lj interlayer style under an MLIP, then check the style itself."""
        from ..potentials.interlayer import check_interlayer_choice  # pylint: disable=import-outside-toplevel,cyclic-import
        _check_mlip_interlayer_choice(self)
        base_dir = info.context.get('base_dir') if isinstance(info.context, dict) else None
        check_interlayer_choice(self, base_dir)
        return self

    @model_validator(mode='after')
    def _check_sheet_sections_agree(self):
        """Refuse hetero/flake sheet sections that disagree on dispersion or allow_unbound."""
        _check_sheet_sections_agree(self, self._READS_FLAKE_SHEETS)
        return self


class AFMSimulationConfig(_InterlayerChecked):
    """Master configuration object for an AFM simulation run."""
    general: GeneralConfig
    tip: TipConfig
    sub: Optional[SubstrateConfig] = Field(default=None, alias='sub')
    sheet: SheetConfig = Field(..., alias='2D')
    sheets: List[SheetConfig] = Field(
        default_factory=list,
        description=(
            "The sheet materials, bottom first: [2D-1], [2D-2], ... (or [2D] "
            "alone). Two or more make a heterostructure."
        ),
    )
    flake: Optional[AFMFlakeConfig] = Field(default=None, alias='flake')
    flake_sheets: List[SheetConfig] = Field(
        default_factory=list,
        description=(
            "The two flake materials of a two-material flake, [Flake-1] and "
            "[Flake-2]; [flake] holds its shape."
        ),
    )
    pes: Optional[PESConfig] = Field(default=None, alias='pes')
    indent: Optional[IndentConfig] = Field(default=None, alias='indent')
    lattice_match: Optional[LatticeMatchConfig] = Field(default=None, alias='lattice_match')
    lj_override: Dict[str, Any] = Field(default_factory=dict, alias='lj_override')
    settings: GlobalSettings

    @model_validator(mode='before')
    @classmethod
    def _fold_sheet_sections(cls, data: Any) -> Any:
        """Fold numbered ``[2D-N]``/``[Flake-N]`` sections into lists."""
        return _fold_sheet_sections(data)

    @model_validator(mode='after')
    def validate_flake_material(self) -> 'AFMSimulationConfig':
        """Require an AFM [flake] to name its own material.

        ``build_flake_component`` and ``PotentialManager.register_component`` both
        read [flake]'s own mat/cif_path/pot_path/pot_type, neither falls back, and
        ``[Flake-N]`` does not help (only the flake slide reads ``flake_sheets``).
        AFM-only, because the sheet-on-sheet flake slide *does* fall back to [2D]
        via ``FlakeSlideSimulation._filled_flake_config`` — which is why the fields
        stay optional on the shared ``FlakeConfig``. Unchecked, the config validates
        and then dies inside ``build_monolayer`` on a ``None`` path.
        """
        if self.flake is None:
            return self
        missing = [name for name in ('mat', 'cif_path', 'pot_path', 'pot_type')
                   if getattr(self.flake, name) is None]
        if missing:
            raise ValueError(
                f"AFM [flake] is missing {', '.join(missing)}. The AFM flake is built "
                "from its own material and has no [2D] fallback (that is a "
                "sheet-on-sheet flake-slide feature), so mat, cif_path, pot_path and "
                "pot_type must all be set on [flake]."
            )
        return self

    @model_validator(mode='after')
    def validate_non_finite_sheet_substrate(self) -> 'AFMSimulationConfig':
        """Require an amorphous substrate under a non-finite AFM sheet.

        Two exemptions: a freestanding run (no [sub]) has nothing to constrain, and
        a lattice-matched crystalline substrate (``amorph='c'`` with ``match``) is
        strained to tile the periodic cell seamlessly (D2b).
        """
        sub = self.sub
        if sub is not None:
            amorph = sub.amorph  # pylint: disable=no-member  # pydantic FieldInfo FP
            match = sub.match  # pylint: disable=no-member  # pydantic FieldInfo FP
            if (not self.general.finite_sheet and amorph != 'a'
                    and not (amorph == 'c' and match)):
                raise ValueError(
                    "Non-finite-sheet AFM requires an amorphous substrate "
                    "([sub] amorph = a), or a lattice-matched crystalline substrate "
                    "([sub] amorph = c, match = true)."
                )
        return self

    @model_validator(mode='after')
    def validate_finite_sheet_geometry(self) -> 'AFMSimulationConfig':
        """Validate finite-sheet substrate sizing against the sheet footprint."""
        if not self.general.finite_sheet:
            return self

        if self.sub is None:
            raise ValueError(
                "Finite-sheet AFM requires a [sub] section: a finite sheet must rest "
                "on a substrate. For a substrate-free scan, use the freestanding tip "
                "PES (omit [sub]) with finite_sheet = false."
            )
        sub = self.sub

        if sub.x is None or sub.y is None:  # pylint: disable=no-member  # pydantic FieldInfo FP
            raise ValueError(
                "Finite-sheet AFM requires substrate x and y to be set in the [sub] section."
            )

        sheet_x = _first(self.sheet.x)  # pylint: disable=no-member  # pydantic FieldInfo FP
        sheet_y = _first(self.sheet.y)  # pylint: disable=no-member  # pydantic FieldInfo FP
        sub_x = float(sub.x)  # pylint: disable=no-member  # pydantic FieldInfo FP
        sub_y = float(sub.y)  # pylint: disable=no-member  # pydantic FieldInfo FP

        if sub_x < sheet_x:
            raise ValueError(
                f"Finite-sheet substrate x ({sub_x}) cannot be smaller than sheet x ({sheet_x})."
            )
        if sub_y < sheet_y:
            raise ValueError(
                f"Finite-sheet substrate y ({sub_y}) cannot be smaller than sheet y ({sheet_y})."
            )

        lj_cutoff = float(self.settings.potential.lj_cutoff)
        margin_x = sub_x - sheet_x
        margin_y = sub_y - sheet_y
        if margin_x <= lj_cutoff:
            raise ValueError(
                "Finite-sheet AFM requires (substrate_x - sheet_x) to be greater than LJ cutoff "
                f"({lj_cutoff}). Got {margin_x}."
            )
        if margin_y <= lj_cutoff:
            raise ValueError(
                "Finite-sheet AFM requires (substrate_y - sheet_y) to be greater than LJ cutoff "
                f"({lj_cutoff}). Got {margin_y}."
            )

        return self

    @model_validator(mode='after')
    def validate_tip_sheet_footprint(self) -> 'AFMSimulationConfig':
        """Reject a periodic AFM sheet too small for the tip diameter.

        The footprint must be >= 2x the tip diameter (``4 * tip.r``), else the tip
        meets its own periodic image. Exempt: a hetero stack (checked by
        ``compute_replication_factors``), a PES scan, and an indent run, which
        only presses down and gets a 1.5x margin (``3 * tip.r``).
        """
        if len(self.sheets) >= 2 or self.pes is not None:
            return self

        tip_r = float(self.tip.r)  # pylint: disable=no-member  # pydantic FieldInfo FP
        sheet_x = _first(self.sheet.x)  # pylint: disable=no-member  # pydantic FieldInfo FP
        sheet_y = _first(self.sheet.y)  # pylint: disable=no-member  # pydantic FieldInfo FP
        is_indent = self.indent is not None
        margin_factor = 3.0 if is_indent else 4.0
        min_footprint = margin_factor * tip_r

        if sheet_x < min_footprint or sheet_y < min_footprint:
            margin_label = "1.5x" if is_indent else "2x"
            raise ValueError(
                f"AFM sheet footprint ({sheet_x} x {sheet_y}) is smaller than {margin_label} "
                f"the tip diameter ({min_footprint}, from [tip] r={tip_r}): the tip would "
                "interact with its own periodic image, corrupting the recorded forces. "
                "Enlarge [2D] x/y, shrink [tip] r, or add a second [2D-N] material to route "
                "to the hetero builder (which replicates the cell automatically)."
            )
        return self


class SheetOnSheetSimulationConfig(_InterlayerChecked):
    """Master configuration object for a Sheet-on-Sheet simulation run."""
    _READS_FLAKE_SHEETS: ClassVar[bool] = True
    general: GeneralConfig
    sheet: SheetConfig = Field(..., alias='2D')
    sheets: List[SheetConfig] = Field(
        default_factory=list,
        description=(
            "The sheet materials, bottom first: [2D-1], [2D-2], ... (or [2D] "
            "alone)."
        ),
    )
    flake: Optional[FlakeConfig] = Field(default=None, alias='Flake')
    flake_sheets: List[SheetConfig] = Field(
        default_factory=list,
        description=(
            "The two flake materials of a two-material flake, [Flake-1] and "
            "[Flake-2]; [Flake] holds its shape."
        ),
    )
    pes: Optional[PESConfig] = Field(default=None, alias='pes')
    lattice_match: Optional[LatticeMatchConfig] = Field(default=None, alias='lattice_match')
    lj_override: Dict[str, Any] = Field(default_factory=dict, alias='lj_override')
    settings: GlobalSettings

    @model_validator(mode='before')
    @classmethod
    def _fold_sheet_sections(cls, data: Any) -> Any:
        """Fold numbered ``[2D-N]``/``[Flake-N]`` sections into lists."""
        return _fold_sheet_sections(data)


# --- Helper Functions ---

def _global_settings_path() -> Path:
    """The per-user settings path, under ``$XDG_CONFIG_HOME`` or ``~/.config``."""
    xdg_config_home = os.environ.get('XDG_CONFIG_HOME')
    base = Path(xdg_config_home) if xdg_config_home else (Path.home() / '.config')
    return base / 'FrictionSim2D' / 'settings.yaml'


def _settings_paths_in_precedence_order(
    settings_file: Optional[Union[str, Path]] = None,
) -> List[Path]:
    """Candidate settings files, highest precedence first.

    An explicit ``settings_file`` for this run beats the semi-permanent
    ``~/.config/FrictionSim2D/settings.yaml``.
    """
    paths: List[Path] = []

    if settings_file:
        paths.append(Path(settings_file).expanduser())

    paths.append(_global_settings_path())
    return paths


#: `AiidaSettings` keys removed when AiiDA became import-only.
_REMOVED_AIIDA_KEYS = ('enabled', 'lammps_code_label')


def _warn_dropped_settings_keys(path: Path, data: Mapping[str, Any]) -> None:
    """Log ONE warning naming every removed key a settings file still carries."""
    dropped = []
    if 'database' in data:
        dropped.append(
            "the database block (the central database is gone; the AiiDA store "
            "is the only database)")
    aiida_block = data.get('aiida')
    if isinstance(aiida_block, dict):
        dropped.extend(f"aiida.{key}" for key in _REMOVED_AIIDA_KEYS
                       if key in aiida_block)
    if dropped:
        logger.warning("settings file %s carries keys that no longer exist and "
                       "are being ignored: %s", path, "; ".join(dropped))


def _settings_candidates(settings_file: Optional[Union[str, Path]] = None):
    """Yield ``(path, data)`` for each existing settings file, highest precedence first.

    ``data`` is the parsed mapping (``{}`` for an empty file), or ``None`` when
    the file cannot be read; that failure is logged here.
    """
    for path in _settings_paths_in_precedence_order(settings_file=settings_file):
        try:
            if not path.is_file():
                continue
            with path.open('r', encoding='utf-8') as f:
                yield path, yaml.safe_load(f) or {}
        except (FileNotFoundError, OSError, yaml.YAMLError) as exc:
            logger.warning("skipping settings file %s: %s", path, exc)
            yield path, None


def load_settings(settings_file: Optional[Union[str, Path]] = None) -> GlobalSettings:
    """Load the first readable settings file onto the hardcoded defaults.

    Candidates come from :func:`_settings_paths_in_precedence_order`; with none
    of them present, :class:`GlobalSettings` defaults are returned unchanged.
    """
    for path, data in _settings_candidates(settings_file):
        if data:
            _warn_dropped_settings_keys(path, data)
            return cast(GlobalSettings, GlobalSettings.model_validate(data))
    return cast(GlobalSettings, GlobalSettings())


def settings_origin(settings_file: Optional[Union[str, Path]] = None) -> Optional[Path]:
    """The file ``load_settings`` would use, or ``None`` (for ``settings show --origin``).

    An unreadable file is still reported, so callers can diagnose it; an empty
    one is skipped, as ``load_settings`` skips it.
    """
    for path, data in _settings_candidates(settings_file):
        if data is None or data:
            return path
    return None


def effective_settings_yaml(settings_file: Optional[Union[str, Path]] = None) -> str:
    """:func:`load_settings` as YAML (``settings show``)."""
    return yaml.dump(load_settings(settings_file=settings_file).model_dump(),
                     default_flow_style=False)


def write_effective_settings(target: Path) -> Path:
    """Write the effective settings (``load_settings()``) to ``target`` as YAML,
    making its directory (``settings init``)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(load_settings().model_dump(), sort_keys=False),
                      encoding='utf-8')
    return target


def parse_config(config_source: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    """Load a config from any supported source into a dict Pydantic can validate.

    Takes a path to an ``.ini``, ``.yaml``/``.yml`` or ``.json`` file, or an
    already-built dict (from the CLI or a UI form), which passes through unchanged.

    Raises:
        ValueError: If the file extension is not supported.
        TypeError: If the source is neither a path nor a dict.
    """
    if isinstance(config_source, (str, Path)):
        path = Path(config_source)
        ext = path.suffix.lower()

        if ext == '.ini':
            return read_config(path)

        if ext in ('.yaml', '.yml'):
            with open(path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}

        if ext == '.json':
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)

        else:
            raise ValueError(
                f"Unsupported configuration file format: {ext}. "
                f"Supported formats: {', '.join(SUPPORTED_FORMATS)}"
            )

    elif isinstance(config_source, dict):
        return config_source

    else:
        raise TypeError(f"Unsupported configuration source type: {type(config_source)}")

#: Mapping of ``section -> key -> comment`` used to annotate ``.ini`` output.
CommentMap = Mapping[str, Mapping[str, str]]

def format_ini_value(value: Any) -> str:
    """Render a Python value as an ``.ini`` right-hand side.

    The exact inverse of the value grammar documented on :func:`read_config` —
    change one and you must change the other.

    Raises:
        ValueError: If the value contains ``#``, which the reader would strip.
    """
    if value is None:
        return ''

    if isinstance(value, bool):
        # The reader has no bool rule: these come back as strings for Pydantic to
        # coerce, and 'True'/'False' is what the existing configs use.
        return 'True' if value else 'False'

    if isinstance(value, (list, tuple)):
        rendered = json.dumps(list(value))
    elif isinstance(value, float):
        rendered = repr(value)
        # repr() already gives an integral float its '.0'; this guards oddities
        # (a float subclass) that would otherwise read back as an int.
        if rendered.isdigit():
            rendered += '.0'
    elif isinstance(value, int):
        rendered = str(value)
    else:
        rendered = str(value)

    if '#' in rendered:
        raise ValueError(
            f"Config values cannot contain '#': {rendered!r}. The reader treats "
            "it as the start of an inline comment and would truncate the value."
        )
    return rendered

def _render_ini(config: Mapping[str, Mapping[str, Any]],
                comments: Optional[CommentMap] = None,
                header: Optional[str] = None) -> str:
    """Render a section mapping as ``.ini`` text.

    Hand-written rather than ``configparser.write`` so inline comments can be
    attached and ``%`` needs no interpolation escaping.
    """
    comments = comments or {}
    lines = []

    if header:
        lines.extend(f"# {line}" if line else "#" for line in header.splitlines())
        lines.append("")

    for section, values in config.items():
        lines.append(f"[{section}]")
        section_comments = comments.get(section, {})
        for key, value in values.items():
            rendered = format_ini_value(value)
            comment = section_comments.get(key)
            if comment:
                lines.append(f"{key} = {rendered} # {comment}")
            else:
                lines.append(f"{key} = {rendered}")
        lines.append("")

    return "\n".join(lines).rstrip("\n") + "\n"

def write_config(config: Mapping[str, Any],
                 path: Union[str, Path],
                 *,
                 comments: Optional[CommentMap] = None,
                 header: Optional[str] = None) -> Path:
    """Write a config mapping (as ``parse_config`` returns it) to ``path``.

    The suffix picks the format. ``comments`` (``section -> key -> comment``) and
    ``header`` annotate ``.ini`` output only; the other writers ignore them.

    Raises:
        ValueError: If the extension is not supported.
    """
    path = Path(path)
    ext = path.suffix.lower()

    if ext == '.ini':
        text = _render_ini(config, comments=comments, header=header)
    elif ext in ('.yaml', '.yml'):
        text = yaml.safe_dump(_to_plain(config), sort_keys=False)
    elif ext == '.json':
        text = json.dumps(_to_plain(config), indent=2) + "\n"
    else:
        raise ValueError(
            f"Unsupported configuration file format: {ext}. "
            f"Supported formats: {', '.join(SUPPORTED_FORMATS)}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return path

def _to_plain(value: Any) -> Any:
    """Convert nested mappings to plain dicts for the yaml/json writers."""
    if isinstance(value, Mapping):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    return value

def _remove_inline_comments(config: configparser.ConfigParser) -> configparser.ConfigParser:
    """Strip everything after a ``#`` from every value, in place.

    Returns the same object it was given, for chaining.
    """
    for section in config.sections():
        for item in config.items(section):
            config.set(section, item[0], item[1].split("#")[0].strip())
    return config

def read_config(filepath: Union[str, Path]) -> Dict[str, Dict[str, Any]]:
    """Read an ``.ini`` file into a ``section -> key -> value`` mapping.

    The value grammar is implicit and easy to violate; :func:`format_ini_value`
    is its exact inverse:

    * an empty right-hand side reads back as ``None``, so never write ``"None"``;
    * a trailing ``]`` is what triggers list detection, so write lists as JSON;
    * ``isdigit()`` decides int-vs-float, so a float needs a decimal point or an
      exponent. ``"-5".isdigit()`` is False, so a *negative* integer reads back as
      a float — long-standing, reproduced by the writer, pinned by the round-trip
      test;
    * a ``#`` starts an inline comment, so the writer rejects values holding one
      rather than let the next read truncate them.
    """

    # interpolation=None: the default BasicInterpolation raises on a bare '%'.
    # Nothing here uses '%(name)s' substitution, so the feature bought only
    # crashes on values a user could reasonably type.
    config = configparser.ConfigParser(interpolation=None)
    config.read(filepath)
    config = _remove_inline_comments(config)

    params = {}
    for section in config.sections():
        params[section] = {}
        for key in config[section]:
            value = config.get(section, key)

            if value == '':
                params[section][key] = None
                continue

            if value.endswith(']'):
                try:
                    params[section][key] = json.loads(value)
                except json.JSONDecodeError:
                    cleaned = value.strip('[]')
                    items = [item.strip() for item in cleaned.split(',')]
                    parsed_items = []
                    for item in items:
                        if item.isdigit():
                            parsed_items.append(int(item))
                        elif is_float(item):
                            parsed_items.append(float(item))
                        else:
                            parsed_items.append(item)
                    params[section][key] = parsed_items
            elif value.isdigit():
                params[section][key] = int(value)
            elif is_float(value):
                params[section][key] = float(value)
            else:
                params[section][key] = value
    general = params.get('general')
    if general and _means_all_loads(general.get('scan_angle_force')):
        # 'all' is the written form of "every angle at every load"; the
        # sweep expansion and the builders read the raw dict, so it becomes
        # None here, once, rather than in each of them.
        general['scan_angle_force'] = None
    return params
