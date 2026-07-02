"""Pydantic-based configuration models for FrictionSim2D.

This module provides robust, type-safe data schemas for all simulation
parameters. By leveraging Pydantic, it ensures that all configurations—from
low-level engine settings to high-level experimental parameters—are validated
for correctness before a simulation is executed.
"""
import json
import os
from pathlib import Path
from typing import List, Optional, Union, Dict, Any, Literal, cast
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator, ValidationInfo

from .utils import read_config, get_potential_path, get_material_path

# --- Internal Settings ---

class GeometrySettings(BaseModel):
    """Geometry settings for tip and substrate positioning."""
    tip_reduction_factor: float = 2.25
    rigid_tip: bool = False
    tip_base_z: float = 55.0
    lat_c_default: float = 6.0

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
    thermo: int = 100000
    min_style: str = 'cg'
    minimization_command: str = 'minimize 1e-4 1e-8 1000000 1000000'
    neighbor_list: float = 0.3
    neigh_modify_command: str = 'neigh_modify every 1 delay 0 check yes'
    slide_run_steps: int = 500000
    drive_method: Literal['smd', 'fix_move', 'virtual_atom'] = 'virtual_atom'
    constraint_mode: Literal['atom_bonds', 'com_spring', 'none'] = 'none'


class FiniteSheetSettings(BaseModel):
    """Shared settings for finite-sheet geometry and edge constraints."""
    margin_x: float = Field(
        default=20.0,
        description="In-plane free margin in x (Angstrom) around finite sheets.",
    )
    margin_y: float = Field(
        default=20.0,
        description="In-plane free margin in y (Angstrom) around finite sheets.",
    )
    edge_width: float = Field(
        default=4.0,
        description="Edge band width (Angstrom), typically 1-2 atoms.",
    )
    afm_edge_mode: Literal['none', 'rigid', 'fixed'] = 'fixed'
    sheetonsheet_edge_mode: Literal['none', 'rigid'] = 'rigid'

class QuenchSettings(BaseModel):
    """Quenching parameters for amorphous material generation."""
    run_local: bool = True
    n_procs: int = 16
    quench_slab_dims: List[int] = Field(default_factory=lambda: [200, 200, 50])
    quench_rate: float = 1e12
    melt_temp: float = Field(default=2500.0, alias='quench_melt_temp')
    quench_temp: float = Field(default=300.0, alias='quench_target_temp')
    timestep: float = 0.002
    melt_steps: int = 50000
    quench_steps: int = 100000
    equilibrate_steps: int = 20000
    model_config = {'validate_by_name': True}

class OutputSettings(BaseModel):
    """Output and dump settings."""
    dump: Dict[str, bool] = Field(
        default_factory=lambda: {'system_init': True, 'slide': True})
    dump_frequency: Dict[str, int] = Field(
        default_factory=lambda: {'system_init': 10000, 'slide': 10000})
    results_frequency: int = 1000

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
    model_config = {'validate_by_name': True}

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
    num_nodes: int = 1
    num_cpus: int = 32
    memory_gb: int = 62
    walltime_hours: int = 20
    max_array_size: int = 300
    modules: Optional[List[str]] = Field(default_factory=lambda: None)
    mpi_command: str = "mpirun"
    use_tmpdir: bool = True
    lammps_scripts: List[str] = Field(default_factory=lambda: [
        'system.in',
        'slide.in'
    ])


class AiidaSettings(BaseModel):
    """AiiDA-specific workflow settings."""
    enabled: bool = False
    lammps_code_label: str = 'lammps@my_hpc'
    postprocess_code_label: str = 'python@my_hpc'
    postprocess_script_path: str = ''
    create_provenance: bool = True
    auto_import_results: bool = False
    hpc_mode: Literal['local', 'remote', 'offline'] = 'offline'

    # AiiDA remote computer configuration (optional, only for 'aiida setup')
    computer_label: Optional[str] = 'localhost'
    transport: Literal['local', 'ssh'] = 'local'
    hostname: Optional[str] = None
    workdir: Optional[str] = None
    username: Optional[str] = None
    ssh_port: int = 22
    key_filename: Optional[str] = None


class DatabaseProfileSettings(BaseModel):
    """Connection parameters for a single database profile."""
    host: str = 'localhost'
    port: int = 5432
    dbname: str = 'frictionsim2ddb'
    user: str = ''
    password: str = ''
    api_key: str = ''


class DatabaseSettings(BaseModel):
    """Database connection and staging pipeline configuration."""
    active_profile: str = 'local'
    local: DatabaseProfileSettings = Field(default_factory=DatabaseProfileSettings)
    central: DatabaseProfileSettings = Field(
        default_factory=lambda: DatabaseProfileSettings(
            host=os.environ.get('FRICTION_CENTRAL_DB_HOST', ''),
            port=int(os.environ.get('FRICTION_CENTRAL_DB_PORT', '5432')),
            dbname=os.environ.get('FRICTION_CENTRAL_DB_NAME', 'frictionsim2ddb'),
            user=os.environ.get('FRICTION_CENTRAL_DB_USER', ''),
            password=os.environ.get('FRICTION_CENTRAL_DB_PASSWORD', ''),
            api_key=os.environ.get('FRICTION_DB_API_KEY', ''),
        )
    )
    auto_validate: bool = True
    skip_fraction: float = 0.2
    api_url: str = os.environ.get('FRICTION_CENTRAL_API_URL', 'http://localhost:8000')
    api_host: str = '0.0.0.0'
    api_port: int = 8000


class GlobalSettings(BaseModel):
    """Represents the full structure of settings.yaml with hardcoded defaults."""
    geometry: GeometrySettings = Field(default_factory=GeometrySettings)
    thermostat: ThermostatSettings = Field(default_factory=ThermostatSettings)
    simulation: SimulationSettings = Field(default_factory=SimulationSettings)
    finite_sheet: FiniteSheetSettings = Field(default_factory=FiniteSheetSettings)
    quench: QuenchSettings = Field(default_factory=QuenchSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)
    potential: PotentialSettings = Field(default_factory=PotentialSettings)
    hpc: HPCSettings = Field(default_factory=HPCSettings)
    aiida: AiidaSettings = Field(default_factory=AiidaSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)

# --- User Input Settings (From .ini files) ---

class ComponentConfig(BaseModel):
    """Base configuration for any material component.

    Attributes:
        mat: Material identifier.
        pot_type: Potential type (e.g., 'sw', 'tersoff').
        pot_path: Path to potential file.
        cif_path: Path to CIF structure file.
    """
    mat: str
    pot_type: str
    pot_path: str
    cif_path: str

    @field_validator('pot_path', 'cif_path', mode='after')
    @classmethod
    def resolve_path(cls, v: str, info: ValidationInfo) -> str:
        """Resolve filesystem paths from config values.

        Args:
            v: Path value from config.
            info: Pydantic validation info including field name.

        Returns:
            Resolved absolute path as string.
        """
        path = Path(v)
        if path.exists():
            return str(path)
        if info.field_name == 'pot_path':
            resolved = get_potential_path(v)
        else:
            resolved = get_material_path(v)

        return str(resolved) if resolved.exists() else v

class TipConfig(ComponentConfig):
    """Tip configuration parameters."""
    r: float = Field(..., description="Tip radius in Angstroms")
    amorph: Literal['c', 'a'] = Field('c', description="'c' for crystalline, 'a' for amorphous")
    dspring: Optional[float] = Field(
        None,
        description=(
            "Explicit viscous damping override (raw value passed to LAMMPS as damp_ev = dspring/0.016). "
            "If set (including 0.0 for no damping) it overrides damping_ratio. If None, the viscous "
            "coefficient is auto-computed from damping_ratio."
        ),
    )
    damping_ratio: Optional[float] = Field(
        0.0072,
        description=(
            "Target damping ratio (zeta) of critical for the spring-driven tip. The viscous coefficient "
            "is computed in the LAMMPS script from the driving spring constant and the actual tip "
            "mass/atom count, so it stays at this zeta for any tip size or spring. Used only when "
            "dspring is None. zeta=1 is critical; ~0.05-0.1 is a light, low-contamination default."
        ),
    )

    @field_validator('amorph', mode='before')
    @classmethod
    def handle_empty_amorph(cls, v):
        """Convert None to default 'c' value."""
        return 'c' if v is None else v

class SubstrateConfig(ComponentConfig):
    """Substrate configuration parameters."""
    thickness: float
    amorph: Literal['c', 'a'] = Field('c', description="'c' for crystalline, 'a' for amorphous")
    @field_validator('amorph', mode='before')
    @classmethod
    def handle_empty_amorph(cls, v):
        """Convert None to default 'c' value."""
        return 'c' if v is None else v

class SheetConfig(ComponentConfig):
    """Sheet configuration parameters."""
    x: Union[float, List[float]]
    y: Union[float, List[float]]
    layers: List[int]
    stack_type: str = 'AA'
    lat_c: Optional[float] = None


class LatticeMatchConfig(BaseModel):
    """Configuration for Zur-McGill coincidence-lattice matching."""
    method: str = 'zur_mcgill'
    strain_tol: float = Field(default=0.02, ge=0.0, le=1.0)
    max_supercell: int = Field(default=10, ge=1)
    area_tol: float = 0.10


class GeneralConfig(BaseModel):
    """General simulation parameters."""
    temp: float = 300.0
    force: Optional[Union[float, List[float]]] = None
    pressure: Optional[Union[float, List[float]]] = None
    scan_angle: Optional[Union[float, List[float]]] = 0.0
    scan_angle_force: Optional[Union[float, List[float]]] = Field(
        None,
        description=(
            "Optional force/pressure selector for applying the scan_angle list. "
            "Accepts a single value or a list of values. If omitted, all scan "
            "angles are applied to all force/pressure values."
        )
    )
    scan_speed: Optional[Union[float, List[float]]] = 2.0
    outer_loop: Optional[Literal['pressure', 'scan_speed']] = Field(
        None,
        description=(
            "Parameter expanded as separate LAMMPS input files (slide_*.in). "
            "If omitted, single-script behavior is used."
        )
    )
    bond_spring: Optional[float] = Field(80.0, description="Spring constant for harmonically bonded sheets")
    driving_spring: Optional[float] = Field(50, description="Driving spring constant for virtual atom method")
    finite_sheet: bool = Field(
        default=False,
        description="Enable finite-sheet geometry/constraints for this run.",
    )
    hetero_stacking: Literal['grouped', 'alternating'] = Field(
        default='grouped',
        description=(
            "Layer ordering for heterostructures with multiple 2D materials. "
            "'grouped': all layers of A then all of B (A1 A2 B1 B2). "
            "'alternating': interleaved (A1 B1 A2 B2)."
        ),
    )
    tip_x: Optional[float] = Field(
        default=None,
        description=(
            "Optional absolute AFM tip x-position (Angstrom) in box coordinates. "
            "If omitted, the sheet center is used."
        ),
    )
    tip_y: Optional[float] = Field(
        default=None,
        description=(
            "Optional absolute AFM tip y-position (Angstrom) in box coordinates. "
            "If omitted, the sheet center is used."
        ),
    )
    tip_x_offset: float = Field(
        default=0.0,
        description=(
            "AFM tip x-offset (Angstrom) relative to the default/explicit tip_x."
        ),
    )
    tip_y_offset: float = Field(
        default=0.0,
        description=(
            "AFM tip y-offset (Angstrom) relative to the default/explicit tip_y."
        ),
    )


class AFMSimulationConfig(BaseModel):
    """Master configuration object for an AFM simulation run."""
    general: GeneralConfig
    tip: TipConfig
    sub: SubstrateConfig
    sheets: List[SheetConfig]
    lj_override: Dict[str, Any] = Field(default_factory=dict, alias='lj_override')
    settings: GlobalSettings

    @model_validator(mode='before')
    @classmethod
    def _fold_sheet_sections(cls, data: Any) -> Any:
        """Fold [2D], [2D-1], [2D-2], ... sections into ``sheets``."""
        if not isinstance(data, dict):
            return data

        folded = dict(data)
        two_d_keys = sorted(
            [k for k in folded if k.startswith('2D-')],
            key=lambda key: int(key.split('-', maxsplit=1)[1]) if key.split('-', maxsplit=1)[1].isdigit() else 10**9,
        )

        if two_d_keys:
            folded['sheets'] = [folded.pop(k) for k in two_d_keys]
        elif '2D' in folded:
            folded['sheets'] = [folded.pop('2D')]

        return folded

    @property
    def sheet(self) -> SheetConfig:
        """Backward-compatible accessor for single-sheet code paths."""
        return self.sheets[0]

class SheetOnSheetSimulationConfig(BaseModel):
    """Master configuration object for a Sheet-on-Sheet simulation run."""
    general: GeneralConfig
    sheets: List[SheetConfig]
    lj_override: Dict[str, Any] = Field(default_factory=dict, alias='lj_override')
    settings: GlobalSettings

    @model_validator(mode='before')
    @classmethod
    def _fold_sheet_sections(cls, data: Any) -> Any:
        """Fold [2D], [2D-1], [2D-2], ... sections into ``sheets``."""
        if not isinstance(data, dict):
            return data

        folded = dict(data)
        two_d_keys = sorted(
            [k for k in folded if k.startswith('2D-')],
            key=lambda key: int(key.split('-', maxsplit=1)[1]) if key.split('-', maxsplit=1)[1].isdigit() else 10**9,
        )

        if two_d_keys:
            folded['sheets'] = [folded.pop(k) for k in two_d_keys]
        elif '2D' in folded:
            folded['sheets'] = [folded.pop('2D')]

        return folded

    @property
    def sheet(self) -> SheetConfig:
        """Backward-compatible accessor for single-sheet code paths."""
        return self.sheets[0]


# --- Helper Functions ---

def _global_settings_path() -> Path:
    """Return the semi-permanent per-user settings path.

    Respects ``$XDG_CONFIG_HOME`` on Linux; falls back to ``~/.config``.
    """
    xdg_config_home = os.environ.get('XDG_CONFIG_HOME')
    base = Path(xdg_config_home) if xdg_config_home else (Path.home() / '.config')
    return base / 'FrictionSim2D' / 'settings.yaml'


def _settings_paths_in_precedence_order(settings_file: Optional[Union[str, Path]] = None) -> List[Path]:
    """Return candidate settings files in descending precedence order.

    Order:
      1. Explicit ``settings_file`` argument (user-provided for this run)
      2. ``~/.config/FrictionSim2D/settings.yaml`` (semi-permanent global)

    If neither is present, hardcoded :class:`GlobalSettings` defaults are used.
    """
    paths: List[Path] = []

    if settings_file:
        paths.append(Path(settings_file).expanduser())

    paths.append(_global_settings_path())
    return paths


def load_settings(settings_file: Optional[Union[str, Path]] = None) -> GlobalSettings:
    """Load settings onto hardcoded defaults.

    Search order (first file found wins):
      1. Explicit ``settings_file`` argument
      2. ``~/.config/FrictionSim2D/settings.yaml`` (semi-permanent global)

    If no file is found, the hardcoded Pydantic defaults in
    :class:`GlobalSettings` are returned unchanged.

    Args:
        settings_file: Optional path to a settings YAML file for explicit,
            per-run configuration.

    Returns:
        :class:`GlobalSettings` populated from the first matching file, or
        pure defaults if no file exists.
    """
    for path in _settings_paths_in_precedence_order(settings_file=settings_file):
        try:
            if not path.is_file():
                continue
            with path.open('r', encoding='utf-8') as f:
                data = yaml.safe_load(f) or {}
            if data:
                return cast(GlobalSettings, GlobalSettings.model_validate(data))
        except (FileNotFoundError, OSError, yaml.YAMLError):
            continue

    return cast(GlobalSettings, GlobalSettings())


def settings_origin(settings_file: Optional[Union[str, Path]] = None) -> Optional[Path]:
    """Return the path of the settings file currently in effect, or ``None``.

    Useful for ``settings show --origin`` to tell the user which file is being used.
    """
    for path in _settings_paths_in_precedence_order(settings_file=settings_file):
        if path.is_file():
            return path
    return None


def parse_config(config_source: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    """Parses configuration from various sources into a dictionary suitable for Pydantic.

    This function acts as a unified entry point for configuration loading. It can
    handle:
    1. File paths (str or Path) pointing to .ini, .yaml/.yml, or .json files.
    2. Dictionaries (e.g., from a CLI arg parser or UI form).

    Args:
        config_source (Union[str, Path, Dict]): The configuration source.

    Returns:
        Dict[str, Any]: A standardized dictionary ready for validation.

    Raises:
        ValueError: If the file extension is not supported.
        TypeError: If the input type is not supported.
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
            raise ValueError(f"Unsupported configuration file format: {ext}. Supported formats: .ini, .yaml, .yml, .json")

    elif isinstance(config_source, dict):
        return config_source

    else:
        raise TypeError(f"Unsupported configuration source type: {type(config_source)}")
