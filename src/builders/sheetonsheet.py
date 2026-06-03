"""Sheet-on-Sheet Simulation Builder.

This module orchestrates the setup of a friction simulation between two
2D material sheets. The model is an N-layer stack (minimum 3):
    - Layer 1: Fixed (bottom)
    - Layers 2 to N-1: Mobile with Langevin thermostat (friction interface)
    - Layer N: Rigid, driven by virtual atom (top)

Constraint modes control interlayer bonding and ghost interactions:
    - atom_bonds: Harmonic bonds between top 2 layers only,
        ghost LJ for non-adjacent layers.
    - com_spring: COM spring between top 2 layers, ghost LJ for non-adjacent
        layers, no constraints on bottom layers.
    - none: No bonds or springs, real LJ for all layer pairs.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, List, Union
import numpy as np

from ..core.simulation_base import SimulationBase
from ..core.config import SheetOnSheetSimulationConfig
from ..core.potential_manager import PotentialManager, POTENTIALS_WITH_INTERNAL_LJ
from ..core.utils import atomic2molecular, format_numeric_token
from ..data.models import EV_A_TO_NN, EV_A3_TO_GPA, NM_TO_EV_A2
from . import components
from .components import count_total_types_for_config, run_merge_hetero

logger = logging.getLogger(__name__)

MIN_LAYERS = 3


class SheetOnSheetSimulation(SimulationBase):
    """Builder for Sheet-on-Sheet friction simulations.

    Creates an N-layer stack of the same 2D material:
        - Layer 1: Fixed bottom layer
        - Layers 2 to N-1: Mobile (Langevin thermostat)
        - Layer N: Driven top layer (rigid body)
    """

    def __init__(
        self,
        config: SheetOnSheetSimulationConfig,
        output_dir: str | Path,
        config_path: Optional[str | Path] = None,
    ):
        super().__init__(config, output_dir, config_path=config_path)
        self.config: SheetOnSheetSimulationConfig = config
        self.structure_paths: Dict[str, Path] = {}
        self.z_positions: Dict[str, float] = {}
        self.groups: Dict[str, str] = {}
        self.pm: Optional[PotentialManager] = None
        self.lat_c: Optional[float] = None
        self.sheet_dims: Optional[Dict] = None
        self.sheet_component_specs: List[Dict[str, Any]] = []
        self.top_bounds: Dict[str, float] = {}

    @property
    def is_dual_sheet_mode(self) -> bool:
        return len(self.config.sheets) == 2

    @property
    def n_layers(self) -> int:
        """Number of layers derived from sheet configuration.

        Sheet-on-sheet currently supports a single explicit layer count
        (not a layer sweep list).
        """
        if len(self.config.sheets) == 1:
            layers = self.config.sheet.layers
            if len(layers) != 1:
                raise ValueError(
                    "Sheet-on-sheet currently requires exactly one value in 2D.layers "
                    "(e.g., layers=[3])."
                )
            return int(layers[0])

        total = 0
        for idx, sheet_cfg in enumerate(self.config.sheets, start=1):
            if len(sheet_cfg.layers) != 1:
                raise ValueError(
                    f"[2D-{idx}] requires exactly one layer value, got {sheet_cfg.layers}."
                )
            total += int(sheet_cfg.layers[0])
        return total

    @staticmethod
    def _normalized_pot_type(value: str) -> str:
        """Normalize potential type for builder-level checks."""
        return value.strip().lower()

    @staticmethod
    def _to_list(value: Optional[Union[float, List[float]]]) -> List[float]:
        """Normalize scalar/list sweep values to a list of floats."""
        if value is None:
            return []
        if isinstance(value, list):
            return [float(v) for v in value]
        return [float(value)]


    def build(self) -> None:
        """Constructs the N-layer sheet stack."""
        n_layers = self.n_layers
        if n_layers < MIN_LAYERS:
            raise ValueError(
                f"Sheet-on-sheet requires at least {MIN_LAYERS} layers, "
                f"got {n_layers}"
            )

        logger.info("Starting Sheet-vs-Sheet Build (%d-layer model)...", n_layers)
        logger.warning("[checkpoint] sheetonsheet.build: start")
        self._create_directories()

        build_dir = self.output_dir / "build"
        build_dir.mkdir(parents=True, exist_ok=True)

        self._init_provenance()

        constraint_mode = self.config.settings.simulation.constraint_mode

        if self.is_dual_sheet_mode:
            bottom_cfg = self.config.sheets[0]
            top_cfg = self.config.sheets[1]
            n_bot = int(bottom_cfg.layers[0])
            n_top = int(top_cfg.layers[0])

            finite_cfg = self.config.settings.finite_sheet
            bottom_cfg_eff = bottom_cfg
            if self.config.general.finite_sheet:
                top_x = float(top_cfg.x[0] if isinstance(top_cfg.x, list) else top_cfg.x)
                top_y = float(top_cfg.y[0] if isinstance(top_cfg.y, list) else top_cfg.y)
                bot_x = float(bottom_cfg.x[0] if isinstance(bottom_cfg.x, list) else bottom_cfg.x)
                bot_y = float(bottom_cfg.y[0] if isinstance(bottom_cfg.y, list) else bottom_cfg.y)
                req_x = top_x + 2.0 * finite_cfg.margin_x
                req_y = top_y + 2.0 * finite_cfg.margin_y
                bottom_cfg_eff = bottom_cfg.model_copy(update={'x': max(bot_x, req_x), 'y': max(bot_y, req_y)})

            bottom_path, bottom_dims, lat_c_bottom = components.build_sheet(
                bottom_cfg_eff,
                build_dir,
                stack_if_multi=True,
                settings=self.config.settings,
                n_layers_override=n_bot,
                stacking_type=getattr(bottom_cfg_eff, 'stack_type', 'AB'),
            )
            logger.warning("[checkpoint] sheetonsheet.build: bottom sheet built")
            top_path, top_dims, lat_c_top = components.build_sheet(
                top_cfg,
                build_dir,
                stack_if_multi=True,
                settings=self.config.settings,
                n_layers_override=n_top,
                stacking_type=getattr(top_cfg, 'stack_type', 'AB'),
            )
            logger.warning("[checkpoint] sheetonsheet.build: top sheet built")

            n_types_bottom = count_total_types_for_config(bottom_cfg_eff, n_bot)
            n_types_top = count_total_types_for_config(top_cfg, n_top)

            shift_x = 0.0
            shift_y = 0.0
            if self.config.general.finite_sheet:
                bot_cx = 0.5 * (bottom_dims['xlo'] + bottom_dims['xhi'])
                bot_cy = 0.5 * (bottom_dims['ylo'] + bottom_dims['yhi'])
                top_cx = 0.5 * (top_dims['xlo'] + top_dims['xhi'])
                top_cy = 0.5 * (top_dims['ylo'] + top_dims['yhi'])
                shift_x = bot_cx - top_cx
                shift_y = bot_cy - top_cy

            lat_c_bottom = float(lat_c_bottom or self.config.settings.geometry.lat_c_default)
            lat_c_top = float(lat_c_top or self.config.settings.geometry.lat_c_default)
            z_interface = (n_bot - 1) * lat_c_bottom + lat_c_top

            merged_path = build_dir / f"sheetonsheet_{bottom_cfg_eff.mat}_{top_cfg.mat}_{n_bot}_{n_top}.lmp"
            logger.warning("[checkpoint] sheetonsheet.build: merging layers")
            run_merge_hetero(
                bottom_path=bottom_path,
                top_path=top_path,
                output_path=merged_path,
                bot_dims=bottom_dims,
                top_dims=top_dims,
                n_types_bottom=n_types_bottom,
                n_types_top=n_types_top,
                z_interface=z_interface,
                ab_shift=np.array([shift_x, shift_y], dtype=float),
                atom_style='atomic',
                settings=self.config.settings,
            )
            logger.warning("[checkpoint] sheetonsheet.build: merge complete")

            self.structure_paths['sheet'] = merged_path
            self.sheet_dims = bottom_dims
            self.lat_c = lat_c_top
            # One entry per physical layer so PM assigns unique type blocks.
            self.sheet_component_specs = []
            for k in range(1, n_bot + 1):
                self.sheet_component_specs.append({
                    'name': f'sheet_{k}',
                    'config': bottom_cfg_eff,
                    'n_layers': 1,
                })
            for k in range(1, n_top + 1):
                self.sheet_component_specs.append({
                    'name': f'sheet_{n_bot + k}',
                    'config': top_cfg,
                    'n_layers': 1,
                })
            self.top_bounds = {
                'xlo': top_dims['xlo'] + shift_x,
                'xhi': top_dims['xhi'] + shift_x,
                'ylo': top_dims['ylo'] + shift_y,
                'yhi': top_dims['yhi'] + shift_y,
            }
        else:
            pot_type_lower = self._normalized_pot_type(self.config.sheet.pot_type)
            if pot_type_lower in POTENTIALS_WITH_INTERNAL_LJ and constraint_mode != 'none':
                raise ValueError(
                    f"Potential '{pot_type_lower}' has internal interlayer interactions "
                    f"and does not support external LJ. "
                    f"Set constraint_mode to 'none' in settings.yaml."
                )

            use_pair_bonding = constraint_mode == 'atom_bonds'
            logger.info("Building %d-layer sheet stack...", n_layers)
            stacking_type = getattr(self.config.sheet, 'stack_type', 'AB')
            sheet_path, dims, lat_c = components.build_sheet(
                self.config.sheet, build_dir,
                stack_if_multi=True, settings=self.config.settings,
                n_layers_override=n_layers, use_pair_bonding=use_pair_bonding,
                stacking_type=stacking_type
            )
            logger.warning("[checkpoint] sheetonsheet.build: single-sheet stack built")
            self.structure_paths['sheet'] = sheet_path
            self.sheet_dims = dims
            self.lat_c = lat_c
            self.sheet_component_specs = [
                {'name': 'sheet', 'config': self.config.sheet, 'n_layers': n_layers}
            ]

        self.pm = self._generate_potentials()
        assert self.lat_c is not None
        for i in range(n_layers):
            self.z_positions[f'layer_{i + 1}'] = i * self.lat_c

        self.write_inputs()
        self._generate_hpc_scripts()
        logger.info("Build complete.")
        logger.warning("[checkpoint] sheetonsheet.build: done")

    def _get_hpc_job_name(self) -> str:
        """Get sheet-on-sheet specific job name."""
        mats = [cfg.mat for cfg in self.config.sheets]
        return f"sheet_{'_'.join(mats)}"

    def _collect_simulation_paths(self) -> List[str]:
        """Sheet-on-sheet has single simulation directory."""
        lammps_dir = self.output_dir / 'lammps'
        if lammps_dir.exists():
            return ['.']
        return []

    def _init_provenance(self) -> None:
        """Initialize provenance folder and collect input files."""
        prov_dir = self.output_dir / 'provenance'
        prov_dir.mkdir(parents=True, exist_ok=True)
        logger.debug("Provenance folder initialized at: %s", prov_dir)

        for idx, sheet_cfg in enumerate(self.config.sheets, start=1):
            self._add_component_files_to_provenance(f'sheet_{idx}', sheet_cfg)

        logger.info("Initialized provenance folder: %s", prov_dir)

    def _generate_potentials(self) -> PotentialManager:
        """Configure potential file for the sheet-on-sheet simulation.

        Interlayer LJ handling depends on constraint_mode and potential type:
            - Potentials with internal LJ (ReaxFF, AIREBO, etc.): No explicit LJ.
            - atom_bonds / com_spring: Ghost LJ for non-adjacent layers.
            - none: Real LJ for all layer pairs.

        Returns:
            Configured PotentialManager instance.
        """
        n_layers = self.n_layers
        constraint_mode = self.config.settings.simulation.constraint_mode

        pm = PotentialManager(
            self.config.settings,
            potentials_dir=self.output_dir / "provenance" / "potentials",
            potentials_prefix=str(
                self.relative_run_dir / "provenance" / "potentials"
            )
        )
        pm.set_lj_overrides(self.config.lj_override)

        if self.is_dual_sheet_mode:
            for spec in self.sheet_component_specs:
                pm.register_component(spec['name'], spec['config'], n_layers=1)
        else:
            pm.register_component('sheet', self.config.sheet, n_layers=n_layers)

        if self.config.settings.simulation.drive_method == 'virtual_atom':
            pm.register_virtual_atom()

        has_internal_lj = False
        if self.is_dual_sheet_mode:
            for spec in self.sheet_component_specs:
                comp_internal = not pm.is_sheet_lj(spec['config'].pot_type)
                has_internal_lj = has_internal_lj or comp_internal
                pm.add_self_interaction(spec['name'])
            if not has_internal_lj:
                n_specs = len(self.sheet_component_specs)
                for i in range(n_specs):
                    for j in range(i + 1, n_specs):
                        c_i = self.sheet_component_specs[i]['name']
                        c_j = self.sheet_component_specs[j]['name']
                        if j - i == 1 or constraint_mode == 'none':
                            pm.add_cross_interaction(c_i, c_j)
                        else:
                            # Non-adjacent layers in constrained mode → ghost LJ
                            pm.add_cross_interaction(
                                c_i, c_j,
                                custom_params={'epsilon': 1e-100, 'sigma': 3.0},
                            )
        else:
            pm.add_self_interaction('sheet')
            has_internal_lj = not pm.is_sheet_lj(self.config.sheet.pot_type)
            if not has_internal_lj:
                if constraint_mode in ('atom_bonds', 'com_spring'):
                    pm.add_ghost_lj('sheet', max_real_distance=1)
                else:
                    pm.add_interlayer_interaction('sheet')

        settings_path = self.output_dir / "lammps" / "system.in.settings"
        pm.write_file(settings_path)

        layer_counter = 1
        if self.is_dual_sheet_mode:
            for spec in self.sheet_component_specs:
                self.groups[f'layer_{layer_counter}'] = pm.types.get_group_string(spec['name'])
                layer_counter += 1
        else:
            for layer in range(n_layers):
                layer_num = layer + 1
                self.groups[f'layer_{layer_num}'] = (
                    pm.types.get_layer_group_string('sheet', layer)
                )

        self.groups['center'] = ' '.join(
            [self.groups[f'layer_{i}'] for i in range(2, n_layers)]
        )
        if self.is_dual_sheet_mode:
            self.groups['all_types'] = ' '.join(
                pm.types.get_group_string(spec['name'])
                for spec in self.sheet_component_specs
            ).strip()
        else:
            self.groups['all_types'] = pm.types.get_group_string('sheet')

        self.groups['has_internal_lj'] = str(has_internal_lj)

        return pm

    def _build_layer_groups(self) -> Dict[str, str]:
        """Build a dict mapping 'layer_N_types' to group type strings."""
        layer_groups = {}
        for i in range(1, self.n_layers + 1):
            layer_groups[f'layer_{i}_types'] = self.groups[f'layer_{i}']
        return layer_groups

    def write_inputs(self) -> None:
        """Generate LAMMPS scripts."""
        logger.info("Writing LAMMPS inputs...")

        assert self.pm is not None
        assert self.sheet_dims is not None
        assert self.lat_c is not None

        n_layers = self.n_layers
        total_types = len(self.pm.types)
        constraint_mode = self.config.settings.simulation.constraint_mode
        base_pot_cfg = self.config.sheets[0]
        pot_type = self._normalized_pot_type(base_pot_cfg.pot_type)

        sim = self.config.settings.simulation
        out = self.config.settings.output

        rel_run_dir_str = str(self.relative_run_dir)

        if constraint_mode == 'atom_bonds':
            n_bond_types = 1
        else:
            n_bond_types = 0

        # Auto-detect atom_style based on potential and constraint mode
        if pot_type in ('reaxff', 'reax/c'):
            atom_style = 'charge'
        elif constraint_mode == 'atom_bonds':
            atom_style = 'molecular'
        else:
            atom_style = 'atomic'

        if atom_style == 'molecular':
            atomic2molecular(self.structure_paths['sheet'])

        layer_group_commands = '\n'.join(
            [f"group layer_{i} type {self.groups[f'layer_{i}']}" for i in range(1, n_layers + 1)]
        )

        if self.is_dual_sheet_mode:
            n_bottom = sum(
                1 for s in self.sheet_component_specs
                if s['config'] is self.config.sheets[0]
                or s['config'].mat == self.config.sheets[0].mat
            )
            top_layer_indices = list(range(n_bottom + 1, n_layers + 1))
        else:
            top_layer_indices = [n_layers]

        base_context = {
            'temp': self.config.general.temp,
            'scan_angle_config': self.config.general.scan_angle,
            'scan_angle_force': self.config.general.scan_angle_force,
            'xlo': self.sheet_dims.get('xlo', 0.0),
            'xhi': self.sheet_dims.get('xhi', 100.0),
            'ylo': self.sheet_dims.get('ylo', 0.0),
            'yhi': self.sheet_dims.get('yhi', 100.0),
            'zhi': self.sheet_dims.get('zhi', 15.0),
            'data_file': (
                f"{rel_run_dir_str}/build/"
                f"{self.structure_paths['sheet'].name}"
            ),
            'potential_file': (
                f"{rel_run_dir_str}/lammps/system.in.settings"
            ),
            'num_atom_types': total_types,
            'ngroups': total_types,
            'n_layers': n_layers,
            'constraint_mode': constraint_mode,
            'n_bond_types': n_bond_types,
            **self._build_layer_groups(),
            'center_types': self.groups['center'],
            'lat_c': self.lat_c,
            'sheet_dims': self.sheet_dims,
            'bond_spring_ev': (
                (self.config.general.bond_spring or 80.0) / NM_TO_EV_A2
            ),
            'bond_min': self.lat_c - 0.15,
            'bond_max': self.lat_c + 0.15,
            'driving_spring_ev': (
                (self.config.general.driving_spring or 50.0) / NM_TO_EV_A2
            ),
            'timestep': sim.timestep,
            'thermo': sim.thermo,
            'neighbor_list': sim.neighbor_list,
            'neigh_modify_command': sim.neigh_modify_command,
            'run_steps': sim.slide_run_steps,
            'min_style': sim.min_style,
            'minimization_command': sim.minimization_command,
            'results_freq': out.results_frequency,
            'dump_freq': out.dump_frequency.get('slide', 1000),
            'dump_enabled': out.dump.get('slide', False),
            'results_file_pattern': (
                f"{rel_run_dir_str}/results/"
                f"friction_p${{pressure}}_a${{a}}_s${{speed}}"
            ),
            'dump_file_pattern': (
                f"{rel_run_dir_str}/visuals/"
                f"slide_p${{pressure}}_a${{a}}_s${{speed}}.lammpstrj"
            ),
            'drive_method': sim.drive_method,
            'thermostat_type': self.config.settings.thermostat.type,
            'atom_style': atom_style,
            'pot_type': pot_type,
            'has_internal_lj': self.groups['has_internal_lj'] == 'True',
            'ev_a_to_nn': EV_A_TO_NN,
            'ev_a3_to_gpa': EV_A3_TO_GPA,
            'layer_group_commands': layer_group_commands,
            'finite_sheet_enabled': bool(self.config.general.finite_sheet),
            'finite_sheet_edge_mode': self.config.settings.finite_sheet.sheetonsheet_edge_mode,
            'finite_sheet_edge_width': self.config.settings.finite_sheet.edge_width,
            'top_xlo': self.top_bounds.get('xlo', self.sheet_dims.get('xlo', 0.0)),
            'top_xhi': self.top_bounds.get('xhi', self.sheet_dims.get('xhi', 0.0)),
            'top_ylo': self.top_bounds.get('ylo', self.sheet_dims.get('ylo', 0.0)),
            'top_yhi': self.top_bounds.get('yhi', self.sheet_dims.get('yhi', 0.0)),
            'top_layer_indices': top_layer_indices,
        }

        outer_loop = getattr(self.config.general, 'outer_loop', None)

        if outer_loop not in ('pressure', 'scan_speed'):
            context = dict(base_context)
            context['pressures'] = self.config.general.pressure
            context['scan_speed_config'] = self.config.general.scan_speed
            script = self.render_template("sheetonsheet/slide.lmp", context)
            self.write_file("lammps/slide.in", script)
            logger.info("Using single-script mode (slide.in).")
            logger.info("Inputs written to %s/lammps/", self.output_dir)
            return

        speeds = self._to_list(self.config.general.scan_speed)
        pressures = self._to_list(self.config.general.pressure)

        if outer_loop == 'pressure':
            outer_values = pressures or [0.0]
            inner_speeds: Union[float, List[float]] = (
                speeds if len(speeds) > 1
                else (speeds[0] if speeds else 0.0)
            )
            for pressure in outer_values:
                context = dict(base_context)
                context['pressures'] = pressure
                context['scan_speed_config'] = inner_speeds
                script_name = (
                    f"slide_p{format_numeric_token(float(pressure))}gpa.in"
                )
                script = self.render_template(
                    "sheetonsheet/slide.lmp", context
                )
                self.write_file(f"lammps/{script_name}", script)
        else:
            outer_values = speeds or [0.0]
            inner_pressures: Union[float, List[float]] = (
                pressures if len(pressures) > 1
                else (pressures[0] if pressures else 0.0)
            )
            for speed in outer_values:
                context = dict(base_context)
                context['pressures'] = inner_pressures
                context['scan_speed_config'] = speed
                script_name = (
                    f"slide_{format_numeric_token(float(speed))}ms.in"
                )
                script = self.render_template(
                    "sheetonsheet/slide.lmp", context
                )
                self.write_file(f"lammps/{script_name}", script)

        logger.info("Inputs written to %s/lammps/", self.output_dir)
