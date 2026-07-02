"""AFM Simulation Builder.

This module orchestrates the setup of a complete Atomic Force Microscopy (AFM)
simulation. It coordinates the construction of the Tip, Substrate, and Sheet,
generates the necessary potentials, and writes the LAMMPS input scripts.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..core.simulation_base import SimulationBase
from ..core.config import AFMSimulationConfig
from ..core.potential_manager import PotentialManager
from ..core.utils import normalize_potential_type
from ..data.models import EV_A_TO_NN
from . import components

logger = logging.getLogger(__name__)


class AFMSimulation(SimulationBase):
    """Builder for AFM simulations (Tip + Sheet + Substrate).
    
    Handles layer sweeps internally - when config.sheet.layers is a list,
    builds common components once and iterates over layer counts.
    """

    def __init__(
        self,
        config: AFMSimulationConfig,
        output_dir: str | Path,
        config_path: Optional[str | Path] = None,
    ):
        super().__init__(config, output_dir, config_path=config_path)
        self.config: AFMSimulationConfig = config
        self.sheet_paths: Dict[int, Path] = {}
        self.tip_path: Path
        self.sub_path: Path
        self.z_positions: Dict[int, Dict[str, float]] = {}
        self.groups: Dict[int, Dict[str, str]] = {}
        self.pm: Dict[int, PotentialManager] = {}
        self.layer_specs: Dict[int, List[Dict[str, Any]]] = {}
        self.lat_c: Optional[float] = None
        self.sheet_dims: Dict[str, float] = {}
        self.output_dir_layer: Dict[int, Path] = {}
        self.relative_run_dir_layer: Dict[int, Path] = {}
        self._substrate_target_dims: Optional[Dict[str, float]] = None

    @staticmethod
    def _normalized_pot_type(value: str) -> str:
        """Normalize potential type for builder-level checks."""
        return value.strip().lower()

    def build(self) -> None:
        """Constructs the atomic systems and layout.
        
        If config.sheet.layers is a list, iterates over layer counts.
        """
        logger.debug("Starting AFM Simulation Build...")
        logger.warning("[checkpoint] afm.build: start")

        build_dir = self.output_dir / "build"
        build_dir.mkdir(parents=True, exist_ok=True)

        self._init_provenance()

        use_multi_sheet_stack = len(self.config.sheets) > 1
        if use_multi_sheet_stack:
            for idx, cfg in enumerate(self.config.sheets, start=1):
                if len(cfg.layers) != 1:
                    raise ValueError(
                        f"[2D-{idx}] must provide exactly one layer count, got {cfg.layers}."
                    )
            layer_keys = [sum(int(cfg.layers[0]) for cfg in self.config.sheets)]
        else:
            layer_keys = self.config.sheet.layers

        for n_layers in layer_keys:
            logger.debug("--- Building for %s layer(s) ---", n_layers)
            logger.warning("[checkpoint] afm.build: preparing layer key %s", n_layers)

            self.output_dir_layer[n_layers] = self.output_dir / f"L{n_layers}"
            self.relative_run_dir_layer[n_layers] = self.relative_run_dir / f"L{n_layers}"
            self._create_directories(self.output_dir_layer[n_layers])

            if use_multi_sheet_stack:
                stack_type = getattr(self.config.sheets[0], 'stack_type', 'AB')
                hetero_stacking = getattr(self.config.general, 'hetero_stacking', 'grouped')

                # For finite-sheet AFM, keep the sheet size exactly as requested
                # in config and expand the substrate footprint by the configured
                # margins to avoid periodic edge interactions.
                use_finite = bool(getattr(self.config.general, 'finite_sheet', False))
                if use_finite:
                    finite_cfg = self.config.settings.finite_sheet
                    _cfg0 = self.config.sheets[0]
                    _sheet_x = float(_cfg0.x[0] if isinstance(_cfg0.x, list) else _cfg0.x)
                    _sheet_y = float(_cfg0.y[0] if isinstance(_cfg0.y, list) else _cfg0.y)
                    _sub_x = _sheet_x + 2.0 * float(finite_cfg.margin_x)
                    _sub_y = _sheet_y + 2.0 * float(finite_cfg.margin_y)
                    _stack_configs = self.config.sheets
                    # Store substrate target dims; zlo/zhi filled after sheet build
                    self._substrate_target_dims: Optional[Dict[str, float]] = {
                        'xlo': 0.0, 'xhi': _sub_x,
                        'ylo': 0.0, 'yhi': _sub_y,
                        'zlo': -5.0, 'zhi': 0.0,
                    }
                    logger.info(
                        "[hetero] finite_sheet: stack %.1f×%.1f Å, "
                        "substrate %.1f×%.1f Å (margin %.1f/%.1f)",
                        _sheet_x, _sheet_y, _sub_x, _sub_y,
                        finite_cfg.margin_x, finite_cfg.margin_y,
                    )
                else:
                    _stack_configs = self.config.sheets
                    self._substrate_target_dims = None

                sheet_path, sheet_dims, layer_specs = components.build_multimaterial_stack(
                    sheet_configs=_stack_configs,
                    build_dir=build_dir,
                    settings=self.config.settings,
                    atomsk=self.atomsk,
                    stacking=stack_type,
                    match_xy_to_first=use_finite,
                    stacking_order=hetero_stacking,
                )
                logger.warning("[checkpoint] afm.build: multimaterial stack built for %s layer(s)", n_layers)
                lat_c = float(layer_specs[0]['lat_c']) if layer_specs else self.config.settings.geometry.lat_c_default
                self.layer_specs[n_layers] = layer_specs
            else:
                stacking_type = getattr(self.config.sheet, 'stack_type', 'AB')
                sheet_path, sheet_dims, lat_c = components.build_sheet(
                    self.config.sheet, build_dir,
                    stack_if_multi=True, settings=self.config.settings,
                    n_layers_override=n_layers, stacking_type=stacking_type
                )
                logger.warning("[checkpoint] afm.build: single-material sheet built for %s layer(s)", n_layers)
                self.layer_specs[n_layers] = [{
                    'name': 'sheet_1',
                    'config': self.config.sheet,
                    'n_layers': int(n_layers),
                    'lat_c': float(lat_c or self.config.settings.geometry.lat_c_default),
                }]
            self.sheet_paths[n_layers] = sheet_path
            if self.lat_c is None:
                self.lat_c = lat_c
                self.sheet_dims = sheet_dims

        self.tip_path, tip_radius, self.sub_path = self._build_components(build_dir)
        logger.warning("[checkpoint] afm.build: tip/substrate built")

        for n_layers in layer_keys:
            logger.warning("[checkpoint] afm.build: potentials+inputs for layer %s", n_layers)
            self.pm[n_layers] = self._generate_potentials(n_layers)
            self._calculate_z_positions(n_layers, tip_radius)
            self.write_inputs(n_layers)
            logger.warning("[checkpoint] afm.build: inputs ready for layer %s", n_layers)

        self._generate_hpc_scripts()
        logger.debug("Build complete for all layer configurations.")
        logger.warning("[checkpoint] afm.build: done")

    def _get_hpc_job_name(self) -> str:
        """Get AFM-specific job name."""
        mats = [cfg.mat for cfg in self.config.sheets]
        return f"afm_{'_'.join(mats)}"

    def _init_provenance(self) -> None:
        """Initialize provenance folder and collect input files."""
        prov_dir = self.output_dir / 'provenance'
        prov_dir.mkdir(parents=True, exist_ok=True)
        logger.debug("Provenance folder initialized at: %s", prov_dir)

        sheet_components = [(f'sheet_{idx}', cfg) for idx, cfg in enumerate(self.config.sheets, start=1)]
        for component_name, config in [
            *sheet_components,
            ('tip', self.config.tip),
            ('sub', self.config.sub)
        ]:
            self._add_component_files_to_provenance(component_name, config)

        logger.debug("Initialized provenance folder: %s", prov_dir)

    def _build_components(self, build_dir: Path) -> Tuple[Path, float, Path]:
        """Builds tip and substrate (shared across layer configurations).
        
        Sheet is built separately for each layer count.
        
        Returns:
            Tuple of (tip_path, tip_radius, sub_path).
        """
        tip_path, tip_radius = components.build_tip(
            self.config.tip, build_dir, self.config.settings
        )
        logger.debug("Built tip: %s", tip_path.name)

        _sub_dims = getattr(self, '_substrate_target_dims', None) or self.sheet_dims
        sub_path = components.build_substrate(
            self.config.sub, build_dir, _sub_dims,
            settings=self.config.settings
        )
        logger.debug("Built substrate: %s", sub_path.name)

        if self.config.settings.thermostat.type == 'langevin':
            tip_height = tip_radius / self.config.settings.geometry.tip_reduction_factor

            components.apply_langevin_regions(
                component_name='tip',
                component_path=tip_path,
                config=self.config.tip,
                settings=self.config.settings,
                component_height=tip_height
            )
            logger.debug("Applied Langevin regions to tip")

            components.apply_langevin_regions(
                component_name='sub',
                component_path=sub_path,
                config=self.config.sub,
                settings=self.config.settings,
                component_height=self.config.sub.thickness,
                substrate_thickness=self.config.sub.thickness
            )
            logger.debug("Applied Langevin regions to substrate")

        return tip_path, tip_radius, sub_path

    def _calculate_z_positions(self, n_layers: int, tip_radius: float) -> None:
        """Calculates vertical positions for all components.
        
        Args:
            n_layers: Number of sheet layers.
            tip_radius: Radius of the tip.
        """
        pm = self.pm[n_layers]
        lat_c = self.lat_c

        if len(self.layer_specs[n_layers]) > 1:
            bottom_sheet_name = 'sheet_1'
            top_sheet_name = f"sheet_{len(self.layer_specs[n_layers])}"
        else:
            bottom_sheet_name = 'sheet_1'
            top_sheet_name = 'sheet_1'

        gap_sub_sheet = pm.calculate_gap('sub', bottom_sheet_name, buffer=0.5)
        gap_sheet_tip = pm.calculate_gap(top_sheet_name, 'tip', buffer=0.5)

        logger.debug("Calculated gaps: Sub-Sheet=%.2fA, Sheet-Tip=%.2fA",
                    gap_sub_sheet, gap_sheet_tip)

        sub_thickness = self.config.sub.thickness

        self.z_positions[n_layers] = {}
        self.z_positions[n_layers]['sub'] = 0.0
        sheet_base_z = sub_thickness + gap_sub_sheet
        self.z_positions[n_layers]['sheet'] = sheet_base_z

        lat_c = (self.config.sheet.lat_c or 6.0) if lat_c is None else lat_c
        sheet_stack_height = max(
            0.0,
            (self.sheet_dims.get('zhi', 0.0) - self.sheet_dims.get('zlo', 0.0)),
        )
        if sheet_stack_height <= 0.0:
            sheet_stack_height = max(0.0, (n_layers - 1) * lat_c)
        tip_z = sheet_base_z + sheet_stack_height + gap_sheet_tip + tip_radius
        self.z_positions[n_layers]['tip'] = tip_z

    def _generate_potentials(
        self,
        n_sheet_layers: int,
    ) -> PotentialManager:
        """Configures and writes the potential file using PotentialManager.
        
        Args:
            n_sheet_layers: Number of 2D material layers.
        
        Returns:
            Configured PotentialManager instance.
        """
        pm = PotentialManager(
            self.config.settings,
            potentials_dir=self.output_dir / "provenance" / "potentials",
            potentials_prefix=str(self.relative_run_dir / "provenance" / "potentials"),
        )
        pm.set_lj_overrides(self.config.lj_override)

        pm.register_component('sub', self.config.sub)
        pm.register_component('tip', self.config.tip)

        sheet_component_names: List[str] = []
        for idx, spec in enumerate(self.layer_specs[n_sheet_layers], start=1):
            comp_name = f"sheet_{idx}"
            cfg = spec['config']
            comp_layers = int(spec.get('n_layers', 1))
            needs_layer_types = comp_layers > 1 and pm.is_sheet_lj(cfg.pot_type)
            pm.register_component(
                comp_name,
                cfg,
                n_layers=comp_layers if needs_layer_types else 1,
            )
            sheet_component_names.append(comp_name)

        if self.config.settings.simulation.drive_method == 'virtual_atom':
            pm.register_virtual_atom()

        pm.add_self_interaction('sub')
        pm.add_self_interaction('tip')
        for idx, comp_name in enumerate(sheet_component_names):
            cfg = self.layer_specs[n_sheet_layers][idx]['config']
            comp_layers = int(self.layer_specs[n_sheet_layers][idx].get('n_layers', 1))
            pm.add_self_interaction(comp_name)
            if comp_layers > 1 and pm.is_sheet_lj(cfg.pot_type):
                pm.add_interlayer_interaction(comp_name)

        pm.add_cross_interaction('sub', 'tip')
        for comp_name in sheet_component_names:
            pm.add_cross_interaction('sub', comp_name)
            pm.add_cross_interaction('tip', comp_name)

        for i in range(len(sheet_component_names)):
            for j in range(i + 1, len(sheet_component_names)):
                pm.add_cross_interaction(sheet_component_names[i], sheet_component_names[j])

        settings_path = self.output_dir_layer[n_sheet_layers] / "lammps" / "system.in.settings"
        pm.write_file(settings_path)

        self.groups[n_sheet_layers] = {}
        self.groups[n_sheet_layers]['sub_types'] = pm.types.get_group_string('sub')
        self.groups[n_sheet_layers]['tip_types'] = pm.types.get_group_string('tip')
        all_sheet_ids: List[str] = []
        for comp_name in sheet_component_names:
            comp_group = pm.types.get_group_string(comp_name)
            if comp_group:
                all_sheet_ids.extend(comp_group.split())
        self.groups[n_sheet_layers]['sheet_types'] = ' '.join(all_sheet_ids)

        return pm

    def write_inputs(self, n_layers: int) -> None:
        """Generates the LAMMPS input scripts.
        
        Args:
            n_layers: Number of sheet layers for this configuration.
        """
        logger.debug("Writing LAMMPS inputs...")

        pm = self.pm[n_layers]
        sheet_dims = self.sheet_dims
        lat_c = self.lat_c
        z_positions = self.z_positions[n_layers]
        groups = self.groups[n_layers]
        sheet_path = self.sheet_paths[n_layers]
        tip_path = self.tip_path
        sub_path = self.sub_path

        total_types = len(pm.types)

        sim = self.config.settings.simulation
        out = self.config.settings.output

        reaxff_types = {'reaxff', 'reax/c'}
        uses_reaxff = (
            normalize_potential_type(self.config.sheet.pot_type) in reaxff_types or
            normalize_potential_type(self.config.tip.pot_type) in reaxff_types or
            normalize_potential_type(self.config.sub.pot_type) in reaxff_types
        )
        atom_style = 'charge' if uses_reaxff else 'atomic'

        if self.config.general.scan_speed is None:
            raise ValueError("scan_speed must be specified in [general] section")

        xlo, xhi = self.sheet_dims['xlo'], self.sheet_dims['xhi']
        ylo, yhi = self.sheet_dims['ylo'], self.sheet_dims['yhi']
        zhi_box = z_positions['tip'] + 50.0

        default_tip_x = (xlo + xhi) / 2.0
        default_tip_y = (ylo + yhi) / 2.0
        tip_x = (
            float(self.config.general.tip_x)
            if self.config.general.tip_x is not None
            else default_tip_x
        ) + float(self.config.general.tip_x_offset)
        tip_y = (
            float(self.config.general.tip_y)
            if self.config.general.tip_y is not None
            else default_tip_y
        ) + float(self.config.general.tip_y_offset)
        tip_z = z_positions['tip']

        sub_natypes = len(groups['sub_types'].split())
        tip_natypes = len(groups['tip_types'].split())
        offset_2d = sub_natypes + tip_natypes

        finite_cfg = self.config.settings.finite_sheet

        # Tip viscous damping: an explicit dspring (including 0.0) overrides; otherwise the
        # viscous coefficient is auto-computed in the LAMMPS script from damping_ratio, the
        # driving spring constant, and the actual tip mass/atom count (see slide template).
        if self.config.tip.dspring is not None:
            damp_ev = self.config.tip.dspring / 0.016
            damping_ratio = None
        else:
            damp_ev = None
            damping_ratio = (
                self.config.tip.damping_ratio
                if self.config.tip.damping_ratio is not None
                else 0.1
            )

        context = {
            'temp': self.config.general.temp,
            'forces': self.config.general.force,
            'scan_angle_config': self.config.general.scan_angle,
            'scan_angle_force': self.config.general.scan_angle_force,
            'scan_speed_config': self.config.general.scan_speed,
            'xlo': xlo,
            'xhi': xhi,
            'ylo': ylo,
            'yhi': yhi,
            'zhi_box': zhi_box,
            'potential_file': f"{self.relative_run_dir_layer[n_layers]}/lammps/system.in.settings",
            'sub_file': f"{self.relative_run_dir}/build/{sub_path.name}",
            'tip_file': f"{self.relative_run_dir}/build/{tip_path.name}",
            'sheet_file': f"{self.relative_run_dir}/build/{sheet_path.name}",
            'path_sub': f"{self.relative_run_dir}/build/{sub_path.name}",
            'path_tip': f"{self.relative_run_dir}/build/{tip_path.name}",
            'path_sheet': f"{self.relative_run_dir}/build/{sheet_path.name}",
            'tip_x': tip_x,
            'tip_y': tip_y,
            'tip_z': tip_z,
            'sheet_z': z_positions['sheet'],
            'offset_2d': offset_2d,
            'results_file_pattern': (f"{self.relative_run_dir_layer[n_layers]}/results/"
                                    f"friction_f$(v_find)_a${{a}}_s${{speed}}_layer{n_layers}.txt"),
            'dump_file_pattern': (f"{self.relative_run_dir_layer[n_layers]}/visuals/"
                                    f"slide_f$(v_find)_a${{a}}_s${{speed}}.lammpstrj"),
            'dump_enabled': out.dump.get('slide', False),
            'z_sub': z_positions['sub'],
            'z_sheet': z_positions['sheet'],
            'z_tip': z_positions['tip'],
            'sub_types': groups['sub_types'],
            'tip_types': groups['tip_types'],
            'sheet_types': groups['sheet_types'],
            'ngroups': total_types,
            'sub_natypes': sub_natypes,
            'tip_natypes': tip_natypes,
            'timestep': sim.timestep,
            'thermo': sim.thermo,
            'neighbor_list': sim.neighbor_list,
            'neigh_modify_command': sim.neigh_modify_command,
            'run_steps': sim.slide_run_steps,
            'drive_method': sim.drive_method,
            'damp_ev': damp_ev,
            'damping_ratio': damping_ratio,
            'spring_ev': (self.config.general.driving_spring or 8.0) / 16.02,
            'virtual_offset': self.config.tip.r * 1.5, 
            'results_freq': out.results_frequency,
            'dump_freq': out.dump_frequency.get('slide', 1000),
            'tip_fix_group': 'tip_all' if self.config.settings.geometry.rigid_tip else 'tip_fix',
            'layer_group': '2D_all',
            'n_sheet_layers': n_layers,
            'lat_c': lat_c,
            'tip_radius': self.config.tip.r,
            'sheet_dims': sheet_dims,
            'thermostat_type': self.config.settings.thermostat.type,
            'use_langevin': self.config.settings.thermostat.type == 'langevin',
            'min_style': sim.min_style,
            'minimization_command': sim.minimization_command,
            'output_dir': f"{self.relative_run_dir_layer[n_layers]}/data",
            'dump_file': f"{self.relative_run_dir_layer[n_layers]}/visuals/system.lammpstrj",
            'atom_style': atom_style,
            'ev_a_to_nn': EV_A_TO_NN,
            'finite_sheet_enabled': bool(self.config.general.finite_sheet),
            'finite_sheet_edge_mode': finite_cfg.afm_edge_mode,
            'finite_sheet_edge_width': finite_cfg.edge_width,
        }

        init_script = self.render_template("afm/system_init.lmp", context)
        self.write_file("lammps/system.in", init_script, self.output_dir_layer[n_layers])

        slide_script = self.render_template("afm/slide.lmp", context)
        self.write_file("lammps/slide.in", slide_script, self.output_dir_layer[n_layers])

        logger.info("Inputs written to %s/lammps/", self.output_dir_layer[n_layers])
