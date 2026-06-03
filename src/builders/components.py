"""Component builders for FrictionSim2D.

This module contains the logic to construct the physical components of the simulation:
the AFM tip, the substrate, and the 2D material sheet. It handles the calculation
of duplication factors based on requested dimensions and unit cell properties.

Function Organization:
1. Low-level utilities (run_lammps_commands, calculate_layer_shifts)
2. Slab creation (create_orthogonal_slab)
3. Amorphous material helpers (get_amorphous_path, make_amorphous)
4. Sheet stacking helpers (stack_multilayer_sheet)
5. Main builders (build_tip, build_substrate, build_sheet)
"""

import logging
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast
from importlib import resources
import re
import subprocess
import math as _math
import numpy as np

from ase import io as ase_io
from jinja2 import Environment

from ..core.config import GlobalSettings, SheetConfig, SubstrateConfig, TipConfig, ComponentConfig
from ..core.potential_manager import PotentialManager
from ..core.utils import (
    cifread, get_material_path, get_model_dimensions,
    count_atomtypes,
    renumber_atom_types, check_potential_cif_compatibility, get_num_atom_types,
    atomic2charge, charge2atom, shift_atoms_to_z_zero, get_potential_element_order
)
from ..interfaces.atomsk import AtomskWrapper
from ..interfaces.jinja import PackageLoader
from ..interfaces.lammps import run_lammps_commands

logger = logging.getLogger(__name__)

# Reuse monolayers across layer sweeps (e.g., L1/L2) within one Python run.
_MONOLAYER_CACHE: Dict[Tuple[str, str, str, str, float, float], Tuple[Path, dict, dict, int, Dict[str, float]]] = {}


def _sheet_cache_key(config: SheetConfig) -> Tuple[str, str, str, str, float, float]:
    """Build a cache key for monolayer generation from config-invariant inputs."""
    target_x = float(config.x[0] if isinstance(config.x, list) else config.x)
    target_y = float(config.y[0] if isinstance(config.y, list) else config.y)
    cif_path = str(get_material_path(config.cif_path))
    pot_path = str(get_material_path(config.pot_path))
    return (str(config.mat), cif_path, pot_path, str(config.pot_type), target_x, target_y)


def _create_lammps_instance():
    from lammps import lammps  # pylint: disable=import-outside-toplevel

    return lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])


def _require_box_dims(
    dims: Dict[str, Optional[float]],
    *,
    context: str,
) -> Dict[str, float]:
    """Validate and narrow parsed box dimensions to floats.

    Args:
        dims: Mapping returned by get_model_dimensions.
        context: Text included in ValueError when a key is missing.

    Returns:
        Dictionary with fully-typed float values for x/y/z bounds.
    """
    keys = ("xlo", "xhi", "ylo", "yhi", "zlo", "zhi")
    missing = [k for k in keys if dims.get(k) is None]
    if missing:
        raise ValueError(f"Could not parse box dimensions ({missing}) from {context}")
    out: Dict[str, float] = {}
    for key in keys:
        value = dims[key]
        if value is None:
            raise ValueError(f"Missing required box dimension '{key}' in {context}")
        out[key] = float(value)
    return out


# =============================================================================
# Flake Geometry and Building
# =============================================================================

def _in_equilateral_triangle(
    x: float,
    y: float,
    edge_length: float,
    center: Tuple[float, float] = (0.0, 0.0),
) -> bool:
    """Check if point (x, y) is inside an equilateral triangle.

    Triangle is oriented with apex pointing up (base horizontal at bottom).

    Args:
        x, y: Point coordinates.
        edge_length: Side length of triangle (Å).
        center: (cx, cy) center of triangle.

    Returns:
        True if point is inside or on the triangle boundary.
    """
    cx, cy = center
    x_rel = x - cx
    y_rel = y - cy

    # Equilateral triangle height
    height = edge_length * _math.sqrt(3) / 2.0
    half_base = edge_length / 2.0

    # Check if inside triangle using barycentric coordinates
    # Apex at (0, height/3), base at y = -2*height/3
    y_apex = height / 3.0
    y_base = -2.0 * height / 3.0

    if y_rel < y_base or y_rel > y_apex:
        return False

    # Linear edges forming the triangle sides
    left_bound = -half_base * (1.0 - (y_rel - y_base) / height)
    right_bound = half_base * (1.0 - (y_rel - y_base) / height)

    return left_bound <= x_rel <= right_bound


def _in_square(
    x: float,
    y: float,
    edge_length: float,
    center: Tuple[float, float] = (0.0, 0.0),
    rotation_deg: float = 0.0,
) -> bool:
    """Check if point (x, y) is inside a square.

    Args:
        x, y: Point coordinates.
        edge_length: Side length of square (Å).
        center: (cx, cy) center of square.
        rotation_deg: Rotation angle (degrees, counter-clockwise).

    Returns:
        True if point is inside or on the square boundary.
    """
    cx, cy = center
    x_rel = x - cx
    y_rel = y - cy

    # Rotate point back to axis-aligned frame
    if rotation_deg != 0.0:
        angle_rad = _math.radians(-rotation_deg)
        cos_a = _math.cos(angle_rad)
        sin_a = _math.sin(angle_rad)
        x_rot = cos_a * x_rel - sin_a * y_rel
        y_rot = sin_a * x_rel + cos_a * y_rel
    else:
        x_rot, y_rot = x_rel, y_rel

    half = edge_length / 2.0
    return -half <= x_rot <= half and -half <= y_rot <= half


def _in_hexagon(
    x: float,
    y: float,
    edge_length: float,
    center: Tuple[float, float] = (0.0, 0.0),
    rotation_deg: float = 0.0,
) -> bool:
    """Check if point (x, y) is inside a regular hexagon.

    Args:
        x, y: Point coordinates.
        edge_length: Distance from center to vertex (Å).
        center: (cx, cy) center of hexagon.
        rotation_deg: Rotation angle (degrees, counter-clockwise, 0 = flat-top).

    Returns:
        True if point is inside or on the hexagon boundary.
    """
    cx, cy = center
    x_rel = x - cx
    y_rel = y - cy

    # Rotate point back to standard orientation
    if rotation_deg != 0.0:
        angle_rad = _math.radians(-rotation_deg)
        cos_a = _math.cos(angle_rad)
        sin_a = _math.sin(angle_rad)
        x_rot = cos_a * x_rel - sin_a * y_rel
        y_rot = sin_a * x_rel + cos_a * y_rel
    else:
        x_rot, y_rot = x_rel, y_rel

    # Regular hexagon: 6 boundary lines in standard orientation
    # Inradius (apothem) for regular hexagon: r = edge_length * sqrt(3) / 2
    apothem = edge_length * _math.sqrt(3) / 2.0

    # Check all 6 half-planes
    thresholds = [
        abs(y_rot) <= apothem,
        abs(x_rot) <= edge_length / 2.0,
        abs(x_rot / 2.0 + _math.sqrt(3) * y_rot / 2.0) <= apothem,
        abs(x_rot / 2.0 - _math.sqrt(3) * y_rot / 2.0) <= apothem,
    ]

    return all(thresholds)


def build_flake(
    base_lmp_path: Path,
    output_path: Path,
    shape: str = "triangle",
    edge_length: float = 40.0,
    rotation_deg: float = 0.0,
    center_xy: Optional[Tuple[float, float]] = None,
) -> Path:
    """Extract a natural-shaped flake from a supercell LAMMPS file.

    Creates a finite patch (triangle/square/hexagon) by selecting atoms within
    the shape boundary and writing them to a new LAMMPS data file. The flake is
    centered at the box center and can be rotated.

    Args:
        base_lmp_path: Path to source LAMMPS data file (single layer).
        output_path: Path for output flake file.
        shape: Flake shape ('triangle', 'square', 'hexagon').
        edge_length: Characteristic edge length (Å). For triangle/square: side;
            for hexagon: circumradius (vertex distance from center).
        rotation_deg: Rotation angle (degrees, counter-clockwise).
        center_xy: Override flake center (default: box center).

    Returns:
        Path to the output flake file.

    Raises:
        ValueError: If shape is not recognized or if base file has no atoms.
    """
    shape_lower = shape.lower()
    if shape_lower not in ("triangle", "square", "hexagon"):
        raise ValueError(f"Unknown flake shape: {shape}. Choose from: triangle, square, hexagon.")

    # Parse base file
    dims = _require_box_dims(get_model_dimensions(base_lmp_path), context=str(base_lmp_path))
    xlo, xhi = dims["xlo"], dims["xhi"]
    ylo, yhi = dims["ylo"], dims["yhi"]

    # Center for flake
    if center_xy is None:
        cx, cy = 0.5 * (xlo + xhi), 0.5 * (ylo + yhi)
    else:
        cx, cy = center_xy

    # Parse atoms
    parsed = _parse_lmp_atoms(base_lmp_path)
    if parsed is None or len(parsed[0]) == 0:
        raise ValueError(f"No atoms found in {base_lmp_path}")

    types, xs, ys, zs = parsed
    natoms = len(types)

    # Select atoms within flake boundary
    boundary_check = {
        "triangle": lambda x, y: _in_equilateral_triangle(x, y, edge_length, (cx, cy)),
        "square": lambda x, y: _in_square(x, y, edge_length, (cx, cy), rotation_deg),
        "hexagon": lambda x, y: _in_hexagon(x, y, edge_length, (cx, cy), rotation_deg),
    }[shape_lower]

    mask = np.array([boundary_check(xs[i], ys[i]) for i in range(natoms)], dtype=bool)
    if not mask.any():
        logger.warning(
            "No atoms found within flake boundary for %s (edge=%.1f Å); "
            "output file will be empty.",
            shape_lower, edge_length,
        )

    # Build output file
    selected_indices = np.where(mask)[0]
    atom_style = "atomic"  # default; refine below if charge style found
    lines = base_lmp_path.read_text(encoding="utf-8").splitlines()

    # Detect atom style
    for line in lines:
        if re.match(r"^\s*Atoms\s*(#|$)", line):
            if "charge" in line.lower():
                atom_style = "charge"
            break

    # Parse header sections
    atoms_start: Optional[int] = None
    for i, line in enumerate(lines):
        if re.match(r"^\s*Atoms\s*(#|$)", line):
            atoms_start = i + 2
            break

    if atoms_start is None:
        raise ValueError(f"Could not find Atoms section in {base_lmp_path}")

    # Collect atom lines for selected atoms
    atom_lines: List[str] = []
    atom_id_map: Dict[int, int] = {}  # old_id -> new_id
    new_id = 1

    for idx in selected_indices:
        raw_line = lines[atoms_start + idx]
        parts = raw_line.strip().split()
        if not parts or not parts[0].isdigit():
            raise ValueError(
                f"Malformed Atoms entry while building flake at line {atoms_start + idx + 1}: '{raw_line}'"
            )
        old_id = int(parts[0])
        atom_lines.append(raw_line)
        atom_id_map[old_id] = new_id
        new_id += 1

    # Renumber atom IDs in the lines
    for i, line in enumerate(atom_lines):
        parts = line.strip().split()
        if parts and parts[0].isdigit():
            old_id = int(parts[0])
            parts[0] = str(atom_id_map[old_id])
            atom_lines[i] = "  ".join(parts)

    # Find min/max z for flake
    selected_z = zs[selected_indices]
    z_min, z_max = float(np.min(selected_z)), float(np.max(selected_z))

    # Build output file header
    output_lines: List[str] = []
    output_lines.append(f"Flake ({shape_lower}, edge={edge_length:.1f} Å)")
    output_lines.append("")
    output_lines.append(f"{len(selected_indices)} atoms")
    output_lines.append("0 bonds")
    output_lines.append("0 angles")
    output_lines.append("0 dihedrals")
    output_lines.append("")

    # Determine number of types
    num_types = int(np.max(types[selected_indices]))
    output_lines.append(f"{num_types} atom types")
    output_lines.append("")

    # Box dimensions: match x/y extent, contract z slightly to exclude flake padding
    output_lines.append(f"{xlo:.6f} {xhi:.6f} xlo xhi")
    output_lines.append(f"{ylo:.6f} {yhi:.6f} ylo yhi")
    output_lines.append(f"{z_min - 1.0:.6f} {z_max + 1.0:.6f} zlo zhi")
    output_lines.append("")

    # Masses section (extract from original)
    masses_section: List[str] = []
    in_masses = False
    seen_mass_values = False
    for line in lines:
        if line.strip() == "Masses":
            in_masses = True
            masses_section.append(line)
            continue
        if in_masses:
            # Keep the blank separator after "Masses".
            if not line.strip() and not seen_mass_values:
                masses_section.append(line)
                continue

            # End section when we hit a blank after mass values.
            if not line.strip() and seen_mass_values:
                masses_section.append(line)
                break

            if line.strip() and line.strip()[0].isalpha():
                break

            seen_mass_values = True
            masses_section.append(line)

    if masses_section:
        output_lines.extend(masses_section)
        output_lines.append("")

    # Atoms section
    output_lines.append(f"Atoms # {atom_style}")
    output_lines.append("")
    output_lines.extend(atom_lines)
    output_lines.append("")

    output_path.write_text("\n".join(output_lines), encoding="utf-8")
    logger.info(
        "[flake] Created %s flake at (%.1f, %.1f) with %d atoms",
        shape_lower, cx, cy, len(selected_indices),
    )

    return output_path



def _write_cif_as_lammps_atomic(
    cif_path: Path,
    output_path: Path,
    specorder: Optional[List[str]] = None
) -> None:
    """Write a CIF structure as LAMMPS data in atomic style.

    ASE's LAMMPS writer omits the Masses section, which is required by
    renumber_atom_types for element identification.  This function injects
    the missing Masses block after the atom-type count header.

    Args:
        cif_path: Input CIF path.
        output_path: Output LAMMPS data path.
        specorder: Optional element order for deterministic type assignment.
    """
    from ase.data import atomic_masses, atomic_numbers  # pylint: disable=import-outside-toplevel

    atoms = ase_io.read(str(cif_path))
    if isinstance(atoms, list):
        atoms = atoms[0]

    if output_path.exists():
        output_path.unlink()

    write_kwargs = {
        'filename': str(output_path),
        'images': atoms,
        'format': 'lammps-data',
        'atom_style': 'atomic'
    }
    if specorder:
        write_kwargs['specorder'] = specorder

    ase_io.write(**write_kwargs)

    # Inject Masses section (ASE omits it); use specorder when available.
    # Insert just before the Atoms section so box-bounds lines aren't mistaken for masses.
    elements = specorder if specorder else sorted(set(atoms.get_chemical_symbols()))
    masses_block = "Masses\n\n"
    for idx, element in enumerate(elements, start=1):
        mass = atomic_masses[atomic_numbers[element]]
        masses_block += f"{idx} {mass:.6f}  # {element}\n"
    masses_block += "\n"

    content = output_path.read_text(encoding='utf-8')
    # Insert the Masses block immediately before the "Atoms" section header
    content = re.sub(
        r'(Atoms\s)',
        masses_block + r'\1',
        content,
        count=1
    )
    output_path.write_text(content, encoding='utf-8')


def _orthogonalize_lammps_data(input_path: Path, output_path: Path) -> None:
    """Orthogonalize a LAMMPS data file.

    For orthogonal (no-tilt) boxes, uses LAMMPS ``change_box all ortho``.
    For triclinic (tilted) boxes, uses ASE ``make_supercell`` to build the
    minimum orthogonal supercell, then writes the result as LAMMPS data and
    re-injects the Masses section preserved from the original file.

    Args:
        input_path: Input LAMMPS data path.
        output_path: Orthogonalized output path.
    """
    from ase.build import make_supercell as _make_supercell  # pylint: disable=import-outside-toplevel

    if output_path.exists():
        output_path.unlink()

    # Check whether the box is already orthogonal (no xy xz yz line with non-zero values)
    content = input_path.read_text(encoding='utf-8')
    tilt_match = re.search(
        r'([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+'
        r'([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+'
        r'([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+xy xz yz',
        content
    )
    has_tilt = tilt_match is not None and any(
        abs(float(tilt_match.group(i))) > 1e-10 for i in (1, 2, 3)
    )

    if not has_tilt:
        # Orthogonal box: LAMMPS change_box approach
        lmp = _create_lammps_instance()
        try:
            lmp.command("clear")
            lmp.command("units metal")
            lmp.command("atom_style atomic")
            lmp.command(f'read_data "{input_path}"')
            lmp.command("change_box all ortho")
            lmp.command(f'write_data "{output_path}"')
        finally:
            lmp.close()
        return

    # Triclinic box: use ASE to build a minimum orthogonal supercell.
    # Read the structure; preserve specorder from the Masses section.
    masses_lines = []
    in_masses = False
    for line in content.splitlines():
        stripped = line.strip()
        if stripped == 'Masses':
            in_masses = True
            continue
        if in_masses:
            if stripped == '' or stripped.startswith('Atoms'):
                if stripped.startswith('Atoms'):
                    in_masses = False
                continue
            parts = stripped.split()
            if len(parts) >= 2 and parts[0].isdigit():
                masses_lines.append(stripped)

    specorder = None
    if masses_lines:
        specorder = []
        for mline in masses_lines:
            parts = mline.split()
            if '#' in mline:
                specorder.append(mline.split('#')[-1].strip())

    atoms = ase_io.read(str(input_path), format='lammps-data',
                        atom_style='atomic', units='metal',
                        Z_of_type={i + 1: _element_z(el)
                                   for i, el in enumerate(specorder or [])})
    if isinstance(atoms, list):
        atoms = atoms[0]

    # Build a minimum orthogonal (no-tilt) supercell.
    # For hexagonal cells, [[1,0,0],[1,2,0],[0,0,1]] gives an orthorhombic 2× cell.
    cell = atoms.get_cell()
    transform_matrix = _find_ortho_transform(cell)
    ortho_atoms = _make_supercell(atoms, transform_matrix)

    write_kwargs: dict = {'filename': str(output_path), 'images': ortho_atoms,
                          'format': 'lammps-data', 'atom_style': 'atomic'}
    if specorder:
        write_kwargs['specorder'] = specorder
    ase_io.write(**write_kwargs)

    # Re-inject Masses section (ASE omits it)
    if specorder:
        from ase.data import atomic_masses as _am, atomic_numbers as _an  # pylint: disable=import-outside-toplevel
        masses_block = "Masses\n\n"
        for idx, element in enumerate(specorder, start=1):
            mass = _am[_an[element]]
            masses_block += f"{idx} {mass:.6f}  # {element}\n"
        masses_block += "\n"
        out_content = output_path.read_text(encoding='utf-8')
        out_content = re.sub(r'(Atoms\s)', masses_block + r'\1', out_content, count=1)
        output_path.write_text(out_content, encoding='utf-8')


def _element_z(symbol: str) -> int:
    """Return atomic number for element symbol."""
    from ase.data import atomic_numbers  # pylint: disable=import-outside-toplevel
    return atomic_numbers.get(symbol, 1)


def _find_ortho_transform(cell) -> "np.ndarray":
    """Find a transformation matrix P such that P @ cell is (nearly) orthogonal.

    For hexagonal cells, the canonical 2× transformation [[1,0,0],[1,2,0],[0,0,1]]
    produces an orthorhombic cell.  For cells already orthogonal, returns the
    identity matrix.

    Args:
        cell: ASE Cell or 3×3 array of cell vectors (rows).

    Returns:
        3×3 integer numpy array P.
    """
    _np = np

    c = _np.array(cell)
    a1, a2 = c[0], c[1]

    # If already orthogonal, return identity
    if abs(_np.dot(a1, a2)) < 1e-6 * _np.linalg.norm(a1) * _np.linalg.norm(a2):
        return _np.eye(3, dtype=int)

    # Search for n1, n2 integers (smallest |det|) such that n1*a1 + n2*a2 is along y.
    best_transform = None
    best_det = None
    search_range = range(-6, 7)
    for n1 in search_range:
        for n2 in search_range:
            if n1 == 0 and n2 == 0:
                continue
            trial = n1 * a1 + n2 * a2
            if abs(trial[0]) < 1e-6 and abs(trial[1]) > 1e-3:
                if best_det is None or abs(n2) < best_det:
                    best_det = abs(n2)
                    best_transform = _np.array([[1, 0, 0], [n1, n2, 0], [0, 0, 1]], dtype=int)

    if best_transform is not None:
        return best_transform

    # Fallback: identity (leave as-is)
    return _np.eye(3, dtype=int)



def _duplicate_lammps_data(
    input_path: Path,
    output_path: Path,
    nx: int,
    ny: int,
    nz: int
) -> None:
    """Duplicate a LAMMPS data file via native LAMMPS replicate.

    This preserves existing atom type IDs, which is required after renumbering.

    Args:
        input_path: Input LAMMPS data path.
        output_path: Duplicated output path.
        nx: X multiplier.
        ny: Y multiplier.
        nz: Z multiplier.
    """
    if output_path.exists():
        output_path.unlink()

    lmp = _create_lammps_instance()
    try:
        lmp.command("clear")
        lmp.command("units metal")
        lmp.command("atom_style atomic")
        lmp.command(f'read_data "{input_path}"')
        lmp.command(f"replicate {nx} {ny} {nz}")
        lmp.command(f'write_data "{output_path}"')
    finally:
        lmp.close()


def _annotate_masses(path: Path, type_element_map: Dict[int, str]) -> None:
    """Re-add ``# element`` comments to the Masses section of a LAMMPS data file.

    LAMMPS ``write_data`` strips element comments; this restores them so that
    ``renumber_atom_types`` can read the element names in its PASS 1.

    Args:
        path: Path to LAMMPS data file (modified in-place).
        type_element_map: Mapping of atom-type int -> element symbol.
    """
    content = path.read_text(encoding='utf-8')
    lines = content.splitlines(keepends=True)
    in_masses = False
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped == 'Masses':
            in_masses = True
            new_lines.append(line)
            continue
        if in_masses:
            if not stripped:
                new_lines.append(line)
                continue
            if not stripped[0].isdigit():
                in_masses = False
                new_lines.append(line)
                continue
            parts = stripped.split()
            type_id = int(parts[0])
            if type_id in type_element_map and '#' not in stripped:
                line = line.rstrip('\n').rstrip() + f'  # {type_element_map[type_id]}\n'
            new_lines.append(line)
        else:
            new_lines.append(line)
    path.write_text(''.join(new_lines), encoding='utf-8')


def _strip_velocities(path: Path) -> None:
    """Remove the Velocities section (and any extra 0 0 0 velocities) from a LAMMPS data file.

    LAMMPS ``write_data`` writes a Velocities section; ``renumber_atom_types``
    appends atom lines at the end of the file, so the Velocities section must
    be removed first to keep Atoms as the last section.

    Args:
        path: Path to LAMMPS data file (modified in-place).
    """
    content = path.read_text(encoding='utf-8')
    lines = content.splitlines(keepends=True)
    new_lines = []
    skip = False
    for line in lines:
        stripped = line.strip()
        if stripped == 'Velocities':
            skip = True
            continue
        if skip:
            # Skip until next section header or end of file
            if stripped and not stripped[0].isdigit() and not stripped[0] == '-':
                # New section header
                skip = False
                new_lines.append(line)
            # else skip this line (velocity data or blank)
        else:
            new_lines.append(line)
    path.write_text(''.join(new_lines), encoding='utf-8')

def calculate_layer_shifts(
    lattice_system: str,
    dims: Dict[str, float],
    n_layers: int = 1,
    use_pair_bonding: bool = False,
    stacking_type: str = 'AB',
    lat_b: Optional[float] = None,
    ang_gamma: Optional[float] = None,
) -> List[Tuple[float, float]]:
    """Calculate in-plane stacking shifts for each layer.
    
    Args:
        lattice_system: 2D lattice class.
        dims: Box dimensions.
        n_layers: Number of layers.
        use_pair_bonding: If True, first and last pairs are bonded with no relative shift.
        stacking_type: Stacking type ('AA' or 'AB'). AA has no shifts, AB has shifts.
        lat_b: Lattice parameter b (Angstroms) from the CIF. Required for monoclinic.
        ang_gamma: In-plane angle gamma (degrees) from the CIF. Required for monoclinic.
        
    Returns:
        List of (shift_x, shift_y) tuples per layer.
    """

    if stacking_type.upper() == 'AA':
        return [(0.0, 0.0) for _ in range(n_layers)]

    lattice = lattice_system.lower()
    if lattice == 'hexagonal':
        base_shift_x = 0.0
        base_shift_y = (dims['yhi'] - dims['ylo']) / 3
    elif lattice in {'tetragonal', 'orthorhombic'}:
        base_shift_x = (dims['xhi'] - dims['xlo']) / 2
        base_shift_y = (dims['yhi'] - dims['ylo']) / 2
    elif lattice == 'monoclinic':
        if lat_b is not None and ang_gamma is not None:
            gamma_rad = _math.radians(ang_gamma)
            base_shift_x = lat_b * _math.cos(gamma_rad) / 2.0
            base_shift_y = lat_b * _math.sin(gamma_rad) / 2.0
        else:
            logger.warning(
                "Monoclinic lattice without lat_b/ang_gamma; "
                "falling back to half-cell shift."
            )
            base_shift_x = (dims['xhi'] - dims['xlo']) / 2
            base_shift_y = (dims['yhi'] - dims['ylo']) / 2
    else:
        logger.warning(
            "Unknown lattice system '%s'; falling back to orthorhombic-like shift rule.",
            lattice_system,
        )
        base_shift_x = (dims['xhi'] - dims['xlo']) / 2
        base_shift_y = (dims['yhi'] - dims['ylo']) / 2

    layer_shifts = []

    if use_pair_bonding and n_layers >= 3:
        for i in range(n_layers):
            if n_layers == 3:
                if i == 0:
                    layer_shifts.append((0.0, 0.0))
                else:
                    layer_shifts.append((base_shift_x, base_shift_y))
            else:
                if i <= 1:
                    layer_shifts.append((0.0, 0.0))
                elif i >= n_layers - 2:
                    num_shifts = n_layers - 3
                    layer_shifts.append((base_shift_x * num_shifts, base_shift_y * num_shifts))
                else:
                    num_shifts = i - 1
                    layer_shifts.append((base_shift_x * num_shifts, base_shift_y * num_shifts))
    else:
        for i in range(n_layers):
            layer_shifts.append((base_shift_x * i, base_shift_y * i))

    return layer_shifts

def create_orthogonal_slab(
    cif_path: Path,
    output_path: Path,
    target_x: float,
    target_y: float,
    target_z: Optional[float] = None,
    atomsk: Optional[AtomskWrapper] = None
) -> Tuple[Path, Dict[str, float], List[int]]:
    """Create orthogonalized slab from CIF file sized to target dimensions.
    
    Args:
        cif_path: Input CIF file path.
        output_path: Output LAMMPS data file path.
        target_x: Target X dimension (Angstroms).
        target_y: Target Y dimension (Angstroms).
        target_z: Target Z dimension (Angstroms), or None for single layer.
        atomsk: Retained for API compatibility (unused).
        
    Returns:
        Tuple of (output_path, box_dimensions, duplication_factors).
    """
    # Keep `atomsk` in signature for backward compatibility with existing callers.
    _ = atomsk
    cif_path = Path(cif_path).absolute()

    unit_cell = Path(tempfile.gettempdir()) / f"{cif_path.stem}_{uuid.uuid4().hex[:8]}_unit.lmp"
    predup_cell = Path(tempfile.gettempdir()) / f"{cif_path.stem}_{uuid.uuid4().hex[:8]}_predup.lmp"
    ortho_cell = Path(tempfile.gettempdir()) / f"{cif_path.stem}_{uuid.uuid4().hex[:8]}_ortho.lmp"

    cif_data = cifread(cif_path)
    _write_cif_as_lammps_atomic(cif_path, unit_cell, specorder=cif_data['elements'])
    _duplicate_lammps_data(unit_cell, predup_cell, 2, 2, 1)
    _orthogonalize_lammps_data(predup_cell, ortho_cell)
    unit_cell.unlink()
    predup_cell.unlink()

    dims = get_model_dimensions(ortho_cell)
    assert all(dims[k] is not None for k in ['xhi', 'xlo', 'yhi', 'ylo', 'zhi', 'zlo'])

    unit_x = (cast(float, dims['xhi']) - cast(float, dims['xlo'])) / 2.0
    unit_y = (cast(float, dims['yhi']) - cast(float, dims['ylo'])) / 2.0
    unit_z = cast(float, dims['zhi']) - cast(float, dims['zlo'])

    dup_x = max(1, round(target_x / unit_x / 2.0))
    dup_y = max(1, round(target_y / unit_y / 2.0))
    dup_z = 1 if target_z is None else max(1, round(target_z / unit_z))

    duplication = [dup_x, dup_y, dup_z]

    if dup_x == 1 and dup_y == 1 and dup_z == 1:
        shutil.copy(ortho_cell, output_path)
    else:
        _duplicate_lammps_data(ortho_cell, output_path, dup_x, dup_y, dup_z)

    ortho_cell.unlink()

    final_dims = get_model_dimensions(output_path)
    assert all(final_dims[k] is not None for k in ['xhi', 'xlo', 'yhi', 'ylo', 'zhi', 'zlo'])
    final_dims_typed: Dict[str, float] = {k: cast(float, v) for k, v in final_dims.items()}
    return output_path, final_dims_typed, duplication

def get_amorphous_path(mat_name: str) -> Optional[Path]:
    """Get path to pre-generated amorphous material file if it exists.
    
    Args:
        mat_name: Material name.
        
    Returns:
        Path to amorphous file or None.
    """
    mat_dir = resources.files('src.data.materials')
    amor_file = mat_dir.joinpath(f"amor_{mat_name}.lmp")
    return Path(str(amor_file)) if amor_file.is_file() else None

def make_amorphous(
    mat_name: str,
    cif_path: Path,
    target_x: float,
    target_y: float,
    target_z: float,
    pot_path: Path,
    pot_type: str,
    output_dir: Path,
    settings: GlobalSettings
) -> Path:
    """Get or generate amorphous structure via melt-quench procedure.
    
    Args:
        mat_name: Material name.
        cif_path: Crystalline CIF file path.
        target_x: Required X dimension (Angstroms).
        target_y: Required Y dimension (Angstroms).
        target_z: Required Z dimension (Angstroms).
        pot_path: Potential file path.
        pot_type: Potential type (sw, tersoff, etc.).
        output_dir: Directory for temporary files.
        settings: Global settings with quench parameters.
        
    Returns:
        Path to amorphous structure file with sufficient dimensions.
    """
    amor_path = get_amorphous_path(mat_name)
    if amor_path:
        amor_dims = get_model_dimensions(amor_path)
        assert all(amor_dims[k] is not None for k in ['xhi', 'xlo', 'yhi', 'ylo', 'zhi', 'zlo'])

        amor_x = cast(float, amor_dims['xhi']) - cast(float, amor_dims['xlo'])
        amor_y = cast(float, amor_dims['yhi']) - cast(float, amor_dims['ylo'])
        amor_z = cast(float, amor_dims['zhi']) - cast(float, amor_dims['zlo'])

        if amor_x >= target_x and amor_y >= target_y and amor_z >= target_z:
            logger.debug("Using existing amorphous file: %s", amor_path)
            return amor_path
        logger.info(
            "Existing amorphous file too small (%.1fx%.1fx%.1f vs %.1fx%.1fx%.1f), regenerating...",
            amor_x, amor_y, amor_z, target_x, target_y, target_z
        )

    logger.info("Generating amorphous %s via melt-quench...", mat_name)

    quench = settings.quench
    slab_x = max(quench.quench_slab_dims[0], target_x)
    slab_y = max(quench.quench_slab_dims[1], target_y)
    slab_z = max(quench.quench_slab_dims[2], target_z)

    if (slab_x > quench.quench_slab_dims[0] or
        slab_y > quench.quench_slab_dims[1] or
        slab_z > quench.quench_slab_dims[2]):
        logger.info(
            "Increasing slab dimensions from (%dx%dx%d) to required (%.1fx%.1fx%.1f)",
            quench.quench_slab_dims[0], quench.quench_slab_dims[1],
            quench.quench_slab_dims[2], slab_x, slab_y, slab_z
        )

    base_block = output_dir / f"{mat_name}_crystal_block.lmp"
    create_orthogonal_slab(
        cif_path, base_block,
        target_x=slab_x, target_y=slab_y, target_z=slab_z
    )

    mat_dir = resources.files('src.data.materials')
    materials_path = Path(str(mat_dir))
    materials_path.mkdir(parents=True, exist_ok=True)

    amor_file = materials_path / f"amor_{mat_name}.lmp"

    cif_data = cifread(cif_path)
    elements = cif_data['elements']

    temp_config = ComponentConfig(
        mat=mat_name,
        pot_type=pot_type,
        pot_path=str(pot_path),
        cif_path=str(cif_path)
    )

    pm = PotentialManager(settings, use_langevin=False)
    pot_commands = pm.get_single_component_commands(temp_config, elements)

    quench_rate = float(quench.quench_rate) * 1e-12 / float(quench.timestep)
    quench_nsteps = max(int((quench.melt_temp - quench.quench_temp) * quench_rate), 1)

    lmp_input_path = output_dir / f"lmp_input_amorphous_{mat_name}.in"

    jinja_env = Environment(
        loader=PackageLoader('src.templates'),
        trim_blocks=True,
        lstrip_blocks=True
    )

    context = {
        'neighbor_list': settings.simulation.neighbor_list,
        'neigh_modify_command': settings.simulation.neigh_modify_command,
        'base_block': base_block,
        'pot_commands': pot_commands,
        'min_style': settings.simulation.min_style,
        'minimization_command': settings.simulation.minimization_command,
        'timestep': quench.timestep,
        'melt_temp': quench.melt_temp,
        'melt_steps': quench.melt_steps,
        'quench_temp': quench.quench_temp,
        'quench_nsteps': quench_nsteps,
        'equilibrate_steps': quench.equilibrate_steps,
        'amor_file': amor_file
    }

    template = jinja_env.get_template('common/make_amorphous.lmp')
    script_content = template.render(context)
    lmp_input_path.write_text(script_content, encoding='utf-8')

    if quench.run_local:
        logger.info("Running melt-quench with %d processors...", quench.n_procs)
        try:
            subprocess.run(
                f"mpiexec -np {quench.n_procs} lmp -in {lmp_input_path}",
                shell=True, check=True
            )
        except subprocess.CalledProcessError as e:
            logger.error("Melt-quench LAMMPS run failed: %s", e)
            raise
    else:
        local_lmp_input = output_dir / f"make_amorphous_{mat_name}.in"
        shutil.copy(lmp_input_path, local_lmp_input)
        logger.info(
            "LAMMPS input file for amorphous structure generation saved to: %s",
            local_lmp_input
        )
        logger.info("Please run the following command to generate the amorphous structure:")
        logger.info("mpiexec -np %d lmp -in %s", quench.n_procs,
                    local_lmp_input)
        logger.info("After the simulation is complete, please rerun the program.")
        raise RuntimeError(
            f"Amorphous structure generation requires manual LAMMPS run. "
            f"See {local_lmp_input} for input script."
        )

    if base_block.exists():
        base_block.unlink()
    if lmp_input_path.exists():
        lmp_input_path.unlink()

    logger.info("Created amorphous structure in materials folder: %s", amor_file)
    return amor_file

def _create_base_slab(
    config,
    cif_path: Path,
    target_x: float,
    target_y: float,
    target_z: float,
    output_path: Path,
    build_dir: Path,
    settings: GlobalSettings
) -> None:
    """Create base slab (amorphous or crystalline).

    Args:
        config: TipConfig or SubstrateConfig.
        cif_path: CIF file path.
        target_x: Target X dimension (Angstroms).
        target_y: Target Y dimension (Angstroms).
        target_z: Target Z dimension (Angstroms).
        output_path: Output slab file path.
        build_dir: Directory for temporary files.
        settings: Global simulation settings.
    """
    if config.amorph == 'a':
        pot_path = get_material_path(config.pot_path)
        amor_path = make_amorphous(
            config.mat, cif_path,
            target_x=target_x, target_y=target_y, target_z=target_z,
            pot_path=pot_path, pot_type=config.pot_type,
            output_dir=build_dir, settings=settings
        )
        shutil.copy(amor_path, output_path)
    else:
        create_orthogonal_slab(
            cif_path, output_path,
            target_x=target_x, target_y=target_y, target_z=target_z
        )

def stack_multilayer_sheet(
    base_layer_path: Path,
    config: SheetConfig,
    output_path: Path,
    box_dims: Dict[str, float],
    n_layers: int,
    types_per_layer: int,
    pot_counts: Dict[str, int],
    supercell_dims: Dict[str, float],
    lat_c: Optional[float] = None,
    settings: Optional[GlobalSettings] = None,
    use_pair_bonding: bool = False,
    stacking_type: str = 'AB',
    lattice_system: str = 'hexagonal',
    lat_b: Optional[float] = None,
    ang_gamma: Optional[float] = None,
) -> float:
    """Stack multiple 2D material layers with proper atom type renumbering.
    
    Args:
        base_layer_path: Single-layer LAMMPS data file path.
        config: Sheet configuration.
        output_path: Stacked output file path.
        box_dims: Box dimensions from base layer.
        n_layers: Number of layers to stack.
        types_per_layer: Atom types per layer before renumbering.
        pot_counts: Element to type count mapping.
        supercell_dims: Original supercell dimensions for calculating shifts.
        lat_c: Interlayer distance (calculated if None).
        settings: Global settings (required if lat_c is None).
        use_pair_bonding: If True, layers are bonded in pairs (L1-L2, L3-L4)
            with no relative shift within pairs. Used for sheetonsheet simulations.
        stacking_type: Stacking type ('AA' or 'AB'). AA has no shifts, AB has shifts.
        lattice_system: 2D lattice class used to derive in-plane AB-like offsets.
        lat_b: Lattice parameter b (Angstroms) for monoclinic shift calculation.
        ang_gamma: In-plane angle gamma (degrees) for monoclinic shift calculation.
    Returns:
        float: Interlayer distance (lat_c).
    """
    if n_layers < 2:
        raise ValueError("stack_multilayer_sheet requires at least 2 layers")

    calculate_lat_c = lat_c is None

    if calculate_lat_c:
        assert settings is not None
        logger.debug("Running minimization to find optimal interlayer distance")
        initial_guess = settings.geometry.lat_c_default
    else:
        assert settings is not None
        initial_guess = lat_c

    layers_for_setup = 2 if calculate_lat_c else n_layers
    pot_file = Path(tempfile.gettempdir()) / f"sheet_{layers_for_setup}_{uuid.uuid4().hex[:8]}.in.settings"

    pm = PotentialManager(settings)
    pm.register_component("sheet", config, n_layers=layers_for_setup)
    pm.add_self_interaction("sheet")

    if pm.is_sheet_lj(config.pot_type):
        pm.add_interlayer_interaction("sheet")

    pm.write_file(pot_file)

    total_types = len(pm.types)
    max_z = initial_guess * (layers_for_setup - 1) + 20.0

    jinja_env = Environment(
        loader=PackageLoader('src.templates'),
        trim_blocks=True,
        lstrip_blocks=True
    )

    layer_shifts = [initial_guess * l for l in range(layers_for_setup)]

    per_layer_shifts = calculate_layer_shifts(
        lattice_system, supercell_dims, n_layers=layers_for_setup,
        use_pair_bonding=use_pair_bonding, stacking_type=stacking_type,
        lat_b=lat_b, ang_gamma=ang_gamma,
    )
    layer_shifts_x = [shift[0] for shift in per_layer_shifts]
    layer_shifts_y = [shift[1] for shift in per_layer_shifts]

    atom_style = 'charge' if config.pot_type in ('reaxff', 'reax/c') else 'atomic'

    context = {
        'box_xlo': box_dims['xlo'],
        'box_xhi': box_dims['xhi'],
        'box_ylo': box_dims['ylo'],
        'box_yhi': box_dims['yhi'],
        'box_zhi': max_z,
        'total_types': total_types,
        'atom_style': atom_style,
        'base_layer_path': base_layer_path,
        'n_layers': layers_for_setup,
        'layer_shifts': layer_shifts,
        'layer_shifts_x': layer_shifts_x,
        'layer_shifts_y': layer_shifts_y,
        'types_per_layer': types_per_layer,
        'pot_counts': pot_counts,
        'pot_file': pot_file,
        'pot_type': config.pot_type.lower(),
        'calculate_lat_c': calculate_lat_c,
        'min_style': settings.simulation.min_style if calculate_lat_c else None,
        'minimization_command': settings.simulation.minimization_command if calculate_lat_c else None,
        'timestep': settings.simulation.timestep if calculate_lat_c else None,
        'output_path': output_path
    }

    template = jinja_env.get_template('common/stack_layers.lmp')
    commands = template.render(context).strip().split('\n')
    commands = [cmd.strip() for cmd in commands if cmd.strip() and not cmd.strip().startswith('#')]

    lmp = _create_lammps_instance()
    shift_check_failed = False
    shift_check_unknown = False
    shift_check_executed = False
    shift_check_tol = 5e-2

    try:
        for cmd in commands:
            match = re.match(r"^displace_atoms\s+(layer_(\d+))\s+move\s+", cmd)
            if match is not None:
                group_name = match.group(1)
                layer_number = int(match.group(2))
                expected_x = layer_shifts_x[layer_number - 1]
                expected_y = layer_shifts_y[layer_number - 1]
                shift_requested = not np.isclose(expected_x, 0.0) or not np.isclose(expected_y, 0.0)

                if shift_requested:
                    shift_check_executed = True
                    try:
                        before_xy = _extract_lammps_group_xy(lmp, group_name)
                    except (RuntimeError, ValueError) as exc:
                        logger.warning(
                            "Live layer shift check could not read pre-shift atoms for '%s' in %s: %s",
                            output_path.name,
                            group_name,
                            exc,
                        )
                        shift_check_unknown = True
                        lmp.command(cmd)
                        continue

                    lmp.command(cmd)

                    try:
                        after_xy = _extract_lammps_group_xy(lmp, group_name)
                    except (RuntimeError, ValueError) as exc:
                        logger.warning(
                            "Live layer shift check could not read post-shift atoms for '%s' in %s: %s",
                            output_path.name,
                            group_name,
                            exc,
                        )
                        shift_check_unknown = True
                        continue

                    if not _point_set_matches_expected_shift(
                        before_xy,
                        after_xy,
                        box_dims,
                        expected_x,
                        expected_y,
                        shift_check_tol,
                    ):
                        logger.warning(
                            "Live layer shift check failed for '%s' at layer %d: expected pre-relaxation shift (%.4g, %.4g) did not match observed coordinates within tol=%.3g.",
                            output_path.name,
                            layer_number,
                            expected_x,
                            expected_y,
                            shift_check_tol,
                        )
                        shift_check_failed = True
                    continue

            lmp.command(cmd)

        if shift_check_executed:
            if shift_check_unknown and not shift_check_failed:
                logger.info("[stack-check] %s: lattice=%s shift=unknown (live check incomplete)", config.mat, lattice_system)
            elif shift_check_failed:
                logger.warning("[stack-check] %s: lattice=%s shift=failed", config.mat, lattice_system)
            else:
                logger.info("[stack-check] %s: lattice=%s shift=successful", config.mat, lattice_system)
        else:
            logger.info("[stack-check] %s: lattice=%s shift=not-requested", config.mat, lattice_system)

        if calculate_lat_c:
            extracted = lmp.extract_variable("lat_c", None, 0)
            lat_c = float(extracted) if extracted is not None else initial_guess
            logger.debug("Found optimal lat_c: %.4f", lat_c)

            if n_layers > 2:
                lmp.close()
                return stack_multilayer_sheet(
                    base_layer_path=base_layer_path,
                    config=config,
                    output_path=output_path,
                    box_dims=box_dims,
                    n_layers=n_layers,
                    types_per_layer=types_per_layer,
                    pot_counts=pot_counts,
                    supercell_dims=supercell_dims,
                    lat_c=lat_c,
                    settings=settings,
                    use_pair_bonding=use_pair_bonding,
                    stacking_type=stacking_type,
                    lattice_system=lattice_system,
                    lat_b=lat_b,
                    ang_gamma=ang_gamma,
                )

        lat_c = lat_c or initial_guess

    except Exception as e:
        logger.error("Failed to stack layers: %s", e)
        if calculate_lat_c:
            lat_c = settings.geometry.lat_c_default
        raise
    finally:
        lmp.close()
        if pot_file.exists():
            pot_file.unlink()

    # Re-anchor the stacked sheet so its lowest atom is at z=0.
    # Without this, some stacking/minimization outcomes can leave atoms below
    # zero, which reduces the intended sheet-substrate separation in AFM setup.
    if output_path.exists():
        shift_atoms_to_z_zero(output_path)

    return lat_c

def build_tip(
    config: TipConfig,
    build_dir: Path,
    settings: GlobalSettings
) -> Tuple[Path, float]:
    """Build AFM tip structure (spherical geometry).
    
    Args:
        config: Tip configuration.
        build_dir: Output directory.
        settings: Global simulation settings.
        
    Returns:
        Tuple of (tip_path, actual_radius).
    """
    cif_path = get_material_path(config.cif_path)

    base_lmp = Path(tempfile.gettempdir()) / f"{config.mat}_{uuid.uuid4().hex[:8]}_base.lmp"
    final_lmp = build_dir / "tip.lmp"
    radius = config.r
    box_size = radius * 2.0

    _create_base_slab(
        config, cif_path,
        target_x=box_size, target_y=box_size, target_z=box_size,
        output_path=base_lmp, build_dir=build_dir,
        settings=settings
    )

    if config.amorph != 'a':
        dim = get_model_dimensions(base_lmp)
        assert all(dim[k] is not None for k in ['xhi', 'xlo', 'yhi', 'ylo'])
        radius = min(cast(float, dim['xhi']) - cast(float, dim['xlo']),
                    cast(float, dim['yhi']) - cast(float, dim['ylo'])) / 2.0

    h = radius / settings.geometry.tip_reduction_factor

    jinja_env = Environment(
        loader=PackageLoader('src.templates'),
        trim_blocks=True,
        lstrip_blocks=True
    )

    context = {
        'base_lmp': base_lmp,
        'radius': radius,
        'tip_height': h,
        'output_path': final_lmp
    }

    template = jinja_env.get_template('common/build_tip.lmp')
    commands = template.render(context).strip().split('\n')
    commands = [cmd.strip() for cmd in commands if cmd.strip() and not cmd.strip().startswith('#')]

    run_lammps_commands(commands)
    base_lmp.unlink()
    return final_lmp, radius

def build_substrate(
    config: SubstrateConfig,
    build_dir: Path,
    box_dims: dict,
    settings: Optional[GlobalSettings] = None
    ) -> Path:
    """Build substrate slab.
    
    Args:
        config: Substrate configuration.
        build_dir: Output directory.
        box_dims: Target box dimensions from sheet.
        settings: Global settings (required for amorphous).
        
    Returns:
        Path to substrate file.
    """

    cif_path = get_material_path(config.cif_path)
    base_lmp = Path(tempfile.gettempdir()) / f"{config.mat}_{uuid.uuid4().hex[:8]}_base.lmp"
    final_lmp = build_dir / "sub.lmp"
    target_x = box_dims['xhi'] - box_dims['xlo']
    target_y = box_dims['yhi'] - box_dims['ylo']
    target_z = config.thickness

    _create_base_slab(
        config, cif_path,
        target_x=target_x, target_y=target_y, target_z=target_z,
        output_path=base_lmp, build_dir=build_dir,
        settings=settings or GlobalSettings()
    )

    jinja_env = Environment(
        loader=PackageLoader('src.templates'),
        trim_blocks=True,
        lstrip_blocks=True
    )

    context = {
        'base_lmp': base_lmp,
        'box_xlo': box_dims['xlo'],
        'box_xhi': box_dims['xhi'],
        'box_ylo': box_dims['ylo'],
        'box_yhi': box_dims['yhi'],
        'box_zlo': box_dims['zlo'],
        'target_z': target_z,
        'output_path': final_lmp
    }

    template = jinja_env.get_template('common/build_substrate.lmp')
    commands = template.render(context).strip().split('\n')
    commands = [cmd.strip() for cmd in commands if cmd.strip() and not cmd.strip().startswith('#')]

    run_lammps_commands(commands)
    base_lmp.unlink()
    return final_lmp

def apply_langevin_regions(
    component_name: str,
    component_path: Path,
    config: ComponentConfig,
    settings: GlobalSettings,
    component_height: float,
    substrate_thickness: Optional[float] = None
) -> Path:
    """Apply Langevin thermostat region splitting to a component.
    
    Splits a component (tip or substrate) into three spatial regions:
    - fix: Bottom region (fixed atoms)
    - thermo: Middle region (thermalized atoms)
    - normal: Top region (mobile atoms)
    
    Each original atom type gets expanded to 3 types (normal, fix, thermo).
    Generates appropriate mass and potential commands.
    
    Args:
        component_name: Name of component ('tip' or 'sub').
        component_path: Path to the component LAMMPS data file.
        config: Component configuration with potential info.
        settings: Global simulation settings with langevin_boundaries.
        component_height: Height of component (tip_height or substrate thickness).
        substrate_thickness: Required if component_name='sub' to calculate boundaries.
        
    Returns:
        Path to the modified component file with 3-region types.
    """
    num_types = get_num_atom_types(component_path)

    boundaries = {}
    if component_name == 'tip':
        h = component_height
        bounds_config = settings.thermostat.langevin_boundaries['tip']
        boundaries['f_zlo'] = h - bounds_config['fix'][0]
        boundaries['f_zhi'] = h - bounds_config['fix'][1]
        boundaries['t_zlo'] = h - bounds_config['thermo'][0]
        boundaries['t_zhi'] = h - bounds_config['thermo'][1]
        boundaries['n_zhi'] = h
    elif component_name == 'sub':
        if substrate_thickness is None:
            raise ValueError("substrate_thickness required for substrate component")
        bounds_config = settings.thermostat.langevin_boundaries['sub']
        boundaries['f_zlo'] = bounds_config['fix'][0] * substrate_thickness
        boundaries['f_zhi'] = bounds_config['fix'][1] * substrate_thickness
        boundaries['t_zlo'] = bounds_config['thermo'][0] * substrate_thickness
        boundaries['t_zhi'] = bounds_config['thermo'][1] * substrate_thickness
        boundaries['n_zhi'] = substrate_thickness
    else:
        raise ValueError(f"Unknown component name: {component_name}")

    pm = PotentialManager(settings, use_langevin=True)
    pm.register_component(component_name, config)
    base_elements = pm.components[component_name]['elements']
    expanded_elements = [elem for elem in base_elements for _ in range(3)]
    potential_commands = pm.get_single_component_commands(config, expanded_elements)

    jinja_env = Environment(
        loader=PackageLoader('src.templates'),
        trim_blocks=True,
        lstrip_blocks=True
    )

    context = {
        'component_name': component_name,
        'input_path': component_path,
        'num_types': num_types,
        'boundaries': boundaries,
        'potential_commands': potential_commands
    }

    template = jinja_env.get_template('common/apply_langevin_regions.lmp')
    commands = template.render(context).strip().split('\n')
    commands = [cmd.strip() for cmd in commands if cmd.strip() and not cmd.strip().startswith('#')]

    run_lammps_commands(commands)

    return component_path

def _parse_lmp_atoms(
    lmp_path: Path,
    dims: Optional[Dict[str, float]] = None,
    fractional: bool = False,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Parse atom positions from a LAMMPS data file.

    If ``fractional`` is True, x/y are normalized by ``dims``. Otherwise x/y
    are returned as Cartesian coordinates.
    """
    content = lmp_path.read_text(encoding='utf-8')
    lines = content.splitlines()

    atom_style = 'charge'

    atoms_start: Optional[int] = None
    for i, line in enumerate(lines):
        if re.match(r'^\s*Atoms\s*(#|$)', line):
            header_lower = line.lower()
            if 'atomic' in header_lower:
                atom_style = 'atomic'
            elif 'charge' in header_lower:
                atom_style = 'charge'
            atoms_start = i + 2
            break
    if atoms_start is None:
        return None

    types: List[int] = []
    xs: List[float] = []
    ys: List[float] = []
    zs: List[float] = []
    xlo = ylo = 0.0
    Lx = Ly = 1.0

    if fractional:
        if dims is None:
            raise ValueError("dims is required when fractional=True")
        xlo, xhi = dims['xlo'], dims['xhi']
        ylo, yhi = dims['ylo'], dims['yhi']
        Lx = xhi - xlo
        Ly = yhi - ylo

    for line in lines[atoms_start:]:
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            if types:
                break
            continue
        parts = stripped.split()
        try:
            if atom_style == 'charge':
                t = int(parts[1])
                x, y, z = float(parts[3]), float(parts[4]), float(parts[5])
            else:
                t = int(parts[1])
                x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
            if fractional:
                x = ((x - xlo) / Lx) % 1.0
                y = ((y - ylo) / Ly) % 1.0
            types.append(t)
            xs.append(x)
            ys.append(y)
            zs.append(z)
        except (ValueError, IndexError):
            break

    if not types:
        return None
    return np.array(types), np.array(xs), np.array(ys), np.array(zs)


def _get_lmp_atom_extents(lmp_path: Path) -> Dict[str, float]:
    """Return Cartesian atom extents from a LAMMPS data file.

    This uses actual atom coordinates rather than the simulation box so merge
    offsets are based on the physical slab thickness, not the surrounding
    vacuum padding.
    """
    parsed = _parse_lmp_atoms(lmp_path)
    if parsed is None:
        raise ValueError(f"Could not parse atoms from {lmp_path}")

    _, xs, ys, zs = parsed
    return {
        'xlo': float(np.min(xs)),
        'xhi': float(np.max(xs)),
        'ylo': float(np.min(ys)),
        'yhi': float(np.max(ys)),
        'zlo': float(np.min(zs)),
        'zhi': float(np.max(zs)),
    }


def _scan_hetero_registry_shift(
    bottom_path: Path,
    top_path: Path,
    cell_dims: Dict[str, float],
    stacking: str,
) -> np.ndarray:
    """Compute the in-plane shift for a heterointerface.

    Returns a zero shift unless AB stacking was requested and the registry scan
    succeeds.
    """
    ab_shift = np.zeros(2, dtype=float)
    if stacking.upper() != 'AB':
        return ab_shift

    try:
        from ..core.lattice_matching import scan_registry_index

        bot_parsed = _parse_lmp_atoms(bottom_path)
        top_parsed = _parse_lmp_atoms(top_path)
        if bot_parsed is None or top_parsed is None:
            raise ValueError("Could not parse atom coordinates for RI scan.")

        _, bx, by, _ = bot_parsed
        _, tx, ty, _ = top_parsed
        bot_cart = np.column_stack([bx, by])
        top_cart = np.column_stack([tx, ty])
        cell_2d = np.array([
            [cell_dims['xhi'] - cell_dims['xlo'], 0.0],
            [0.0, cell_dims['yhi'] - cell_dims['ylo']],
        ])

        ri = scan_registry_index(bot_cart, top_cart, cell_2d, n_grid=20)
        ab_shift = np.array(ri.ab_shift, dtype=float)
        logger.info(
            "[hetero] RI scan AB shift: (%.3f, %.3f) A, RI=%.4f",
            ab_shift[0], ab_shift[1], ri.ab_ri,
        )
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        logger.warning("[hetero] RI scan failed, using zero shift: %s", exc)

    return ab_shift

def _strip_pair_coeff_sections(lmp_path: Path) -> None:
    """Remove Pair Coeffs blocks from a LAMMPS data file in-place.

    This avoids forcing downstream ``read_data`` users to define ``pair_style``
    before loading geometry-only stack files.
    """
    if not lmp_path.exists():
        logger.warning("Could not strip Pair Coeffs; file not found: %s", lmp_path)
        return

    lines = lmp_path.read_text(encoding='utf-8').splitlines()
    out: List[str] = []
    idx = 0
    removed = False

    while idx < len(lines):
        stripped = lines[idx].strip()
        if re.match(r'^Pair(?:IJ)?\s+Coeffs\b', stripped):
            removed = True
            idx += 1
            # Skip blank lines/comments right after the section header.
            while idx < len(lines) and (not lines[idx].strip() or lines[idx].lstrip().startswith('#')):
                idx += 1
            # Skip coefficient records until the next blank separator.
            while idx < len(lines) and lines[idx].strip():
                idx += 1
            # Consume following blank separators to avoid double spacing.
            while idx < len(lines) and not lines[idx].strip():
                idx += 1
            continue

        out.append(lines[idx])
        idx += 1

    if removed:
        lmp_path.write_text("\n".join(out).rstrip() + "\n", encoding='utf-8')
        logger.info("[hetero] Removed Pair Coeffs from %s", lmp_path.name)


def _match_point_sets(pts_a: np.ndarray, pts_b: np.ndarray, tol: float) -> bool:
    """Return whether two 2D point clouds match within tolerance.

    Points are compared order-independently by lexicographically sorting x/y
    coordinates before applying an absolute-tolerance allclose check.
    """
    if pts_a.shape != pts_b.shape:
        return False
    idx_a = np.lexsort((pts_a[:, 1], pts_a[:, 0]))
    idx_b = np.lexsort((pts_b[:, 1], pts_b[:, 0]))
    return bool(np.allclose(pts_a[idx_a], pts_b[idx_b], atol=tol))


def _point_set_matches_expected_shift(
    before_xy: np.ndarray,
    after_xy: np.ndarray,
    dims: Dict[str, float],
    expected_x: float,
    expected_y: float,
    tol: float,
) -> bool:
    """Check whether *after_xy* equals *before_xy* displaced by expected shift.

    The expected displacement is wrapped into the periodic x/y simulation box
    defined by *dims* and then compared to *after_xy* order-independently.
    """
    before_xy = np.asarray(before_xy, dtype=float)
    after_xy = np.asarray(after_xy, dtype=float)

    box_x = dims['xhi'] - dims['xlo']
    box_y = dims['yhi'] - dims['ylo']
    expected_after = np.column_stack([
        ((before_xy[:, 0] + expected_x - dims['xlo']) % box_x) + dims['xlo'],
        ((before_xy[:, 1] + expected_y - dims['ylo']) % box_y) + dims['ylo'],
    ])
    return _match_point_sets(expected_after, after_xy, tol)


def _extract_lammps_group_xy(lmp, group_name: str) -> np.ndarray:
    """Extract Cartesian x/y coordinates for atoms in a LAMMPS group.

    Temporary per-atom LAMMPS variables are created to read x, y, and group
    mask values for all atoms, then filtered to the requested group.

    Raises:
        RuntimeError: If the target group contains no atoms.
    """
    natoms = int(lmp.extract_global("natoms"))
    suffix = uuid.uuid4().hex[:8]
    x_var = f"fs2d_x_{suffix}"
    y_var = f"fs2d_y_{suffix}"
    mask_var = f"fs2d_mask_{suffix}"

    try:
        lmp.command(f"variable {x_var} atom x")
        lmp.command(f"variable {y_var} atom y")
        lmp.command(f"variable {mask_var} atom gmask({group_name})")

        xs = np.ctypeslib.as_array(lmp.extract_variable(x_var, "all", 1), shape=(natoms,)).copy()
        ys = np.ctypeslib.as_array(lmp.extract_variable(y_var, "all", 1), shape=(natoms,)).copy()
        mask = np.ctypeslib.as_array(lmp.extract_variable(mask_var, "all", 1), shape=(natoms,)).copy()
    finally:
        for var_name in (x_var, y_var, mask_var):
            try:
                lmp.command(f"variable {var_name} delete")
            except RuntimeError:
                logger.debug("Failed to delete temporary LAMMPS variable '%s'", var_name, exc_info=True)

    indices = np.where(mask > 0.5)[0]
    if len(indices) == 0:
        raise RuntimeError(f"No atoms found in LAMMPS group '{group_name}'")

    return np.column_stack([xs[indices], ys[indices]])


def _verify_layer_shift_application(
    material_name: str,
    lattice_system: str,
    base_layer_path: Path,
    stacked_path: Path,
    dims: Dict[str, float],
    layer_shifts_x: List[float],
    layer_shifts_y: List[float],
    tol: float = 5e-3,
) -> bool:
    """Verify per-layer in-plane shifts for homogeneous multi-layer stacks.

    This compatibility helper validates that each layer in ``stacked_path`` is
    a shifted copy of ``base_layer_path`` according to ``layer_shifts_x/y``.
    Layers are identified by sorting atoms by z and slicing by base atom count.
    """
    n_layers = len(layer_shifts_x)
    if n_layers == 0 or len(layer_shifts_y) != n_layers:
        logger.warning("Layer shift check received invalid shift arrays for '%s'.", stacked_path.name)
        logger.warning("[stack-check] %s: lattice=%s shift=unknown (invalid inputs)", material_name, lattice_system)
        return False

    base_atoms = _parse_lmp_atoms(base_layer_path)
    stacked_atoms = _parse_lmp_atoms(stacked_path)
    if base_atoms is None or stacked_atoms is None:
        logger.warning("Could not parse atoms for layer shift check on '%s'.", stacked_path.name)
        logger.warning("[stack-check] %s: lattice=%s shift=unknown (parse failed)", material_name, lattice_system)
        return False

    _base_types, base_x, base_y, _base_z = base_atoms
    _stack_types, stack_x, stack_y, stack_z = stacked_atoms

    base_count = len(base_x)
    expected_total = base_count * n_layers
    if base_count == 0 or len(stack_x) != expected_total:
        logger.warning(
            "Layer shift check atom count mismatch for '%s': expected %d, found %d.",
            stacked_path.name,
            expected_total,
            len(stack_x),
        )
        logger.warning("[stack-check] %s: lattice=%s shift=failed", material_name, lattice_system)
        return False

    base_xy = np.column_stack([base_x, base_y])
    sorted_idx = np.argsort(stack_z)

    for layer_idx in range(n_layers):
        start = layer_idx * base_count
        end = start + base_count
        idx = sorted_idx[start:end]
        layer_xy = np.column_stack([stack_x[idx], stack_y[idx]])
        if not _point_set_matches_expected_shift(
            base_xy,
            layer_xy,
            dims,
            layer_shifts_x[layer_idx],
            layer_shifts_y[layer_idx],
            tol,
        ):
            logger.warning(
                "Layer shift check failed for '%s' layer %d: expected shift (%.4g, %.4g).",
                stacked_path.name,
                layer_idx + 1,
                layer_shifts_x[layer_idx],
                layer_shifts_y[layer_idx],
            )
            logger.warning("[stack-check] %s: lattice=%s shift=failed", material_name, lattice_system)
            return False

    logger.info("[stack-check] %s: lattice=%s shift=successful", material_name, lattice_system)
    return True


def _verify_hetero_layer_shift_application(
    material_names: List[str],
    source_layer_paths: List[Path],
    stacked_path: Path,
    dims: Dict[str, float],
    layer_shifts_x: List[float],
    layer_shifts_y: List[float],
    tol: float = 5e-3,
) -> bool:
    """Verify per-layer in-plane shifts for a heterostructure stack.

    Each physical layer in *stacked_path* is compared against its source
    monolayer in *source_layer_paths* after applying the requested shift for
    that layer. Layers are assigned by sorting stacked atoms in z and slicing
    by the known source-layer atom counts.

    Returns:
        True when every layer matches its expected in-plane displacement,
        otherwise False.
    """
    mat_label = "+".join(material_names) if material_names else stacked_path.stem

    n_layers = len(source_layer_paths)
    if not (
        len(material_names) == n_layers
        and len(layer_shifts_x) == n_layers
        and len(layer_shifts_y) == n_layers
    ):
        logger.warning(
            "Hetero layer shift check received mismatched inputs for '%s'.",
            stacked_path.name,
        )
        logger.warning("[stack-check] %s: lattice=hetero shift=unknown (invalid inputs)", mat_label)
        return False

    stacked_atoms = _parse_lmp_atoms(stacked_path)
    if stacked_atoms is None:
        logger.warning("Could not parse atoms from '%s'; skipping hetero shift check.", stacked_path.name)
        logger.warning("[stack-check] %s: lattice=hetero shift=unknown (parse failed)", mat_label)
        return False

    _, stacked_x, stacked_y, stacked_z = stacked_atoms

    source_xys: List[np.ndarray] = []
    source_counts: List[int] = []
    for src in source_layer_paths:
        parsed = _parse_lmp_atoms(src)
        if parsed is None:
            logger.warning("Could not parse atoms from '%s'; skipping hetero shift check.", src.name)
            logger.warning("[stack-check] %s: lattice=hetero shift=unknown (parse failed)", mat_label)
            return False
        _types, xs, ys, _zs = parsed
        source_xys.append(np.column_stack([xs, ys]))
        source_counts.append(len(xs))

    expected_atoms = sum(source_counts)
    if len(stacked_x) != expected_atoms or len(stacked_y) != expected_atoms:
        logger.warning(
            "Hetero stacked file '%s' atom count (%d) does not match expected %d.",
            stacked_path.name,
            len(stacked_x),
            expected_atoms,
        )
        logger.warning("[stack-check] %s: lattice=hetero shift=failed", mat_label)
        return False

    sorted_idx = np.argsort(stacked_z)
    cursor = 0
    for layer_idx, count in enumerate(source_counts):
        idx = sorted_idx[cursor:cursor + count]
        cursor += count
        layer_xy = np.column_stack([stacked_x[idx], stacked_y[idx]])
        if not _point_set_matches_expected_shift(
            source_xys[layer_idx],
            layer_xy,
            dims,
            layer_shifts_x[layer_idx],
            layer_shifts_y[layer_idx],
            tol,
        ):
            logger.warning(
                "Hetero shift check failed for '%s' layer %d (%s): expected shift (%.4g, %.4g).",
                stacked_path.name,
                layer_idx + 1,
                material_names[layer_idx],
                layer_shifts_x[layer_idx],
                layer_shifts_y[layer_idx],
            )
            logger.warning("[stack-check] %s: lattice=hetero shift=failed", mat_label)
            return False

    logger.info("[stack-check] %s: lattice=hetero shift=successful", mat_label)
    return True


def _verify_monolayer_periodicity(
    lmp_path: Path,
    dims: Dict[str, float],
    dup_x: int,
    dup_y: int,
    tol: float = 1e-3,
) -> None:
    """Verify the monolayer is structurally periodic by inspecting atom positions.

    For a supercell built from *dup_x* × *dup_y* unit cells, translating every
    atom by one unit-cell vector (1/dup_x of the box in fractional x, or
    1/dup_y in fractional y) must reproduce the same labelled point set within
    *tol* (fractional units).  Any positional error introduced during CIF
    conversion or orthogonalisation that breaks translational symmetry is
    detected here.

    This check is important because atomsk can orthogonalize 2D slabs by moving
    atoms in z while also perturbing the in-plane coordinates. The check verifies
    that the duplicated orthogonalized cell is still translationally periodic in
    x and y.

    Raises:
        RuntimeError: describing which direction(s) fail, with diagnostics.
    """
    result = _parse_lmp_atoms(lmp_path, dims=dims, fractional=True)
    if result is None:
        logger.warning(
            "Could not parse atom positions from '%s'; skipping periodicity check.",
            lmp_path.name,
        )
        return

    types, frac_x, frac_y, _ = result

    pts = np.column_stack([frac_x, frac_y])
    errors: List[str] = []

    def _labeled_sets_match(pts_a: np.ndarray, pts_b: np.ndarray) -> bool:
        if pts_a.shape != pts_b.shape:
            return False
        idx_a = np.lexsort((pts_a[:, 1], pts_a[:, 0], types))
        idx_b = np.lexsort((pts_b[:, 1], pts_b[:, 0], types))
        return bool(np.allclose(pts_a[idx_a], pts_b[idx_b], atol=tol))

    def _find_axis_period(axis: str, n_dup: int) -> Optional[int]:
        if n_dup <= 1:
            return None

        for step in range(1, n_dup):
            if axis == 'x':
                shifted = np.column_stack([(frac_x + step / n_dup) % 1.0, frac_y])
            else:
                shifted = np.column_stack([frac_x, (frac_y + step / n_dup) % 1.0])
            if _labeled_sets_match(pts, shifted):
                return step

        return None

    if dup_x > 1:
        x_period = _find_axis_period('x', dup_x)
        if x_period is None:
            Lx = dims['xhi'] - dims['xlo']
            errors.append(
                f"Atom positions are not periodic in X: shifting by "
                f"{Lx / dup_x:.4g} \u00c5 (1/{dup_x} of box) does not reproduce "
                f"the structure."
            )

    if dup_y > 1:
        y_period = _find_axis_period('y', dup_y)
        if y_period is None:
            Ly = dims['yhi'] - dims['ylo']
            errors.append(
                f"Atom positions are not periodic in Y: shifting by "
                f"{Ly / dup_y:.4g} \u00c5 (1/{dup_y} of box) does not reproduce "
                f"the structure."
            )

    if errors:
        logger.warning("[periodicity-check] %s: periodicity=failed", lmp_path.stem)
        raise RuntimeError(
            f"Monolayer periodicity check failed for '{lmp_path.name}':\n"
            + "\n".join(f"  - {e}" for e in errors)
        )

    msg = f"[periodicity-check] {lmp_path.stem}: periodicity=successful"
    logger.info(msg)
    # Batch helper scripts often run without INFO logging configured.
    # Mirror the success line to stdout in that case so users can see it.
    if not logger.isEnabledFor(logging.INFO):
        print(msg)


def build_monolayer(
    config: SheetConfig,
) -> Tuple[Path, dict, dict, int, Dict[str, float]]:
    """Build single-layer 2D material sheet.
    
    Workflow:
    1. Read CIF structure and validate against potential.
    2. Write as LAMMPS data with types matching CIF element order.
    3. Renumber types to match potential file expectations (if multi-type).
    4. Duplicate and orthogonalize as needed.
    
    Args:
        config: Sheet configuration.
        
    Returns:
        Tuple of (path, box_dims, pot_counts, total_types, supercell_dims).
        
    Raises:
        ValueError: If CIF elements do not match potential file expectations.
    """
    cif_path = get_material_path(config.cif_path)
    pot_path = get_material_path(config.pot_path)
    base_path = Path(tempfile.gettempdir()) / f"{config.mat}_1_{uuid.uuid4().hex[:8]}.lmp"

    logger.warning("[checkpoint] build_monolayer(%s): start", config.mat)

    cif_data = cifread(cif_path)
    cif_elements = cif_data['elements']

    pot_element_order, pot_element_counts = get_potential_element_order(
        pot_path, config.pot_type, cif_elements
    )
    pot_counts = pot_element_counts
    total_pot_types = sum(pot_counts.values())

    logger.debug(
        "Potential mapping: CIF elements %s -> %d types per element %s",
        cif_elements, total_pot_types, pot_counts
    )

    type_multiplier = 1 if config.pot_type in ['rebo', 'rebomos', 'airebo', 'meam', 'reaxff'] else \
        check_potential_cif_compatibility(cif_path, pot_path)

    temp_unit_cell = Path(tempfile.gettempdir()) / f"{config.mat}_{uuid.uuid4().hex[:8]}_unit.lmp"
    _write_cif_as_lammps_atomic(cif_path, temp_unit_cell, specorder=cif_elements)

    # Orthogonalize FIRST (while the file has only the simple CIF element types),
    # then renumber.  Renumbering after orthogonalization avoids confusion in the
    # ASE-based tilt removal when types outnumber distinct chemical elements.
    ortho_cell = Path(tempfile.gettempdir()) / f"{config.mat}_{uuid.uuid4().hex[:8]}_ortho.lmp"
    _orthogonalize_lammps_data(temp_unit_cell, ortho_cell)
    temp_unit_cell.unlink()
    logger.warning("[checkpoint] build_monolayer(%s): orthogonalized", config.mat)

    if any(v != 1 for v in pot_counts.values()) or type_multiplier != 1:
        renumber_atom_types(ortho_cell, pot=pot_element_order)

    dims = get_model_dimensions(ortho_cell)

    if type_multiplier != 1:
        atoms = ase_io.read(str(ortho_cell), format="lammps-data")
        num_atoms = len(atoms)
        dup_factor_x = 1
        dup_factor_y = 1
        if total_pot_types % num_atoms == 0:
            for factor_candidate in range(int(np.sqrt(total_pot_types / num_atoms)) + 1, 0, -1):
                if (total_pot_types / num_atoms) % factor_candidate == 0:
                    dup_factor_x = int(factor_candidate)
                    dup_factor_y = int(total_pot_types / num_atoms / factor_candidate)
                    break
            # Capture type→element mapping BEFORE duplication (# comments still present)
            type_elem_map: Dict[int, str] = {}
            for raw_line in ortho_cell.read_text(encoding='utf-8').splitlines():
                stripped_line = raw_line.strip()
                if '#' in stripped_line and stripped_line and stripped_line[0].isdigit():
                    line_parts = stripped_line.split()
                    try:
                        type_id = int(line_parts[0])
                        element_symbol = stripped_line.split('#')[-1].strip().split()[0]
                        type_elem_map[type_id] = element_symbol
                    except (ValueError, IndexError):
                        pass
            dup_ortho = Path(tempfile.gettempdir()) / f"{config.mat}_{uuid.uuid4().hex[:8]}_dup.lmp"
            _duplicate_lammps_data(ortho_cell, dup_ortho, dup_factor_x, dup_factor_y, 1)
            ortho_cell.unlink()
            ortho_cell = dup_ortho
            # Strip velocities and renumber using explicit type->element map.
            # This avoids depending on ``# element`` Masses comments after
            # LAMMPS write_data strips them.
            _strip_velocities(ortho_cell)
            renumber_atom_types(
                ortho_cell,
                pot=list(pot_counts.keys()),
                type_to_element_map=type_elem_map
            )
            dims = get_model_dimensions(ortho_cell)

    dims_calc = get_model_dimensions(ortho_cell)
    dims_calc_typed: Dict[str, float] = {k: cast(float, v) for k, v in dims_calc.items()}

    supercell_dims = dims_calc_typed.copy()

    unit_x = cast(float, dims_calc_typed['xhi']) - cast(float, dims_calc_typed['xlo'])
    unit_y = cast(float, dims_calc_typed['yhi']) - cast(float, dims_calc_typed['ylo'])

    target_x = config.x[0] if isinstance(config.x, list) else config.x
    target_y = config.y[0] if isinstance(config.y, list) else config.y
    dup_x = max(1, round(target_x / unit_x))
    dup_y = max(1, round(target_y / unit_y))

    if dup_x == 1 and dup_y == 1:
        shutil.copy(ortho_cell, base_path)
    else:
        _duplicate_lammps_data(ortho_cell, base_path, dup_x, dup_y, 1)
    ortho_cell.unlink()
    logger.warning("[checkpoint] build_monolayer(%s): duplicated to target size", config.mat)

    # Type assignment is finalized before this point during renumber/duplication.

    dims = get_model_dimensions(base_path)

    shift_atoms_to_z_zero(base_path)
    dims = get_model_dimensions(base_path)
    dims_typed: Dict[str, float] = {k: cast(float, v) for k, v in dims.items()}
    logger.warning("[checkpoint] build_monolayer(%s): before periodicity check", config.mat)
    _verify_monolayer_periodicity(base_path, dims_typed, dup_x, dup_y)

    if config.pot_type in ['tersoff', 'sw', 'rebo', 'airebo']:
        charge2atom(base_path)
    elif config.pot_type in ['reaxff', 'reax/c']:
        atomic2charge(base_path)

    observed_types = get_num_atom_types(base_path)
    if observed_types != total_pot_types:
        raise ValueError(
            f"Type count mismatch after build_monolayer: expected {total_pot_types} "
            f"(from potential) but observed {observed_types} in final structure. "
            f"Potential mapping: {pot_counts}"
        )

    logger.info(
        "Built %s monolayer: %d atom types, mapping %s",
        config.mat, total_pot_types, pot_counts
    )
    logger.warning("[checkpoint] build_monolayer(%s): done", config.mat)

    return base_path, dims, pot_counts, total_pot_types, supercell_dims

def build_sheet(
    config: SheetConfig,
    build_dir: Path,
    stack_if_multi: bool = False,
    settings: Optional[GlobalSettings] = None,
    n_layers_override: Optional[int] = None,
    use_pair_bonding: bool = False,
    stacking_type: str = 'AB'
) -> Tuple[Path, dict, Optional[float]]:
    """Build 2D material sheet (single or multi-layer).
    
    Args:
        config: Sheet configuration.
        build_dir: Output directory.
        stack_if_multi: If True, stack multiple layers.
        settings: Global settings (required for multi-layer).
        n_layers_override: Override layer count.
        use_pair_bonding: If True, use pair bonding stacking (for sheetonsheet).
        stacking_type: Stacking type ('AA' or 'AB'). AA has no shifts, AB has shifts.
        
    Returns:
        Tuple of (path, box_dims, lat_c).
    """
    logger.warning("[checkpoint] build_sheet(%s): start", config.mat)
    key = _sheet_cache_key(config)
    cached = _MONOLAYER_CACHE.get(key)
    if cached is not None and cached[0].exists():
        base_path, dims, pot_counts, total_pot_types, supercell_dims = cached
        dims = dict(dims)
        pot_counts = dict(pot_counts)
        supercell_dims = dict(supercell_dims)
        logger.warning("[checkpoint] build_sheet(%s): monolayer cache hit", config.mat)
    else:
        logger.warning("[checkpoint] build_sheet(%s): building monolayer", config.mat)
        base_path, dims, pot_counts, total_pot_types, supercell_dims = build_monolayer(config)
        _MONOLAYER_CACHE[key] = (base_path, dict(dims), dict(pot_counts), total_pot_types, dict(supercell_dims))
        logger.warning("[checkpoint] build_sheet(%s): monolayer built", config.mat)

    n_layers = n_layers_override or (max(config.layers) if config.layers else 1)
    stacked_path = build_dir / f"{config.mat}_{n_layers}.lmp"
    lat_c = config.lat_c
    if not stack_if_multi:
        shutil.copy(base_path, stacked_path)
        logger.warning("[checkpoint] build_sheet(%s): single-layer copy complete", config.mat)
        return stacked_path, dims, lat_c

    if stack_if_multi and n_layers > 1:
        logger.warning("[checkpoint] build_sheet(%s): stacking %d layer(s)", config.mat, n_layers)
        cif_path_resolved = get_material_path(config.cif_path)
        cif_data = cifread(cif_path_resolved)
        lattice_system = cif_data.get('lattice_system_2d', 'hexagonal')
        sheet_lat_b: Optional[float] = cif_data.get('lat_b')
        sheet_ang_gamma: Optional[float] = cif_data.get('ang_g')
        sg_symbol = cif_data.get('space_group_symbol', '')
        sg_str = f"  spacegroup={sg_symbol}" if sg_symbol else ''
        logger.info("[lattice] %s: lattice=%s%s", config.mat, lattice_system, sg_str)
        lat_c = stack_multilayer_sheet(
            base_layer_path=base_path,
            config=config,
            output_path=stacked_path,
            box_dims=dims,
            n_layers=n_layers,
            types_per_layer=total_pot_types,
            pot_counts=pot_counts,
            supercell_dims=supercell_dims,
            lat_c=lat_c,
            settings=settings,
            use_pair_bonding=use_pair_bonding,
            stacking_type=stacking_type,
            lattice_system=lattice_system,
            lat_b=sheet_lat_b,
            ang_gamma=sheet_ang_gamma,
        )
        logger.warning("[checkpoint] build_sheet(%s): stacking complete", config.mat)
        return stacked_path, dims, lat_c

    # Stacking disabled: materialize requested output path as a monolayer copy
    # so downstream workflows always receive an existing sheet file.
    shutil.copy(base_path, stacked_path)
    logger.warning("[checkpoint] build_sheet(%s): output copy complete", config.mat)
    return stacked_path, dims, lat_c


# ---------------------------------------------------------------------------
# Heterostructure helpers
# ---------------------------------------------------------------------------

def _parse_lmp_masses(lmp_path: Path) -> Dict[int, Tuple[str, float]]:
    """Parse the Masses section from a LAMMPS data file.

    Returns:
        Mapping ``type_id -> (element_name, mass)``.
    """
    result: Dict[int, Tuple[str, float]] = {}
    in_masses = False
    with open(lmp_path, 'r', encoding='utf-8') as fh:
        for line in fh:
            stripped = line.strip()
            if stripped == 'Masses':
                in_masses = True
                continue
            if in_masses:
                if not stripped:
                    if result:
                        break
                    continue
                if stripped and stripped[0].isalpha() and not stripped.startswith('#'):
                    break
                parts = stripped.split()
                if len(parts) >= 2 and parts[0].isdigit():
                    tid = int(parts[0])
                    mass = float(parts[1])
                    elem = line.split('#', 1)[1].strip() if '#' in line else f'Type{tid}'
                    result[tid] = (elem.strip(), mass)
    return result


def _rotate_monolayer(lmp_path: Path, angle_deg: float, build_dir: Path) -> Path:
    """Rotate all atom (x, y) positions in a LAMMPS data file by *angle_deg* degrees.

    Rotation is about the box centre.  Atoms are wrapped into the periodic box
    after rotation.  A new file is written; the original is unchanged.

    Args:
        lmp_path: Input LAMMPS data file (atomic or charge style).
        angle_deg: Counter-clockwise rotation angle in degrees.
        build_dir: Directory for the output file.

    Returns:
        Path to the rotated file.
    """

    if abs(angle_deg) < 1e-6:
        return lmp_path

    lines = lmp_path.read_text(encoding='utf-8').splitlines()
    dims = _require_box_dims(get_model_dimensions(lmp_path), context=str(lmp_path))
    xlo, xhi = dims['xlo'], dims['xhi']
    ylo, yhi = dims['ylo'], dims['yhi']
    Lx, Ly = xhi - xlo, yhi - ylo
    cx, cy = 0.5 * (xlo + xhi), 0.5 * (ylo + yhi)

    theta = _math.radians(angle_deg)
    cos_t, sin_t = _math.cos(theta), _math.sin(theta)

    atom_style = 'atomic'
    atoms_start: Optional[int] = None
    for i, line in enumerate(lines):
        if re.match(r'^\s*Atoms\s*(#|$)', line):
            if 'charge' in line.lower():
                atom_style = 'charge'
            atoms_start = i + 2
            break

    if atoms_start is None:
        return lmp_path

    new_lines = list(lines)
    x_col = 3 if atom_style == 'charge' else 2
    y_col = x_col + 1

    section_headers = {'Velocities', 'Bonds', 'Angles', 'Dihedrals', 'Impropers'}
    for i in range(atoms_start, len(new_lines)):
        stripped = new_lines[i].strip()
        if not stripped:
            continue
        if any(stripped.startswith(h) for h in section_headers):
            break
        parts = stripped.split()
        if len(parts) < y_col + 1 or not parts[0].isdigit():
            continue
        try:
            x = float(parts[x_col]) - cx
            y = float(parts[y_col]) - cy
            xr = cos_t * x - sin_t * y + cx
            yr = sin_t * x + cos_t * y + cy
            # Wrap into periodic box
            xr = xlo + (xr - xlo) % Lx
            yr = ylo + (yr - ylo) % Ly
            parts[x_col] = f'{xr:.6f}'
            parts[y_col] = f'{yr:.6f}'
            new_lines[i] = '  '.join(parts)
        except (ValueError, IndexError):
            continue

    out_path = build_dir / f"{lmp_path.stem}_rot{angle_deg:.1f}.lmp"
    out_path.write_text('\n'.join(new_lines) + '\n', encoding='utf-8')
    return out_path


def build_hetero_stack(
    sheet_configs: List[SheetConfig],
    build_dir: Path,
    settings: GlobalSettings,
    atomsk: Optional[AtomskWrapper] = None,
    stacking_order: str = 'grouped',
    stacking: str = 'AB',
    match_xy_to_first: bool = False,
) -> Tuple[Path, Dict[str, float], List[Dict[str, Any]]]:
    """Build a heterostructure from multiple 2D material monolayers.

    Generates one monolayer file per material (each with the correct number of
    atom types matching its potential file), then merges them into a single
    LAMMPS data file using :mod:`hetero/stack_hetero.lmp`.

    Each physical layer receives its own atom-type block (same methodology as
    homogeneous multi-layer stacking).  For example, with three layers each
    carrying 12 potential labels, the stacked file will contain 36 sheet atom
    types.

    Two stacking orders are supported:

    * ``'grouped'``: ``A₁ A₂ … B₁ B₂ …``
    * ``'alternating'``: ``A₁ B₁ A₂ B₂ …``

    Args:
        sheet_configs: One :class:`SheetConfig` per material.  Each must have
            exactly one entry in ``layers``.
        atomsk: Optional :class:`AtomskWrapper` instance (currently unused).
        build_dir: Directory where intermediate and final files are written.
        settings: Global simulation settings.
        stacking_order: ``'grouped'`` or ``'alternating'``.
        stacking: ``'AB'`` (use Hod RI for interface shift) or ``'AA'``.

    Returns:
        ``(merged_path, box_dims, layer_specs)`` with one *layer_specs* entry
        per physical layer (``n_layers=1`` for each entry), enabling distinct
        groups/types for each sheet.

    Notes:
        Full-stack translational periodicity is intentionally not enforced for
        heterostructures. In general, multi-material/twisted stacks are only
        approximately commensurate (or explicitly incommensurate), so forcing a
        strict periodicity pass/fail on the merged stack would be unphysical.
        The validation strategy is therefore:
        1) strict periodicity on each source monolayer,
        2) shift/layer-placement consistency on the merged heterostructure.
    """

    logger.warning("[checkpoint] build_hetero_stack: start (%d materials)", len(sheet_configs))

    if not sheet_configs:
        raise ValueError("At least one [2D-*] section is required.")

    _ = atomsk

    if len(sheet_configs) == 1:
        cfg = sheet_configs[0]
        n_layers = int(cfg.layers[0]) if cfg.layers else 1
        sheet_path, dims, lat_c = build_sheet(
            cfg, build_dir,
            stack_if_multi=True, settings=settings,
            n_layers_override=n_layers,
        )
        n_types = get_num_atom_types(sheet_path)
        return sheet_path, {k: float(v) for k, v in dims.items()}, [{
            'name': 'sheet_1',
            'n_layers': n_layers,
            'n_types': n_types,
            'lat_c': float(lat_c or settings.geometry.lat_c_default),
            'config': cfg,
        }]

    # -----------------------------------------------------------------------
    # 0. Lattice matching — AA only
    #
    # AA stacking seeks the most commensurate configuration: Zur-McGill finds
    # the smallest supercell where both materials can share a common cell with
    # minimal strain, and the resulting rotation is applied to material B.
    #
    # AB stacking seeks the most incommensurate configuration.  Different
    # materials inherently have different lattice constants; as long as no
    # matching rotation is applied the interface is already incommensurate.
    # No lattice-matching step is needed or desired for AB.
    # -----------------------------------------------------------------------
    _zm_match = None
    rotation_angle_deg = 0.0
    _use_aa_matching = stacking.upper() == 'AA'

    if _use_aa_matching and len(sheet_configs) >= 2:
        try:
            from ..core.lattice_matching import (  # pylint: disable=import-outside-toplevel
                find_coincidence_lattice_from_cif,
                rotation_angle_from_match,
            )
            _zm_match = find_coincidence_lattice_from_cif(
                cif_a=sheet_configs[0].cif_path,
                cif_b=sheet_configs[1].cif_path,
                strain_tol=0.05,
                max_supercell=10,
            )
            if _zm_match is not None:
                rotation_angle_deg = rotation_angle_from_match(_zm_match)
                logger.info(
                    "[hetero] Zur-McGill (AA): M_A=%s M_B=%s area=%.1f Å² "
                    "mean_strain=%.3f rotation=%.2f°",
                    _zm_match.matrix_a.tolist(), _zm_match.matrix_b.tolist(),
                    _zm_match.area, _zm_match.mean_strain, rotation_angle_deg,
                )
        except (ImportError, RuntimeError, ValueError, OSError) as exc:
            logger.debug("[hetero] AA lattice matching skipped: %s", exc)

    def _unit_ortho_dims(cif_path: str) -> Tuple[float, float]:
        """Estimate atomsk-orthogonalised unit cell x/y from CIF data.

        For hexagonal/trigonal systems atomsk produces a rectangular cell with
        dimensions (a, a√3).  For all other systems it uses (a, b).
        """
        try:
            _d = cifread(cif_path)
            _a = float(_d['lat_a'])
            _sys = str(_d.get('lattice_system_2d', 'hexagonal')).lower()
            if 'hex' in _sys or 'trig' in _sys:
                return _a, _a * _math.sqrt(3)
            return _a, float(_d.get('lat_b', _a))
        except (OSError, KeyError, ValueError):
            return 3.16, 3.16 * _math.sqrt(3)  # safe fallback

    # Compute per-material target (x, y) sizes.
    #
    # AA: Zur-McGill HNF diagonals scale each material's repeat counts so both
    #   occupy the same physical area with minimal strain.
    # AB: All materials are built at the first material's config dimensions.
    #   No alignment is applied; natural lattice-constant differences between
    #   the materials produce the incommensurate interface.
    # Fallback: same as AB.
    _target_sizes: List[Tuple[float, float]] = []
    _cfg0 = sheet_configs[0]
    _ref_x = float(_cfg0.x[0] if isinstance(_cfg0.x, list) else _cfg0.x)
    _ref_y = float(_cfg0.y[0] if isinstance(_cfg0.y, list) else _cfg0.y)

    if _zm_match is not None and len(sheet_configs) == 2:
        # AA: use Zur-McGill HNF diagonals for both x and y
        _matrices = [_zm_match.matrix_a, _zm_match.matrix_b]
        for _k, _cfg in enumerate(sheet_configs):
            _mat = _matrices[_k]
            _na_x = max(1, int(_mat[0, 0]))
            _na_y = max(1, int(_mat[1, 1]))
            _ux, _uy = _unit_ortho_dims(_cfg.cif_path)
            _kx = max(1, round(_ref_x / (_na_x * _ux)))
            _ky = max(1, round(_ref_y / (_na_y * _uy)))
            _target_sizes.append((_kx * _na_x * _ux, _ky * _na_y * _uy))
            logger.info(
                "[hetero] %s AA target: %.2f × %.2f Å (%d×%d ortho cells)",
                _cfg.mat, _kx * _na_x * _ux, _ky * _na_y * _uy,
                _kx * _na_x, _ky * _na_y,
            )
    else:
        # AB or no match: use the first material's config dimensions for all
        _target_sizes = [(_ref_x, _ref_y)] * len(sheet_configs)

    # -----------------------------------------------------------------------
    # 1. Build one monolayer per material at its Zur-McGill-derived target size
    # -----------------------------------------------------------------------
    # list of (mono_path, dims, pot_counts, total_pot_types)
    monolayers: List[Tuple[Path, Dict[str, float], Dict[str, int], int]] = []

    for idx, cfg in enumerate(sheet_configs):
        _tx, _ty = _target_sizes[idx]
        work_cfg = cfg.model_copy(update={'x': _tx, 'y': _ty})
        mono_path, dims, pot_counts, total_pot_types, _sc_dims = build_monolayer(work_cfg)

        try:
            cif_data = cifread(cfg.cif_path)
            lattice_system = str(cif_data.get('lattice_system_2d', 'unknown'))
            sg_symbol = str(cif_data.get('space_group_symbol', 'unknown'))
        except (OSError, KeyError, ValueError):
            lattice_system = 'unknown'
            sg_symbol = 'unknown'
        logger.info("[lattice] %s: lattice=%s spacegroup=%s", cfg.mat, lattice_system, sg_symbol)

        stable_mono = build_dir / f"{work_cfg.mat}_mono.lmp"
        shutil.copy(mono_path, stable_mono)
        mono_path.unlink(missing_ok=True)

        monolayers.append((stable_mono, {k: float(v) for k, v in dims.items()}, pot_counts, total_pot_types))
        logger.warning("[checkpoint] build_hetero_stack: monolayer ready for %s", cfg.mat)

    logger.warning("[checkpoint] build_hetero_stack: all monolayers ready")

    # -----------------------------------------------------------------------
    # 2. Actual type counts from the built files
    # -----------------------------------------------------------------------
    n_types_per_mat: List[int] = [get_num_atom_types(m[0]) for m in monolayers]

    # -----------------------------------------------------------------------
    # 3. Interlayer distances per material
    # -----------------------------------------------------------------------
    lat_c_default = float(settings.geometry.lat_c_default)
    lat_c_per_mat: List[float] = [
        float(cfg.lat_c) if cfg.lat_c else lat_c_default
        for cfg in sheet_configs
    ]

    # -----------------------------------------------------------------------
    # 4. Rotation (AA only)
    #
    # For AA stacking the Zur-McGill rotation aligns material B to the common
    # commensurate cell.  For AB stacking no rotation is applied: the two
    # materials are kept in their natural orientation so that the x-direction
    # remains incommensurate.
    # -----------------------------------------------------------------------
    _ROTATION_THRESHOLD_DEG = 0.5
    if _use_aa_matching and abs(rotation_angle_deg) > _ROTATION_THRESHOLD_DEG:
        for k in range(1, len(monolayers)):
            old_path, dims_k, pc_k, tp_k = monolayers[k]
            rotated = _rotate_monolayer(old_path, rotation_angle_deg, build_dir)
            if rotated != old_path:
                old_path.unlink(missing_ok=True)
            monolayers[k] = (rotated, dims_k, pc_k, tp_k)
            logger.info("[hetero] Rotated %s by %.2f° (AA commensurate)", sheet_configs[k].mat, rotation_angle_deg)

    # -----------------------------------------------------------------------
    # 5. RI scan for the A→B interface shift, applied to interface material
    # -----------------------------------------------------------------------
    ab_shift = _scan_hetero_registry_shift(
        monolayers[0][0],
        monolayers[1][0],
        monolayers[0][1],
        stacking,
    )
    logger.warning("[checkpoint] build_hetero_stack: RI scan complete")
    
    logger.debug("[hetero] ab_shift computed: (%.3f, %.3f), stacking=%s, len(monolayers)=%d",
        float(ab_shift[0]), float(ab_shift[1]), stacking, len(monolayers))
    
    # Pre-apply RI shift to the interface material's monolayer so that
    # centering in finite-sheet mode doesn't interfere with registry physics.
    if len(monolayers) > 1 and (abs(float(ab_shift[0])) > 1e-8 or abs(float(ab_shift[1])) > 1e-8):
        logger.info("[hetero] Applying RI shift condition met: ab_shift=(%.3f, %.3f)",
                    float(ab_shift[0]), float(ab_shift[1]))
        old_path = monolayers[1][0]
        shifted_path = old_path.parent / f"{old_path.stem}_ri_shifted{old_path.suffix}"
        
        # Read, shift, and write interface material
        def shift_monolayer_coords(src: Path, dst: Path, shift_x: float, shift_y: float) -> None:
            """Apply in-plane shift to monolayer atom coordinates."""
            with open(src, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            output = []
            in_atoms = False
            for line in lines:
                if line.startswith('Atoms'):
                    in_atoms = True
                    output.append(line)
                elif in_atoms:
                    if any(line.startswith(s) for s in ['Bonds', 'Velocities', 'Ellipsoids', 'Masses']) and line.strip():
                        in_atoms = False
                        output.append(line)
                    else:
                        # Shift x, y coordinates
                        parts = line.split()
                        if len(parts) >= 5:
                            try:
                                parts[2] = str(float(parts[2]) + shift_x)
                                parts[3] = str(float(parts[3]) + shift_y)
                                output.append(' '.join(parts) + '\n')
                            except (ValueError, IndexError):
                                output.append(line)
                        else:
                            output.append(line)
                else:
                    output.append(line)

            with open(dst, 'w', encoding='utf-8') as f:
                f.writelines(output)

        shift_monolayer_coords(old_path, shifted_path, float(ab_shift[0]), float(ab_shift[1]))
        monolayers[1] = (shifted_path, monolayers[1][1], monolayers[1][2], monolayers[1][3])
        logger.info(
            "[hetero] Pre-applied RI shift (%.3f, %.3f) Å to %s monolayer",
            float(ab_shift[0]),
            float(ab_shift[1]),
            sheet_configs[1].mat,
        )
    else:
        logger.debug("[hetero] RI shift NOT applied: condition failed or ab_shift is zero")

    # -----------------------------------------------------------------------
    # 6. Layer sequence
    # -----------------------------------------------------------------------
    n_layers_per_mat: List[int] = [int(cfg.layers[0]) if cfg.layers else 1 for cfg in sheet_configs]

    layer_sequence: List[Tuple[int, int]] = []
    if stacking_order.lower() == 'alternating':
        max_steps = max(n_layers_per_mat)
        for step in range(max_steps):
            for mat_idx, n_l in enumerate(n_layers_per_mat):
                if step < n_l:
                    layer_sequence.append((mat_idx, step + 1))
    else:  # grouped (default)
        for mat_idx, n_l in enumerate(n_layers_per_mat):
            for layer_k in range(1, n_l + 1):
                layer_sequence.append((mat_idx, layer_k))

    # -----------------------------------------------------------------------
    # 7. Per-layer type offsets and z-positions
    # -----------------------------------------------------------------------
    per_layer_type_offsets: List[int] = []
    running_type_offset = 0
    for mat_idx, _layer_k in layer_sequence:
        per_layer_type_offsets.append(running_type_offset)
        running_type_offset += n_types_per_mat[mat_idx]

    # Inherent z-centre of each monolayer (used to compute LAMMPS shift)
    inherent_z: List[float] = [
        0.5 * (_get_lmp_atom_extents(m[0])['zlo'] + _get_lmp_atom_extents(m[0])['zhi'])
        for m in monolayers
    ]

    # Inherent XY centres of each monolayer; used to compute exact shift anchors
    # in Cartesian coordinates instead of chaining relative offsets.
    mono_centers_xy: List[Tuple[float, float]] = []
    mono_extents_xy: List[Tuple[float, float, float, float]] = []
    _ref_ext = _get_lmp_atom_extents(monolayers[0][0])
    _ref_cx = 0.5 * (_ref_ext['xlo'] + _ref_ext['xhi'])
    _ref_cy = 0.5 * (_ref_ext['ylo'] + _ref_ext['yhi'])
    for mono_path, _dims_m, _pc_m, _tp_m in monolayers:
        _ext = _get_lmp_atom_extents(mono_path)
        _cx = 0.5 * (_ext['xlo'] + _ext['xhi'])
        _cy = 0.5 * (_ext['ylo'] + _ext['yhi'])
        mono_centers_xy.append((_cx, _cy))
        mono_extents_xy.append((_ext['xlo'], _ext['xhi'], _ext['ylo'], _ext['yhi']))

    if match_xy_to_first:
        for _m_idx, (_cx, _cy) in enumerate(mono_centers_xy):
            dx = _ref_cx - _cx
            dy = _ref_cy - _cy
            # Only log centering for materials other than the first in finite-sheet mode.
            # The first material is the reference; others are centered to previous material's footprint.
            if _m_idx > 0 and (abs(dx) > 1e-8 or abs(dy) > 1e-8):
                logger.info(
                    "[hetero] Interface %s monolayer shifted by RI; "
                    "will be centered over previous layer footprint",
                    sheet_configs[_m_idx].mat,
                )

    # Within-material AB shifts
    within_mat_shifts: List[List[Tuple[float, float]]] = []
    for mat_idx, cfg in enumerate(sheet_configs):
        n_l = n_layers_per_mat[mat_idx]
        _, dims_m, _, _ = monolayers[mat_idx]
        try:
            cif_data = cifread(cfg.cif_path)
            lattice_sys = cif_data.get('lattice_system_2d', 'hexagonal')
            lat_b_val = cif_data.get('lat_b')
            ang_g_val = cif_data.get('ang_g')
        except (OSError, KeyError):
            lattice_sys, lat_b_val, ang_g_val = 'hexagonal', None, None
        shifts = calculate_layer_shifts(
            lattice_sys, dims_m,
            n_layers=max(n_l, 2),
            stacking_type=stacking,
            lat_b=lat_b_val,
            ang_gamma=ang_g_val,
        )
        within_mat_shifts.append(shifts)

    # Build per-layer specs for the template
    current_z = 0.0
    layer_within_mat_count: List[int] = [0] * len(sheet_configs)
    layers_for_template: List[Dict[str, Any]] = []

    material_anchor_shift: List[Optional[Tuple[float, float]]] = [None] * len(sheet_configs)
    placed_layer_centers_xy: List[Tuple[float, float]] = []
    material_footprint_bounds: List[Optional[Tuple[float, float, float, float]]] = [None] * len(sheet_configs)
    for seq_idx, (mat_idx, layer_k) in enumerate(layer_sequence):
        if seq_idx == 0:
            target_z = 0.0
        else:
            prev_mat_idx = layer_sequence[seq_idx - 1][0]
            if prev_mat_idx == mat_idx:
                current_z += lat_c_per_mat[mat_idx]
            else:
                current_z += 0.5 * (lat_c_per_mat[prev_mat_idx] + lat_c_per_mat[mat_idx])
            target_z = current_z

        # In-plane shift for this layer
        count_so_far = layer_within_mat_count[mat_idx]
        mat_shifts = within_mat_shifts[mat_idx]
        k = count_so_far
        this_s = mat_shifts[k] if k < len(mat_shifts) else (0.0, 0.0)

        # In finite-sheet mode, don't apply within-material shifts at material
        # interfaces; only centering matters.
        if match_xy_to_first and material_anchor_shift[mat_idx] is None and seq_idx > 0:
            this_s = (0.0, 0.0)
        mono_cx, mono_cy = mono_centers_xy[mat_idx]

        if material_anchor_shift[mat_idx] is None:
            # First occurrence of this material in the global sequence.
            if seq_idx == 0:
                # Bottom layer: center to reference.
                desired_cx, desired_cy = mono_centers_xy[0]
            else:
                # Interface layer (new material).
                if match_xy_to_first:
                    # Finite-sheet mode: center interface material to the REFERENCE center
                    # (same as bottom material), preserving RI registry within the interface.
                    desired_cx, desired_cy = mono_centers_xy[0]
                else:
                    # Periodic mode: use previous layer's center (no extra shift needed;
                    # RI is already in the monolayer).
                    prev_cx, prev_cy = placed_layer_centers_xy[-1]
                    desired_cx, desired_cy = prev_cx, prev_cy
            anchor_x = desired_cx - mono_cx
            anchor_y = desired_cy - mono_cy
            material_anchor_shift[mat_idx] = (anchor_x, anchor_y)

        anchor_x, anchor_y = material_anchor_shift[mat_idx] or (0.0, 0.0)
        shift_x = anchor_x + float(this_s[0])
        shift_y = anchor_y + float(this_s[1])
        placed_layer_centers_xy.append((mono_cx + shift_x, mono_cy + shift_y))

        # Track material-specific footprint bounds for finite-sheet centering.
        ex_xlo, ex_xhi, ex_ylo, ex_yhi = mono_extents_xy[mat_idx]
        lx0 = float(ex_xlo) + shift_x
        lx1 = float(ex_xhi) + shift_x
        ly0 = float(ex_ylo) + shift_y
        ly1 = float(ex_yhi) + shift_y
        mat_bounds = material_footprint_bounds[mat_idx]
        if mat_bounds is None:
            material_footprint_bounds[mat_idx] = (lx0, lx1, ly0, ly1)
        else:
            px_min, px_max, py_min, py_max = mat_bounds
            material_footprint_bounds[mat_idx] = (
                min(px_min, lx0),
                max(px_max, lx1),
                min(py_min, ly0),
                max(py_max, ly1),
            )

        z_shift_lammps = target_z - inherent_z[mat_idx]

        if match_xy_to_first:
            logger.info(
                "[hetero] layer placement: %s L%d shift=(%.3f, %.3f) center=(%.3f, %.3f)",
                sheet_configs[mat_idx].mat,
                layer_k,
                shift_x,
                shift_y,
                mono_cx + shift_x,
                mono_cy + shift_y,
            )

        layers_for_template.append({
            'material': sheet_configs[mat_idx].mat,
            'layer_num': layer_k,
            'path': str(monolayers[mat_idx][0]),
            'z_shift': z_shift_lammps,
            'shift_x': shift_x,
            'shift_y': shift_y,
            'type_offset': per_layer_type_offsets[seq_idx],
            'n_types': n_types_per_mat[mat_idx],
        })
        layer_within_mat_count[mat_idx] += 1

    logger.warning("[checkpoint] build_hetero_stack: layer placement complete")

    # -----------------------------------------------------------------------
    # 8. type_masses: one entry per global type (offset from monolayer file)
    # -----------------------------------------------------------------------
    type_masses: List[Tuple[int, float]] = []
    masses_by_material: List[Dict[int, Tuple[str, float]]] = [
        _parse_lmp_masses(mono_path) for mono_path, _, _, _ in monolayers
    ]
    for seq_idx, (mat_idx, _layer_k) in enumerate(layer_sequence):
        mat_masses = masses_by_material[mat_idx]
        offset = per_layer_type_offsets[seq_idx]
        for tid in sorted(mat_masses.keys()):
            _, mass = mat_masses[tid]
            type_masses.append((tid + offset, mass))

    # -----------------------------------------------------------------------
    # 9. Render and run stack_hetero.lmp
    # -----------------------------------------------------------------------
    total_types = running_type_offset
    ref_dims = monolayers[0][1]
    xlo, xhi = ref_dims['xlo'], ref_dims['xhi']
    ylo, yhi = ref_dims['ylo'], ref_dims['yhi']
    zlo = -10.0
    zhi = current_z + 30.0

    atom_style = 'atomic'
    for mono_path, _, _, _ in monolayers:
        txt = mono_path.read_text(encoding='utf-8', errors='ignore')
        if 'Atoms # charge' in txt or 'Atoms  # charge' in txt:
            atom_style = 'charge'
            break

    pot_type = sheet_configs[0].pot_type.lower()

    # Temporary dummy potential so the stacking script can run
    pot_lines = ["pair_style lj/cut 10.0"]
    for i in range(1, total_types + 1):
        for j in range(i, total_types + 1):
            pot_lines.append(f"pair_coeff {i} {j} 0.0 3.0")
    pot_file = Path(tempfile.gettempdir()) / f"hetero_stack_dummy_{uuid.uuid4().hex[:8]}.pot"
    pot_file.write_text("\n".join(pot_lines) + "\n", encoding='utf-8')

    total_layers = sum(n_layers_per_mat)
    mat_labels = "_".join(f"{cfg.mat}_{n}" for cfg, n in zip(sheet_configs, n_layers_per_mat))
    output_path = build_dir / f"{mat_labels}_stacked_{total_layers}.lmp"

    jinja_env = Environment(
        loader=PackageLoader('src.templates'),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = jinja_env.get_template('hetero/stack_hetero.lmp')
    context = {
        'atom_style': atom_style,
        'xlo': xlo, 'xhi': xhi,
        'ylo': ylo, 'yhi': yhi,
        'zlo': zlo, 'zhi': zhi,
        'total_types': total_types,
        'layers': layers_for_template,
        'type_masses': type_masses,
        'pot_file': str(pot_file),
        'output_path': str(output_path),
        'pot_type': pot_type,
    }

    try:
        commands = [
            c.strip()
            for c in template.render(context).strip().split('\n')
            if c.strip() and not c.strip().startswith('#')
        ]
        logger.warning("[checkpoint] build_hetero_stack: invoking lammps stack merge")
        run_lammps_commands(commands)
        _strip_pair_coeff_sections(output_path)
        logger.warning("[checkpoint] build_hetero_stack: lammps stack merge complete")
    finally:
        pot_file.unlink(missing_ok=True)

    # -----------------------------------------------------------------------
    # 10. Build output layer_specs (one entry per physical layer)
    # -----------------------------------------------------------------------
    out_dims_typed = _require_box_dims(get_model_dimensions(output_path), context=str(output_path))

    logger.info(
        "[periodicity-check] %s: skipped for merged heterostructure (incommensurate/interfacial stacking)",
        output_path.stem,
    )

    _verify_hetero_layer_shift_application(
        material_names=[str(layer['material']) for layer in layers_for_template],
        source_layer_paths=[Path(str(layer['path'])) for layer in layers_for_template],
        stacked_path=output_path,
        dims=out_dims_typed,
        layer_shifts_x=[float(layer['shift_x']) for layer in layers_for_template],
        layer_shifts_y=[float(layer['shift_y']) for layer in layers_for_template],
    )
    logger.warning("[checkpoint] build_hetero_stack: post-merge shift verification complete")

    layer_specs: List[Dict[str, Any]] = []
    for seq_idx, (mat_idx, layer_k) in enumerate(layer_sequence, start=1):
        cfg = sheet_configs[mat_idx]
        layer_specs.append({
            'name': f'sheet_{seq_idx}',
            'n_layers': 1,
            'n_types': n_types_per_mat[mat_idx],
            'lat_c': lat_c_per_mat[mat_idx],
            'config': cfg,
            'source_material': cfg.mat,
            'source_layer': layer_k,
        })

    logger.info(
        "[hetero] Built %s → %s (%d types, %d total layers)",
        " + ".join(cfg.mat for cfg in sheet_configs),
        output_path.name,
        total_types,
        total_layers,
    )
    logger.warning("[checkpoint] build_hetero_stack: done")
    return output_path, out_dims_typed, layer_specs


def _count_total_types_for_config(config: SheetConfig, n_layers: int) -> int:
    """Return total LAMMPS atom-type count for *n_layers* of *config* material.

    This mirrors the per-layer type expansion done inside
    :func:`stack_multilayer_sheet` / :func:`build_monolayer`.
    """
    cif_data = cifread(config.cif_path)
    pot_counts = count_atomtypes(config.pot_path, cif_data['elements'])
    types_per_layer = sum(pot_counts.values())
    return n_layers * types_per_layer


def count_total_types_for_config(config: SheetConfig, n_layers: int) -> int:
    """Public wrapper for total type counting."""
    return _count_total_types_for_config(config, n_layers)


def _run_merge_hetero(
    bottom_path: Path,
    top_path: Path,
    output_path: Path,
    bot_dims: dict,
    top_dims: dict,
    n_types_bottom: int,
    n_types_top: int,
    z_interface: float,
    ab_shift: "np.ndarray",
    atom_style: str,
    settings: Optional[GlobalSettings],
) -> None:
    """Run a LAMMPS script that merges two stacked-layer files into one.

    The top-layer atom types (1..n_types_top in *top_path*) are renumbered
    to n_types_bottom+1..n_types_bottom+n_types_top using the LAMMPS
    ``set group ... type`` mechanism.  A temporary potential file (all-zero
    coefficients) is written so the script can run without a real potential.
    """
    _ = settings
    logger.warning(
        "[checkpoint] run_merge_hetero: start bottom=%s top=%s output=%s",
        bottom_path.name,
        top_path.name,
        output_path.name,
    )
    total_types = n_types_bottom + n_types_top
    xlo = min(bot_dims['xlo'], top_dims['xlo'])
    xhi = max(bot_dims['xhi'], top_dims['xhi'])
    ylo = min(bot_dims['ylo'], top_dims['ylo'])
    yhi = max(bot_dims['yhi'], top_dims['yhi'])
    zlo = bot_dims.get('zlo', -15.0) - 5.0
    zhi = max(bot_dims.get('zhi', 15.0),
              top_dims.get('zhi', 15.0) + z_interface) + 15.0

    # Minimal potential file: LJ/cut zero coefficients for all pairs
    pot_lines = ["pair_style lj/cut 10.0"]
    for i in range(1, total_types + 1):
        for j in range(i, total_types + 1):
            pot_lines.append(f"pair_coeff {i} {j} 0.0 3.0")
    pot_file = Path(tempfile.gettempdir()) / f"hetero_dummy_{uuid.uuid4().hex[:8]}.pot"
    pot_file.write_text("\n".join(pot_lines) + "\n", encoding='utf-8')

    jinja_env = Environment(
        loader=PackageLoader('src.templates'),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = jinja_env.get_template('hetero/merge.lmp')
    context = {
        'atom_style': atom_style,
        'xlo': xlo, 'xhi': xhi,
        'ylo': ylo, 'yhi': yhi,
        'zlo': zlo, 'zhi': zhi,
        'total_types': total_types,
        'n_types_bottom': n_types_bottom,
        'n_types_top': n_types_top,
        'bottom_path': bottom_path,
        'top_path': top_path,
        'ab_shift_x': float(ab_shift[0]),
        'ab_shift_y': float(ab_shift[1]),
        'z_interface': float(z_interface),
        'pot_file': pot_file,
        'output_path': output_path,
    }
    commands = [c.strip() for c in template.render(context).strip().split('\n')
                if c.strip() and not c.strip().startswith('#')]
    try:
        logger.warning("[checkpoint] run_merge_hetero: invoking lammps merge")
        run_lammps_commands(commands)
        _strip_pair_coeff_sections(output_path)
        logger.warning("[checkpoint] run_merge_hetero: merge complete")
    finally:
        pot_file.unlink(missing_ok=True)


def run_merge_hetero(
    bottom_path: Path,
    top_path: Path,
    output_path: Path,
    bot_dims: dict,
    top_dims: dict,
    n_types_bottom: int,
    n_types_top: int,
    z_interface: float,
    ab_shift: "np.ndarray",
    atom_style: str,
    settings: Optional[GlobalSettings],
) -> None:
    """Public wrapper for heterostructure merging helper."""
    _run_merge_hetero(
        bottom_path=bottom_path,
        top_path=top_path,
        output_path=output_path,
        bot_dims=bot_dims,
        top_dims=top_dims,
        n_types_bottom=n_types_bottom,
        n_types_top=n_types_top,
        z_interface=z_interface,
        ab_shift=ab_shift,
        atom_style=atom_style,
        settings=settings,
    )


def build_multimaterial_stack(
    sheet_configs: List[SheetConfig],
    build_dir: Path,
    settings: GlobalSettings,
    atomsk: Optional[AtomskWrapper] = None,
    stacking: str = 'AB',
    match_xy_to_first: bool = True,
    stacking_order: str = 'grouped',
) -> Tuple[Path, Dict[str, float], List[Dict[str, Any]]]:
    """Build and merge an ordered stack of one or more 2D materials.

    For multi-material stacks (heterostructures) this delegates to
    :func:`build_hetero_stack` which uses the new per-material type scheme and
    the ``hetero/stack_hetero.lmp`` LAMMPS template.

    Returns:
        (merged_path, box_dims, layer_specs)
        where layer_specs entries contain: name, n_layers, n_types, lat_c, config.
    """
    if not sheet_configs:
        raise ValueError("At least one [2D-*] section is required.")

    if len(sheet_configs) > 1:
        return build_hetero_stack(
            sheet_configs=sheet_configs,
            atomsk=atomsk,
            build_dir=build_dir,
            settings=settings,
            stacking_order=stacking_order,
            stacking=stacking,
            match_xy_to_first=match_xy_to_first,
        )

    # Single material: use original stacking logic
    cfg = sheet_configs[0]
    if len(cfg.layers) != 1:
        raise ValueError(
            f"Section [2D-1] must provide exactly one layer count, got {cfg.layers}."
        )
    n_layers = int(cfg.layers[0])
    sheet_path, dims, lat_c = build_sheet(
        cfg, build_dir,
        stack_if_multi=True, settings=settings,
        n_layers_override=n_layers,
        stacking_type=stacking,
    )
    n_types = get_num_atom_types(sheet_path)
    dims_typed: Dict[str, float] = {k: float(v) for k, v in dims.items()}
    return sheet_path, dims_typed, [{
        'name': 'sheet_1',
        'n_layers': n_layers,
        'n_types': n_types,
        'lat_c': float(lat_c or settings.geometry.lat_c_default),
        'config': cfg,
    }]
