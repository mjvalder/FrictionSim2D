"""A collection of utility functions for file processing and calculations.

This module provides tools for reading, writing, and modifying simulation
files (e.g., CIF, LAMMPS data), parsing configuration files, and calculating
physical parameters like Lennard-Jones coefficients.
"""
import configparser
import json
import re
import logging
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Dict, List, Tuple, Union, Any, Optional
import math
from ase.io import read as ase_read

from . import UFF_params as lj

logger = logging.getLogger(__name__)

_SPGLIB_AVAILABLE = find_spec('spglib') is not None


@dataclass
class SymmetryInfo:
    """Crystallographic symmetry metadata for a 2D material."""
    space_group_number: int
    space_group_symbol: str
    point_group: str
    wyckoff_labels: List[str]

# LAMMPS file section markers
LAMPS_SECTION_ATOMS = 'Atoms'
LAMMPS_SECTION_MASSES = 'Masses'
LAMMPS_SECTION_VELOCITIES = 'Velocities'

# LAMMPS atom style markers
LAMMPS_STYLE_ATOMIC = '# atomic'
LAMMPS_STYLE_CHARGE = '# charge'
LAMMPS_STYLE_MOLECULAR = '# molecular'


def _is_float(value: str) -> bool:
    """Check if a string represents a valid float, including scientific notation.
    
    Handles integer floats, decimal floats, and scientific notation (e.g., 1e-5, -3.2e+4).
    
    Args:
        value: String to check.
    
    Returns:
        True if value can be parsed as a float, False otherwise.
    """
    try:
        float(value)
        return True
    except ValueError:
        return False


def get_material_path(mat_name: str) -> Path:
    """Find material files.

    Args:
        mat_name: Material identifier or file path.

    Returns:
        Path to the material file.

    Raises:
        FileNotFoundError: If the material file is not found.
    """
    user_path = Path(mat_name)
    if user_path.exists():
        return user_path

    raise FileNotFoundError(
        f"Material file '{mat_name}' not found. "
        f"Please provide a valid path to a CIF file."
        f"For a collection of 2D material CIF files, check the 'examples/materials' "
        f"folder in the GitHub repository: https://github.com/mjvalder/FrictionSim2D"
    )

def get_potential_path(pot_name: str) -> Path:
    """Find potential files.

    Args:
        pot_name: Potential name or file path.

    Returns:
        Path to the potential file.

    Raises:
        FileNotFoundError: If the potential file is not found.
    """
    pot_path = Path(pot_name)
    if pot_path.exists():
        return pot_path

    raise FileNotFoundError(
        f"Potential file '{pot_name}' not found. "
        f"Please provide a valid path to a potential file. "
        f"For a collection of potential files (sw, tersoff, rebo, reaxff, etc.), "
        f"check the 'examples/potentials' folder in the GitHub repository: "
        f"https://github.com/mjvalder/FrictionSim2D"
    )

def cifread(cif_path: Union[str, Path]) -> Dict[str, Any]:
    """Read a CIF file and extract crystal structure information using ASE.

    Args:
        cif_path: Path to the CIF file.

    Returns:
        Dictionary containing lattice constants ('lat_a', 'lat_b', 'lat_c'),
        cell angles, chemical formula, and list of elements.
    """
    cif_path = Path(cif_path)
    filename = cif_path.stem

    atoms = ase_read(str(cif_path))
    if isinstance(atoms, list):
        atoms = atoms[0]
    cell = atoms.cell.cellpar()

    symbols = atoms.get_chemical_symbols()
    elements = list(dict.fromkeys(symbols))
    elem_comp = {el: symbols.count(el) for el in elements}
    lattice_system_2d = classify_2d_lattice_from_cell(
        float(cell[0]), float(cell[1]), float(cell[5])
    )

    result: Dict[str, Any] = {
        'lat_a': float(cell[0]),
        'lat_b': float(cell[1]),
        'lat_c': float(cell[2]),
        'ang_a': float(cell[3]),
        'ang_b': float(cell[4]),
        'ang_g': float(cell[5]),
        'formula': atoms.get_chemical_formula(mode='hill'),
        'elements': elements,
        'elem_comp': elem_comp,
        'nelements': len(elements),
        'filename': filename,
        'lattice_system_2d': lattice_system_2d,
    }
    if _SPGLIB_AVAILABLE:
        try:
            sym = detect_symmetry(cif_path)
            result['space_group_number'] = sym.space_group_number
            result['space_group_symbol'] = sym.space_group_symbol
            result['point_group'] = sym.point_group
            result['wyckoff_labels'] = sym.wyckoff_labels
        except Exception as exc:  # noqa: BLE001
            logger.warning("Symmetry detection failed for '%s': %s", cif_path, exc)
    return result


def detect_symmetry(cif_path: Union[str, Path]) -> SymmetryInfo:
    """Detect crystallographic symmetry of a CIF file using spglib.

    Args:
        cif_path: Path to the CIF file.

    Returns:
        SymmetryInfo dataclass with space group, point group, and Wyckoff labels.

    Raises:
        ImportError: If spglib is not installed.
        RuntimeError: If spglib fails to determine the symmetry dataset.
    """
    if not _SPGLIB_AVAILABLE:
        raise ImportError(
            "spglib is required for symmetry detection. "
            "Install with: pip install 'FrictionSim2D[crystallography]'"
        )
    import spglib  # noqa: PLC0415 — guarded by _SPGLIB_AVAILABLE

    cif_path = Path(cif_path)
    atoms = ase_read(str(cif_path))
    if isinstance(atoms, list):
        atoms = atoms[0]

    cell = (
        atoms.get_cell().array,
        atoms.get_scaled_positions(),
        atoms.get_atomic_numbers(),
    )
    dataset = spglib.get_symmetry_dataset(cell)
    if dataset is None:
        raise RuntimeError(
            f"spglib could not determine symmetry dataset for '{cif_path}'. "
            "Check that the CIF contains a valid unit cell."
        )
    return SymmetryInfo(
        space_group_number=int(dataset.number),
        space_group_symbol=str(dataset.international),
        point_group=str(dataset.pointgroup),
        wyckoff_labels=list(dataset.wyckoffs),
    )


def classify_2d_lattice_from_cell(
    lat_a: float,
    lat_b: float,
    ang_gamma: float,
    rel_tol: float = 0.03,
    angle_tol: float = 2.0,
) -> str:
    """Classify a 2D lattice into one of four coarse systems.

    The output is intentionally limited to the classes used by this project:
    ``hexagonal``, ``tetragonal``, ``orthorhombic``, ``monoclinic``.

    Args:
        lat_a: In-plane lattice parameter a.
        lat_b: In-plane lattice parameter b.
        ang_gamma: In-plane angle gamma (degrees).
        rel_tol: Relative tolerance for a ~= b checks.
        angle_tol: Absolute tolerance for gamma comparisons.

    Returns:
        Lattice class string.
    """
    a_eq_b = math.isclose(lat_a, lat_b, rel_tol=rel_tol, abs_tol=1e-6)
    gamma_90 = abs(ang_gamma - 90.0) <= angle_tol
    gamma_120 = abs(ang_gamma - 120.0) <= angle_tol

    if a_eq_b and gamma_120:
        return 'hexagonal'
    if a_eq_b and gamma_90:
        return 'tetragonal'
    if gamma_90:
        return 'orthorhombic'
    return 'monoclinic'


def count_atomtypes(
    potential_filepath: Union[str, Path],
    elements: List[str],
    pot_type: Optional[str] = None
) -> Dict[str, int]:
    """Count the number of different atom types per element in a potential file.

    Args:
        potential_filepath: Path to the LAMMPS potential file.
        elements: List of element symbols to look for.
        pot_type: Potential type string (e.g., 'sw', 'reaxff'). Used as
            fallback when file extension is ambiguous.

    Returns:
        Dictionary where keys are element names and values are the count of
        unique atom types for that element (e.g., {'C': 2} for C1, C2).
    """
    elem_type = {el: 0 for el in elements}
    str_path = str(potential_filepath)
    pot_lower = (pot_type or '').lower()

    single_type_pots = {'reaxff', 'reax/c', 'rebo', 'rebomos', 'airebo', 'meam'}
    single_type_exts = ('.rebo', '.rebomos', '.airebo', '.meam', '.reaxff')

    if pot_lower in single_type_pots or str_path.lower().endswith(single_type_exts):
        return {el: 1 for el in elements}

    pattern = re.compile(r'([A-Za-z]+)(\d*)')

    with open(potential_filepath, 'r', encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        stripped_line = line.strip()
        if stripped_line.startswith('#') or not stripped_line:
            continue

        parts = stripped_line.split()
        for element in parts[:3]:
            match = pattern.match(element)
            if match:
                element_name = match.group(1)
                element_number = int(match.group(2)) if match.group(2) else 1
                if element_name in elem_type:
                    elem_type[element_name] = max(elem_type[element_name], element_number)
    return elem_type

def get_model_dimensions(lmp_path: Union[str, Path]) -> Dict[str, Optional[float]]:
    """Read a LAMMPS data file and extract the simulation box dimensions.

    Args:
        lmp_path: Path to the LAMMPS data file.

    Returns:
        Dictionary containing the box dimensions with keys 'xlo', 'xhi',
        'ylo', 'yhi', 'zlo', 'zhi'. Returns None for any dimension that
        cannot be parsed from the file.
        
    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is missing critical dimension lines.
    """
    lmp_path = Path(lmp_path)
    if not lmp_path.exists():
        raise FileNotFoundError(f"LAMMPS data file not found: {lmp_path}")

    dims: Dict[str, Optional[float]] = {k: None for k in ["xlo", "xhi", "ylo", "yhi", "zlo", "zhi"]}
    found_dims = set()

    with open(lmp_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
        for line in lines:
            try:
                if "xlo xhi" in line:
                    dims["xlo"], dims["xhi"] = map(float, line.split()[0:2])
                    found_dims.add("xlo")
                elif "ylo yhi" in line:
                    dims["ylo"], dims["yhi"] = map(float, line.split()[0:2])
                    found_dims.add("ylo")
                elif "zlo zhi" in line:
                    dims["zlo"], dims["zhi"] = map(float, line.split()[0:2])
                    found_dims.add("zlo")
            except (ValueError, IndexError) as e:
                logger.warning("Failed to parse dimension line '%s': %s", line.strip(), e)

    expected_dims = {"xlo", "ylo", "zlo"}
    missing = expected_dims - found_dims
    if missing:
        logger.warning(
            "LAMMPS file %s missing dimension markers: %s. Some dimension values are None.",
            lmp_path, missing
        )

    return dims

def get_num_atom_types(lmp_path: Union[str, Path]) -> int:
    """Read a LAMMPS data file and extract the number of atom types.

    Args:
        lmp_path: Path to the LAMMPS data file.

    Returns:
        Number of atom types in the file.
    """
    with open(lmp_path, "r", encoding="utf-8") as f:
        for line in f:
            if "atom types" in line:
                return int(line.split()[0])
    return 1

def _normalize_element_symbol(value: str) -> str:
    """Normalize element-like tokens to canonical symbol case."""
    token = value.strip()
    if not token:
        return token
    return token[0].upper() + token[1:].lower()


def lj_params(atom_type_1: str, atom_type_2: str) -> Tuple[float, float]:
    """Calculate LJ parameters using Lorentz-Berthelot mixing rules.

    Pulls UFF parameters and applies mixing rules to determine interaction
    parameters between two atom types. Atom types are normalized to canonical
    element symbol case (e.g., 'nb'/'NB'/'nB' -> 'Nb').

    Args:
        atom_type_1: Symbol of the first atom type (e.g., 'C', 'c', 'H').
        atom_type_2: Symbol of the second atom type (e.g., 'H', 'h').

    Returns:
        Tuple of (epsilon, sigma) - potential well depth and zero-potential distance.
        
    Raises:
        KeyError: If atom type is not found in LJ parameters database.
    """
    # Normalize to canonical symbol case so two-letter elements map correctly
    key1 = _normalize_element_symbol(atom_type_1)
    key2 = _normalize_element_symbol(atom_type_2)

    try:
        e1 = lj.lj_params[key1][1]
        e2 = lj.lj_params[key2][1]
        s1 = lj.lj_params[key1][0]
        s2 = lj.lj_params[key2][0]
    except KeyError as e:
        raise KeyError(
            f"Atom type '{e.args[0]}' not found in LJ parameters database. "
            f"Available types: {', '.join(lj.lj_params.keys())}"
        ) from e

    epsilon = math.sqrt(e1 * e2)
    sigma = (s1 + s2) / 2
    return epsilon, sigma

def _remove_inline_comments(config: configparser.ConfigParser) -> configparser.ConfigParser:
    """Remove inline comments from a ConfigParser object.

    Args:
        config: The ConfigParser object to process.

    Returns:
        The object with inline comments removed.
    """
    for section in config.sections():
        for item in config.items(section):
            config.set(section, item[0], item[1].split("#")[0].strip())
    return config

def read_config(filepath: Union[str, Path]) -> Dict[str, Dict[str, Any]]:
    """Read a configuration file and return a dictionary with parsed values.

    Args:
        filepath: Path to the configuration file.

    Returns:
        Dictionary containing the parsed configuration parameters.
    """
    config = configparser.ConfigParser()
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
                        elif _is_float(item):
                            parsed_items.append(float(item))
                        else:
                            parsed_items.append(item)
                    params[section][key] = parsed_items
            elif value.isdigit():
                params[section][key] = int(value)
            elif _is_float(value):
                params[section][key] = float(value)
            else:
                params[section][key] = value
    return params

def atomic2charge(filepath: Union[str, Path]) -> None:
    """Convert a LAMMPS data file from atomic to charge format in-place.

    Modifies the "Atoms" section of a LAMMPS data file, changing the style
    from 'atomic' to 'charge' and inserting a zero charge field between
    atom type and position. No-op if the file is already in charge format.

    Args:
        filepath: Path to the LAMMPS data file to be modified.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    atoms_section = False
    modified_lines = []

    for line in lines:
        line = line.strip()

        if line.startswith(LAMMPS_SECTION_VELOCITIES):
            break

        if line == f"{LAMPS_SECTION_ATOMS} {LAMMPS_STYLE_ATOMIC}":
            modified_lines.append(f"{LAMPS_SECTION_ATOMS} {LAMMPS_STYLE_CHARGE}")
            atoms_section = True
            continue

        if atoms_section and line:
            parts = line.split()
            if len(parts) >= 5 and all(c in '0123456789.-+eE' for c in parts[0]):
                atom_id = parts[0]
                atom_type = parts[1]
                x, y, z = parts[2:5]
                modified_lines.append(f"{atom_id} {atom_type} 0.0 {x} {y} {z}")
                continue

        modified_lines.append(line)

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("\n".join(modified_lines) + "\n")


def atomic2molecular(filepath: Union[str, Path]) -> None:
    """Convert a LAMMPS data file from atomic to molecular format in-place.

    Modifies the "Atoms" section of a LAMMPS data file, changing the style
    from 'atomic' to 'molecular' and adding the required molecule ID and
    charge/dipole fields.

    Args:
        filepath: Path to the LAMMPS data file to be modified.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    atoms_section = False
    modified_lines = []

    for line in lines:
        line = line.strip()

        if line.startswith(LAMMPS_SECTION_VELOCITIES):
            break

        if line == f"{LAMPS_SECTION_ATOMS} {LAMMPS_STYLE_ATOMIC}":
            modified_lines.append(f"{LAMPS_SECTION_ATOMS} {LAMMPS_STYLE_MOLECULAR}")
            atoms_section = True
            continue

        if atoms_section and line:
            parts = line.split()
            if len(parts) >= 5 and all(c in '0123456789.-+eE' for c in parts[0]):
                atom_id = parts[0]
                atom_type = parts[1]
                x, y, z = parts[2:5]
                # Preserve nx, ny, nz if present to avoid unwrapped-topology warnings.
                image_flags = ""
                if len(parts) >= 8:
                    image_flags = f" {parts[5]} {parts[6]} {parts[7]}"
                new_line = f"{atom_id} 0 {atom_type} {x} {y} {z}{image_flags}"
                modified_lines.append(new_line)
                continue

        modified_lines.append(line)

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("\n".join(modified_lines) + "\n")


def renumber_atom_types(filename: Union[str, Path], pot: Optional[List[str]] = None) -> None:
    """Renumber atom types in a LAMMPS data file to sequential order.

    Modifies a LAMMPS data file in-place to ensure atom types are numbered
    sequentially from 1. If a potential `pot` is provided, renumbers the types
    to match the order of elements in that list.
    
    Algorithm:
    1. Parse the Masses section to build a map of type_id -> (element_name, mass).
    2. Scan Atoms section and renumber each atom's type field to sequential order.
    3. If pot list is provided, reorder atoms by element to match pot order.
    4. Rebuild Masses section with new sequential type IDs.

    Args:
        filename: Path to the LAMMPS data file to be modified.
        pot: List of element symbols in the desired order for renumbering.
    """
    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # PASS 1: Parse Masses section to extract type ID -> (element_name, mass) mapping
    masses_section = False
    atom_types = {}  # maps old type_id -> (element_name, mass)

    for i, line in enumerate(lines):
        if line.strip() == LAMMPS_SECTION_MASSES:
            masses_section = True
            continue

        if masses_section:
            if LAMPS_SECTION_ATOMS in line:
                break

            parts = line.split()
            if len(parts) < 2:
                continue

            atom_type_id = int(parts[0])
            mass = float(parts[1])
            # Extract element name from comment if present (e.g., "1 12.011  # C")
            if '#' in line:
                atom_type_name = line.split('#')[-1].strip()
                lines[i] = ''
            else:
                atom_type_name = f'Unknown_{atom_type_id}'
            atom_types[atom_type_id] = (atom_type_name, mass)

    # PASS 2: Scan Atoms section and build mapping of new type IDs -> atom lines
    # If pot is provided, this also reorders by element.
    modified_lines = set()  # Track which line indices have been processed
    mod_lines = {}  # Maps new type_id -> reformatted atom line string
    elem = {}  # Maps new type_id -> (element_name, mass)
    type_offset = len(atom_types) if pot is not None else 1  # Stride for type numbering
    current_type = 1

    # For each old type ID, find atoms with that type and assign new type IDs
    for old_type_id in range(1, len(atom_types) + 1):
        atoms_section = False
        if pot is not None:
            # When reordering by element list, use pot index as new type
            current_type = old_type_id

        # Scan atoms section to find all atoms with old_type_id
        for line_idx, line in enumerate(lines):
            stripped_line = line.strip()

            if LAMPS_SECTION_ATOMS in line:
                atoms_section = True
                continue

            # Process atoms in the Atoms section if not yet processed
            if atoms_section and stripped_line and line_idx not in modified_lines:
                parts = stripped_line.split()

                # Check if this atom has the current old_type_id
                if len(parts) > 1 and parts[1] == str(old_type_id):
                    # Renumber: set both atom_id and atom_type to new type
                    parts[1] = parts[0] = str(current_type)
                    lines[line_idx] = ''  # Clear old line
                    mod_lines[current_type] = '  '.join(parts) + '\n'
                    modified_lines.add(line_idx)
                    elem[current_type] = atom_types[old_type_id]
                    current_type += type_offset

    # PASS 3: If pot list is provided, reorder atoms to match pot element order
    if pot is not None:
        atom_idx = 1
        atom_lines = {}  # Final mapping of new type_id -> atom line
        elem_pot = {}  # Element re-ordering map

        # For each element in the pot list, find corresponding atoms and renumber sequentially
        for element in pot:
            # Search mod_lines for atoms matching current element
            for line_num in range(1, len(mod_lines) + 1):
                if line_num not in mod_lines:
                    continue
                stripped_line = mod_lines[line_num].strip()
                parts = stripped_line.split()
                # Match element name (case-insensitive)
                if elem[int(parts[1])][0].upper() == element.upper():
                    elem_pot[atom_idx] = elem[int(parts[1])]
                    parts[1] = str(atom_idx)
                    atom_lines[atom_idx] = '  '.join(parts) + '\n'
                    atom_idx += 1
        elem = elem_pot
        mod_lines = atom_lines

    # PASS 4: Update header "atom types" count and rebuild Masses section with new IDs
    masses_section = False
    for i, line in enumerate(lines):
        if re.match(r'^\s*\d+\s+atom types\s*$', line.strip()):
            # Update the atom type count header
            lines[i] = f"  {len(elem)}  atom types\n"
            continue

        if line.strip() == LAMMPS_SECTION_MASSES:
            masses_section = True
            continue

        if masses_section:
            # Rewrite Masses section with sequential type IDs
            for atom_type_id in range(1, len(elem) + 1):
                lines[i] += f"{atom_type_id} {elem[atom_type_id][1]}  #{elem[atom_type_id][0]}\n"
            break

    with open(filename, 'w', encoding='utf-8') as f:
        f.writelines(lines)
    with open(filename, 'a', encoding='utf-8') as f:
        for line in mod_lines.values():
            f.write(line)

def shift_atoms_to_z_zero(filename: Union[str, Path]) -> None:
    """Shift all atom z-coordinates so the minimum z is 0, and update the box bounds.

    Modifies the LAMMPS data file in-place. After this operation, the lowest
    atom z-coordinate will be 0.0, and zlo/zhi are updated accordingly.

    Args:
        filename: Path to the LAMMPS data file.
    """
    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Find minimum z across all atom lines
    atoms_section = False
    z_values: List[float] = []
    for line in lines:
        if LAMPS_SECTION_ATOMS in line:
            atoms_section = True
            continue
        if atoms_section and line.strip():
            parts = line.strip().split()
            if len(parts) >= 5 and parts[0].lstrip('-').isdigit():
                try:
                    z_values.append(float(parts[4]))
                except ValueError:
                    pass

    if not z_values:
        return

    z_min = min(z_values)
    if abs(z_min) < 1e-10:
        return  # Already at zero, nothing to do

    # Shift atom z-coordinates and update zlo/zhi box bounds
    atoms_section = False
    for i, line in enumerate(lines):
        if LAMPS_SECTION_ATOMS in line:
            atoms_section = True
            continue
        if atoms_section and line.strip():
            parts = line.strip().split()
            if len(parts) >= 5 and parts[0].lstrip('-').isdigit():
                try:
                    parts[4] = f"{float(parts[4]) - z_min:.15f}"
                    lines[i] = '  '.join(parts) + '\n'
                except ValueError:
                    pass
        elif 'zlo zhi' in line:
            zlo, zhi = map(float, line.split()[:2])
            lines[i] = f"      {zlo - z_min:.15f}      {zhi - z_min:.15f}  zlo zhi\n"

    with open(filename, 'w', encoding='utf-8') as f:
        f.writelines(lines)


def assign_position_based_subtypes(
    filename: Union[str, Path],
    pot_counts: Dict[str, int],
) -> None:
    """Assign unique sub-type IDs to atoms in file order within each element.

    Converts a duplicated supercell where multiple atoms of the same element
    share one LAMMPS type into a file with ``sum(count)`` unique types (one per
    distinct atomic position), matching multi-type potential schemes such as the
    Jing 12-type Stillinger-Weber.

    Types are assigned element-by-element in *pot_counts* order.  Within each
    element the atoms keep their original file order, which is deterministic and
    preserves the subtype sequence produced by the upstream structure builder.

    Args:
        filename: Path to a LAMMPS *atomic*-style data file (modified in-place).
        pot_counts: Mapping ``element -> expected sub-type count`` for that element.
    """
    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    masses_idx = next((i for i, l in enumerate(lines) if l.strip() == LAMMPS_SECTION_MASSES), None)
    atoms_idx = next((i for i, l in enumerate(lines) if LAMPS_SECTION_ATOMS in l), None)
    if masses_idx is None or atoms_idx is None:
        return

    # --- parse masses: old_type -> (element_name, mass) -----------------
    old_type_info: Dict[int, Tuple[str, float]] = {}
    mass_line_indices: List[int] = []
    for i in range(masses_idx + 1, atoms_idx):
        stripped = lines[i].strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        tid = int(parts[0])
        mass = float(parts[1])
        elem = lines[i].split('#', 1)[1].strip() if '#' in lines[i] else f'Type{tid}'
        old_type_info[tid] = (elem, mass)
        mass_line_indices.append(i)

    if not old_type_info:
        return

    # Normalise element names to upper-first (e.g. 'mo' -> 'Mo')
    def _norm(s: str) -> str:
        s = s.strip()
        return s[0].upper() + s[1:].lower() if len(s) > 1 else s.upper()

    old_type_info = {tid: (_norm(elem), mass) for tid, (elem, mass) in old_type_info.items()}

    # --- parse atoms: atom_id, old_type, line index ----------------------
    section_headers = {
        LAMMPS_SECTION_MASSES, LAMPS_SECTION_ATOMS, LAMMPS_SECTION_VELOCITIES,
        'Bonds', 'Angles', 'Dihedrals', 'Impropers',
        'Pair Coeffs', 'Bond Coeffs', 'Angle Coeffs',
    }
    atom_data: List[Tuple[int, int]] = []  # (line_idx, old_type)

    for i in range(atoms_idx + 1, len(lines)):
        stripped = lines[i].strip()
        if not stripped:
            continue
        if stripped in section_headers or any(stripped.startswith(h) for h in section_headers):
            break
        parts = stripped.split()
        if len(parts) < 5 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        old_type = int(parts[1])
        atom_data.append((i, old_type))

    if not atom_data:
        return

    # --- build element -> [line_idx] groups ------------------------------
    elem_atoms: Dict[str, List[int]] = {}
    for (line_idx, old_type) in atom_data:
        elem = old_type_info.get(old_type, (f'Type{old_type}', 1.0))[0]
        elem_atoms.setdefault(elem, []).append(line_idx)

    # --- assign new types -----------------------------------------------
    new_type_counter = 1
    # line_idx -> new_type
    line_to_new_type: Dict[int, int] = {}
    # new_type -> (element, mass)
    new_type_info: Dict[int, Tuple[str, float]] = {}

    for elem, expected_count in pot_counts.items():
        norm_elem = _norm(elem)
        atom_line_list = elem_atoms.get(norm_elem, [])
        if not atom_line_list:
            # skip element not present (shouldn't happen but be safe)
            new_type_counter += expected_count
            continue

        # Get mass for this element from old_type_info
        mass_for_elem = next(
            (m for (_e, m) in old_type_info.values() if _norm(_e) == norm_elem),
            1.0,
        )

        # Assign: group consecutive atoms into expected_count bins by position rank
        n_atoms = len(atom_line_list)
        if n_atoms == 0:
            new_type_counter += expected_count
            continue

        # Preserve the original file order so the subtype sequence matches the
        # upstream builder and does not depend on coordinate sorting.
        for rank, line_idx in enumerate(atom_line_list):
            new_t = new_type_counter + (rank % expected_count)
            line_to_new_type[line_idx] = new_t

        for sub in range(expected_count):
            new_type_info[new_type_counter + sub] = (norm_elem, mass_for_elem)

        new_type_counter += expected_count

    # --- rewrite atom type column ----------------------------------------
    for i, old_type in atom_data:
        new_t = line_to_new_type.get(i)
        if new_t is None:
            continue
        parts = lines[i].split()
        parts[1] = str(new_t)
        lines[i] = '  '.join(parts) + '\n'

    # --- update header ---------------------------------------------------
    total_new_types = new_type_counter - 1
    for i, line in enumerate(lines):
        if re.match(r'^\s*\d+\s+atom types\s*$', line.strip()):
            lines[i] = f'  {total_new_types}  atom types\n'
            break

    # --- rewrite Masses section ------------------------------------------
    new_mass_lines = [
        f'{tid} {info[1]}  #{info[0]}\n'
        for tid, info in sorted(new_type_info.items())
    ]
    if mass_line_indices:
        insert_at = mass_line_indices[0]
        for idx in reversed(mass_line_indices):
            del lines[idx]
        for offset, ml in enumerate(new_mass_lines):
            lines.insert(insert_at + offset, ml)
    else:
        lines[masses_idx + 1:masses_idx + 1] = new_mass_lines

    with open(filename, 'w', encoding='utf-8') as f:
        f.writelines(lines)


def check_potential_cif_compatibility(cif_path: Union[str, Path],
                                        pot_path: Union[str, Path]) -> float:
    """Check if the number of atom types per element is compatible.

    Compares the number of atom types for each element defined in a CIF file
    versus a potential file. Returns a multiplier if the potential defines
    a consistent multiple of atom types compared to the CIF.

    Args:
        cif_path: Path to the CIF file.
        pot_path: Path to the potential file.

    Returns:
        The consistent ratio of atom types in the potential vs. the CIF.

    Raises:
        ValueError: If the ratio of atom types is not consistent across all elements.
    """
    cif_data = cifread(cif_path)
    potentials_count = count_atomtypes(pot_path, cif_data['elements'])

    multiples = {
        element: (potentials_count.get(element, 0) / cif_count
                    if cif_count > 0 and potentials_count.get(element, 0) != 1 else 1)
        for element, cif_count in cif_data['elem_comp'].items()
    }

    unique_multiples = set(multiples.values())
    if len(unique_multiples) > 1:
        raise ValueError(
            f'Inconsistent atom type multiplier between potential and CIF file. '
            f'Ratios found: {unique_multiples}'
        )

    return unique_multiples.pop()


def normalize_potential_type(potential_type: str) -> str:
    """Normalize a potential type string for comparison and validation.
    
    Converts to lowercase and strips whitespace for case-insensitive comparison.
    
    Args:
        potential_type: Potential type string (e.g., 'SW', 'reaxff', 'ReaxFF')
    
    Returns:
        Normalized lowercase potential type string.
    
    Example:
        >>> normalize_potential_type('ReaxFF')
        'reaxff'
        >>> normalize_potential_type('  SW  ')
        'sw'
    """
    return potential_type.strip().lower()


def format_numeric_token(value: float) -> str:
    """Format a numeric value into a filename-safe token string.
    
    Converts numbers to strings suitable for use in filenames and directory names.
    Replaces problematic characters: minus signs become 'm', decimals become 'p'.
    
    Args:
        value: Numeric value to format (int, float, or scientific notation)
    
    Returns:
        Alphanumeric token string (e.g., '1p5' for 1.5, 'm2p3' for -2.3)
    
    Example:
        >>> format_numeric_token(1.5)
        '1p5'
        >>> format_numeric_token(-2.3)
        'm2p3'
        >>> format_numeric_token(1e-5)
        '1e-05'
    """
    token = f"{value:g}"
    token = token.replace('-', 'm').replace('.', 'p')
    return re.sub(r'[^A-Za-z0-9_]+', '_', token)
