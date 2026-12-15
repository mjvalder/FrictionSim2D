"""Reading and rewriting LAMMPS data files (atom styles, section surgery).

Lives under builders/ rather than core/utils/ because every consumer is a
builder: core, run, potentials and gui never touch a LAMMPS data file
directly. Uses no ASE.
"""
import logging
import re
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

from ...core.utils.tokens import is_int_token

logger = logging.getLogger(__name__)

# LAMMPS file section markers
LAMMPS_SECTION_ATOMS = 'Atoms'


# LAMMPS atom style markers
LAMMPS_STYLE_ATOMIC = '# atomic'
LAMMPS_STYLE_CHARGE = '# charge'
LAMMPS_STYLE_MOLECULAR = '# molecular'


def _is_lammps_section_header(line: str) -> bool:
    """Detect a section header line while scanning an Atoms block."""
    if not line:
        return False
    first = line[0]
    if first == '#':
        return False
    if first.isdigit() or first in ['-', '+', '.']:
        return False
    return True


def _convert_atoms_style(
    filepath: Union[str, Path],
    source_style: str,
    target_style: str,
    transform_atom_fields
) -> None:
    """Convert Atoms section style in-place using a per-line transformation callback."""
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    in_atoms_section = False
    converted_lines = []

    for raw_line in lines:
        stripped = raw_line.strip()

        if stripped == f"{LAMMPS_SECTION_ATOMS} {source_style}":
            converted_lines.append(f"{LAMMPS_SECTION_ATOMS} {target_style}\n")
            in_atoms_section = True
            continue

        if in_atoms_section:
            if not stripped:
                converted_lines.append(raw_line)
                continue

            if _is_lammps_section_header(stripped):
                in_atoms_section = False
                converted_lines.append(raw_line)
                continue

            parts = stripped.split()
            transformed = transform_atom_fields(parts)
            if transformed is None:
                converted_lines.append(raw_line)
            else:
                converted_lines.append(f"{transformed}\n")
            continue

        converted_lines.append(raw_line)

    with open(filepath, 'w', encoding='utf-8') as f:
        f.writelines(converted_lines)


def atomic2charge(filepath: Union[str, Path]) -> None:
    """Convert a LAMMPS data file from atomic to charge format in-place.

    Modifies the "Atoms" section of a LAMMPS data file, changing the style
    from 'atomic' to 'charge' and inserting a zero charge field between
    atom type and position. No-op if the file is already in charge format.

    Args:
        filepath: Path to the LAMMPS data file to be modified.
    """
    def _to_charge(parts: List[str]) -> Optional[str]:
        if len(parts) < 5 or not is_int_token(parts[0]) or not is_int_token(parts[1]):
            return None
        return ' '.join([parts[0], parts[1], '0.0'] + parts[2:])

    _convert_atoms_style(filepath, LAMMPS_STYLE_ATOMIC, LAMMPS_STYLE_CHARGE, _to_charge)


def charge2atom(filepath: Union[str, Path]) -> None:
    """Convert a LAMMPS data file from charge to atomic format in-place.

    Modifies the "Atoms" section by switching header style from charge to
    atomic and removing the charge column. If the file is not in charge style,
    this function is a no-op.

    Args:
        filepath: Path to the LAMMPS data file to be modified.
    """
    def _to_atomic(parts: List[str]) -> Optional[str]:
        if len(parts) < 6 or not is_int_token(parts[0]) or not is_int_token(parts[1]):
            return None
        return ' '.join([parts[0], parts[1]] + parts[3:])

    _convert_atoms_style(filepath, LAMMPS_STYLE_CHARGE, LAMMPS_STYLE_ATOMIC, _to_atomic)


def atomic2molecular(filepath: Union[str, Path]) -> None:
    """Convert a LAMMPS data file from atomic to molecular format in-place.

    Modifies the "Atoms" section of a LAMMPS data file, changing the style
    from 'atomic' to 'molecular' and adding the required molecule ID and
    charge/dipole fields.

    Args:
        filepath: Path to the LAMMPS data file to be modified.
    """
    def _to_molecular(parts: List[str]) -> Optional[str]:
        if len(parts) < 5 or not is_int_token(parts[0]) or not is_int_token(parts[1]):
            return None
        # Preserve image flags (nx, ny, nz) and any trailing atom metadata.
        return ' '.join([parts[0], '0', parts[1]] + parts[2:])

    _convert_atoms_style(filepath, LAMMPS_STYLE_ATOMIC, LAMMPS_STYLE_MOLECULAR, _to_molecular)


def _atom_lines(lines: List[str]) -> Iterator[Tuple[int, List[str]]]:
    """``(index, fields)`` of every atom line in the ``Atoms`` section."""
    in_atoms = False
    for i, line in enumerate(lines):
        if LAMMPS_SECTION_ATOMS in line:
            in_atoms = True
            continue
        if not in_atoms or not line.strip():
            continue
        parts = line.split()
        if len(parts) >= 5 and parts[0].lstrip('-').isdigit():
            yield i, parts


def shift_atoms_to_z_zero(filename: Union[str, Path]) -> None:
    """Shift all atom z-coordinates so the minimum z is 0, and update the box bounds.

    Modifies the LAMMPS data file in-place. After this operation, the lowest
    atom z-coordinate will be 0.0, and zlo/zhi are updated accordingly.

    Args:
        filename: Path to the LAMMPS data file.
    """
    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    z_values: List[float] = []
    for _, parts in _atom_lines(lines):
        try:
            z_values.append(float(parts[4]))
        except ValueError:
            pass

    if not z_values:
        return

    z_min = min(z_values)
    if abs(z_min) < 1e-10:
        return  # Already at zero, nothing to do

    for i, parts in _atom_lines(lines):
        try:
            parts[4] = f"{float(parts[4]) - z_min:.15f}"
            lines[i] = '  '.join(parts) + '\n'
        except ValueError:
            pass
    for i, line in enumerate(lines):
        if 'zlo zhi' in line:
            zlo, zhi = map(float, line.split()[:2])
            lines[i] = f"      {zlo - z_min:.15f}      {zhi - z_min:.15f}  zlo zhi\n"

    with open(filename, 'w', encoding='utf-8') as f:
        f.writelines(lines)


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


def _atom_z_column(n_columns: int) -> int:
    """Index of the z column in an Atoms line of ``n_columns`` fields.

    atomic is ``id type x y z`` (5, or 8 with image flags); charge is
    ``id type q x y z`` (6, or 9 with image flags).
    """
    return 5 if n_columns in (6, 9) else 4


def atom_count_and_z_extent(path: Union[str, Path]) -> Tuple[int, float]:
    """Atom count in the ``Atoms`` section and ``max(z) - min(z)``.

    Handles ``atomic`` (``id type x y z``) and ``charge``
    (``id type q x y z``) styles: the last three numeric columns before any
    image flags are the coordinates, so the z column is the one found by
    :func:`_atom_z_column`.
    """
    n_atoms = 0
    z_values: List[float] = []
    for _, parts in _atom_lines(Path(path).read_text(encoding='utf-8').splitlines()):
        try:
            z_values.append(float(parts[_atom_z_column(len(parts))]))
        except ValueError:
            continue
        n_atoms += 1
    if not z_values:
        return 0, 0.0
    return n_atoms, max(z_values) - min(z_values)


def atoms_section_start(lines: List[str]) -> Optional[Tuple[int, str]]:
    """``(index of the first atom line, atom style)`` of a data file, or None without Atoms.

    The style is ``'charge'`` when the ``Atoms`` header comment says so, else ``'atomic'``.
    """
    for i, line in enumerate(lines):
        if re.match(r'^\s*Atoms\s*(#|$)', line):
            return i + 2, 'charge' if 'charge' in line.lower() else 'atomic'
    return None


def parse_lmp_atoms(
    lmp_path: Path,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Parse atom types and Cartesian positions from a LAMMPS data file.

    Supports both 'atomic' and 'charge' atom styles (auto-detected from the
    ``Atoms`` header comment).

    Returns:
        Tuple of (types, xs, ys, zs) numpy arrays, or None if no atoms found.
    """
    lines = lmp_path.read_text(encoding='utf-8').splitlines()

    section = atoms_section_start(lines)
    if section is None:
        return None
    atoms_start, atom_style = section

    types: List[int] = []
    xs: List[float] = []
    ys: List[float] = []
    zs: List[float] = []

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
            types.append(t)
            xs.append(x)
            ys.append(y)
            zs.append(z)
        except (ValueError, IndexError):
            break

    if not types:
        return None
    return np.array(types), np.array(xs), np.array(ys), np.array(zs)


def parse_cell_atoms_masses(content: str):
    """Parse a LAMMPS ``atomic``-style data file string.

    Returns:
        Tuple of (cell 3x3 list, atoms [(type, x, y, z)], masses {type: (mass, element)}).
        Atoms are returned in file order; the cell includes any xy/xz/yz tilt.
    """
    bounds = {}
    tilt = {'xy': 0.0, 'xz': 0.0, 'yz': 0.0}
    masses: Dict[int, tuple] = {}
    atoms = []
    section = None
    for raw in content.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.split('#', 1)[0].strip()
        if low.endswith(('xlo xhi', 'ylo yhi', 'zlo zhi')):
            parts = low.split()
            key = parts[2][0]  # 'x' | 'y' | 'z'
            bounds[f'{key}lo'] = float(parts[0])
            bounds[f'{key}hi'] = float(parts[1])
            continue
        if low.endswith('xy xz yz'):
            parts = low.split()
            tilt['xy'], tilt['xz'], tilt['yz'] = (float(parts[0]), float(parts[1]), float(parts[2]))
            continue
        if line in ('Masses', 'Atoms') or line.startswith('Atoms'):
            section = 'Masses' if line == 'Masses' else 'Atoms'
            continue
        if line in ('Velocities', 'Bonds', 'Angles'):
            section = None
            continue
        if section == 'Masses':
            parts = line.split()
            if parts[0].lstrip('-').isdigit():
                elem = line.split('#')[-1].strip().split()[0] if '#' in line else 'X'
                masses[int(parts[0])] = (float(parts[1]), elem)
        elif section == 'Atoms':
            parts = low.split()
            if len(parts) >= 5 and parts[0].lstrip('-').isdigit():
                atoms.append((int(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))

    lx = bounds['xhi'] - bounds['xlo']
    ly = bounds['yhi'] - bounds['ylo']
    lz = bounds['zhi'] - bounds['zlo']
    cell = [[lx, 0.0, 0.0], [tilt['xy'], ly, 0.0], [tilt['xz'], tilt['yz'], lz]]
    return cell, atoms, masses


def write_typed_atomic(output_path: Path, cell, positions, types,
                        masses: Dict[int, tuple]) -> None:
    """Write a LAMMPS ``atomic`` data file preserving explicit per-atom types.

    Args:
        output_path: Destination path.
        cell: 3x3 lower-triangular cell (rows are a, b, c vectors).
        positions: Nx3 atom coordinates.
        types: length-N per-atom integer type ids.
        masses: mapping type-id -> (mass, element) for the Masses section.
    """
    n_types = max(masses) if masses else max(types)
    lx, ly, lz = cell[0][0], cell[1][1], cell[2][2]
    xy, xz, yz = cell[1][0], cell[2][0], cell[2][1]
    lines = [
        "LAMMPS data file via FrictionSim2D (type-preserving orthogonalization)\n\n",
        f"{len(positions)} atoms\n",
        f"{n_types} atom types\n\n",
        f"0.0 {lx:.12f} xlo xhi\n",
        f"0.0 {ly:.12f} ylo yhi\n",
        f"0.0 {lz:.12f} zlo zhi\n",
    ]
    if any(abs(v) > 1e-10 for v in (xy, xz, yz)):
        lines.append(f"{xy:.12f} {xz:.12f} {yz:.12f} xy xz yz\n")
    lines.append("\nMasses\n\n")
    for t in range(1, n_types + 1):
        mass, elem = masses.get(t, (1.0, 'X'))
        lines.append(f"{t} {mass:.6f}  # {elem}\n")
    lines.append("\nAtoms # atomic\n\n")
    for i, (pos, t) in enumerate(zip(positions, types), start=1):
        lines.append(f"{i} {int(t)} {pos[0]:.12f} {pos[1]:.12f} {pos[2]:.12f}\n")
    output_path.write_text(''.join(lines), encoding='utf-8')


def snap_small_tilts(path: Path, tol: float = 0.05) -> None:
    """Drop a negligible xy/xz/yz tilt line so the box is treated as orthogonal.

    Near-hexagonal cells orthogonalize to a box with a sub-0.01 Å residual tilt
    (float non-commensurability). LAMMPS then refuses to stack such a box onto an
    orthogonal one ("cannot switch to restricted triclinic"), so we snap tiny
    tilts to zero (atom displacement over the box is far below tol).
    """
    lines = path.read_text(encoding='utf-8').splitlines(keepends=True)
    out = []
    for line in lines:
        low = line.split('#', 1)[0].strip()
        if low.endswith('xy xz yz'):
            parts = low.split()
            if all(abs(float(parts[i])) < tol for i in range(3)):
                continue  # drop the tilt line -> orthogonal box
        out.append(line)
    path.write_text(''.join(out), encoding='utf-8')


def write_mirror_bonds(filepath: Union[str, Path], lower_types: List[int],
                       upper_types: List[int], *, bond_type: int = 1,
                       tol: float = 0.1) -> int:
    """Bond every upper-layer atom to its mirror atom in the lower layer, in-place.

    The sheet stack's ``atom_bonds`` constraint ties the driven top layer to the
    layer below it. The two layers are stacked with no relative shift
    (``calculate_layer_shifts(use_pair_bonding=True)``): the upper layer is the
    lower one translated straight up, so each upper atom's mirror is the lower
    atom at the same in-plane position AND the same height within its layer. The
    height matters: in a multi-atom-thick sheet (e.g. 1H MoS2) two atoms of a
    layer can share an in-plane position, one above the other. Bonding by distance
    instead (``create_bonds many`` with a window around the layer spacing) also
    caught diagonal pairs in any sheet with sub-layers -- buckled or
    multi-atom-thick -- which then shared the mirror bonds' rest length.

    The pairs are matched in 3D -- the upper layer moved down by the difference
    of the two layers' median heights, the minimum image in x and y. A pair counts
    only if the matched positions are within ``tol`` and both atoms have the same
    mass. Every upper atom must have exactly one partner and every lower atom
    must be used once, or ``ValueError`` is raised and the file is left alone.
    The file must be ``Atoms # molecular`` (``atomic2molecular`` first). Writes
    the ``N bonds`` / ``M bond types`` header lines and a ``Bonds`` section
    (``id type lower upper``), replacing any earlier one.

    Returns:
        The number of bonds written.
    """
    from scipy.spatial import cKDTree  # pylint: disable=import-outside-toplevel

    path = Path(filepath)
    lines = path.read_text(encoding='utf-8').splitlines()
    # drop an earlier Bonds section and its header lines, so a rerun rewrites them
    if 'Bonds' in (l.strip() for l in lines):
        start = next(i for i, l in enumerate(lines) if l.strip() == 'Bonds')
        end = next((j for j in range(start + 1, len(lines))
                    if _is_lammps_section_header(lines[j].strip())), len(lines))
        lines = lines[:start] + lines[end:]
    lines = [l for l in lines if not re.match(r'\s*\d+\s+bond(s| types)\s*$', l)]

    header = next((i for i, l in enumerate(lines) if re.match(r'^\s*Atoms\s*(#|$)', l)), None)
    if header is None or 'molecular' not in lines[header]:
        raise ValueError(f"{path}: needs an 'Atoms # molecular' section")
    box: Dict[str, Tuple[float, float]] = {}
    for l in lines[:header]:
        m = re.match(r'\s*(\S+)\s+(\S+)\s+([xyz])lo\s+[xyz]hi', l)
        if m:
            box[m[3]] = (float(m[1]), float(m[2]))
    masses: Dict[int, float] = {}
    if 'Masses' in (l.strip() for l in lines):
        i = next(k for k, l in enumerate(lines) if l.strip() == 'Masses')
        for l in lines[i + 1:]:
            p = l.split('#', 1)[0].split()
            if not p:
                if masses:
                    break
                continue
            if not is_int_token(p[0]):
                break
            masses[int(p[0])] = float(p[1])
    ids, types, xyz = [], [], []
    for _, p in _atom_lines([l + '\n' for l in lines]):
        if len(p) < 6:
            continue
        ids.append(int(p[0]))
        types.append(int(p[2]))
        xyz.append((float(p[3]), float(p[4]), float(p[5])))
    ids_a, types_a, xyz_a = np.array(ids), np.array(types), np.array(xyz)
    lower = np.isin(types_a, lower_types)
    upper = np.isin(types_a, upper_types)
    if not lower.any() or not upper.any():
        raise ValueError(f"{path}: no atoms of types {lower_types} and/or {upper_types}")
    if lower.sum() != upper.sum():
        raise ValueError(f"{path}: {int(upper.sum())} upper atoms vs {int(lower.sum())} lower; "
                         "the bonded layers are not mirror copies")
    lx = box['x'][1] - box['x'][0]
    ly = box['y'][1] - box['y'][0]
    wrap = np.array([box['x'][0], box['y'][0]])
    pl = xyz_a[lower].copy()
    pu = xyz_a[upper].copy()
    pu[:, 2] -= np.median(pu[:, 2]) - np.median(pl[:, 2])     # translate the copy down
    for p in (pl, pu):
        p[:, :2] = (p[:, :2] - wrap) % [lx, ly]
        # clip to [0, L): a coordinate equal to L after the modulo is outside the boxsize
        p[:, :2] = np.minimum(p[:, :2], np.nextafter([lx, ly], 0))
    zmin = min(pl[:, 2].min(), pu[:, 2].min())
    pl[:, 2] -= zmin
    pu[:, 2] -= zmin
    lz = max(pl[:, 2].max(), pu[:, 2].max()) + 10.0 * (tol + 1.0)   # no z periodicity
    dist, j = cKDTree(pl, boxsize=[lx, ly, lz]).query(pu)
    if np.any(dist > tol):
        raise ValueError(f"{path}: {int((dist > tol).sum())} upper atoms have no lower atom "
                         f"within {tol} A of the same place in the layer (worst "
                         f"{dist.max():.3f} A); the bonded layers are not translated copies")
    if len(set(j.tolist())) != len(j):
        raise ValueError(f"{path}: the upper-lower mirror pairing is not one-to-one")
    low_ids, low_types = ids_a[lower][j], types_a[lower][j]
    up_ids, up_types = ids_a[upper], types_a[upper]
    if masses:
        bad = [(int(a), int(b)) for a, b in zip(low_types, up_types)
               if abs(masses.get(int(a), 0.0) - masses.get(int(b), 0.0)) > 1e-6]
        if bad:
            raise ValueError(f"{path}: {len(bad)} mirror pairs join different elements "
                             f"(type pairs {sorted(set(bad))[:5]})")

    n = len(up_ids)
    out = []
    for l in lines:
        out.append(l)
        if re.match(r'\s*\d+\s+atoms\s*$', l):
            out.append(f'{n} bonds')
        elif re.match(r'\s*\d+\s+atom types\s*$', l):
            out.append(f'{bond_type} bond types')
    while out and not out[-1].strip():
        out.pop()
    out += ['', 'Bonds', '']
    out += [f'{k} {bond_type} {a} {b}' for k, (a, b) in
            enumerate(zip(low_ids.tolist(), up_ids.tolist()), start=1)]
    path.write_text('\n'.join(out) + '\n', encoding='utf-8')
    logger.info("%s: %d mirror bonds between types %s and %s", path.name, n,
                lower_types, upper_types)
    return n
