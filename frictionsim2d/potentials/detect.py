"""The LAMMPS pair style a potential file implies, read from the file itself.

A config no longer has to say ``pot_type``: the file decides, in this order.

1. A header line ``# pair_style: <style>`` (written by
   :mod:`frictionsim2d.potentials.kim_sw_mx2`), or a comment saying the file
   ``uses sw/mod``.
2. The entry format: a Stillinger-Weber entry carrying an angle-table name is
   ``sw/angle/table``; a Tersoff entry's parameter count tells ``tersoff``
   from ``tersoff/mod``.
3. The folder or extension (:func:`~frictionsim2d.potentials.utils.resolve_pot_type`).
4. For a plain SW file: ``sw/mod`` when one triplet has to cover angles far
   from its equilibrium angle in the material itself
   (:func:`sw_angle_conflict`). LAMMPS ``sw/mod`` reads the same file and
   switches those angles off; plain ``sw`` penalises them and the sheet
   distorts (Jiang's lumped TMD files). A file that gives each sublayer its
   own type (``S1``/``S2``) never needs it.

:func:`companion_files` names the other files a potential reads (the angle
table of an ``sw/angle/table`` file), which a run must carry along.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

#: An element label in a potential file: ``Mo``, ``S``, ``S1``.
_LABEL = re.compile(r'^([A-Z][a-z]?)(\d*)$')
_HEADER = re.compile(r'^\s*#\s*pair_style\s*:\s*(\S+)', re.IGNORECASE | re.MULTILINE)
_USES_MOD = re.compile(r'uses\s+(?:pair_style\s+)?sw/mod\b', re.IGNORECASE)

#: Off-window three-body energy (eV/atom, at the built structure) above which a
#: plain SW file is run as sw/mod. The library splits cleanly around it: the
#: files that fail under plain sw score 1.7-3.4, every sound one 0.14 or less.
SW_MOD_THRESHOLD = 0.5
#: |cos - cos0| beyond which sw/mod (maxdelcs default 0.25) switches a term off.
SW_MOD_WINDOW = 0.25

#: Numbers per entry (after the three element labels).
SW_NUMBERS = 11
TERSOFF_NUMBERS = {14: 'tersoff', 17: 'tersoff/mod'}


@dataclass(frozen=True)
class Detected:
    """A potential file's pair style, how it was decided, and why."""
    pot_type: str
    route: str          # 'header' | 'format' | 'directory' | 'extension' | 'structure'
    reason: str
    companions: Tuple[Path, ...] = field(default=())


def _comments(text: str) -> str:
    return '\n'.join(line for line in text.splitlines() if line.lstrip().startswith('#'))


def entries(path: PathLike) -> Iterator[Tuple[Tuple[str, ...], List[str]]]:
    """``(labels, fields)`` per entry of a three-label potential file (SW,
    Tersoff, ...): an entry is three element labels and every token after
    them up to the next three labels, across lines."""
    tokens: List[str] = []
    for line in Path(path).read_text(encoding='utf-8', errors='replace').splitlines():
        tokens += line.split('#', 1)[0].split()
    i = 0
    while i < len(tokens):
        if i + 2 < len(tokens) and all(_LABEL.match(t) for t in tokens[i:i + 3]):
            j = i + 3
            while j < len(tokens) and not (
                    j + 2 < len(tokens) and all(_LABEL.match(t) for t in tokens[j:j + 3])):
                j += 1
            yield tuple(tokens[i:i + 3]), tokens[i + 3:j]
            i = j
        else:
            i += 1


def _numbers(fields: List[str]) -> int:
    count = 0
    for token in fields:
        try:
            float(token)
        except ValueError:
            break
        count += 1
    return count


def companion_files(path: PathLike, pot_type: str) -> Tuple[Path, ...]:
    """The other files ``path`` makes LAMMPS read, resolved next to it.

    ``sw/angle/table``: each entry names its table file; ``meam``: the
    library a parameter file belongs with (:func:`meam_files`). Raises
    ``FileNotFoundError`` when one is missing.
    """
    path = Path(path)
    if pot_type == 'meam':
        library, param = meam_files(path)
        return (library,) if param is not None else ()
    if pot_type != 'sw/angle/table':
        return ()
    names = []
    for _labels, fields in entries(path):
        if len(fields) > SW_NUMBERS and fields[SW_NUMBERS] not in names:
            names.append(fields[SW_NUMBERS])
    found = []
    for name in names:
        candidate = path.parent / name
        if not candidate.is_file():
            raise FileNotFoundError(
                f"{path.name} reads the angle table {name}, which is not next to it "
                f"({path.parent}).")
        found.append(candidate)
    return tuple(found)


_MEAM_ELEMENT = re.compile(r"^\s*'([A-Z][a-z]?)'")


def meam_library_elements(path: PathLike) -> List[str]:
    """The elements a MEAM library file defines (its quoted ``'El'`` lines)."""
    text = Path(path).read_text(encoding='utf-8', errors='replace')
    return [m.group(1) for m in map(_MEAM_ELEMENT.match, text.splitlines()) if m]


def meam_files(path: PathLike) -> Tuple[Path, Optional[Path]]:
    """``(library, parameter file or None)`` for a MEAM ``pot_path``.

    ``pot_path`` may be the library itself (no parameter file: LAMMPS's
    ``NULL``) or a parameter file, whose library is ``library.meam`` next to
    it -- else the one other ``.meam`` there that defines elements.

    Raises:
        FileNotFoundError: a parameter file with no library beside it.
    """
    path = Path(path)
    if meam_library_elements(path):
        return path, None
    candidates = [path.parent / 'library.meam'] if (path.parent / 'library.meam').is_file() else [
        p for p in sorted(path.parent.glob('*.meam'))
        if p != path and meam_library_elements(p)]
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"{path.name} is a MEAM parameter file; LAMMPS also needs the MEAM library it "
            f"goes with. Put it next to it as library.meam ({path.parent}).")
    return candidates[0], path


_TABLE_COPIES: Dict[str, str] = {}


def with_absolute_tables(path: PathLike) -> str:
    """``path``, or for a potential that names angle tables a copy of it that
    names them by absolute path (in a temporary directory kept for the life
    of the process).

    LAMMPS opens such a table relative to the working directory, not to the
    potential file, so a run started anywhere else would not find it.
    """
    path = Path(str(path).strip('"'))
    if path.suffix.lower() != '.sw' or not path.is_file():
        return str(path)
    key = str(path.resolve())
    if key not in _TABLE_COPIES:
        tables = companion_files(path, 'sw/angle/table')
        if not tables:
            _TABLE_COPIES[key] = str(path)
        else:
            import atexit  # pylint: disable=import-outside-toplevel
            import shutil  # pylint: disable=import-outside-toplevel
            import tempfile  # pylint: disable=import-outside-toplevel
            tmp = Path(tempfile.mkdtemp(prefix='fs2d_tables_'))
            atexit.register(shutil.rmtree, tmp, ignore_errors=True)
            copy = tmp / path.name
            copy.write_text(retarget_tables(path.read_text(encoding='utf-8'), {
                t.name: str(t.resolve()) for t in tables}), encoding='utf-8')
            _TABLE_COPIES[key] = str(copy)
    return _TABLE_COPIES[key]


def retarget_tables(text: str, refs: Dict[str, str]) -> str:
    """``text`` (a potential file) with each table name ``refs`` maps replaced."""
    for name, ref in refs.items():
        text = re.sub(rf'(?<=\s){re.escape(name)}(?=\s)', ref.replace('\\', '/'), text)
    return text


def sw_angle_conflict(sw_path: PathLike, cif_path: PathLike
                      ) -> Tuple[float, Dict[Tuple[str, str, str], Tuple[float, float]]]:
    """How badly plain ``sw`` fits ``sw_path`` to the material in ``cif_path``.

    Returns the three-body energy (eV/atom) of the angles ``sw/mod`` would
    switch off, and for each triplet that has them ``(worst cos, cos0)``.
    Only files with one type per element are checked; sublattice-typed files
    score 0.
    """
    import numpy as np  # pylint: disable=import-outside-toplevel
    from ase.io import read  # pylint: disable=import-outside-toplevel
    from ase.neighborlist import neighbor_list  # pylint: disable=import-outside-toplevel

    params: Dict[Tuple[str, str, str], List[float]] = {}
    for labels, fields in entries(sw_path):
        if _numbers(fields) < SW_NUMBERS:
            continue
        if any(_LABEL.match(label).group(2) for label in labels):
            return 0.0, {}                      # sublattice types: one angle per triplet
        params[labels] = [float(v) for v in fields[:SW_NUMBERS]]
    atoms = read(str(cif_path))
    sym = atoms.get_chemical_symbols()
    pair = {(a, b): v for (a, b, c), v in params.items() if b == c}
    if not pair or len(atoms) == 0:
        return 0.0, {}
    cut = max(v[1] * v[2] for v in pair.values())
    first, second, vec = neighbor_list('ijD', atoms, cut)
    near: Dict[int, list] = {}
    for i, j, d in zip(first, second, vec):
        p = pair.get((sym[i], sym[j]))
        if p is None:
            continue
        r = float(np.linalg.norm(d))
        if r < p[1] * p[2]:
            near.setdefault(i, []).append(
                (j, d, r, np.exp(p[4] * p[1] / (r - p[1] * p[2]))))
    energy = 0.0
    worst: Dict[Tuple[str, str, str], Tuple[float, float]] = {}
    for i, legs in near.items():
        for (j, dj, rj, fj), (k, dk, rk, fk) in combinations(legs, 2):
            p = params.get((sym[i], sym[j], sym[k]))
            if p is None or p[0] * p[3] == 0.0:
                continue
            cos = float(np.dot(dj, dk) / (rj * rk))
            off = abs(cos - p[5])
            if off > SW_MOD_WINDOW:
                energy += p[0] * p[3] * (cos - p[5]) ** 2 * fj * fk
                key = (sym[i], sym[j], sym[k])
                if off > abs(worst.get(key, (p[5], p[5]))[0] - p[5]):
                    worst[key] = (cos, p[5])
    return energy / len(atoms), worst


def _degrees(cos: float) -> float:
    import math  # pylint: disable=import-outside-toplevel
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def detect_pot_type(path: PathLike, cif_path: Optional[PathLike] = None) -> Detected:
    """The pair style ``path`` implies (see the module docstring).

    Args:
        path: The potential file.
        cif_path: The material's structure; needed to tell ``sw`` from
            ``sw/mod`` for a plain SW file. Without it such a file is ``sw``.

    Raises:
        PotentialTypeError: nothing decides it (from ``resolve_pot_type``).
    """
    # pylint: disable-next=import-outside-toplevel,cyclic-import
    from .utils import EXTENSION_MAP, resolve_pot_type
    path = Path(path)
    text = path.read_text(encoding='utf-8', errors='replace') if path.is_file() else ''
    comments = _comments(text)
    header = _HEADER.search(comments)
    if header:
        style = header.group(1).lower()
        return Detected(style, 'header', f"{path.name} says pair_style: {style}",
                        companion_files(path, style))
    suffix = path.suffix.lower()
    name = path.name.lower()
    if (suffix == '.sw' or path.parent.name.lower() == 'sw') and (
            not path.is_file() or not any(entries(path))):
        return Detected('sw', 'extension', f"{path.name}: .sw name, no entries to read")
    if suffix == '.sw' or path.parent.name.lower() == 'sw':
        widths = {_numbers(fields) for _l, fields in entries(path)}
        if any(len(fields) > SW_NUMBERS and not _is_number(fields[SW_NUMBERS])
               for _l, fields in entries(path)):
            return Detected('sw/angle/table', 'format',
                            f"{path.name}: entries name an angle table",
                            companion_files(path, 'sw/angle/table'))
        if _USES_MOD.search(comments):
            return Detected('sw/mod', 'header', f"{path.name} says it uses sw/mod")
        if widths and widths != {SW_NUMBERS}:
            logger.debug("%s: SW entry widths %s", path, sorted(widths))
        if cif_path is not None:
            try:
                score, worst = sw_angle_conflict(path, cif_path)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                # An unreadable structure leaves only the file itself to go on.
                logger.debug("%s: structure test skipped (%s)", path, exc)
                score, worst = 0.0, {}
            if score > SW_MOD_THRESHOLD:
                (i, j, k), (cos, cos0) = max(worst.items(),
                                             key=lambda kv: abs(kv[1][0] - kv[1][1]))
                return Detected(
                    'sw/mod', 'structure',
                    f"{path.name}: in {Path(cif_path).stem} the {i}-centred {j} {k} term covers "
                    f"{_degrees(cos):.0f} deg as well as its {_degrees(cos0):.0f} deg "
                    f"({score:.2f} eV/atom under plain sw), so it needs sw/mod")
            return Detected('sw', 'format', f"{path.name}: Stillinger-Weber entries")
        return Detected('sw', 'format', f"{path.name}: Stillinger-Weber entries")
    if path.is_file() and (suffix == '.tersoff'
                           or (path.parent.name.lower() == 'tersoff' and suffix != '.modc')):
        widths = {_numbers(fields) for _l, fields in entries(path)}
        if len(widths) == 1 and next(iter(widths)) in TERSOFF_NUMBERS:
            style = TERSOFF_NUMBERS[next(iter(widths))]
            return Detected(style, 'format',
                            f"{path.name}: {next(iter(widths))} parameters per entry")
    if suffix == '.modc':
        return Detected('tersoff/mod/c', 'extension', f"{path.name}: .modc")
    if '.reax' in name or name.startswith('ffield'):
        return Detected('reaxff', 'format', f"{path.name}: a ReaxFF force field")
    if name.endswith('.bop.table'):
        return Detected('bop', 'extension', f"{path.name}: .bop.table")
    if suffix in EXTENSION_MAP:
        # The extension names the style more narrowly than a folder can
        # (rebo/MoS.rebomos is rebomos).
        return Detected(EXTENSION_MAP[suffix], 'extension', f"{path.name}: {suffix}")
    resolved = resolve_pot_type(str(path))
    return Detected(resolved.pot_type, resolved.route,
                    f"{path.name}: {resolved.route}")


def _is_number(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True
