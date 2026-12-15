"""Sweep expansion, material preflight, and build counting."""
# pylint: disable=cyclic-import
# The builder selectors live in simulate.py, which imports this module;
# _builder_cls_for_count imports them lazily, and pylint reports the cycle
# on whichever module it analyses first, so the disable sits here.
from dataclasses import dataclass, field as dataclass_field
import itertools
import logging
import re
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import TypeAdapter, ValidationError

from .placeholders import (
    TEMPLATE_MARKERS,
    has_template_marker,
    substitute_materials,
)
from ..core.config import fill_material_names
from ..core.utils.paths import find_existing
from .naming import (
    AFM_LIKE_MODELS,
    LAMMPS_LOOP_PARAMS,
    SHEET_LIKE_MODELS,
    _flake_section,
    _numbered_keys,
    loopability,
    output_dir_for,
    primary_sheet,
)

logger = logging.getLogger(__name__)


def _as_float_list(value: Any) -> List[float]:
    """``value`` as a list of floats (None -> empty, scalar -> one element)."""
    if value is None:
        return []
    if isinstance(value, list):
        return [float(v) for v in value]
    return [float(value)]


def _is_ascending(values: List[float]) -> bool:
    """True when ``values`` never decreases."""
    return all(values[i] <= values[i + 1] for i in range(len(values) - 1))


def _is_subsequence(subseq: List[float], seq: List[float], tol: float = 1.0e-12) -> bool:
    """True when ``subseq`` appears in ``seq`` in order (within ``tol``)."""
    if not subseq:
        return True
    idx = 0
    for value in seq:
        if abs(value - subseq[idx]) <= tol:
            idx += 1
            if idx == len(subseq):
                return True
    return False


def _validate_runtime_sweep_ordering(general_cfg: Dict[str, Any]) -> None:
    """Validate sweep ordering in runtime path (CLI/script flow)."""
    for field_name in ('force', 'pressure', 'scan_angle', 'scan_angle_force'):
        values = _as_float_list(general_cfg.get(field_name))
        if len(values) > 1 and not _is_ascending(values):
            raise ValueError(f"{field_name} must be in ascending order")

    selector = _as_float_list(general_cfg.get('scan_angle_force'))
    if len(selector) <= 1:
        return

    force_values = _as_float_list(general_cfg.get('force'))
    pressure_values = _as_float_list(general_cfg.get('pressure'))
    target_field = 'force' if force_values else 'pressure'
    target_values = force_values if force_values else pressure_values

    if not target_values:
        raise ValueError("scan_angle_force list requires force or pressure values")

    if not _is_subsequence(selector, target_values):
        raise ValueError(
            f"scan_angle_force must follow the same order as {target_field} values"
        )


def read_material_entries(path: Union[str, Path],
                          base_dir: Optional[Union[str, Path]] = None
                          ) -> List[Tuple[str, ...]]:
    """Read a material list file as ordered entries -- singles or pairs.

    Blank lines, whitespace and ``#`` comments (whole-line or trailing) are
    ignored. A comma-separated line is several single materials
    (``'MoS2, WS2'`` -> ``('MoS2',), ('WS2',)``); a ``'+'`` line is one ordered
    pair (``'h-MoS2 + h-WS2'`` -> ``('h-MoS2', 'h-WS2')``), whose order is never
    normalised. Duplicates dedupe in order; a duplicated pair also warns.

    Args:
        path: Path to the list file.
        base_dir: Directory to resolve a relative ``path`` against.

    Raises:
        FileNotFoundError: If the file does not exist.
        OSError: If the file cannot be read.
        ValueError: If a line mixes ',' and '+', or a '+' line does not name
            exactly two materials.
    """
    found = find_existing(str(path), base_dir)
    if found is None:
        raise FileNotFoundError(f"Material list file '{path}' not found.")

    entries: List[Tuple[str, ...]] = []
    seen = set()
    for raw_line in found.read_text(encoding='utf-8').splitlines():
        line = raw_line.split('#', 1)[0].strip()
        if not line:
            continue

        if '+' in line:
            if ',' in line:
                raise ValueError(
                    f"Material list line '{line}' mixes ',' and '+': a pair "
                    "line ('mat1 + mat2') cannot also list comma-separated "
                    "materials."
                )
            members = tuple(m.strip() for m in line.split('+'))
            if not all(members):
                raise ValueError(
                    f"Material list line '{line}' has an empty member around '+'."
                )
            if len(members) != 2:
                raise ValueError(
                    f"Material list line '{line}' names {len(members)} materials; "
                    "an ordered pair needs exactly 2, e.g. 'mat1 + mat2'."
                )
            if members in seen:
                logger.warning("Duplicate material pair '%s' ignored.",
                               ' + '.join(members))
                continue
            seen.add(members)
            entries.append(members)
            continue

        for raw_name in line.split(','):
            name = raw_name.strip()
            if not name:
                continue
            single = (name,)
            if single in seen:
                continue
            seen.add(single)
            entries.append(single)

    return entries


def read_material_list(path: Union[str, Path],
                       base_dir: Optional[Union[str, Path]] = None) -> List[str]:
    """Read a material list file of single materials only.

    Raises:
        FileNotFoundError: If the file does not exist.
        OSError: If the file cannot be read.
        ValueError: If the file contains a ``'+'`` pair line.
    """
    entries = read_material_entries(path, base_dir)
    pairs = [e for e in entries if len(e) != 1]
    if pairs:
        raise ValueError(
            f"Material list '{path}' contains an ordered pair "
            f"('{' + '.join(pairs[0])}'), which read_material_list does not "
            "support -- use read_material_entries for a two-sheet sweep."
        )
    return [m for e in entries for m in (e if len(e) == 1 else ())]


@dataclass
class MaterialPreflight:
    """Which materials in a sweep can actually be built.

    ``usable``/``skipped`` hold plain material names for
    :func:`preflight_materials`, or ordered ``(mat1, mat2)`` pairs for
    :func:`preflight_material_pairs` -- both share this result type and
    ``summary()`` rendering.
    """

    usable: List[Any] = dataclass_field(default_factory=list)
    skipped: List[Tuple[Any, str]] = dataclass_field(default_factory=list)

    def summary(self) -> str:
        """One line: how many resolved and, if any, which were skipped and why."""
        if not self.skipped:
            return f"{len(self.usable)} material(s) resolved"
        detail = "; ".join(f"{mat} ({reason})" for mat, reason in self.skipped)
        return (
            f"{len(self.usable)} material(s) resolved, "
            f"{len(self.skipped)} skipped: {detail}"
        )


def preflight_materials(materials: List[str],
                        section_config: Dict[str, Any],
                        base_dir: Optional[Union[str, Path]] = None) -> MaterialPreflight:
    """Check which materials have the files their config template refers to.

    A missing CIF used to surface only part-way through a build, after other
    materials had already been generated. Resolving up front means one clear
    warning instead of a late crash, and the rest of the sweep still runs.

    Args:
        materials: Candidate material names.
        section_config: The config section holding the ``{mat}`` templates
            (``cif_path``, ``pot_path``).
        base_dir: Directory to resolve relative paths against.

    Returns:
        The usable materials and the reason each skipped one was dropped.
    """
    result = MaterialPreflight()
    for mat in materials:
        missing = []
        for key in ('cif_path', 'pot_path'):
            template = section_config.get(key)
            if not isinstance(template, str) or not template:
                continue
            candidate = substitute_materials(template, mat)
            if find_existing(candidate, base_dir) is None:
                missing.append(f"{key}={candidate}")
        if missing:
            result.skipped.append((mat, "missing " + ", ".join(missing)))
        else:
            result.usable.append(mat)
    return result


def preflight_material_pairs(entries: List[Tuple[str, str]],
                             primary_section: Dict[str, Any],
                             second_section: Dict[str, Any],
                             base_dir: Optional[Union[str, Path]] = None
                             ) -> MaterialPreflight:
    """Check which ordered material pairs have both sheets' files on disk.

    The pair analogue of :func:`preflight_materials`: member 1 (``mat1``) is
    checked against the primary section's ``cif_path``/``pot_path``
    templates, member 2 (``mat2``) against ``second_section``'s -- a pair is
    usable only when both sides resolve, since a hetero build needs both
    sheets.

    Args:
        entries: Ordered 2-tuples, e.g. from :func:`read_material_entries`.
        primary_section: The ``[2D]``/``[2D-1]`` config section, checked
            against ``mat1``.
        second_section: The ``[2D-2]`` config section, checked against
            ``mat2``.
        base_dir: Directory to resolve relative paths against.

    Returns:
        The usable pairs and the reason each skipped one was dropped.
    """
    result = MaterialPreflight()
    for mat1, mat2 in entries:
        missing = []
        for label, section, key in (
            ('2D-1', primary_section, 'cif_path'),
            ('2D-1', primary_section, 'pot_path'),
            ('2D-2', second_section, 'cif_path'),
            ('2D-2', second_section, 'pot_path'),
        ):
            template = (section or {}).get(key)
            if not isinstance(template, str) or not template:
                continue
            candidate = substitute_materials(template, mat1, mat2)
            if find_existing(candidate, base_dir) is None:
                missing.append(f"[{label}] {key}={candidate}")
        if missing:
            result.skipped.append((f"{mat1} + {mat2}", "missing " + ", ".join(missing)))
        else:
            result.usable.append((mat1, mat2))
    return result


#: The placeholders each sheet of an ordered pair may template on. The primary
#: sheet accepts both spellings of the first material: ``{mat}`` predates the
#: pair form and substitutes identically to ``{mat1}`` (see
#: :func:`substitute_materials`), so a single-material config that later gains
#: a second sheet keeps sweeping without being rewritten.
PRIMARY_PAIR_MARKERS = ('{mat}', '{mat1}')
SECOND_PAIR_MARKERS = ('{mat2}',)


def _section_markers(section: Optional[Dict[str, Any]]) -> Tuple[str, ...]:
    """Every placeholder a sheet section templates on, in TEMPLATE_MARKERS order.

    Drawn from the shared marker vocabulary rather than matched literally, so
    this cannot drift from what :func:`substitute_materials` actually replaces.

    ``materials_list`` is excluded because it names the file that *drives* the
    sweep rather than a value the sweep fills in -- a placeholder there would
    never be substituted, so it must not count as templating.
    """
    values = [value for key, value in (section or {}).items()
              if key != 'materials_list']
    return tuple(marker for marker in TEMPLATE_MARKERS
                 if any(isinstance(value, str) and marker in value
                        for value in values))


def _pair_template_fault(section: Optional[Dict[str, Any]],
                         accepted: Tuple[str, ...],
                         canonical: str,
                         pinned: str) -> Optional[str]:
    """Why this sheet cannot take its member of an ordered pair, or None.

    Two faults: no marker at all (the sheet is pinned to its literal value for
    every member), or a marker naming the other sheet's material (both sheets
    would build one material). Markers are checked per key, so a stray wrong
    marker is a fault even when the right one is also present.
    """
    found = _section_markers(section)
    wrong = [marker for marker in found if marker not in accepted]
    if wrong:
        return (
            f"templates on {', '.join(repr(marker) for marker in wrong)}, "
            "which names the other sheet's material, so both sheets would "
            f"build the same one. Use '{canonical}' in its mat, cif_path and "
            "pot_path"
        )
    if not found:
        return (
            f"holds no material template, so {pinned}. Write '{canonical}' "
            "into its mat, cif_path and pot_path"
        )
    return None


def resolve_lj_override_file(section: Dict[str, Any],
                             base_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Merge a shared LJ-override table into an ``[lj_override]`` section.

    ``file`` names a table of ``pair  epsilon  sigma`` rows (comma or whitespace
    separated, ``#`` comments allowed) covering a whole material sweep; pairs
    whose elements are absent from a run are unused. Inline keys win over the
    file. The ``'file'`` key is dropped either way, and a missing or unreadable
    file is skipped with a warning.
    """
    result = dict(section)
    file_path = result.pop('file', None)
    if not file_path:
        return result

    found = find_existing(str(file_path), base_dir)
    if found is None:
        logger.warning("LJ override file '%s' not found; ignoring.", file_path)
        return result

    try:
        text = found.read_text(encoding='utf-8')
    except OSError as exc:
        logger.warning("LJ override file '%s' could not be read (%s); ignoring.",
                       file_path, exc)
        return result

    for raw_line in text.splitlines():
        line = raw_line.split('#', 1)[0].strip()
        if not line:
            continue
        tokens = [tok for tok in re.split(r'[\s,]+', line) if tok]
        if len(tokens) != 3:
            continue
        pair_key, epsilon, sigma = tokens
        try:
            values = [float(epsilon), float(sigma)]
        except ValueError:
            continue
        # Inline wins: only fill in a pair the section did not already name.
        result.setdefault(pair_key, values)

    return result


def _resolve_lj_override_files(configs: List[Dict[str, Any]],
                               base_dir: Optional[Union[str, Path]]) -> List[Dict[str, Any]]:
    """Apply `resolve_lj_override_file` to every config's [lj_override]."""
    for config in configs:
        section = config.get('lj_override')
        if isinstance(section, dict):
            config['lj_override'] = resolve_lj_override_file(section, base_dir)
    return configs


def potential_sweep_conflict(config: Dict[str, Any]) -> Optional[str]:
    """Why a ``pot_path`` list in this config cannot be swept, or None.

    One run per potential works for a single homogeneous sheet only: a list
    on a second material, a flake or a tip/substrate, or a sheet list next to
    a second material or a flake, is refused.
    """
    listed = [section for section, values in config.items()
              if isinstance(values, dict) and isinstance(values.get('pot_path'), list)]
    if not listed:
        return None
    primary = '2D' if '2D' in config else next(
        (k for k in _numbered_keys(config, '2D-')), None)
    second = [k for k in config if k.startswith('2D-') and k != primary]
    flake = [k for k in config if k.lower() == 'flake' or k.lower().startswith('flake-')]
    if primary in listed and (second or flake):
        return ("a list of potential files sweeps a single homogeneous sheet only; "
                f"this config also has [{(second or flake)[0]}]. Give one file, "
                "or write one config per potential")
    others = [s for s in listed if s != primary]
    if others:
        return (f"a list of potential files is a sweep only on the sheet; "
                f"[{others[0]}] pot_path must name one file")
    return None


def expand_config_sweeps(base_config: Dict[str, Any],
                         base_dir: Optional[Union[str, Path]] = None,
                         notes: Optional[List[str]] = None,
                         model: Optional[str] = None) -> List[Dict[str, Any]]:
    """Expand config with material lists and parameter sweeps.

    Args:
        base_config: Raw config mapping.
        base_dir: Directory to resolve relative material-list and component
            paths against (default: the current working directory).
        notes: Optional list to collect informational messages about expansion
            decisions (e.g., when a materials_list file is ignored).
        model: Simulation model. When given, a sweep whose members would build
            into one output directory is rejected.

    Raises:
        ValueError: If a material list was given but none of its materials can
            be resolved, or (with ``model``) if swept values collide on one
            output directory. The message names the colliding parameter.
    """
    sweep_params = {}
    # A blank component mat is its CIF stem; naming below reads the raw dict.
    base_config = fill_material_names(base_config)

    # The primary sheet key: plain '2D', else the first numbered '2D-N'.
    if '2D' in base_config:
        primary_key: Optional[str] = '2D'
    else:
        numbered = _numbered_keys(base_config, '2D-')
        primary_key = numbered[0] if numbered else None

    has_second_sheet = '2D-2' in base_config

    def resolve_material_entries(section_config: Dict[str, Any]) -> List[Tuple[str, ...]]:
        if 'materials_list' not in section_config:
            return []

        mat_list_path = section_config.get('materials_list', '')
        if not isinstance(mat_list_path, str) or not mat_list_path.endswith(".txt"):
            if mat_list_path and notes is not None:
                # Literally '[2D]', even when the primary section is numbered:
                # MainWindow._validate (frictionsim2d/gui/app.py) filters expansion
                # notes on this exact prefix.
                notes.append(
                    f"[2D] materials_list: '{mat_list_path}' is not a .txt file, "
                    f"so no material sweep was expanded.")
            return []

        try:
            entries = read_material_entries(mat_list_path, base_dir)
        except (FileNotFoundError, OSError) as exc:
            logger.warning("%s", exc)
            if notes is not None:
                notes.append(
                    f"[2D] materials_list: '{mat_list_path}' could not be read "
                    f"({exc}), so no material sweep was expanded.")
            return []

        # Each sheet of a pair must template on its OWN marker. A section with
        # the wrong marker, or none, still expands and still lands in a
        # directory named after the pair the list asked for, while building
        # something else. Nothing downstream catches that: the substituted
        # paths exist, so the preflight below is happy and validation is
        # clean. A config-level property, so it is decided once here rather
        # than per entry.
        pair_faults = [
            (label, _pair_template_fault(section, accepted, canonical, pinned))
            for label, section, accepted, canonical, pinned in (
                (primary_key, section_config, PRIMARY_PAIR_MARKERS, '{mat1}',
                 'every run would build the same first material'),
                ('2D-2', base_config.get('2D-2'), SECOND_PAIR_MARKERS, '{mat2}',
                 'every run would build the same second material'),
            )
        ]

        single_fault = _pair_template_fault(
            section_config, PRIMARY_PAIR_MARKERS, '{mat}',
            'every run would build the same material')

        for entry in entries:
            is_pair = len(entry) == 2
            if not is_pair and not has_second_sheet and single_fault is not None:
                raise ValueError(
                    f"[{primary_key}] materials_list '{mat_list_path}' lists "
                    f"'{entry[0]}', but the [{primary_key}] section {single_fault}."
                )
            if is_pair and not has_second_sheet:
                raise ValueError(
                    f"Material list '{mat_list_path}' line "
                    f"'{' + '.join(entry)}' names an ordered pair, but this "
                    "config has no [2D-2] section to hold the second material."
                )
            if not is_pair and has_second_sheet:
                raise ValueError(
                    f"Material list '{mat_list_path}' line '{entry[0]}' names "
                    "a single material, but this config has a [2D-2] section "
                    "and expects ordered pairs ('mat1 + mat2')."
                )
            if is_pair:
                for label, fault in pair_faults:
                    if fault is not None:
                        raise ValueError(
                            f"Material list '{mat_list_path}' line "
                            f"'{' + '.join(entry)}' names an ordered pair, but "
                            f"the [{label}] section {fault}."
                        )

        if has_second_sheet:
            preflight = preflight_material_pairs(
                entries, section_config, base_config.get('2D-2', {}), base_dir)
        else:
            preflight = preflight_materials(
                [e[0] for e in entries], section_config, base_dir)
            preflight = MaterialPreflight(
                usable=[(mat,) for mat in preflight.usable],
                skipped=preflight.skipped,
            )

        if preflight.skipped:
            logger.warning(
                "Material list %s: %s", mat_list_path, preflight.summary()
            )
        if entries and not preflight.usable:
            raise ValueError(
                f"None of the {len(entries)} materials in '{mat_list_path}' could "
                f"be resolved. {preflight.summary()}"
            )
        return preflight.usable

    def expand_mat_template(section_config: Dict[str, Any], mat1: str,
                            mat2: Optional[str] = None) -> Dict[str, Any]:
        expanded = {}
        for key, val in section_config.items():
            if key == 'materials_list':
                continue
            if isinstance(val, str) and has_template_marker(val):
                expanded[key] = substitute_materials(val, mat1, mat2)
            else:
                expanded[key] = val
        return expanded

    if primary_key is not None:
        entries = resolve_material_entries(base_config[primary_key])
        if entries:
            sweep_params[(primary_key, '_material_expand')] = entries

    if 'general' in base_config:
        for key, val in base_config['general'].items():
            if not isinstance(val, list) or key in LAMMPS_LOOP_PARAMS:
                continue
            kind = loopability('general', key)
            if kind != 'sweep':
                raise ValueError(
                    f"[general] {key} is a list, but naming.LOOPABILITY does "
                    f"not classify it as sweepable (got {kind!r}). Add "
                    f"('general', {key!r}) to LOOPABILITY -- 'sweep' if it "
                    "should expand into one output directory per value, or "
                    "'in_file' if a LAMMPS script already loops over it -- "
                    "before sweeping it; otherwise every value builds to the "
                    "same output directory and silently overwrites the last."
                )
            if key == 'interlayer_style' and len(set(val)) != len(val):
                raise ValueError(
                    f"[general] interlayer_style lists a style twice: {val}")
            sweep_params[('general', key)] = val

    # Sweepable keys outside [general] (tip radius, sheet size): one output
    # directory per value. materials_list and pot_path have their own handling.
    for section, section_config in base_config.items():
        if section == 'general' or not isinstance(section_config, dict):
            continue
        for key, val in section_config.items():
            if (isinstance(val, list) and key not in ('materials_list', 'pot_path')
                    and loopability(section, key) == 'sweep'):
                sweep_params[(section, key)] = val

    # A pot_path list on the primary sheet sweeps into one run per member
    # (homogeneous sheets only).
    conflict = potential_sweep_conflict(base_config)
    if conflict is not None:
        raise ValueError(conflict)
    if primary_key is not None:
        pot_val = base_config.get(primary_key, {}).get('pot_path')
        if isinstance(pot_val, list):
            from ..potentials.utils import resolve_pot_type  # pylint: disable=import-outside-toplevel
            # deferred: potentials.utils imports the UFF table
            resolved = [resolve_pot_type(entry) for entry in pot_val]
            sweep_params[(primary_key, '_pot_expand')] = resolved

    if not sweep_params:
        return _resolve_lj_override_files([base_config], base_dir)

    def build(perm: Dict[Tuple[str, str], Any]) -> Dict[str, Any]:
        perm = dict(perm)
        new_conf = deepcopy(base_config)

        mat_entry = (perm.pop((primary_key, '_material_expand'), None)
                     if primary_key is not None else None)
        if mat_entry and primary_key in new_conf:
            mat1 = mat_entry[0]
            mat2 = mat_entry[1] if len(mat_entry) > 1 else None
            new_conf[primary_key] = expand_mat_template(new_conf[primary_key], mat1, mat2)
            if mat2 is not None and '2D-2' in new_conf:
                new_conf['2D-2'] = expand_mat_template(new_conf['2D-2'], mat1, mat2)

        pot_entry = (perm.pop((primary_key, '_pot_expand'), None)
                     if primary_key is not None else None)
        if pot_entry is not None and primary_key in new_conf:
            new_conf[primary_key]['pot_path'] = pot_entry.path
            new_conf[primary_key]['pot_type'] = pot_entry.pot_type
            new_conf[primary_key]['pot_resolution_route'] = pot_entry.route

        for (section, key), val in perm.items():
            new_conf[section][key] = val
        return new_conf

    if model is not None:
        _reject_colliding_sweeps(sweep_params, build, model)

    keys, values = zip(*sweep_params.items())
    expanded_configs = [build(dict(zip(keys, v))) for v in itertools.product(*values)]
    return _resolve_lj_override_files(expanded_configs, base_dir)


#: Why each swept key can collide, appended to the error naming it.
_COLLISION_HINTS = {
    'r': "the directory token is the whole angstrom (r<int(r)>), so tip radii "
         "must differ by at least 1 A",
    'temp': "the directory token is the whole kelvin (K<int(temp)>), so "
            "temperatures must differ by at least 1 K",
    '_material_expand': "the directory is named after the sheet's mat, so mat "
                        "(not only a path) must carry a '{mat}' marker",
    '_pot_expand': "the directory token is pot_<type>_<file stem>, so each entry "
                   "needs a distinct type or file name",
}


def _describe_sweep_value(value: Any) -> str:
    if isinstance(value, tuple):
        return ' + '.join(value)
    return str(getattr(value, 'path', value))


def _reject_colliding_sweeps(sweep_params: Dict[Tuple[str, str], List[Any]],
                             build, model: str) -> None:
    """Raise when two values of one swept parameter map to the same output directory.

    Each swept parameter is varied alone, the others held at their first value;
    a directory name is the join of independent per-parameter tokens, so a
    collision between combinations needs a collision on one axis.
    """
    first = {axis: values[0] for axis, values in sweep_params.items()}
    for axis, values in sweep_params.items():
        if len(values) < 2:
            continue
        section, key = axis
        seen: Dict[Path, Any] = {}
        for value in values:
            try:
                out = output_dir_for(build({**first, axis: value}), model)
            except (KeyError, TypeError, ValueError):
                break  # a half-filled value the naming rules cannot read yet
            if out in seen:
                label = 'materials_list' if key == '_material_expand' else (
                    'pot_path' if key == '_pot_expand' else key)
                raise ValueError(
                    f"[{section}] {label}: {_describe_sweep_value(seen[out])} and "
                    f"{_describe_sweep_value(value)} would both build into "
                    f"'{out}' and overwrite each other; "
                    f"{_COLLISION_HINTS.get(key, 'give each value a distinct directory name')}."
                )
            seen[out] = value


@dataclass
class ExpansionSummary:
    """How much work a config will produce.

    ``configs`` are separate output directories, ``builds`` is configs x layer
    counts (the ``L{n}`` trees written), ``jobs`` is run scripts (HPC array entries).
    """

    configs: int
    builds: int
    jobs: int
    notes: List[str] = dataclass_field(default_factory=list)

    def render(self) -> str:
        """``'N config(s) -> M build(s) -> K job(s)'``."""
        return f"{self.configs} config(s) -> {self.builds} build(s) -> {self.jobs} job(s)"


def _as_list(value: Any) -> List[Any]:
    """``value`` as a list (None -> empty, scalar -> one element)."""
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


#: Coerces a raw value the way the pydantic models do. `read_config` leaves
#: `.ini` values as strings, and `bool('false')` is True -- the opposite of
#: what a config saying `finite_sheet = false` means (and of what the model
#: would produce). Reusing pydantic's own parser keeps the two in step.
_BOOL_ADAPTER = TypeAdapter(bool)


def _as_model_bool(value: Any, default: bool = False) -> bool:
    """`value` as pydantic would read it, or `default` if it would not."""
    if value is None:
        return default
    try:
        return _BOOL_ADAPTER.validate_python(value)
    except ValidationError:
        return default


def _routing_view(config: Dict[str, Any], model: str) -> SimpleNamespace:
    """A stand-in for the validated config object, built from a raw mapping.

    The builder-routing functions (:func:`_select_afm_builder_cls`,
    :func:`_select_sheet_builder_cls`) read a handful of fields off a validated
    config object. The prediction path has only the raw mapping and cannot
    validate it -- ``AFMSimulationConfig`` / ``SheetOnSheetSimulationConfig``
    resolve potential files and require a ``GlobalSettings``, so they raise on
    configs that are perfectly countable -- so they are handed this view
    instead.

    Only the fields are mirrored (the ``2D-N`` folding and the ``flake``/``Flake``
    alias); the routing rules stay in the two selector functions.
    """
    general = config.get('general', {}) or {}
    numbered = [k for k in config if isinstance(k, str) and k.startswith('2D-')]
    sheets = numbered or (['2D'] if '2D' in config else [])
    twist = general.get('twist_angle')
    return SimpleNamespace(
        sub=config.get('sub'),
        sheets=sheets,
        flake=_flake_section(config, model),
        general=SimpleNamespace(
            # A blank value is an unset key, not a twist of nothing: configparser
            # gives None, but a half-typed GUI field or a JSON config can hand
            # over ''. Only presence is read, so '' would route to hetero.
            twist_angle=None if twist == '' else twist,
            finite_sheet=_as_model_bool(general.get('finite_sheet')),
        ),
    )


def _builder_cls_for_count(config: Dict[str, Any], model: str) -> Optional[type]:
    """The builder class a raw config would route to, or None if unroutable
    (e.g. a substrate-free AFM), in which case callers keep a model-only answer.
    """
    # deferred: simulate.py imports this module
    from .simulate import (  # pylint: disable=import-outside-toplevel
        _select_afm_builder_cls,
        _select_sheet_builder_cls,
    )

    view = _routing_view(config, model)
    try:
        if model in AFM_LIKE_MODELS:
            return _select_afm_builder_cls(model, view)
        if model in SHEET_LIKE_MODELS:
            return _select_sheet_builder_cls(model, view)
    except Exception:  # pylint: disable=broad-except
        return None
    return None


def outer_loop_conflict(config: Dict[str, Any], model: str) -> Optional[str]:
    """Why this config's ``outer_loop`` cannot be honoured, or None.

    The one conflict is ``outer_loop='scan_angle'`` with ``scan_angle_force``,
    and only for a builder that splits by angle (``SPLIT_OUTER_LOOPS``): each
    per-angle script applies its angle to every force, dropping the selector.
    An unroutable config reports nothing. Called before anything is built, by
    :func:`run_simulations` (which raises) and the GUI validation panel.
    """
    general = config.get('general', {}) or {}
    if general.get('outer_loop') != 'scan_angle':
        return None
    if general.get('scan_angle_force') is None:
        return None
    if len(_as_list(general.get('scan_angle'))) <= 1:
        return None

    builder_cls = _builder_cls_for_count(config, model)
    if builder_cls is None or 'scan_angle' not in builder_cls.SPLIT_OUTER_LOOPS:
        return None

    return (
        "outer_loop='scan_angle' cannot be combined with scan_angle_force: "
        f"{builder_cls.__name__} splits the run phase into one script per "
        "angle, and each script applies its angle to every force/pressure "
        "value -- silently dropping the selective filter. Remove "
        "scan_angle_force, or drop outer_loop to keep the in-script angle "
        "loop (which honors it)."
    )


def missing_pressure(config: Dict[str, Any], model: str) -> Optional[str]:
    """Why this config's loaded slide cannot run without a pressure, or None.

    Applies to builders declaring ``REQUIRES_PRESSURE`` (every sheet-on-sheet
    slide): without a load the run reports a meaningless COF. Routing-aware
    because ``run pes-sheet`` needs no pressure. An unroutable config reports
    nothing. Called by :func:`run_simulations` (which raises) and the GUI.
    """
    general = config.get('general', {}) or {}
    pressure = general.get('pressure')
    if pressure not in (None, '', []):
        return None

    builder_cls = _builder_cls_for_count(config, model)
    if builder_cls is None or not getattr(builder_cls, 'REQUIRES_PRESSURE', False):
        return None

    return (
        f"[general] pressure is required for a loaded slide: {builder_cls.__name__} "
        "applies the normal load as a pressure (GPa), and without one the run "
        "would slide at 0 GPa and report a meaningless COF. Set [general] "
        "pressure to a value or a list (GPa)."
    )


def _run_scripts_per_build(config: Dict[str, Any], model: str) -> Tuple[int, List[str]]:
    """How many run scripts one built directory will contain.

    ``outer_loop`` splits one in-file loop into separate ``slide_*.in`` files
    only for builders that declare it in ``SPLIT_OUTER_LOOPS``; a PES sheet scan
    adds a refinement script.
    """
    general = config.get('general', {}) or {}
    outer_loop = general.get('outer_loop')
    notes: List[str] = []

    scripts = 1
    if outer_loop:
        values = _as_list(general.get(outer_loop))
        builder_cls = _builder_cls_for_count(config, model)
        splits = (outer_loop in builder_cls.SPLIT_OUTER_LOOPS
                  if builder_cls is not None else True)
        if len(values) > 1 and splits:
            scripts = len(values)
            notes.append(f"outer_loop={outer_loop} splits the run phase into {scripts} scripts")
        elif len(values) > 1:
            notes.append(
                f"outer_loop={outer_loop} is ignored by {builder_cls.__name__}: "
                f"the run phase stays a single script"
            )

    if model == 'pes_sheet':
        pes = config.get('pes', {}) or {}
        if pes.get('grid_n_refine'):
            scripts += 1
            notes.append("pes.grid_n_refine adds a refinement script")

    return scripts, notes


def count_expansion(base_config: Dict[str, Any],
                    model: str,
                    base_dir: Optional[Union[str, Path]] = None) -> ExpansionSummary:
    """Predict how many configs, builds and jobs a config will generate.

    Args:
        base_config: Raw config mapping.
        model: Simulation model name (``afm``, ``indent``, ``pes_tip``,
            ``sheetonsheet``, ``pes_sheet``).
        base_dir: Directory to resolve relative paths against.

    Returns:
        An :class:`ExpansionSummary`.
    """
    notes: List[str] = []
    expanded = expand_config_sweeps(base_config, base_dir, notes, model)
    configs = len(expanded)

    builds = 0
    jobs = 0
    for config in expanded:
        layers = _as_list(primary_sheet(config).get('layers')) or [1]
        scripts, script_notes = _run_scripts_per_build(config, model)
        builds += len(layers)
        jobs += len(layers) * scripts
        for note in script_notes:
            if note not in notes:
                notes.append(note)

    return ExpansionSummary(configs=configs, builds=builds, jobs=jobs, notes=notes)
