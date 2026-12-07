"""A run's trajectories, and what each atom type in them is.

Builders write ``dump ... atom`` files into each run's ``visuals/`` folder:

* AFM family: ``L{n}/visuals/system.lammpstrj`` (approach and indent) and
  ``L{n}/visuals/slide_f<force>_a<angle>_s<speed>.lammpstrj``;
* sheet-on-sheet, flake and hetero slides:
  ``visuals/slide_p<pressure>_a<angle>_s<speed>.lammpstrj``.

The values in those names are expanded by LAMMPS at run time, so they are
plain numbers (``10``, ``-30``, ``2.5``), not the ``m``/``p`` directory tokens.

Trajectories are not imported into AiiDA (``aiida/layout.py`` excludes
``visuals/``): they are only ever found in run folders on disk, which is why the
finding lives here and is shared by the CLI and the GUI.

A dump's ``atom`` style carries type ids only. :func:`type_map` turns them into
element, component and sheet layer from the run's ``lammps/system.in.settings``.
Sheet layers come from its ``layer_N`` groups where the builder writes them
(AFM, sheet-on-sheet, the flake slide's substrate). Hetero sheets and flakes
share types across layers, so for those components :attr:`TypeMap.layers_by_position`
says the layer has to be read from the atoms' heights instead
(:func:`assign_layers_by_position`).

No Qt, no ovito. :class:`DumpReader` reads dump frames itself (numpy, imported
lazily), so a GUI can index a large file off its main thread and read frames on
demand.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .naming import MODELS
from .tree import RunLocator, discover_runs
from .type_identity import parse_identity

__all__ = [
    'Trajectory', 'RunTrajectories', 'TypeInfo', 'TypeMap',
    'run_trajectories', 'find_simulation_roots', 'discover_trajectories', 'simulation_root_of',
    'type_map', 'assign_layers_by_position', 'is_sheet_like', 'DEFAULT_LAYER_GAP',
    'DumpReader', 'DumpFrame', 'DumpFormatError', 'ovito_app', 'open_in_ovito',
]

#: ``slide_f10_a0_s2.0`` (AFM, force in nN) or ``slide_p1.5_a30_s2`` (sheet, GPa).
_SLIDE = re.compile(r'^slide_(?P<kind>[fp])(?P<load>.+?)_a(?P<angle>.+?)_s(?P<speed>.+)$')
_LAYER_GROUP = re.compile(r'^layer_(\d+)$')
_COMPONENT_SUFFIX = '_all'

#: Smallest vertical gap (Å) that separates two sheet layers. Inside one layer
#: the sublayers sit closer (MoS2 S-Mo 1.6 Å, puckered P 2.1 Å); between layers
#: the vdW gap is wider (MoS2 S-S ~3.0 Å, graphite 3.35 Å).
DEFAULT_LAYER_GAP = 2.5


# --------------------------------------------------------------- trajectories

@dataclass(frozen=True)
class Trajectory:
    """One ``.lammpstrj`` file and what its name says about it."""

    path: Path
    #: The run level it belongs to: ``L{n}`` for the AFM family, else the run folder.
    level_dir: Path
    #: ``system`` (AFM approach and indent), ``slide``, or ``other``.
    kind: str
    #: ``force`` (nN, AFM) or ``pressure`` (GPa, sheet-like); None when not a slide.
    load_kind: Optional[str] = None
    load: Optional[float] = None
    angle: Optional[float] = None
    speed: Optional[float] = None

    @property
    def size(self) -> int:
        """File size in bytes, 0 when the file has gone."""
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    @property
    def label(self) -> str:
        """Short human name: ``system``, ``10 nN, 0°, 2 m/s``, or the file stem."""
        if self.kind == 'system':
            return 'system (approach and indent)'
        if self.kind != 'slide':
            return self.path.stem
        unit = 'nN' if self.load_kind == 'force' else 'GPa'
        return (f"{_fmt(self.load)} {unit}, {_fmt(self.angle)}°, "
                f"{_fmt(self.speed)} m/s")

    def to_dict(self) -> Dict[str, object]:
        """JSON-ready record."""
        return {'path': str(self.path), 'kind': self.kind, 'label': self.label,
                'load_kind': self.load_kind, 'load': self.load, 'angle': self.angle,
                'speed': self.speed, 'size_bytes': self.size}


def _fmt(value: Optional[float]) -> str:
    return '?' if value is None else f"{value:g}"


def _number(text: str) -> Optional[float]:
    """A number from a dump name; also accepts the ``m``/``p`` token spelling."""
    for candidate in (text, text.replace('m', '-').replace('p', '.')):
        try:
            return float(candidate)
        except ValueError:
            continue
    return None


def _describe(path: Path, level_dir: Path) -> Trajectory:
    stem = path.name[:-len('.lammpstrj')]
    if stem == 'system':
        return Trajectory(path=path, level_dir=level_dir, kind='system')
    match = _SLIDE.match(stem)
    if match is None:
        return Trajectory(path=path, level_dir=level_dir, kind='other')
    return Trajectory(
        path=path, level_dir=level_dir, kind='slide',
        load_kind='force' if match['kind'] == 'f' else 'pressure',
        load=_number(match['load']), angle=_number(match['angle']),
        speed=_number(match['speed']),
    )


def _order(traj: Trajectory) -> Tuple:
    inf = float('inf')
    return ({'system': 0, 'slide': 1}.get(traj.kind, 2),
            traj.load if traj.load is not None else inf,
            traj.angle if traj.angle is not None else inf,
            traj.speed if traj.speed is not None else inf,
            traj.path.name)


def run_trajectories(level_dir: Path) -> List[Trajectory]:
    """The trajectories in one run level's ``visuals/``, system first, then by load,
    angle and speed. Empty when the run has not been run or dumps were off."""
    visuals = Path(level_dir) / 'visuals'
    if not visuals.is_dir():
        return []
    found = [_describe(p, Path(level_dir)) for p in visuals.glob('*.lammpstrj') if p.is_file()]
    return sorted(found, key=_order)


@dataclass
class RunTrajectories:
    """One run and its trajectories."""

    simulation_root: Path
    locator: RunLocator
    trajectories: List[Trajectory] = field(default_factory=list)

    @property
    def label(self) -> str:
        """The run's path below its simulation root, e.g. ``afm/h-MoS2/.../L1``."""
        return self.locator.tokens.rel_path

    def to_dict(self) -> Dict[str, object]:
        """JSON-ready record."""
        return {'simulation_root': str(self.simulation_root), 'run': self.label,
                'run_dir': str(self.locator.run_dir), 'family': self.locator.tokens.family,
                'trajectories': [t.to_dict() for t in self.trajectories]}


def find_simulation_roots(root: Path, max_depth: int = 3) -> List[Path]:
    """Every simulation root at or below ``root``.

    A simulation root is a folder holding at least one model folder (``afm/``,
    ``sheetonsheet/`` ...). ``root`` may be one itself, or a folder of generated
    packages such as a GUI workspace. Hidden folders (``.preview``) are skipped.
    """
    root = Path(root)
    found: List[Path] = []
    frontier = [(root, 0)]
    while frontier:
        folder, depth = frontier.pop(0)
        if any((folder / model).is_dir() for model in MODELS):
            found.append(folder)
            continue
        if depth >= max_depth:
            continue
        try:
            children = sorted(c for c in folder.iterdir()
                              if c.is_dir() and not c.name.startswith('.'))
        except OSError:
            continue
        frontier.extend((child, depth + 1) for child in children)
    return found


def simulation_root_of(path: Path) -> Optional[Path]:
    """The simulation root a run folder (or anything inside one) belongs to.

    The nearest ancestor holding a model folder (``afm/``, ``sheetonsheet/`` ...)
    that ``path`` sits under; None when there is none.
    """
    path = Path(path)
    for parent in path.parents:
        for model in MODELS:
            model_dir = parent / model
            if model_dir.is_dir() and (path == model_dir or model_dir in path.parents):
                return parent
    return None


def discover_trajectories(root: Path, *, include_empty: bool = False) -> List[RunTrajectories]:
    """Every run below ``root`` with its trajectories.

    Args:
        root: A simulation root, or a folder of them (see :func:`find_simulation_roots`).
        include_empty: Also list runs that have no trajectory yet.
    """
    result: List[RunTrajectories] = []
    for sim_root in find_simulation_roots(root):
        for locator in discover_runs(sim_root):
            trajectories = run_trajectories(locator.run_dir)
            if trajectories or include_empty:
                result.append(RunTrajectories(sim_root, locator, trajectories))
    return result


# ------------------------------------------------------------------ type map

@dataclass(frozen=True)
class TypeInfo:
    """What one atom type is."""

    element: str
    #: ``tip``, ``sub``, ``2D``, ``flake``, ``sheet_1`` ...; None for types no
    #: component group claims (the virtual drive atom).
    component: Optional[str] = None
    #: Sheet layer, counted from 1 at the bottom; None for bulk components and
    #: for components listed in :attr:`TypeMap.layers_by_position`.
    layer: Optional[int] = None


@dataclass
class TypeMap:
    """Type id -> :class:`TypeInfo` for one run level."""

    types: Dict[int, TypeInfo] = field(default_factory=dict)
    #: Sheet-like components whose layers are not told apart by type, so the
    #: viewer must cluster their atoms by height.
    layers_by_position: Tuple[str, ...] = ()

    def components(self) -> List[str]:
        """Component names in type order."""
        seen: List[str] = []
        for type_id in sorted(self.types):
            name = self.types[type_id].component
            if name and name not in seen:
                seen.append(name)
        return seen

    def elements(self) -> List[str]:
        """Element labels in type order."""
        seen: List[str] = []
        for type_id in sorted(self.types):
            element = self.types[type_id].element
            if element not in seen:
                seen.append(element)
        return seen

    def layers(self, component: str) -> List[int]:
        """The type-defined layers of ``component``; empty if it has none."""
        return sorted({info.layer for info in self.types.values()
                       if info.component == component and info.layer is not None})


def is_sheet_like(component: str) -> bool:
    """Sheets and flakes have layers; tips and substrates do not."""
    return component in ('2D', 'flake') or component.startswith(('sheet_', '2D-', 'flake_'))


def type_map(level_dir: Path) -> TypeMap:
    """What each atom type in this run level's dumps is.

    Read from ``<level_dir>/lammps/system.in.settings``, the file whose type ids
    the decks (and therefore the dumps) use. Empty when the file is missing.
    """
    identity = parse_identity(Path(level_dir) / 'lammps' / 'system.in.settings')

    components: Dict[int, str] = {}
    for group, types in identity.groups.items():
        if group.endswith(_COMPONENT_SUFFIX):
            for type_id in types:
                components.setdefault(type_id, group[:-len(_COMPONENT_SUFFIX)])

    layers: Dict[int, int] = {}
    for group, types in identity.groups.items():
        match = _LAYER_GROUP.match(group)
        if match:
            for type_id in types:
                layers[type_id] = int(match.group(1))

    type_ids = sorted(set(identity.elements) | set(components))
    types = {
        t: TypeInfo(element=identity.elements.get(t, str(t)),
                    component=components.get(t),
                    layer=layers.get(t))
        for t in type_ids
    }

    by_position = []
    for name in dict.fromkeys(components.values()):
        if not is_sheet_like(name):
            continue
        if not any(info.layer is not None for info in types.values() if info.component == name):
            by_position.append(name)

    return TypeMap(types=types, layers_by_position=tuple(by_position))


def assign_layers_by_position(z: Sequence[float], min_gap: float = DEFAULT_LAYER_GAP):
    """Layer number (1 = lowest) for each height in ``z``.

    Heights are sorted and split wherever two neighbours are at least
    ``min_gap`` apart. Use the first frame of a trajectory: the minimised
    starting structure, before thermal motion blurs the gaps.

    Returns:
        An integer numpy array the length of ``z``.
    """
    import numpy as np  # pylint: disable=import-outside-toplevel  # keep run/ import-light

    heights = np.asarray(z, dtype=float)
    if heights.size == 0:
        return np.zeros(0, dtype=int)
    order = np.argsort(heights, kind='stable')
    breaks = np.diff(heights[order]) >= min_gap
    sorted_layers = np.concatenate(([1], 1 + np.cumsum(breaks)))
    layers = np.empty_like(sorted_layers)
    layers[order] = sorted_layers
    return layers.astype(int)


# ------------------------------------------------------------- reading dumps

class DumpFormatError(ValueError):
    """A dump this reader cannot parse (or a frame cut short)."""


@dataclass
class DumpFrame:
    """One frame of a LAMMPS dump, as plain arrays."""

    types: object          # numpy int array
    ids: object            # numpy int array
    positions: object      # numpy (n, 3) float array, real (unscaled) coordinates
    cell: Optional[Tuple[float, float, float, float, float, float]]
    timestep: Optional[int] = None


#: Position column triples, best first: wrapped, unwrapped, scaled, scaled unwrapped.
_POSITION_COLUMNS = (('x', 'y', 'z', False), ('xu', 'yu', 'zu', False),
                     ('xs', 'ys', 'zs', True), ('xsu', 'ysu', 'zsu', True))
_TIMESTEP_MARK = b'ITEM: TIMESTEP'


class DumpReader:
    """Frames of a LAMMPS text dump, read one at a time.

    :meth:`index` finds where each frame starts -- a byte search, so a
    multi-GB file takes seconds and can run off the GUI thread. :meth:`read`
    then parses just the requested frame. An incomplete last frame (a run
    still writing) is dropped by :meth:`index`.

    Handles the ``atom`` and ``custom`` styles with ``id``, ``type`` and any of
    ``x y z`` / ``xu yu zu`` / ``xs ys zs`` / ``xsu ysu zsu``, in orthogonal or
    triclinic boxes. Anything else raises :class:`DumpFormatError`.
    """

    #: Report progress about this often while indexing (bytes).
    PROGRESS_STEP = 64 * 1024 * 1024

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.offsets: List[int] = []
        self._size = 0

    @property
    def num_frames(self) -> int:
        return len(self.offsets)

    def index(self, progress=None, should_stop=None) -> int:
        """Find every frame. Returns the number of complete frames.

        Args:
            progress: Optional ``callable(done_bytes, total_bytes)``.
            should_stop: Optional ``callable() -> bool``; True abandons the scan
                (the reader is then left with no frames).
        """
        import mmap  # pylint: disable=import-outside-toplevel

        self._size = self.path.stat().st_size
        offsets: List[int] = []
        if self._size:
            with open(self.path, 'rb') as handle, \
                    mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
                position = data.find(_TIMESTEP_MARK)
                next_report = self.PROGRESS_STEP
                while position != -1:
                    offsets.append(position)
                    if position >= next_report:
                        if should_stop is not None and should_stop():
                            self.offsets = []
                            return 0
                        if progress is not None:
                            progress(position, self._size)
                        next_report = position + self.PROGRESS_STEP
                    position = data.find(_TIMESTEP_MARK, position + len(_TIMESTEP_MARK))
        self.offsets = offsets
        if offsets:
            try:
                self.read(len(offsets) - 1)
            except DumpFormatError:
                self.offsets = offsets[:-1]
        if progress is not None:
            progress(self._size, self._size)
        return self.num_frames

    def read(self, index: int) -> DumpFrame:
        """Parse frame ``index``."""
        if not 0 <= index < len(self.offsets):
            raise IndexError(f"frame {index} of {len(self.offsets)}")
        start = self.offsets[index]
        end = self.offsets[index + 1] if index + 1 < len(self.offsets) else None
        with open(self.path, 'rb') as handle:
            handle.seek(start)
            block = handle.read(None if end is None else end - start)
        return _parse_frame(block.decode('ascii', errors='replace'), self.path, index)


def _parse_frame(text: str, path: Path, index: int) -> DumpFrame:
    import numpy as np  # pylint: disable=import-outside-toplevel

    lines = text.split('\n')
    where = f"{path.name}, frame {index}"
    try:
        timestep = int(lines[1].split()[0])
        n_line = next(i for i, l in enumerate(lines) if l.startswith('ITEM: NUMBER OF ATOMS'))
        count = int(lines[n_line + 1])
        box_line = next(i for i, l in enumerate(lines) if l.startswith('ITEM: BOX BOUNDS'))
        bounds = [[float(v) for v in lines[box_line + k].split()] for k in (1, 2, 3)]
        atoms_line = next(i for i, l in enumerate(lines) if l.startswith('ITEM: ATOMS'))
    except (IndexError, ValueError, StopIteration) as exc:
        raise DumpFormatError(f"{where}: incomplete or unreadable header") from exc

    columns = lines[atoms_line].split()[2:]
    rows = lines[atoms_line + 1: atoms_line + 1 + count]
    if len(rows) < count or (count and not rows[-1].strip()):
        raise DumpFormatError(f"{where}: {len(rows)} of {count} atom lines (cut short)")
    values = np.fromstring('\n'.join(rows), dtype=float, sep=' ')  # text mode
    if values.size != count * len(columns):
        raise DumpFormatError(f"{where}: atom lines do not match the columns {columns}")
    table = values.reshape(count, len(columns)) if columns else values.reshape(count, 0)

    def column(name):
        return table[:, columns.index(name)] if name in columns else None

    chosen = next(((cx, cy, cz, scaled) for cx, cy, cz, scaled in _POSITION_COLUMNS
                   if all(c in columns for c in (cx, cy, cz))), None)
    if chosen is None:
        raise DumpFormatError(f"{where}: no position columns in {columns}")
    cx, cy, cz, scaled = chosen

    # Triclinic bounds carry a tilt factor: xlo_bound xhi_bound xy, etc.
    xy, xz, yz = (bounds[0][2] if len(bounds[0]) > 2 else 0.0,
                  bounds[1][2] if len(bounds[1]) > 2 else 0.0,
                  bounds[2][2] if len(bounds[2]) > 2 else 0.0)
    xlo = bounds[0][0] - min(0.0, xy, xz, xy + xz)
    xhi = bounds[0][1] - max(0.0, xy, xz, xy + xz)
    ylo = bounds[1][0] - min(0.0, yz)
    yhi = bounds[1][1] - max(0.0, yz)
    zlo, zhi = bounds[2][0], bounds[2][1]

    a, b, c = column(cx), column(cy), column(cz)
    if scaled:
        lx, ly, lz = xhi - xlo, yhi - ylo, zhi - zlo
        positions = np.column_stack([xlo + a * lx + b * xy + c * xz,
                                     ylo + b * ly + c * yz,
                                     zlo + c * lz])
    else:
        positions = np.column_stack([a, b, c])

    ids = column('id')
    types = column('type')
    return DumpFrame(
        types=(types.astype(int) if types is not None else np.ones(count, dtype=int)),
        ids=(ids.astype(int) if ids is not None else np.arange(1, count + 1)),
        positions=positions,
        cell=(xlo, xhi, ylo, yhi, zlo, zhi),
        timestep=timestep,
    )


# ------------------------------------------------------------ OVITO desktop

#: Executable names of the OVITO desktop application, best first.
OVITO_APP_NAMES = ('ovito', 'OVITO', 'ovito-basic', 'ovito-pro')


def ovito_app() -> Optional[str]:
    """Path of the OVITO desktop application on PATH, or None.

    The ``ovito`` Python module the GUI renders with is not this: it has no
    desktop executable.
    """
    import shutil  # pylint: disable=import-outside-toplevel
    for name in OVITO_APP_NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def open_in_ovito(path: Path):
    """Open ``path`` in the OVITO desktop application, without waiting for it.

    Returns:
        The started ``subprocess.Popen``.

    Raises:
        FileNotFoundError: No OVITO desktop application on PATH.
    """
    import subprocess  # pylint: disable=import-outside-toplevel
    app = ovito_app()
    if app is None:
        raise FileNotFoundError(
            "OVITO desktop application not found on PATH (looked for "
            f"{', '.join(OVITO_APP_NAMES)}). Install it from https://www.ovito.org/, "
            "or play the file in the GUI's Runs tab.")
    return subprocess.Popen([app, str(path)],  # pylint: disable=consider-using-with
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
