"""A machine-learned potential given as a folder: which model in it a run uses.

The models are not shipped; a run's ``pot_path`` may name the folder holding
them instead of one file. The folder's models decide the framework:

- a symmetrix MACE export (``.json`` whose header lists ``atomic_numbers``) is
  extracted for a fixed element set, so a folder may hold one per set
  (``mace-mpa-0-medium-Mo-S.json``, ``...-Mo-S-Si.json``). The run takes the one
  for exactly its elements, else the smallest one covering them (a warning:
  the extra elements cost time), else it is refused with the export command;
- a DeePMD model (``.pth`` -- a zip archive -- or ``.pb``) serves every element,
  so the folder holds one.

Folders mixing frameworks are refused: which one a run meant is not the
folder's to guess. The chosen file is what the run records as its ``pot_path``,
so provenance carries its name and sha256.
"""
from __future__ import annotations

import json
import logging
import re
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import FrozenSet, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

#: Bytes of a MACE export read to find its element list (it is near the top).
_HEADER_BYTES = 65536
_ATOMIC_NUMBERS = re.compile(r'"atomic_numbers"\s*:\s*\[([\d,\s]*)\]')


@dataclass(frozen=True)
class ModelChoice:
    """The model a run uses from a folder."""

    path: Path
    pot_type: str
    reason: str


def model_framework(path: Path) -> Optional[str]:
    """``'mace'``, ``'deepmd'`` or None for a file, from its contents."""
    path = Path(path)
    suffix = path.suffix.lower()
    if not path.is_file():
        return None
    if suffix == '.json':
        return 'mace' if mace_elements(path) else None
    if suffix == '.pth':
        return 'deepmd' if zipfile.is_zipfile(path) else None
    if suffix == '.pb':
        return 'deepmd'
    return None


def mace_elements(path: Path) -> FrozenSet[str]:
    """The elements a symmetrix MACE export was extracted for (empty if none)."""
    path = Path(path)
    return _mace_elements(str(path), path.stat().st_mtime_ns)


@lru_cache(maxsize=64)
def _mace_elements(path: str, _mtime: int) -> FrozenSet[str]:
    with open(path, 'rb') as handle:
        head = handle.read(_HEADER_BYTES).decode('utf-8', errors='replace')
    match = _ATOMIC_NUMBERS.search(head)
    if not match:
        return frozenset()
    # pylint: disable-next=import-outside-toplevel
    from ase.data import chemical_symbols
    numbers = json.loads(f'[{match.group(1)}]')
    return frozenset(chemical_symbols[n] for n in numbers)


def folder_models(folder: Path) -> List[Tuple[Path, str]]:
    """``(file, framework)`` for every model in ``folder``, sorted by name
    (read once per state of the folder)."""
    folder = Path(folder)
    stamp = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size)
                  for p in sorted(folder.iterdir()) if p.is_file())
    return list(_folder_models(str(folder), stamp))


@lru_cache(maxsize=32)
def _folder_models(folder: str, _stamp: tuple) -> Tuple[Tuple[Path, str], ...]:
    return tuple((p, fw) for p in sorted(Path(folder).iterdir())
                 if (fw := model_framework(p)) is not None)


def choose_model(folder: Path, elements: Iterable[str]) -> ModelChoice:
    """The model in ``folder`` a run of ``elements`` uses.

    Raises:
        ValueError: no model, models of two frameworks, more than one DeePMD
            model, or no MACE export covering ``elements``; each names what
            the folder holds and what to do.
    """
    folder = Path(folder)
    wanted = frozenset(elements)
    models = folder_models(folder)
    if not models:
        raise ValueError(
            f"{folder} holds no MLIP model: expected a symmetrix MACE export (.json) "
            f"or a DeePMD model (.pth, .pb).")
    frameworks = sorted({fw for _p, fw in models})
    if len(frameworks) > 1:
        raise ValueError(
            f"{folder} holds models of {' and '.join(frameworks)}: "
            f"{', '.join(p.name for p, _fw in models)}. Keep one framework per folder, "
            f"or point pot_path at the model file.")
    if frameworks == ['deepmd']:
        if len(models) > 1:
            raise ValueError(
                f"{folder} holds {len(models)} DeePMD models "
                f"({', '.join(p.name for p, _fw in models)}); a DeePMD model serves "
                f"every element, so keep one, or point pot_path at the file.")
        path = models[0][0]
        return ModelChoice(path, 'deepmd', f"{path.name}: the DeePMD model in {folder.name}")
    exports = [(p, mace_elements(p)) for p, _fw in models]
    exact = [p for p, els in exports if els == wanted]
    if len(exact) == 1:
        return ModelChoice(exact[0], 'mace',
                           f"{exact[0].name}: the MACE export for {_names(wanted)}")
    if len(exact) > 1:
        raise ValueError(f"{folder} holds {len(exact)} MACE exports for {_names(wanted)} "
                         f"({', '.join(p.name for p in exact)}); keep one.")
    covering = sorted(((p, els) for p, els in exports if wanted <= els),
                      key=lambda pe: (len(pe[1]), pe[0].name))
    if covering:
        path, els = covering[0]
        if len(covering) > 1 and len(covering[1][1]) == len(els):
            raise ValueError(
                f"{folder} has no MACE export for exactly {_names(wanted)}, and "
                f"{path.name} and {covering[1][0].name} cover it equally; export one "
                f"for {_names(wanted)}: {export_command(wanted)}")
        logger.warning(
            "%s: no MACE export for exactly %s; using %s (%s), whose extra elements "
            "slow the run. Export one with: %s", folder, _names(wanted), path.name,
            _names(els), export_command(wanted))
        return ModelChoice(path, 'mace',
                           f"{path.name}: the smallest MACE export covering {_names(wanted)}")
    held = '; '.join(f"{p.name} ({_names(els)})" for p, els in exports)
    raise ValueError(
        f"{folder} has no MACE export covering {_names(wanted)} (it holds {held}). "
        f"Export one: {export_command(wanted)}")


def export_command(elements: Iterable[str]) -> str:
    """The symmetrix command that extracts a MACE model for ``elements``."""
    return (f"symmetrix_extract_mace -m <model>.model --chemical-symbols "
            f"{' '.join(sorted(elements))}")


def _names(elements: Iterable[str]) -> str:
    return '-'.join(sorted(elements))
