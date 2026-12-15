"""LAMMPS Python-binding helpers."""

import functools
import importlib
import logging
import subprocess
import threading
from pathlib import Path
from typing import FrozenSet, Optional

logger = logging.getLogger(__name__)
_IMPORT_LOCK = threading.Lock()


def _import_lammps_module():
    """Import and return the ``lammps`` module."""
    with _IMPORT_LOCK:
        return importlib.import_module("lammps")


def create_lammps_instance():
    """Start a headless LAMMPS instance (no log, no screen output)."""
    return _import_lammps_module().lammps(
        cmdargs=["-log", "none", "-screen", "none", "-nocite"])


def with_absolute_tables(commands: list[str]) -> list[str]:
    """``commands`` with each ``pair_coeff`` potential that names angle tables
    (``sw/angle/table``) swapped for a copy naming them by absolute path
    (:func:`frictionsim2d.potentials.detect.with_absolute_tables`)."""
    # pylint: disable-next=import-outside-toplevel
    from ..potentials.detect import with_absolute_tables as absolute
    out = []
    for cmd in commands:
        parts = cmd.split()
        if parts[:1] == ['pair_coeff']:
            cmd = ' '.join(absolute(tok) if tok.lower().endswith('.sw') else tok
                           for tok in parts)
        out.append(cmd)
    return out


def run_lammps_commands(commands: list[str]) -> None:
    """Runs a list of LAMMPS commands using the Python interface.
    
    Args:
        commands: List of LAMMPS command strings to execute.
        
    Raises:
        Exception: If any LAMMPS command fails during execution.
    """
    lmp = create_lammps_instance()
    try:
        for cmd in with_absolute_tables(commands):
            lmp.command(cmd)
    except Exception as e:
        logger.error("LAMMPS execution failed: %s", e)
        raise
    finally:
        lmp.close()


def run_on_data_file(
    input_path: Path,
    atom_style: str,
    commands: list[str],
    output_path: Path,
) -> None:
    """Read ``input_path`` in metal units, run ``commands``, write ``output_path``.

    Args:
        input_path: LAMMPS data file to read.
        atom_style: ``atom_style`` used to read it.
        commands: LAMMPS commands run between ``read_data`` and ``write_data``.
        output_path: Data file to write.
    """
    run_lammps_commands([
        "clear",
        "units metal",
        f"atom_style {atom_style}",
        f'read_data "{input_path}"',
        *commands,
        f'write_data "{output_path}"',
    ])


def replicate_data_file(input_path: Path, output_path: Path, nx: int, ny: int, nz: int) -> None:
    """Replicate a LAMMPS data file ``nx x ny x nz`` with native ``replicate``.

    Atom type IDs are preserved. An existing ``output_path`` is overwritten.
    """
    if output_path.exists():
        output_path.unlink()
    run_on_data_file(input_path, "atomic", [f"replicate {nx} {ny} {nz}"], output_path)


#: First LAMMPS release with the sw/angle/table fix for exactly collinear
#: triplets (commit 4dbb5ade, 14 Nov 2024): older versions stop with "Illegal
#: angle" on any freshly built crystal.
SW_ANGLE_TABLE_MIN_VERSION = 20241119
_MONTHS = {m: i + 1 for i, m in enumerate(
    ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'))}


@functools.lru_cache(maxsize=1)
def lammps_version() -> Optional[int]:
    """The installed ``lmp``'s release date as ``YYYYMMDD``, or None."""
    import re  # pylint: disable=import-outside-toplevel
    try:
        out = subprocess.run(["lmp", "-h"], capture_output=True, text=True,
                             timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r'(\d{1,2}) ([A-Z][a-z]{2}) (\d{4})', out)
    if not match or match.group(2) not in _MONTHS:
        return None
    return int(match.group(3)) * 10000 + _MONTHS[match.group(2)] * 100 + int(match.group(1))


def sw_angle_table_version_warning() -> Optional[str]:
    """A warning when the local ``lmp`` is too old for ``sw/angle/table``, else None."""
    version = lammps_version()
    if version is None or version >= SW_ANGLE_TABLE_MIN_VERSION:
        return None
    return (f"The local LAMMPS ({version}) predates the sw/angle/table fix of 19 Nov 2024: "
            f"it stops with 'Illegal angle' on any freshly built sheet. Run these decks "
            f"with LAMMPS 19 Nov 2024 or newer (e.g. pip install -U lammps).")


@functools.lru_cache(maxsize=1)
def lammps_pair_styles() -> Optional[FrozenSet[str]]:
    """Pair styles of the installed serial LAMMPS (``lmp -h``), lowercased.

    Returns:
        The styles from the "Pair styles:" block, or None when the binary is
        missing or the call fails.
    """
    try:
        out = subprocess.run(["lmp", "-h"], capture_output=True, text=True,
                             timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    styles = []
    in_block = False
    for line in out.splitlines():
        if "styles:" in line:
            if in_block:
                break
            in_block = "Pair styles:" in line
            continue
        if in_block:
            styles.extend(tok.lower() for tok in line.split())
    return frozenset(styles) if styles else None
