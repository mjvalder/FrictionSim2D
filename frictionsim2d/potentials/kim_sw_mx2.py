"""OpenKIM ``SW_MX2`` Stillinger-Weber models as LAMMPS ``sw/angle/table`` files.

The OpenKIM driver ``SW_MX2__MD_242389978788_001`` (used by Wen et al. 2017
and Kurniawan et al. 2022 for MoS2) differs from LAMMPS ``pair_style sw`` in
one term: its three-body energy is cut off when the two neighbours ``j`` and
``k`` are farther apart than ``cutoff_jk`` (a hard cutoff, set per centre
species). For a Mo centre that keeps the ~82 deg in-layer S-Mo-S angles and
drops the ~136 deg cross-layer ones. LAMMPS ``sw`` has no such term, so a
plain conversion penalises the cross-layer angles and the sheet swells.

Everything else maps exactly: the two-body term (``sigma``, ``a = cutoff /
sigma``, ``A``, ``B``, ``p``, ``q``) and the three-body radial factors
(``gamma_LAMMPS = gamma_KIM / sigma``). The angle term ``lambda (cos -
cos0)^2`` becomes a table (``sw/angle/table``) that is switched off, on the
wide side only, at the angle where ``r_jk = cutoff_jk`` for the model's own
equilibrium bond ``r0`` -- a one-sided cutoff, as in the driver. A short
cosine taper replaces the hard step so forces stay finite.

The driver only evaluates M-X-X and X-M-M triplets; every other triplet gets
a zero table. ``sw/angle/table`` needs LAMMPS with the 180-degree fix
(14 Nov 2024; first in the 19 Nov 2024 release): earlier versions stop with
"Illegal angle" on any exactly collinear triplet, as in a freshly built
crystal.

:func:`reference_energy` is a transcription of the driver's energy
(``StillingerWeberImplementation.hpp``), used to check a conversion.
"""
from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

#: Half-width (degrees) of the cosine taper replacing the driver's hard cutoff.
TAPER_DEG = 3.0
#: Table points over 0..180 degrees.
TABLE_POINTS = 1801

Pairs = Dict[Tuple[str, str], Dict[str, float]]
Triplets = Dict[str, Dict[str, float]]


def read_params(path) -> Tuple[Pairs, Triplets]:
    """``(two, three)`` from a KIM ``SW_MX2`` ``.params`` file.

    ``two[(a, b)]`` holds ``A B p q sigma gamma rc`` (both orders);
    ``three[centre]`` holds ``lam cos0 rcjk``.
    """
    rows = [line.split('#', 1)[0].split() for line in
            Path(path).read_text(encoding='utf-8').splitlines()]
    rows = [r for r in rows if r]
    two: Pairs = {}
    three: Triplets = {}
    for row in rows[1:]:
        if len(row) == 9:
            a, b = row[:2]
            vals = dict(zip(('A', 'B', 'p', 'q', 'sigma', 'gamma', 'rc'), map(float, row[2:])))
            two[(a, b)] = two[(b, a)] = vals
        elif len(row) == 6:
            three[row[0]] = dict(zip(('lam', 'cos0', 'rcjk'), map(float, row[3:])))
        else:
            raise ValueError(f"{path}: unexpected line {' '.join(row)!r}")
    return two, three


def cutoff_angle(rcjk: float, r0: float) -> Optional[float]:
    """The angle (degrees) at which ``r_jk = rcjk`` for two bonds of ``r0``,
    or None when no angle reaches it."""
    x = rcjk / (2.0 * r0)
    return None if x >= 1.0 else float(np.degrees(2.0 * np.arcsin(x)))


def angle_table(lam: float, cos0: float, cut: Optional[float],
                points: int = TABLE_POINTS) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(theta, E, -dE/dtheta)`` in degrees for ``lam (cos - cos0)^2``,
    tapered to zero across ``cut +- TAPER_DEG`` when ``cut`` is given."""
    theta = np.linspace(0.0, 180.0, points)
    rad = np.radians(theta)
    energy = lam * (np.cos(rad) - cos0) ** 2
    slope = -2.0 * lam * (np.cos(rad) - cos0) * np.sin(rad) * np.pi / 180.0
    if cut is not None:
        lo, hi = cut - TAPER_DEG, cut + TAPER_DEG
        s = np.clip((theta - lo) / (hi - lo), 0.0, 1.0)
        weight = 0.5 * (1.0 + np.cos(np.pi * s))
        dweight = np.where((theta > lo) & (theta < hi),
                           -0.5 * np.pi * np.sin(np.pi * s) / (hi - lo), 0.0)
        slope = slope * weight + energy * dweight
        energy = energy * weight
    return theta, energy, -slope


def _table_section(key: str, theta, energy, force) -> str:
    rows = '\n'.join(f'{i + 1} {t:.4f} {e:.12e} {f:.12e}'
                     for i, (t, e, f) in enumerate(zip(theta, energy, force)))
    return f'{key}\nN {len(theta)}\n\n{rows}\n'


def write_lammps(params, out_sw, r0: float, header: str,
                 table_name: Optional[str] = None) -> Tuple[Path, Path]:
    """Write ``out_sw`` (``sw/angle/table`` format) and its angle table.

    Args:
        params: The KIM ``.params`` file.
        out_sw: The ``.sw`` file to write; the table goes next to it.
        r0: The model's equilibrium M-X bond (A), which places the angle cutoff.
        header: Comment lines (source, citation) for the top of the ``.sw``.
        table_name: The table's file name; default ``<stem>.angle.table``.

    Returns:
        ``(sw_path, table_path)``.
    """
    two, three = read_params(params)
    out_sw = Path(out_sw)
    out_sw.parent.mkdir(parents=True, exist_ok=True)
    table = out_sw.with_name(table_name or f'{out_sw.stem}.angle.table')
    species = sorted({a for a, _ in two}, key=lambda s: (s not in three, s))
    grid = np.linspace(0.0, 180.0, TABLE_POINTS)
    sections = [_table_section('ZERO', grid, 0 * grid, 0 * grid)]
    cuts = {}
    for centre, t in three.items():
        cuts[centre] = cutoff_angle(t['rcjk'], r0)
        sections.append(_table_section(f'{centre}_CENTRE',
                                       *angle_table(t['lam'], t['cos0'], cuts[centre])))
    lines = [f'# {line}' if line and not line.startswith('#') else line
             for line in header.strip('\n').splitlines()]
    lines += [
        '#',
        '# pair_style: sw/angle/table',
        f'# angle table: {table.name}',
        '# Converted by frictionsim2d.potentials.kim_sw_mx2: two-body terms and three-body',
        '# radial factors exact; the KIM r_jk cutoff becomes a one-sided angle cutoff at',
        f'# r0 = {r0:.4f} A: ' + ', '.join(
            f"{c}-centred {'none' if v is None else f'{v:.2f} deg'}" for c, v in cuts.items()),
        f'# (cosine taper +-{TAPER_DEG:g} deg). Needs LAMMPS >= 19 Nov 2024.',
        '#',
        '# i j k epsilon sigma a lambda gamma cos(theta0) A B p q tol table keyword style N',
    ]
    for i, j, k in product(species, repeat=3):
        if j == k:
            p = two[(i, j)]
            t = three.get(i, {}) if i != j else {}
            vals = [1.0, p['sigma'], p['rc'] / p['sigma'], t.get('lam', 0.0),
                    p['gamma'] / p['sigma'], t.get('cos0', 0.0), p['A'], p['B'],
                    p['p'], p['q'], 0.0]
        else:
            vals = [0.0] * 11
        key = f'{i}_CENTRE' if (j == k and i != j and i in three) else 'ZERO'
        lines.append(f'{i:<3}{j:<3}{k:<3}' + ' '.join(f'{v:.12g}' for v in vals)
                     + f' {table.name} {key} spline {TABLE_POINTS}')
    out_sw.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    table.write_text(f'# angle-term tables for {out_sw.name}\n\n' + '\n'.join(sections),
                     encoding='utf-8')
    return out_sw, table


def reference_energy(atoms, two: Pairs, three: Triplets) -> float:
    """The KIM driver's total energy (eV) of an ASE ``atoms``."""
    from ase.neighborlist import neighbor_list  # pylint: disable=import-outside-toplevel
    sym = atoms.get_chemical_symbols()
    rcmax = max(v['rc'] for v in two.values())
    first, second, vec = neighbor_list('ijD', atoms, rcmax)
    total = 0.0
    neighbours = [[] for _ in sym]
    for i, j, d in zip(first, second, vec):
        p = two[(sym[i], sym[j])]
        r = float(np.linalg.norm(d))
        if r < p['rc']:
            neighbours[i].append((j, d, r))
            x = r / p['sigma']
            total += 0.5 * p['A'] * (p['B'] * x ** -p['p'] - x ** -p['q']) \
                * np.exp(p['sigma'] / (r - p['rc']))
    for i, near in enumerate(neighbours):
        t = three.get(sym[i])
        if t is None:
            continue
        for a, (j, dj, rij) in enumerate(near):
            if sym[j] == sym[i]:
                continue
            for k, dk, rik in near[a + 1:]:
                if sym[k] == sym[i]:
                    continue
                rjk = float(np.linalg.norm(dk - dj))
                if rjk > t['rcjk']:
                    continue
                pj, pk = two[(sym[i], sym[j])], two[(sym[i], sym[k])]
                cos = (rij ** 2 + rik ** 2 - rjk ** 2) / (2 * rij * rik)
                total += t['lam'] * (cos - t['cos0']) ** 2 * np.exp(
                    pj['gamma'] / (rij - pj['rc']) + pk['gamma'] / (rik - pk['rc']))
    return total
