"""Small stored datasets for the integrity panel: an AFM bilayer and a 4-layer sheet stack.

`install(monkeypatch, tmp_path, stack)` makes ``RunSource.from_dataset('paper')``
return the stack's rows over files written under ``tmp_path``, and returns the
fetcher (``.asked`` records every snapshot read). `traces(stack)` is the stored
``integrity_traces`` table of the same points. Used by
``tests/postprocessing/test_integrity_panel.py`` and to render the legacy
reference image ``tests/fixtures/golden/integrity_panel_legacy.png``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LEGACY_SPEC = {'plot_type': 'integrity_panel', 'filename': 'legacy.png', 'material': 'M',
               'dataset': 'paper', 'layer': 2, 'loads': [10, 20, 30],
               'traces_file': {'analysis': 'integrity_traces', 'dataset': 'paper'}}

#: stack -> (family, layers, settings text, {layer type: z}, points)
#: a point is (load, angle, verdict, has a final snapshot, window length)
STACKS = {
    'afm': ('afm', 2, 'group layer_1 type 1\ngroup layer_2 type 2\ngroup tip_all type 4\n',
            {1: 0.0, 2: 3.0},
            [(10.0, 0.0, 'complete', True, 40), (20.0, 0.0, 'failed_integrity', False, 40)]),
    'sheet': ('sheetonsheet', 4,
              ''.join(f'group layer_{i} type {i}\n' for i in range(1, 5)),
              {1: 0.0, 2: 3.0, 3: 6.0, 4: 9.0},
              [(1.0, 0.0, 'complete', True, 40), (1.0, 90.0, 'complete', True, 40),
               (20.0, 0.0, 'halted', False, 15), (20.0, 90.0, 'not_reached', False, 0)]),
}


def write_data(path: Path, types, xyz, box: float = 40.0, velocities=None) -> None:
    """A LAMMPS data file: atomic style; with ``velocities``, Masses and Velocities too."""
    lines = ['LAMMPS data', '', f'{len(types)} atoms', f'{max(types)} atom types', '',
             f'0 {box} xlo xhi', f'0 {box} ylo yhi', '-20 60 zlo zhi', '']
    if velocities is not None:
        lines += ['Masses', ''] + [f'{t} 10.0' for t in range(1, max(types) + 1)] + ['']
    lines += ['Atoms # atomic', '']
    lines += [f'{i + 1} {t} {x} {y} {z}' for i, (t, (x, y, z)) in enumerate(zip(types, xyz))]
    if velocities is not None:
        lines += ['', 'Velocities', '']
        lines += [f'{i + 1} {vx} {vy} {vz}' for i, (vx, vy, vz) in enumerate(velocities)]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _snapshot(path: Path, layer_z, with_tip: bool, velocities: bool) -> None:
    g = np.arange(0, 40, 2.0)
    xx, yy = (a.ravel() for a in np.meshgrid(g, g))
    atoms = [(t, (x, y, z)) for t, z in layer_z.items() for x, y in zip(xx, yy)]
    if with_tip:
        atoms += [(4, (20.0 + dx, 20.0 + dy, 6.0 + dz)) for dx in (-1, 0, 1)
                  for dy in (-1, 0, 1) for dz in (0, 1)]
    types, xyz = zip(*atoms)
    vel = None
    if velocities:
        rng = np.random.default_rng(0)
        vel = rng.normal(0.0, 1.0, (len(types), 3))
    write_data(path, types, xyz, velocities=vel)


class Fetch:
    """`StoreFetcher`'s methods over files under ``root``."""

    def __init__(self, root: Path, settings: str):
        self.root, self.settings, self.asked = root, settings, []

    def snapshot(self, row, kind):
        self.asked.append((kind, row.load, row.angle))
        path = self.root / f'final_{row.load:g}_a{row.angle:g}.data'
        return path if kind == 'final' and path.exists() else None

    def settings_text(self, row):  # pylint: disable=unused-argument
        return self.settings

    def close(self):
        pass


def rows(stack: str) -> pd.DataFrame:
    family, layers, _, _, points = STACKS[stack]
    kind = 'force' if family == 'afm' else 'pressure'
    return pd.DataFrame({
        'family': family, 'run_uuid': 'r', 'calc_uuid': 'c',
        'point_uuid': [f'p{i}' for i in range(len(points))],
        'materials': [['M']] * len(points), 'layers': layers,
        'load': [p[0] for p in points], 'load_kind': kind,
        'angle': [p[1] for p in points], 'verdict_status': [p[2] for p in points]})


def install(monkeypatch, tmp_path: Path, stack: str, velocities: bool = False) -> Fetch:
    """``RunSource.from_dataset`` returns ``stack``'s rows over files under ``tmp_path``."""
    import frictionsim2d.aiida as aiida_pkg  # pylint: disable=import-outside-toplevel
    from frictionsim2d.analysis.source import RunSource  # pylint: disable=import-outside-toplevel
    monkeypatch.setattr(aiida_pkg, 'load_aiida_profile', lambda profile=None: None)
    family, _, settings, layer_z, points = STACKS[stack]
    root = tmp_path / f'store_{stack}'
    root.mkdir(exist_ok=True)
    for load, angle, _, snap, _ in points:
        if snap:
            _snapshot(root / f'final_{load:g}_a{angle:g}.data', layer_z, family == 'afm',
                      velocities)
    fetch = Fetch(root, settings)
    monkeypatch.setattr(RunSource, 'from_dataset',
                        staticmethod(lambda name: RunSource(rows(stack), None, fetch)))
    return fetch


def traces(stack: str) -> pd.DataFrame:
    """The ``integrity_traces`` rows of ``stack``'s points (every channel a panel reads)."""
    family, layers, _, _, points = STACKS[stack]
    kind = 'f' if family == 'afm' else 'p'
    frames = []
    for load, angle, verdict, _, n in points:
        if n == 0:
            continue
        s = np.arange(n, dtype=float)
        part = {'run_id': f'M/l{layers}/{kind}{load:g}/a{angle:g}', 'step': np.arange(n),
                'verdict_status': verdict}
        hot = 3.0 if verdict == 'halted' else 0.0
        part['temp_sheet_3d'] = 300.0 + 5.0 * np.sin(s / 3.0) + hot * s
        part['temp_center_3d'] = part['temp_sheet_3d']
        for i in range(1, layers + 1):
            part[f'comz_L{i}'] = 3.0 * (i - 1) + 0.05 * np.sin(s / (2.0 + i))
            part[f'comx_L{i}'] = 0.1 * s * (i >= layers - 1)
            part[f'comy_L{i}'] = np.zeros(n)
        if verdict == 'halted':
            part['comz_L3'] = part['comz_L3'] - 2.0 * s
        part['lfx'] = -1.0 - 0.5 * np.sin(s)
        part['lfy'] = 0.2 * np.cos(s)
        part['tipx'] = 0.1 * s
        part['tipy'] = np.zeros(n)
        part['w_thermostat_center'] = 0.05 * s
        part['w_thermostat_tip'] = 0.02 * s
        part['w_thermostat_sub'] = 0.03 * s
        frames.append(pd.DataFrame(part))
    table = pd.concat(frames, ignore_index=True)
    table['gap'] = table['comz_L2'] - table['comz_L1']
    return table
