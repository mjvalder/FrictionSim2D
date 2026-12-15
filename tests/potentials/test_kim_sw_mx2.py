"""OpenKIM SW_MX2 -> LAMMPS sw/angle/table conversion (kim_sw_mx2)."""
from pathlib import Path

import numpy as np
import pytest

from frictionsim2d.potentials import kim_sw_mx2 as kim
from frictionsim2d.potentials.detect import companion_files, detect_pot_type

REPO = Path(__file__).resolve().parents[2]
SW_DIR = REPO / 'frictionsim2d' / 'data' / 'potentials' / 'sw'
MOS2_CIF = REPO / 'frictionsim2d' / 'data' / 'materials' / 'h-MoS2.cif'

# Wen et al., J. Appl. Phys. 122, 244301 (2017): OpenKIM MO_201919462778_001.
WEN_PARAMS = """2
Mo  Mo   3.9781804791   0.4446021306  5 0  2.85295  1.3566322033  5.54660
Mo  S   11.3797414404   0.5266688197  5 0  2.17517  1.3566322033  4.02692
S   S    1.1907355764   0.9015152673  5 0  2.84133  1.3566322033  4.51956
Mo  S   S   7.4767529158  0.1428569579923222  3.86095
S   Mo  Mo  8.1595181220  0.1428569579923222  5.54660
"""


@pytest.fixture
def wen(tmp_path):
    params = tmp_path / 'wen.params'
    params.write_text(WEN_PARAMS, encoding='utf-8')
    sw, table = kim.write_lammps(params, tmp_path / 'wen.sw', r0=2.4402,
                                 header='test conversion')
    return params, sw, table


def _sw_rows(path):
    rows = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        tok = line.split('#', 1)[0].split()
        if len(tok) == 18:
            rows[tuple(tok[:3])] = tok[3:]
    return rows


def test_read_params_holds_both_orders(wen):
    two, three = kim.read_params(wen[0])
    assert two[('Mo', 'S')] is two[('S', 'Mo')]
    assert two[('Mo', 'S')]['sigma'] == pytest.approx(2.17517)
    assert set(three) == {'Mo', 'S'}
    assert three['Mo']['rcjk'] == pytest.approx(3.86095)


def test_two_body_and_radial_terms_map_exactly(wen):
    params, sw, _table = wen
    two, three = kim.read_params(params)
    rows = _sw_rows(sw)
    assert len(rows) == 8                       # every Mo/S triplet
    for (i, j, k), vals in rows.items():
        nums = [float(v) for v in vals[:11]]
        if j != k:
            assert nums == [0.0] * 11
            assert vals[12] == 'ZERO'
            continue
        p = two[(i, j)]
        eps, sigma, a, lam, gamma, cos0, A, B, pp, q, _tol = nums
        assert eps == 1.0
        assert sigma == pytest.approx(p['sigma'])
        assert a * sigma == pytest.approx(p['rc'])
        assert gamma * sigma == pytest.approx(p['gamma'])
        assert (A, B, pp, q) == pytest.approx((p['A'], p['B'], p['p'], p['q']))
        if i != j:
            assert lam == pytest.approx(three[i]['lam'])
            assert cos0 == pytest.approx(three[i]['cos0'])
            assert vals[12] == f'{i}_CENTRE'
        assert vals[11] == 'wen.angle.table' and vals[13:] == ['spline', str(kim.TABLE_POINTS)]


def test_angle_cutoff_is_one_sided():
    """Mo-centred: cut where r_jk = 3.86095 A for r0 = 2.4402 (104.6 deg);
    S-centred: r_jk cutoff never reached, no cut."""
    assert kim.cutoff_angle(3.86095, 2.4402) == pytest.approx(104.58, abs=0.01)
    assert kim.cutoff_angle(5.54660, 2.4402) is None
    theta, energy, _force = kim.angle_table(7.4767529158, 1 / 7, 104.58)
    full = 7.4767529158 * (np.cos(np.radians(theta)) - 1 / 7) ** 2
    below = theta < 104.58 - kim.TAPER_DEG
    above = theta > 104.58 + kim.TAPER_DEG
    assert np.allclose(energy[below], full[below])
    assert np.allclose(energy[above], 0.0)


def test_force_column_is_minus_the_energy_slope():
    """Integrating the force column back gives the energy column (on a grid
    fine enough that the trapezoid rule resolves the taper)."""
    theta, energy, force = kim.angle_table(7.4767529158, 1 / 7, 104.58, points=18001)
    steps = 0.5 * (force[1:] + force[:-1]) * np.diff(theta)
    rebuilt = energy[0] - np.concatenate([[0.0], np.cumsum(steps)])
    assert np.allclose(rebuilt, energy, atol=1e-5)


def test_converted_file_is_detected_with_its_table(wen):
    _params, sw, table = wen
    found = detect_pot_type(sw)
    assert found.pot_type == 'sw/angle/table'
    assert list(companion_files(sw, 'sw/angle/table')) == [table]


@pytest.mark.parametrize('name', ['MoS2_wen', 'MoS2_kurniawan'])
def test_shipped_conversions_carry_their_table(name):
    sw = SW_DIR / f'{name}.sw'
    assert detect_pot_type(sw).pot_type == 'sw/angle/table'
    assert list(companion_files(sw, 'sw/angle/table')) == [SW_DIR / f'{name}.angle.table']


def _lammps_new_enough():
    try:
        import lammps  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    except ImportError:
        return False
    from frictionsim2d.interfaces.lammps import create_lammps_instance, SW_ANGLE_TABLE_MIN_VERSION
    lmp = create_lammps_instance()
    try:
        return lmp.version() >= SW_ANGLE_TABLE_MIN_VERSION
    finally:
        lmp.close()


def test_lammps_energy_matches_the_kim_driver(wen, tmp_path):
    """A rattled 3x3 MoS2 sheet: LAMMPS sw/angle/table on the converted file
    gives the KIM driver's energy to well under 1 meV/atom."""
    if not _lammps_new_enough():
        pytest.skip('needs python LAMMPS >= 19 Nov 2024 with sw/angle/table')
    from ase.io import read, write  # pylint: disable=import-outside-toplevel
    from frictionsim2d.interfaces.lammps import create_lammps_instance

    params, sw, _table = wen
    atoms = read(str(MOS2_CIF)).repeat((3, 3, 1))
    atoms.center(vacuum=10.0, axis=2)
    atoms.pbc = True
    atoms.rattle(0.05, seed=3)
    two, three = kim.read_params(params)
    want = kim.reference_energy(atoms, two, three)

    data = tmp_path / 'cell.lmp'
    order = ['Mo', 'S']
    write(str(data), atoms, format='lammps-data', specorder=order, atom_style='atomic')
    lmp = create_lammps_instance()
    try:
        for cmd in ['units metal', 'atom_style atomic', 'boundary p p p',
                    f'read_data {data}', 'mass 1 95.95', 'mass 2 32.06',
                    'pair_style sw/angle/table',
                    f'pair_coeff * * {kim_table_ready(sw)} Mo S', 'run 0']:
            lmp.command(cmd)
        got = lmp.get_thermo('pe')
    finally:
        lmp.close()
    assert abs(got - want) / len(atoms) < 1e-3


def kim_table_ready(sw):
    """The .sw naming its table by absolute path, as a build-time run sees it."""
    from frictionsim2d.potentials.detect import with_absolute_tables  # pylint: disable=import-outside-toplevel
    return with_absolute_tables(sw)
