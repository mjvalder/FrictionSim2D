"""Unit tests for lattice-system-based layer shift generation."""

import math

from src.builders.components import calculate_layer_shifts


def _dims(lx: float = 12.0, ly: float = 9.0):
    return {'xlo': 0.0, 'xhi': lx, 'ylo': 0.0, 'yhi': ly}


def test_aa_stacking_has_no_shift() -> None:
    shifts = calculate_layer_shifts('hexagonal', _dims(), n_layers=4, stacking_type='AA')
    assert shifts == [(0.0, 0.0)] * 4


def test_hexagonal_ab_shift_rule() -> None:
    shifts = calculate_layer_shifts('hexagonal', _dims(lx=12.0, ly=9.0), n_layers=3, stacking_type='AB')
    assert shifts == [(0.0, 0.0), (0.0, 3.0), (0.0, 6.0)]


def test_tetragonal_ab_shift_rule() -> None:
    shifts = calculate_layer_shifts('tetragonal', _dims(lx=12.0, ly=10.0), n_layers=2, stacking_type='AB')
    assert shifts == [(0.0, 0.0), (6.0, 5.0)]


def test_monoclinic_vector_shift_rule() -> None:
    """AB shift for monoclinic = half b-vector in Cartesian (orthogonalized) frame."""
    lat_b = 4.5
    ang_gamma = 103.0
    gamma_rad = math.radians(ang_gamma)
    expected_x = lat_b * math.cos(gamma_rad) / 2.0
    expected_y = lat_b * math.sin(gamma_rad) / 2.0

    # Simulate a 2× duplicated supercell in y; Lx is arbitrary
    Ly = lat_b * math.sin(gamma_rad) * 2
    dims = {'xlo': 0.0, 'xhi': 10.0, 'ylo': 0.0, 'yhi': Ly}
    shifts = calculate_layer_shifts(
        'monoclinic', dims, n_layers=3,
        lat_b=lat_b, ang_gamma=ang_gamma,
    )
    assert shifts[0] == (0.0, 0.0)
    assert math.isclose(shifts[1][0], expected_x, abs_tol=1e-10)
    assert math.isclose(shifts[1][1], expected_y, abs_tol=1e-10)
    assert math.isclose(shifts[2][0], 2 * expected_x, abs_tol=1e-10)
    assert math.isclose(shifts[2][1], 2 * expected_y, abs_tol=1e-10)


def test_monoclinic_fallback_without_params() -> None:
    """When lat_b/ang_gamma are absent the monoclinic case falls back to half-cell."""
    dims = _dims(lx=8.0, ly=6.0)
    shifts = calculate_layer_shifts('monoclinic', dims, n_layers=2)
    assert shifts[0] == (0.0, 0.0)
    assert shifts[1] == (4.0, 3.0)


def test_pair_bonding_keeps_initial_pair_aligned() -> None:
    shifts = calculate_layer_shifts(
        'orthorhombic',
        _dims(lx=10.0, ly=8.0),
        n_layers=4,
        use_pair_bonding=True,
        stacking_type='AB',
    )
    assert shifts[0] == (0.0, 0.0)
    assert shifts[1] == (0.0, 0.0)
