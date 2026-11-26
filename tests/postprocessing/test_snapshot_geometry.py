"""Snapshot geometry helpers shared by the sheet-profile, integrity and analysis code."""
import numpy as np
import pytest

from frictionsim2d.analysis.sheet_geometry import read_settings
from frictionsim2d.postprocessing.snapshot_geometry import (expand_lammps_types, parse_type_groups,
                                                            radial_profile)


def test_expand_lammps_types():
    assert expand_lammps_types('7 8 11*14') == {7, 8, 11, 12, 13, 14}
    assert expand_lammps_types('3') == {3}
    assert expand_lammps_types('') == set()


def test_parse_type_groups_first_definition_wins():
    text = 'group layer_1 type 1*2\ngroup tip type 9\ngroup layer_1 type 5\n'

    assert parse_type_groups(text) == {'layer_1': {1, 2}, 'tip': {9}}


def test_sheet_geometry_reads_element_and_layer_types_through_it():
    text = ('mass 1*2 32.06 #S\nmass 3 95.95 #Mo\n'
            'group layer_1 type 1*3\ngroup layer_2 type 4 5\n')

    elem, sigma, layers = read_settings(text)

    assert elem == {1: 'S', 2: 'S', 3: 'Mo'}
    assert sigma == {} and layers == {1: {1, 2, 3}, 2: {4, 5}}


def _grid(n=40, step=1.0):
    g = np.arange(n) * step
    xx, yy = np.meshgrid(g, g)
    return np.column_stack([xx.ravel(), yy.ravel()])


def test_radial_profile_flat_sheet_is_zero():
    xy = _grid()
    z = np.full(len(xy), 5.0)
    mid, prof = radial_profile(xy, z, np.array([20.0, 20.0]), 5.0, np.arange(0, 15, 1.5))
    assert len(mid) == len(prof) > 0
    assert np.allclose(prof, 0.0)


def test_radial_profile_dimple():
    xy = _grid()
    r2 = ((xy - 20.0) ** 2).sum(axis=1)
    z = 5.0 - np.exp(-r2 / (2 * 3.0 ** 2))
    _, prof = radial_profile(xy, z, np.array([20.0, 20.0]), 5.0, np.arange(0, 15, 1.5))
    assert prof[0] == pytest.approx(-1.0, abs=0.1)
    assert prof[-1] == pytest.approx(0.0, abs=0.01)


def test_bins_with_fewer_than_three_atoms_are_skipped():
    xy = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 0.0], [5.1, 0.0], [5.2, 0.0]])
    mid, _ = radial_profile(xy, np.zeros(5), np.array([0.0, 0.0]), 0.0, np.array([0, 1, 6]))
    assert list(mid) == [3.5]


def test_kinetic_temperature_ignores_the_drift_of_the_group():
    from frictionsim2d.postprocessing.snapshot_geometry import (  # pylint: disable=import-outside-toplevel
        KB_EV, MVV2E, kinetic_temperature)
    rng = np.random.default_rng(1)
    mass = np.full(5000, 12.0)
    t = 300.0
    v = rng.normal(0.0, np.sqrt(KB_EV * t / (12.0 * MVV2E)), (5000, 3))
    assert kinetic_temperature(mass, v) == pytest.approx(t, rel=0.03)
    assert kinetic_temperature(mass, v + [5.0, 0.0, 0.0]) == pytest.approx(
        kinetic_temperature(mass, v))
    assert np.isnan(kinetic_temperature(mass[:1], v[:1]))


def test_read_velocities_follows_the_atoms_order(tmp_path):
    from frictionsim2d.postprocessing.integrity import read_velocities  # pylint: disable=import-outside-toplevel
    path = tmp_path / 'v.data'
    path.write_text('LAMMPS data\n\n2 atoms\n2 atom types\n\n0 10 xlo xhi\n0 10 ylo yhi\n'
                    '0 10 zlo zhi\n\nMasses\n\n1 1.0\n2 4.0\n\nAtoms # atomic\n\n'
                    '7 2 0 0 0\n3 1 1 1 1\n\nVelocities\n\n3 0.5 0 0\n7 0 2.0 0\n',
                    encoding='utf-8')
    mass, vel = read_velocities(path)
    assert mass.tolist() == [4.0, 1.0]
    assert vel.tolist() == [[0.0, 2.0, 0.0], [0.5, 0.0, 0.0]]
    path.write_text(path.read_text(encoding='utf-8').split('\nVelocities')[0] + '\n',
                    encoding='utf-8')
    assert read_velocities(path) is None
