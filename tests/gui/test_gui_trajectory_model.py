"""Trajectory visibility rules (gui/trajectory/model.py): no Qt, no ovito."""
from pathlib import Path

import numpy as np

from frictionsim2d.gui.trajectory.model import TrajectoryFilter
from frictionsim2d.run.trajectories import TypeInfo, TypeMap, type_map

SNAPSHOT = Path(__file__).resolve().parents[1] / 'fixtures' / 'deck_snapshot'
AFM_L2 = (SNAPSHOT / 'afm_config' / 'sim' / 'afm' / 'MoS2' / '100x_100y'
          / 'sub_amorph-Si_tip_Si_r25' / 'K300' / 'pot_sw-mod_mos2_jiang3' / 'L2')


def _afm_frame():
    """One atom of every AFM bilayer type, at believable heights.

    Types (afm_config L2): 1-3 sub Si, 4-6 tip Si, 7/9 layer 1 Mo/S,
    8/10 layer 2 Mo/S, 11 the virtual atom.
    """
    types = np.array([1, 2, 3, 4, 5, 6, 7, 9, 8, 10, 11])
    z = np.array([0., 1., 2., 30., 31., 32., 15., 16.5, 21., 22.5, 40.])
    positions = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])
    ids = np.arange(1, len(types) + 1)
    return types, ids, positions


def _afm_filter():
    types, ids, positions = _afm_frame()
    return TrajectoryFilter(type_map(AFM_L2), types, ids, positions), types, ids


def _shown(flt, types, ids):
    return types[flt.visible_mask(types, ids)].tolist()


def test_everything_shown_by_default():
    flt, types, ids = _afm_filter()
    assert flt.visible_mask(types, ids).all()
    assert flt.components == ['sub', 'tip', '2D']
    assert flt.layers == {'sub': [], 'tip': [], '2D': [1, 2]}
    assert {'Si', 'Mo', 'S'} <= set(flt.elements)


def test_each_filter_alone():
    flt, types, ids = _afm_filter()
    flt.set_component('tip', False)
    assert 4 not in _shown(flt, types, ids) and 7 in _shown(flt, types, ids)
    flt.show_all()
    flt.set_layer(('2D', 2), False)
    assert _shown(flt, types, ids) == [1, 2, 3, 4, 5, 6, 7, 9, 11]
    flt.show_all()
    flt.set_element('S', False)
    assert 9 not in _shown(flt, types, ids) and 10 not in _shown(flt, types, ids)


def test_filters_combine():
    """Layer 1 shown but its S hidden: only layer 1's Mo is left of the sheet."""
    flt, types, ids = _afm_filter()
    flt.set_layer(('2D', 2), False)
    flt.set_element('S', False)
    sheet = [t for t in _shown(flt, types, ids) if 7 <= t <= 10]
    assert sheet == [7]


def test_presets():
    flt, types, ids = _afm_filter()
    flt.sheet_only()
    assert {t for t in _shown(flt, types, ids)} == {7, 8, 9, 10, 11}
    flt.show_all()
    flt.hide_tip()
    assert not {4, 5, 6} & set(_shown(flt, types, ids))
    flt.interface_only()          # AFM: the tip and the top sheet layer
    assert flt.interface_layers() == ('tip', [('2D', 2)])
    assert {t for t in _shown(flt, types, ids)} == {4, 5, 6, 8, 10, 11}
    flt.show_all()
    assert flt.visible_mask(types, ids).all()


def _hetero_map():
    """Two sheets whose layers share types: layers by position."""
    return TypeMap(
        types={1: TypeInfo('Mo', 'sheet_1'), 2: TypeInfo('S', 'sheet_1'),
               3: TypeInfo('W', 'sheet_2'), 4: TypeInfo('S', 'sheet_2')},
        layers_by_position=('sheet_1', 'sheet_2'))


def test_position_layers_follow_atom_ids_across_frames():
    # sheet_1 is a bilayer (types shared by both layers), sheet_2 a monolayer.
    types0 = np.array([2, 1, 2, 2, 1, 2, 4, 3, 4])
    z0 = np.array([0., 1.56, 3.12, 6.2, 7.76, 9.32, 12.4, 14.0, 15.6])
    ids0 = np.arange(1, 10)
    flt = TrajectoryFilter(_hetero_map(), types0, ids0,
                           np.column_stack([np.zeros(9), np.zeros(9), z0]))
    assert flt.layers == {'sheet_1': [1, 2], 'sheet_2': [1]}

    # A later frame, written in another order and with the atoms moved.
    order = np.array([8, 0, 4, 2, 6, 1, 3, 7, 5])
    types, ids = types0[order], ids0[order]
    flt.set_layer(('sheet_1', 2), False)
    shown_ids = sorted(ids[flt.visible_mask(types, ids)].tolist())
    assert shown_ids == [1, 2, 3, 7, 8, 9]

    flt.interface_only()          # no tip: the two highest layers
    assert flt.interface_layers() == (None, [('sheet_2', 1), ('sheet_1', 2)])
    assert sorted(ids[flt.visible_mask(types, ids)].tolist()) == [4, 5, 6, 7, 8, 9]


def test_types_missing_from_the_map_are_still_shown():
    flt = TrajectoryFilter(TypeMap(), np.array([1, 2]), np.array([1, 2]), np.zeros((2, 3)))
    assert flt.visible_mask(np.array([1, 2, 5]), np.array([1, 2, 3])).all()
    flt.set_element('5', False)
    assert flt.visible_mask(np.array([1, 2, 5]), np.array([1, 2, 3])).tolist() == [True, True, False]
