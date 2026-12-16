"""The potential type read from the file (detect), its companions and staging."""
from pathlib import Path

import pytest

from frictionsim2d.core.config import check_stated_pot_type, infer_pot_type
from frictionsim2d.potentials.detect import (
    companion_files, detect_pot_type, retarget_tables, with_absolute_tables)
from frictionsim2d.potentials.manager import stage_potential_file
from frictionsim2d.potentials.utils import get_potential_element_order

REPO = Path(__file__).resolve().parents[2]
POT = REPO / 'frictionsim2d' / 'data' / 'potentials'
MAT = REPO / 'frictionsim2d' / 'data' / 'materials'


@pytest.mark.parametrize('rel, cif, expected', [
    ('sw/MoS2_wen.sw', None, 'sw/angle/table'),           # header + table entries
    ('sw/MoS2_kurniawan.sw', None, 'sw/angle/table'),
    ('sw/mos2_jiang3.sw', None, 'sw/mod'),                # "uses sw/mod" comment
    ('sw/mos2_jiang2.sw', 'h-MoS2.cif', 'sw/mod'),         # structure test only
    ('sw/tmd.sw', 'h-MoS2.cif', 'sw/mod'),                # structure test
    ('sw/MoS2_sevik.sw', 'h-MoS2.cif', 'sw'),
    ('sw/sw_lammps/h-MoS2.sw', 'h-MoS2.cif', 'sw'),
    ('sw/ws2_jrmidas.sw', 'h-WS2.cif', 'sw'),
    ('sw/Si.sw', None, 'sw'),
    ('tersoff/Si.tersoff.modc', None, 'tersoff/mod/c'),
    ('rebo/MoS.rebomos', None, 'rebomos'),
    ('meam/Bi.meam', None, 'meam'),
])
def test_library_types(rel, cif, expected):
    found = detect_pot_type(POT / rel, MAT / cif if cif else None)
    assert found.pot_type == expected, found.reason


def test_structure_test_names_the_offending_angle():
    found = detect_pot_type(POT / 'sw' / 'tmd.sw', MAT / 'h-MoS2.cif')
    assert found.route == 'structure'
    assert 'sw/mod' in found.reason and 'eV/atom' in found.reason


def test_unreadable_structure_falls_back_to_the_file(tmp_path):
    cif = tmp_path / 'x.cif'
    cif.write_text('#', encoding='utf-8')
    assert detect_pot_type(POT / 'sw' / 'MoS2_sevik.sw', cif).pot_type == 'sw'


def test_empty_sw_is_named_only_and_never_refuses(tmp_path):
    empty = tmp_path / 'dummy.sw'
    empty.write_text('', encoding='utf-8')
    assert detect_pot_type(empty).route == 'extension'
    check_stated_pot_type('tersoff', str(empty))          # nothing to contradict


def test_stated_type_must_match_the_file():
    with pytest.raises(ValueError, match=r"\[2D\] pot_type = sw does not match.*sw/angle/table"):
        check_stated_pot_type('sw', str(POT / 'sw' / 'MoS2_wen.sw'), section='2D')
    with pytest.raises(ValueError, match='uses sw/mod'):
        check_stated_pot_type('sw', str(POT / 'sw' / 'mos2_jiang3.sw'))
    check_stated_pot_type('sw/mod', str(POT / 'sw' / 'mos2_jiang3.sw'))
    check_stated_pot_type('sw/angle/table', str(POT / 'sw' / 'MoS2_wen.sw'))


def test_sw_mod_is_not_an_alias_for_a_plain_sw_file():
    """sw/mod with no keyword smooths every angle's three-body term, so it
    changes a plain SW file's physics: stating it was silently accepted and ran
    the Si tip and substrate under sw/mod (a hetero AFM run then blew up)."""
    with pytest.raises(ValueError, match='sw/mod is not a synonym'):
        check_stated_pot_type('sw/mod', str(POT / 'sw' / 'Si.sw'), section='tip')
    check_stated_pot_type('sw', str(POT / 'sw' / 'Si.sw'))


@pytest.mark.parametrize('stated, rel', [
    ('tersoff', 'meam/library.meam'),
    ('rebo', 'airebo/CH.airebo'),
    ('airebo', 'rebo/CH.rebo'),
    ('rebo', 'rebo/MoS.rebomos'),
    ('tersoff', 'tersoff/Si.tersoff.modc'),
    ('sw', 'vashishta/InP.vashishta'),
])
def test_a_type_named_by_the_extension_is_checked(stated, rel):
    with pytest.raises(ValueError, match='does not match the potential file'):
        check_stated_pot_type(stated, str(POT / rel))


def test_reax_c_is_the_one_alias():
    check_stated_pot_type('reax/c', str(POT / 'reaxff' / 'ffield.reax.CH'))


def test_blank_type_is_inferred():
    assert infer_pot_type(str(POT / 'sw' / 'MoS2_wen.sw')) == 'sw/angle/table'
    assert infer_pot_type(str(POT / 'sw' / 'tmd.sw'), str(MAT / 'h-MoS2.cif')) == 'sw/mod'


# -- tmd.sw: only the materials it describes ---------------------------------

@pytest.mark.parametrize('elements', [['Mo', 'S'], ['W', 'Se'], ['Mo', 'S', 'Se'], ['Mo', 'W', 'S']])
def test_tmd_accepts_what_it_describes(elements):
    order, _counts = get_potential_element_order(POT / 'sw' / 'tmd.sw', 'sw/mod', elements)
    assert sorted(order) == sorted(elements)


@pytest.mark.parametrize('elements, match', [
    (['S', 'Se'], 'no bond'),
    (['Nb', 'S'], 'no definition'),
])
def test_tmd_refuses_what_it_does_not(elements, match):
    with pytest.raises(ValueError, match=match):
        get_potential_element_order(POT / 'sw' / 'tmd.sw', 'sw/mod', elements)


# -- jrmidas: sublattice labels, not carbon -----------------------------------

@pytest.mark.parametrize('name, metal, chalcogen', [
    ('ws2_jrmidas.sw', 'W', 'S'), ('wse2_jrmidas.sw', 'W', 'Se')])
def test_jrmidas_labels_are_two_chalcogen_sublattices(name, metal, chalcogen):
    text = (POT / 'sw' / name).read_text(encoding='utf-8')
    rows = [line.split() for line in text.splitlines()
            if line.strip() and not line.startswith('#')]
    labels = {tok for row in rows for tok in row[:3] if not tok[0].isdigit()
              and not tok.startswith(('-', '.'))}
    assert 'C' not in labels
    assert {f'{chalcogen}1', f'{chalcogen}2'} <= labels
    order, counts = get_potential_element_order(POT / 'sw' / name, 'sw', [metal, chalcogen])
    assert order == [metal, chalcogen] and counts[chalcogen] == 2


# -- angle tables travel with the potential ----------------------------------

def test_companions_are_the_named_tables():
    sw = POT / 'sw' / 'MoS2_wen.sw'
    assert list(companion_files(sw, 'sw/angle/table')) == [POT / 'sw' / 'MoS2_wen.angle.table']
    assert not companion_files(POT / 'sw' / 'mos2_jiang3.sw', 'sw/mod')


def test_staging_copies_the_table_and_points_at_it(tmp_path):
    src = POT / 'sw' / 'MoS2_wen.sw'
    dest = tmp_path / 'run' / 'provenance' / 'potentials' / src.name
    dest.parent.mkdir(parents=True)
    staged = stage_potential_file(src, dest, prefix='run/provenance/potentials')
    assert staged == [dest.parent / 'MoS2_wen.angle.table']
    assert staged[0].read_bytes() == (POT / 'sw' / 'MoS2_wen.angle.table').read_bytes()
    text = dest.read_text(encoding='utf-8')
    assert ' run/provenance/potentials/MoS2_wen.angle.table ' in text
    assert ' MoS2_wen.angle.table ' not in text
    assert src.read_text(encoding='utf-8').count(' MoS2_wen.angle.table ') == 8   # source untouched


def test_staging_a_single_file_potential_copies_nothing_else(tmp_path):
    dest = tmp_path / 'mos2_jiang3.sw'
    assert stage_potential_file(POT / 'sw' / 'mos2_jiang3.sw', dest) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ['mos2_jiang3.sw']


def test_build_time_copy_names_tables_absolutely():
    copy = Path(with_absolute_tables(POT / 'sw' / 'MoS2_wen.sw'))
    assert copy != POT / 'sw' / 'MoS2_wen.sw'
    assert f" {POT / 'sw' / 'MoS2_wen.angle.table'} " in copy.read_text(encoding='utf-8')
    plain = POT / 'sw' / 'mos2_jiang3.sw'
    assert with_absolute_tables(plain) == str(plain)


def test_retarget_replaces_whole_tokens_only():
    text = 'Mo S S 1 2 x.table KEY spline 9\n# angle table: x.table\nyx.table'
    out = retarget_tables(text, {'x.table': 'p/x.table'})
    assert out.count('p/x.table') == 2 and 'yx.table' in out


@pytest.mark.parametrize('cmd, want', [
    ('pair_coeff * * sw 1 /p/Si.sw Si NULL # tip', 'pair_coeff * * /p/Si.sw Si NULL # tip'),
    ('pair_coeff * * sw/mod p/mos2_jiang3.sw Mo S', 'pair_coeff * * p/mos2_jiang3.sw Mo S'),
    ('pair_coeff * * sw/angle/table 2 run/MoS2_wen.sw Mo S # sheet',
     'pair_coeff * * run/MoS2_wen.sw Mo S # sheet'),
])
def test_non_hybrid_lines_drop_a_style_with_a_slash(cmd, want):
    from frictionsim2d.potentials.manager import PotentialManager
    assert PotentialManager._strip_hybrid_prefix(cmd) == want  # pylint: disable=protected-access


# -- MEAM: a parameter file and its library ----------------------------------

def test_meam_parameter_file_finds_its_library():
    from frictionsim2d.potentials.detect import meam_files, meam_library_elements
    library, param = meam_files(POT / 'meam' / 'Bi.meam')
    assert library == POT / 'meam' / 'library.meam' and param == POT / 'meam' / 'Bi.meam'
    assert meam_files(library) == (library, None)
    assert {'Bi', 'In'} <= set(meam_library_elements(library))
    assert list(companion_files(POT / 'meam' / 'Bi.meam', 'meam')) == [library]


def test_meam_parameter_file_without_a_library_is_refused(tmp_path):
    from frictionsim2d.potentials.detect import meam_files
    lone = tmp_path / 'Bi.meam'
    lone.write_text((POT / 'meam' / 'Bi.meam').read_text(encoding='utf-8'), encoding='utf-8')
    with pytest.raises(FileNotFoundError, match='library.meam'):
        meam_files(lone)


def _bi_tip(tmp_path):
    from ase.build import bulk
    from ase.io import write
    from frictionsim2d.core.config import TipConfig
    cif = tmp_path / 'Bi.cif'
    write(str(cif), bulk('Bi', 'sc', a=3.2))
    return TipConfig(mat='Bi', pot_path=str(POT / 'meam' / 'Bi.meam'), cif_path=str(cif),
                     r=20.0, amorph='c', dspring=0.1)


def test_meam_pair_coeff_names_library_elements_and_parameters(tmp_path):
    from frictionsim2d.core.config import load_settings
    from frictionsim2d.potentials.manager import PotentialManager
    tip = _bi_tip(tmp_path)
    assert tip.pot_type == 'meam'
    pots = tmp_path / 'pots'
    pm = PotentialManager(load_settings(), potentials_dir=pots, potentials_prefix='pots')
    pm.register_component('tip', tip)
    pm.add_self_interaction('tip')
    line = pm.self_interaction_commands[0].split('#')[0].split()
    assert line[3:7] == ['meam', 'pots/library.meam', 'Bi', 'pots/Bi.meam']
    assert set(line[7:]) == {'Bi'}
    assert sorted(p.name for p in pots.iterdir()) == ['Bi.meam', 'library.meam']


def test_shipped_meam_library_parses_in_lammps(tmp_path):
    """Every library entry is the 19 values LAMMPS reads (the Bi entry once
    ran its element and lattice together), and Bi evaluates."""
    lammps = pytest.importorskip('lammps')
    del lammps
    from frictionsim2d.interfaces.lammps import create_lammps_instance
    lib = POT / 'meam' / 'library.meam'
    lmp = create_lammps_instance()
    try:
        for cmd in ['units metal', 'atom_style atomic', 'lattice sc 3.2',
                    'region b block 0 3 0 3 0 3', 'create_box 1 b', 'create_atoms 1 box',
                    'mass 1 208.98', 'pair_style meam',
                    f"pair_coeff * * {lib} Bi {POT / 'meam' / 'Bi.meam'} Bi", 'run 0']:
            lmp.command(cmd)
        per_atom = lmp.get_thermo('pe') / lmp.get_natoms()
    finally:
        lmp.close()
    assert -2.5 < per_atom < -1.5
