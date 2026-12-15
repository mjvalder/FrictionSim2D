"""An MLIP given as a folder of models: which one a run takes."""
import json
import logging
import zipfile
from pathlib import Path

import pytest

from frictionsim2d.core.config import resolve_model_folders, section_pot_types
from frictionsim2d.potentials.mlip_folder import (
    choose_model, folder_models, mace_elements, model_framework)

REPO = Path(__file__).resolve().parents[2]
MAT = REPO / 'frictionsim2d' / 'data' / 'materials'
Z = {'S': 16, 'Mo': 42, 'Si': 14, 'W': 74, 'Se': 34}


def _mace(folder: Path, *elements) -> Path:
    path = folder / f"mace-{'-'.join(elements)}.json"
    path.write_text(json.dumps({'num_channels': 8, 'atomic_numbers': sorted(Z[e] for e in elements),
                                'weights': [0.0] * 10}, indent=4), encoding='utf-8')
    return path


def _deepmd(folder: Path, name='dpa.pth') -> Path:
    path = folder / name
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('model/data.pkl', b'x')
    return path


def test_frameworks_are_read_from_the_files(tmp_path):
    mace = _mace(tmp_path, 'Mo', 'S')
    pth = _deepmd(tmp_path)
    (tmp_path / 'notes.json').write_text('{"a": 1}', encoding='utf-8')
    (tmp_path / 'fake.pth').write_text('not a zip', encoding='utf-8')
    assert model_framework(mace) == 'mace' and mace_elements(mace) == {'Mo', 'S'}
    assert model_framework(pth) == 'deepmd'
    assert model_framework(tmp_path / 'notes.json') is None
    assert model_framework(tmp_path / 'fake.pth') is None
    assert [fw for _p, fw in folder_models(tmp_path)] == ['deepmd', 'mace']


def test_mace_takes_the_export_for_exactly_the_elements(tmp_path):
    _mace(tmp_path, 'Mo', 'S', 'Si')
    exact = _mace(tmp_path, 'Mo', 'S')
    choice = choose_model(tmp_path, ['S', 'Mo'])
    assert choice.path == exact and choice.pot_type == 'mace'


def test_mace_falls_back_to_the_smallest_cover_with_a_warning(tmp_path, caplog):
    _mace(tmp_path, 'Mo', 'S', 'Si', 'W')
    small = _mace(tmp_path, 'Mo', 'S', 'Si')
    with caplog.at_level(logging.WARNING):
        assert choose_model(tmp_path, ['Mo', 'S']).path == small
    assert 'symmetrix_extract_mace' in caplog.text and 'Mo S' in caplog.text


def test_mace_without_a_cover_is_refused_with_the_export_command(tmp_path):
    _mace(tmp_path, 'Mo', 'S')
    with pytest.raises(ValueError, match=r'no MACE export covering Se-W.*--chemical-symbols Se W'):
        choose_model(tmp_path, ['W', 'Se'])


def test_an_even_tie_between_covers_is_refused(tmp_path):
    _mace(tmp_path, 'Mo', 'S', 'Si')
    _mace(tmp_path, 'Mo', 'S', 'W')
    with pytest.raises(ValueError, match='cover it equally'):
        choose_model(tmp_path, ['Mo', 'S'])


def test_deepmd_folder_holds_one_model(tmp_path):
    pth = _deepmd(tmp_path)
    assert choose_model(tmp_path, ['Mo', 'S', 'Si']).path == pth
    _deepmd(tmp_path, 'other.pth')
    with pytest.raises(ValueError, match='2 DeePMD models'):
        choose_model(tmp_path, ['Mo', 'S'])


def test_mixed_and_empty_folders_are_refused(tmp_path):
    with pytest.raises(ValueError, match='holds no MLIP model'):
        choose_model(tmp_path, ['Mo'])
    _mace(tmp_path, 'Mo', 'S')
    _deepmd(tmp_path)
    with pytest.raises(ValueError, match='deepmd and mace'):
        choose_model(tmp_path, ['Mo', 'S'])


def test_one_model_spans_every_component_naming_the_folder(tmp_path):
    """Tip (Si) and sheet (MoS2) share the folder: the Mo-S-Si export, not Mo-S."""
    _mace(tmp_path, 'Mo', 'S')
    both = _mace(tmp_path, 'Mo', 'S', 'Si')
    config = {
        '2D': {'cif_path': str(MAT / 'h-MoS2.cif'), 'pot_path': str(tmp_path)},
        'tip': {'cif_path': str(MAT / 'Si.cif'), 'pot_path': str(tmp_path)},
        'general': {'temp': 300},
    }
    out = resolve_model_folders(config)
    assert out['2D']['pot_path'] == out['tip']['pot_path'] == str(both)
    assert out['2D']['pot_type'] == out['tip']['pot_type'] == 'mace'
    assert out['general'] == {'temp': 300}


def test_a_stated_type_must_match_the_folder(tmp_path):
    _deepmd(tmp_path)
    config = {'2D': {'cif_path': str(MAT / 'h-MoS2.cif'), 'pot_path': str(tmp_path),
                     'pot_type': 'mace'}}
    with pytest.raises(ValueError, match='does not match the model folder'):
        resolve_model_folders(config)


def test_a_sheet_built_directly_resolves_its_folder(tmp_path):
    from frictionsim2d.core.config import SheetConfig
    exact = _mace(tmp_path, 'Mo', 'S')
    sheet = SheetConfig(cif_path=str(MAT / 'h-MoS2.cif'), pot_path=str(tmp_path),
                        x=10, y=10, layers=[1], lat_c=6.15)
    assert sheet.pot_type == 'mace' and sheet.pot_path == str(exact)


def test_section_type_of_a_folder_is_its_framework(tmp_path):
    _deepmd(tmp_path)
    assert section_pot_types({'pot_path': str(tmp_path)}) == ['deepmd']
    assert section_pot_types({'pot_path': str(tmp_path), 'pot_type': 'mace'}) == ['mace']
    assert section_pot_types({'pot_path': 'potentials/sw/mos2_jiang3.sw'}) == ['sw/mod']
    assert section_pot_types({'pot_path': 'potentials/sw/{mat}.sw'}) == [None]
