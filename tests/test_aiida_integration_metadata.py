"""Tests for CIF-derived lattice metadata extraction used in AiiDA registration."""

from pathlib import Path

import pytest

from src.aiida.integration import _extract_sheet_lattice_metadata


def _write_minimal_cif(path: Path, a: float, b: float, gamma: float) -> None:
    path.write_text(
        f"""
data_test
_symmetry_space_group_name_H-M   'P 1'
_cell_length_a   {a}
_cell_length_b   {b}
_cell_length_c   20.0
_cell_angle_alpha   90
_cell_angle_beta    90
_cell_angle_gamma   {gamma}

loop_
  _atom_site_type_symbol
  _atom_site_label
  _atom_site_fract_x
  _atom_site_fract_y
  _atom_site_fract_z
  C C1 0.0 0.0 0.5
        """.strip() + "\n",
        encoding='utf-8',
    )


def test_extract_metadata_uses_explicit_cif_path(tmp_path: Path) -> None:
    cif_path = tmp_path / 'sheet_hex.cif'
    _write_minimal_cif(cif_path, a=3.18, b=3.18, gamma=120.0)

    config = {'2D': {'mat': 'h-MoS2', 'cif_path': str(cif_path)}}
    metadata = _extract_sheet_lattice_metadata(config, tmp_path)

    assert metadata['lattice_system_2d'] == 'hexagonal'
    assert metadata['lattice_a'] == 3.18
    assert metadata['lattice_b'] == 3.18
    assert metadata['lattice_angle_gamma'] == pytest.approx(120.0)


def test_extract_metadata_falls_back_to_provenance_cif_folder(tmp_path: Path) -> None:
    prov_dir = tmp_path / 'provenance'
    cif_dir = prov_dir / 'cif'
    cif_dir.mkdir(parents=True)
    fallback_cif = cif_dir / 'black_phosphorus.cif'
    _write_minimal_cif(fallback_cif, a=3.3, b=4.5, gamma=90.0)

    config = {'2D': {'mat': 'black-phosphorus'}}
    metadata = _extract_sheet_lattice_metadata(config, prov_dir)

    assert metadata['lattice_system_2d'] == 'orthorhombic'
    assert metadata['lattice_a'] == 3.3
    assert metadata['lattice_b'] == 4.5


def test_extract_metadata_returns_empty_when_no_cif_available(tmp_path: Path) -> None:
    metadata = _extract_sheet_lattice_metadata({'2D': {'mat': 'unknown'}}, tmp_path)
    assert metadata == {}
