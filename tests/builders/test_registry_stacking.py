"""Homostack stacking by Hod's registry index (stack_type = ri_min / ri_max)."""
import pytest

from frictionsim2d.builders.construction import components
from frictionsim2d.core.config import SheetConfig


def _square_layer(path, a=3.0, n=4):
    """One atom per a x a cell, n x n cells: the hollow site is (a/2, a/2)."""
    atoms = [(i * a, j * a) for i in range(n) for j in range(n)]
    lines = ["square layer", "", f"{len(atoms)} atoms", "1 atom types", "",
             f"0 {n * a} xlo xhi", f"0 {n * a} ylo yhi", "-5 5 zlo zhi", "",
             "Masses", "", "1 12.0", "", "Atoms # atomic", ""]
    lines += [f"{k + 1} 1 {x} {y} 0.0" for k, (x, y) in enumerate(atoms)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


_UNIT = {'xlo': 0.0, 'xhi': 3.0, 'ylo': 0.0, 'yhi': 3.0}


def test_ri_min_is_the_hollow_site_and_ri_max_full_overlap(tmp_path):
    layer = _square_layer(tmp_path / "layer.data")
    assert components.registry_stacking_shift(layer, _UNIT, 'ri_min') == pytest.approx((1.5, 1.5))
    assert components.registry_stacking_shift(layer, _UNIT, 'ri_max') == pytest.approx((0.0, 0.0))


def test_registry_shift_repeats_on_every_layer():
    shifts = components.calculate_layer_shifts('x', _UNIT, n_layers=3, stacking_type='ri_min',
                                               base_shift=(1.5, 1.5))
    assert shifts == [(0.0, 0.0), (1.5, 1.5), (3.0, 3.0)]


def test_registry_stacking_needs_the_shift():
    with pytest.raises(ValueError, match="registry-index shift"):
        components.calculate_layer_shifts('x', _UNIT, n_layers=2, stacking_type='ri_min')


def test_registry_scan_needs_three_unit_cells(tmp_path):
    layer = _square_layer(tmp_path / "small.data", n=2)
    with pytest.raises(ValueError, match="at least 3 unit cells"):
        components.registry_stacking_shift(layer, _UNIT, 'ri_min')


@pytest.mark.parametrize("given, stored", [("ab", "AB"), ("AA", "AA"), ("RI_MIN", "ri_min"),
                                           ("ri_max", "ri_max")])
def test_stack_type_is_normalised(tmp_path, given, stored):
    cif, pot = tmp_path / "a.cif", tmp_path / "a.sw"
    cif.write_text("#", encoding="utf-8")
    pot.write_text("#", encoding="utf-8")
    sheet = SheetConfig(mat="h-MoS2", pot_type="sw", pot_path=str(pot), cif_path=str(cif),
                        x=10, y=10, layers=[2], stack_type=given)
    assert sheet.stack_type == stored


def test_unknown_stack_type_is_refused(tmp_path):
    cif, pot = tmp_path / "a.cif", tmp_path / "a.sw"
    cif.write_text("#", encoding="utf-8")
    pot.write_text("#", encoding="utf-8")
    with pytest.raises(ValueError, match="AA, AB, ri_min or ri_max"):
        SheetConfig(mat="h-MoS2", pot_type="sw", pot_path=str(pot), cif_path=str(cif),
                    x=10, y=10, layers=[2], stack_type="ABC")
