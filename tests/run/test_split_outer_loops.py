"""Which `outer_loop` keys each builder splits into separate run scripts.

`run.expand._run_scripts_per_build` consumes `SPLIT_OUTER_LOOPS` to promise a
job count, so a wrong value makes the GUI promise scripts the build never
writes. The static scans and the indent hold+retract never read the lateral
drive, so they split by load only (indent) or not at all (PES).
"""
import pytest

from frictionsim2d.builders.afm.hetero import HeteroIndentSimulation
from frictionsim2d.builders.afm.indent import IndentSimulation
from frictionsim2d.builders.afm.pes_tip import HeteroPESTipSimulation, PESTipSimulation
from frictionsim2d.builders.sheetonsheet.pes_sheet import (
    HeteroPESSheetSimulation,
    PESSheetSimulation,
)


@pytest.mark.parametrize("cls, expected", [
    (IndentSimulation, frozenset({"force"})),
    (HeteroIndentSimulation, frozenset({"force"})),
    (PESTipSimulation, frozenset()),
    (HeteroPESTipSimulation, frozenset()),
    (PESSheetSimulation, frozenset()),
    (HeteroPESSheetSimulation, frozenset()),
])
def test_split_outer_loops_by_class(cls, expected):
    assert cls.SPLIT_OUTER_LOOPS == expected


def test_hetero_indent_runs_the_indent_template_not_the_hetero_slide():
    assert HeteroIndentSimulation.SLIDE_TEMPLATE == "afm/indent.lmp"


def test_slide_builders_split_by_speed():
    from frictionsim2d.builders.afm.base import AFMSimulation
    from frictionsim2d.builders.afm.hetero import HeteroAFMSimulation
    from frictionsim2d.builders.sheetonsheet.flake_slide import FlakeSlideSimulation
    from frictionsim2d.builders.sheetonsheet.hetero import HeteroSheetOnSheetSimulation
    assert AFMSimulation.SPLIT_OUTER_LOOPS == frozenset({"force", "scan_angle", "scan_speed"})
    assert HeteroAFMSimulation.SPLIT_OUTER_LOOPS == AFMSimulation.SPLIT_OUTER_LOOPS
    assert HeteroSheetOnSheetSimulation.SPLIT_OUTER_LOOPS == frozenset({"scan_speed"})
    assert FlakeSlideSimulation.SPLIT_OUTER_LOOPS == frozenset({"scan_speed"})


@pytest.mark.parametrize("outer_loop, speeds, expected", [
    ("scan_speed", [1.0, 2.5], ["slide_1ms.in", "slide_2p5ms.in"]),
    ("scan_speed", [1.0], []),          # one speed: the caller writes slide.in
    ("pressure", [1.0, 2.0], []),       # hetero/flake keep pressure in-script
])
def test_write_per_speed_for_the_sheet_slides(tmp_path, outer_loop, speeds, expected):
    from types import SimpleNamespace
    from frictionsim2d.builders.sheetonsheet.hetero import HeteroSheetOnSheetSimulation
    sim = HeteroSheetOnSheetSimulation.__new__(HeteroSheetOnSheetSimulation)
    sim.config = SimpleNamespace(general=SimpleNamespace(outer_loop=outer_loop, scan_speed=speeds))
    sim.output_dir, sim.z_box = tmp_path, None
    sim.render_template = lambda _name, ctx: f"speed {ctx['scan_speed_config']}\n"
    wrote = sim._write_per_speed("hetero/slide.lmp", {})
    assert wrote is bool(expected)
    if expected:
        assert sorted(p.name for p in (tmp_path / "lammps").glob("*.in")) == expected
        assert (tmp_path / "lammps" / expected[1]).read_text() == f"speed {speeds[1]}\n"
