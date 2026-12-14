"""Tests for AFMSimulation builder layer sweep behavior."""

import json
import logging
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from frictionsim2d.builders.afm import AFMSimulation
from frictionsim2d.builders.construction import components
from frictionsim2d.data.models import NM_TO_EV_A2
from tests.builders.test_builders import MOS2_CIF, MOS2_POT
from tests.helpers.afm import _make_afm_config, _prepare_builder_for_slide_write, _seed_builder_state

# The langevin fixes embed a fresh `{{ range(1, 999999) | random }}` seed on
# every render (see afm/slide.lmp), so raw output can't be pinned literally.
# Normalize both seeds to a fixed placeholder before comparing.
_SEED_RE = re.compile(
    r'(langevin [\d.]+ [\d.]+ \$\(100\.0\*dt\) )\d+( zero yes)'
)


def _normalize_random_seeds(content: str) -> str:
    return _SEED_RE.sub(r'\1SEED\2', content)


# Captured from AFMSimulation.write_inputs() with outer_loop unset, on the
# `_make_afm_config` fixture config, before the scan_angle split was added.
# Pins that the unset (default) path is byte-identical to today.
_EXPECTED_SLIDE_UNSET_OUTER_LOOP = """\
# LAMMPS input script for AFM Sliding Simulation

variable        speed equal 2.0

variable        find equal 10.0


variable        a equal 0.0


clear
units           metal
atom_style      atomic
boundary        p p p

neighbor        0.3 bin
neigh_modify every 1 delay 0 check yes

timestep        0.001
thermo          100000
comm_style      tiled

# A load whose system.in ramp halted (common/halt.lmp) or never ran has no
# load_*.data: skip it rather than let read_data end the whole script.
variable        load_file string out/L1/data/load_$(v_find)N.data
variable        have_load equal is_file(${load_file})
if              "${have_load} == 0" then &
                "print '# SKIP no ${load_file}'" &
                "jump SELF slide_next"
read_data       ${load_file}
include         out/L1/lammps/system.in.settings

group           2D type 3
velocity        2D zero angular



dump            sys all atom 10000 out/L1/visuals/slide_f$(v_find)_a${a}_s${speed}.lammpstrj

balance         1.0 rcb

fix             sub_fix sub_fix setforce 0.0 0.0 0.0
fix             tip_f tip_fix rigid/nve single force * on on on torque * off off off

compute         temp_tip tip_thermo temp/partial 0 1 0
fix             lang_tip tip_thermo langevin 300.0 300.0 $(100.0*dt) SEED zero yes tally yes
fix_modify      lang_tip temp temp_tip

compute         temp_sub sub_thermo temp/partial 0 1 0
fix             lang_sub sub_thermo langevin 300.0 300.0 $(100.0*dt) SEED zero yes tally yes
fix_modify      lang_sub temp temp_sub

group           nve_apply subtract all sub_fix tip_fix
fix             nve_all nve_apply nve

# --- runaway-temperature guard ----------------------------------------------
variable        halt_T equal temp
fix             halt_hot all halt 1000 v_halt_T > 3000.0 error continue message yes

compute         COM_top 2D_all com
variable        comx equal c_COM_top[1]
variable        comy equal c_COM_top[2]
variable        comz equal c_COM_top[3]

compute         COM_tip tip_fix com
variable        comx_tip equal c_COM_tip[1]
variable        comy_tip equal c_COM_tip[2]
variable        comz_tip equal c_COM_tip[3]

# --- observable registry channels (spec §3) ---------------------------------
compute T_sheet 2D_all temp
compute cz_tip_s tip_all reduce min z
compute COM_L1 layer_1 com
compute eint tip_all group/group 2D_all pair yes
compute peat_tip_all tip_all pe/atom
compute pesum_tip_all tip_all reduce sum c_peat_tip_all
compute peat_sub_all sub_all pe/atom
compute pesum_sub_all sub_all reduce sum c_peat_sub_all
compute peat_2D_all 2D_all pe/atom
compute pesum_2D_all 2D_all reduce sum c_peat_2D_all
compute coordc 2D_all coord/atom cutoff 5.0 group tip_all
compute contacts 2D_all reduce sum c_coordc
compute satom 2D_all stress/atom NULL
compute sxx 2D_all reduce sum c_satom[1]
compute syy 2D_all reduce sum c_satom[2]
variable etot equal etotal
variable pe_now equal pe
variable ke_now equal ke
variable w_lang_tip equal f_lang_tip
variable w_lang_sub equal f_lang_sub
variable temp_sheet equal c_T_sheet
variable tip_min_z equal c_cz_tip_s
variable comx_L1 equal c_COM_L1[1]
variable comy_L1 equal c_COM_L1[2]
variable comz_L1 equal c_COM_L1[3]
variable e_int equal c_eint
variable pe_tip_all equal c_pesum_tip_all
variable pe_sub_all equal c_pesum_sub_all
variable pe_2D_all equal c_pesum_2D_all
variable n_contact equal c_contacts
variable sxx_2d equal c_sxx
variable syy_2d equal c_syy

run             0

variable        Ftotal equal -v_find/1.602176634
variable        n equal v_Ftotal/count(tip_fix)
fix             forcetip tip_fix aveforce 0.0 0.0 $n

variable        fz_tip equal f_forcetip[3]*1.602176634

variable        fx_spr equal f_spr[1]*1.602176634
variable        fy_spr equal f_spr[2]*1.602176634

fix             damp tip_fix viscous 6.25

variable        spring_x equal cos(v_a*PI/180)
variable        spring_y equal sin(v_a*PI/180)
variable        drive_vx equal v_spring_x*v_speed/100
variable        drive_vy equal v_spring_y*v_speed/100

run             0
variable        virtual_x equal xcm(tip_fix,x)+30.0*v_spring_x
variable        virtual_y equal xcm(tip_fix,y)+30.0*v_spring_y
variable        virtual_z equal xcm(tip_fix,z)

create_atoms    3 single $(v_virtual_x) $(v_virtual_y) $(v_virtual_z) units box
group           virtual type 3
velocity        virtual set 0.0 0.0 0.0

fix             spr tip_fix spring couple virtual 3.1207545372303813 0.0 0.0 NULL 30.0
fix             move_virtual virtual move linear $(v_drive_vx) $(v_drive_vy) 0.0

# Output fixes AFTER the drive block: fix spr must exist before any tier can
# sample v_fx_spr. With Nrepeat=1, ave/time samples IMMEDIATELY at setup when
# the (restored) timestep is a multiple of Nfreq — the load_*.data timestep
# always is a multiple of 100, so fc_raw defined earlier fires at run 0 and
# dies on the missing fix. (The legacy fc_ave survived the same layout only
# because Nrepeat=1000's phase shift never aligns.)
fix             fc_win all ave/time 1 1000 1000 v_fz_tip v_fx_spr v_fy_spr v_comx v_comy v_comz v_comx_tip v_comy_tip v_comz_tip v_etot v_pe_now v_ke_now v_w_lang_tip v_w_lang_sub v_temp_sheet v_tip_min_z v_comx_L1 v_comy_L1 v_comz_L1 file out/L1/results/friction_f$(v_find)_a${a}_s${speed}_layer1.txt title1 "# schema=2 lf_units=nN family=afm"
fix             fc_raw all ave/time 100 1 100 v_fx_spr v_fy_spr v_fz_tip v_comx_tip v_comy_tip v_comz_tip file out/L1/results/raw_f$(v_find)_a${a}_s${speed}_layer1.txt title1 "# schema=2 lf_units=nN family=afm"
fix             fc_pa all ave/time 1000 1 1000 v_e_int v_pe_tip_all v_pe_sub_all v_pe_2D_all v_n_contact v_sxx_2d v_syy_2d file out/L1/results/peratom_f$(v_find)_a${a}_s${speed}_layer1.txt title1 "# schema=2 lf_units=nN family=afm"


run             500000
if              "$(v_halt_T) > 3000.0" then &
                "print '# HALT stage=slide load=$(v_find) angle=$(v_a) speed=$(v_speed) T=$(v_halt_T) step=$(step)' append out/L1/results/halted.txt screen yes" &
                "jump SELF slide_next"


# Final-state retention (spec §5 F6): the post-slide configuration is always
# available for contact/deflection reconstruction — never lucky again.
write_data      out/L1/data/final_f$(v_find)N_a$(v_a).data

# A halted or skipped point jumps here, past its write_data.
label           slide_next"""


def test_afm_build_creates_an_l_n_directory_tree_per_layer(tmp_path: Path, monkeypatch) -> None:
    """Build creates an L{n} directory tree on disk for every requested layer.

    The component builders and LAMMPS-facing steps are stubbed (a real build
    needs lmp); ``_create_directories`` is real, so the L{n} claim is checked
    against the filesystem, not inferred from a mock having been called.
    """
    config = _make_afm_config(tmp_path, layers=[2, 4])
    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))

    def mock_build_sheet(*_args, **kwargs):
        return (
            tmp_path / f"sheet_L{kwargs['n_layers_override']}.lmp",
            {"xlo": 0, "xhi": 100, "ylo": 0, "yhi": 100, "zlo": 0, "zhi": 20},
            3.0,
        )

    monkeypatch.setattr("frictionsim2d.builders.construction.components.build_sheet", mock_build_sheet)
    monkeypatch.setattr("frictionsim2d.builders.afm.AFMSimulation._init_provenance", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "frictionsim2d.builders.afm.AFMSimulation._get_substrate_box_dims",
        lambda _self: {"xlo": 0.0, "xhi": 100.0, "ylo": 0.0, "yhi": 100.0, "zlo": -5.0, "zhi": 0.0},
    )
    monkeypatch.setattr(
        "frictionsim2d.builders.afm.AFMSimulation._build_components",
        lambda _self, _build_dir: (tmp_path / "tip.lmp", 20.0, tmp_path / "sub.lmp"),
    )
    monkeypatch.setattr("frictionsim2d.builders.afm.AFMSimulation._generate_potentials",
                        lambda _self, _n: object())
    monkeypatch.setattr("frictionsim2d.builders.afm.AFMSimulation._calculate_z_positions",
                        lambda _self, _n, _r: None)
    monkeypatch.setattr("frictionsim2d.builders.afm.AFMSimulation.write_inputs",
                        lambda _self, _n: None)
    monkeypatch.setattr("frictionsim2d.builders.afm.AFMSimulation._generate_hpc_scripts",
                        lambda *_a, **_k: None)

    builder.build()

    assert sorted(builder.output_dir_layer.keys()) == [2, 4]
    for n in (2, 4):
        layer_dir = builder.output_dir_layer[n]
        assert layer_dir == tmp_path / "out" / f"L{n}"
        assert layer_dir.is_dir()
        for sub_dir in ("visuals", "results", "lammps", "data"):
            assert (layer_dir / sub_dir).is_dir(), f"L{n}/{sub_dir} missing"


def test_afm_finite_sheet_computes_box_and_center_offsets(tmp_path: Path) -> None:
    """Finite-sheet mode should use substrate x/y as box and center the sheet."""
    config = _make_afm_config(tmp_path, layers=[1])
    config.general.finite_sheet = True
    config.sub.x = 160.0
    config.sub.y = 140.0

    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    builder.sheet_dims = {
        "xlo": 0.0,
        "xhi": 100.0,
        "ylo": 0.0,
        "yhi": 100.0,
        "zlo": 0.0,
        "zhi": 12.0,
    }
    builder.box_dims = {
        "xlo": 0.0,
        "xhi": 160.0,
        "ylo": 0.0,
        "yhi": 140.0,
        "zlo": -5.0,
        "zhi": 0.0,
    }

    offsets = builder._compute_sheet_offset()

    assert builder.box_dims["xhi"] == 160.0
    assert builder.box_dims["yhi"] == 140.0
    assert offsets == {"x": 30.0, "y": 20.0}


@pytest.mark.parametrize(
    "box_xhi, box_yhi, match",
    [
        # sub_x (90) < sheet_x (100) -- checked before y or either margin.
        pytest.param(90.0, 140.0, "smaller than sheet x", id="sub_x_too_small"),
        # sub_x (140) clears sheet_x; sub_y (90) < sheet_y (100).
        pytest.param(140.0, 90.0, "smaller than sheet y", id="sub_y_too_small"),
        # both spans clear the sheet; margin_x (10) <= lj_cutoff (11).
        pytest.param(110.0, 140.0,
                     "Final built substrate x-span delta must be greater than LJ cutoff",
                     id="margin_x_too_small"),
        # margin_x (12) clears lj_cutoff; margin_y (10) <= lj_cutoff (11).
        pytest.param(112.0, 110.0,
                     "Final built substrate y-span delta must be greater than LJ cutoff",
                     id="margin_y_too_small"),
    ],
)
def test_afm_finite_sheet_validates_final_substrate_dims(
    tmp_path: Path, box_xhi: float, box_yhi: float, match: str
) -> None:
    """Final substrate dims from .lmp should be validated, not only requested config dims.

    Parametrized over all four raise branches (builders-afm.md finding 2):
    previously only the margin_x case was exercised, leaving sub_x < sheet_x,
    sub_y < sheet_y and margin_y <= lj_cutoff untested.
    """
    config = _make_afm_config(tmp_path, layers=[1])
    config.general.finite_sheet = True
    config.sub.x = 160.0
    config.sub.y = 140.0
    config.settings.potential.lj_cutoff = 11.0

    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    builder.sheet_dims = {
        "xlo": 0.0,
        "xhi": 100.0,
        "ylo": 0.0,
        "yhi": 100.0,
        "zlo": 0.0,
        "zhi": 12.0,
    }
    # Simulate post-build substrate dimensions read from sub.lmp.
    builder.box_dims = {
        "xlo": 0.0,
        "xhi": box_xhi,
        "ylo": 0.0,
        "yhi": box_yhi,
        "zlo": -5.0,
        "zhi": 0.0,
    }

    with pytest.raises(ValueError, match=match):
        builder._validate_final_substrate_dims()


def _builder_with_pm_types(tmp_path: Path, types) -> AFMSimulation:
    config = _make_afm_config(tmp_path, layers=[2])
    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    builder.pm[2] = SimpleNamespace(types=types)
    return builder


class _NoSheetIds:
    def get_layer_group_string(self, component, layer):
        return '3'

    def ids_by_component(self, component):
        return []


class _Raises:
    def get_layer_group_string(self, component, layer):
        raise RuntimeError("boom")

    def ids_by_component(self, component):
        return [3]


@pytest.mark.parametrize("types", [SimpleNamespace(), _NoSheetIds(), _Raises()],
                         ids=["missing-methods", "no-sheet-ids", "raises"])
def test_layer_groups_unavailable_fails_safe(tmp_path: Path, types) -> None:
    """builders-afm.md finding 3: a broken types stand-in fails safe to False.

    Missing methods ("exotic builder"), no sheet ids, or a raising lookup must
    not crash write_inputs -- they silently disable the zref block and the
    layer-resolved COM channels instead.
    """
    builder = _builder_with_pm_types(tmp_path, types)
    assert builder._layer_groups_available(2) is False


@pytest.mark.parametrize("angles, rendered", [
    ([2.0, 10.0, 4.0], "2.0 10.0 4.0"),
    ([0.0, 2.0, 6.0, 10.0], "0.0 2.0 6.0 10.0"),
])
def test_afm_scan_angle_list_with_force_gate(tmp_path: Path, angles, rendered) -> None:
    """Explicit angle lists are used directly (no interval expansion), with a separate force gate."""
    config = _make_afm_config(tmp_path, layers=[1])
    config.general.force = [2.0, 5.0, 10.0, 20.0, 30.0]
    config.general.scan_angle = angles
    config.general.scan_angle_force = 30.0

    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    slide_path = _prepare_builder_for_slide_write(builder, tmp_path)
    slide_script = slide_path.read_text(encoding="utf-8")

    assert f"variable        a index {rendered}" in slide_script
    assert "variable        scan_angle_force equal 30.0" in slide_script
    assert "abs(v_find-v_scan_angle_force) < 1.0e-12" in slide_script


def test_afm_scan_angle_force_accepts_multiple_targets(tmp_path: Path) -> None:
    """scan_angle_force should support lists of target force values."""
    config = _make_afm_config(tmp_path, layers=[1])
    config.general.force = [2.0, 5.0, 10.0, 20.0, 30.0]
    config.general.scan_angle = [0.0, 45.0, 90.0]
    config.general.scan_angle_force = [10.0, 30.0]

    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    slide_path = _prepare_builder_for_slide_write(builder, tmp_path)
    slide_script = slide_path.read_text(encoding="utf-8")

    assert "variable        scan_angle_force index 10.0 30.0" in slide_script
    assert "abs(v_find-v_scan_angle_force) < 1.0e-12" in slide_script
    assert "then \"next scan_angle_force\"" in slide_script


@pytest.mark.parametrize("forces, names", [
    ([2.0, 5.0, 10.0], ["slide_f10N.in", "slide_f2N.in", "slide_f5N.in"]),
    ([2.0, 5.0], ["slide_f2N.in", "slide_f5N.in"]),   # two loads already split
])
def test_afm_outer_loop_force_splits_slide_per_load(tmp_path: Path, forces, names) -> None:
    """outer_loop=force emits one slide_f<load>N.in per load, sharing system.in."""
    config = _make_afm_config(tmp_path, layers=[1])
    config.general.force = forces
    config.general.outer_loop = "force"

    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    _prepare_builder_for_slide_write(builder, tmp_path)
    lammps_dir = tmp_path / "out" / "L1" / "lammps"

    # One shared system.in; one slide script per load; no monolithic slide.in.
    assert (lammps_dir / "system.in").exists()
    assert not (lammps_dir / "slide.in").exists()
    slide_scripts = sorted(p.name for p in lammps_dir.glob("slide_*.in"))
    assert slide_scripts == names

    # system.in still writes every load's data file (full force loop retained).
    system_script = (lammps_dir / "system.in").read_text(encoding="utf-8")
    assert "variable        find index " + " ".join(str(f) for f in forces) in system_script

    # Each split slide reads its own load and pins a scalar force (no force loop).
    slide_5 = (lammps_dir / "slide_f5N.in").read_text(encoding="utf-8")
    assert "variable        load_file string out/L1/data/load_$(v_find)N.data" in slide_5
    assert "variable        find equal 5.0" in slide_5
    assert "label           force_loop" not in slide_5


def test_afm_outer_loop_force_single_load_stays_slide_in(tmp_path: Path) -> None:
    """A single load keeps slide.in so the combined system+slide HPC path applies."""
    config = _make_afm_config(tmp_path, layers=[1])
    config.general.force = [10.0]
    config.general.outer_loop = "force"

    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    _prepare_builder_for_slide_write(builder, tmp_path)
    lammps_dir = tmp_path / "out" / "L1" / "lammps"

    assert (lammps_dir / "slide.in").exists()
    assert not list(lammps_dir.glob("slide_f*.in"))


def test_afm_slide_unset_outer_loop_matches_pinned_baseline(tmp_path: Path) -> None:
    """outer_loop unset must emit byte-identical slide.in to today (pinned)."""
    config = _make_afm_config(tmp_path, layers=[1])

    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    slide_path = _prepare_builder_for_slide_write(builder, tmp_path)
    slide_script = slide_path.read_text(encoding="utf-8")

    assert _normalize_random_seeds(slide_script.rstrip()) == _EXPECTED_SLIDE_UNSET_OUTER_LOOP


@pytest.mark.parametrize("angles, names", [
    ([0.0, 30.0, 60.0], ["slide_a0.in", "slide_a30.in", "slide_a60.in"]),
    ([0.0, 30.0], ["slide_a0.in", "slide_a30.in"]),   # two angles already split
])
def test_afm_outer_loop_scan_angle_splits_slide_per_angle(tmp_path: Path, angles, names) -> None:
    """outer_loop=scan_angle emits one slide_a<angle>.in per angle, sharing system.in."""
    config = _make_afm_config(tmp_path, layers=[1])
    config.general.scan_angle = angles
    config.general.outer_loop = "scan_angle"

    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    _prepare_builder_for_slide_write(builder, tmp_path)
    lammps_dir = tmp_path / "out" / "L1" / "lammps"

    # One shared system.in; one slide script per angle; no monolithic slide.in.
    assert (lammps_dir / "system.in").exists()
    assert not (lammps_dir / "slide.in").exists()
    slide_scripts = sorted(p.name for p in lammps_dir.glob("slide_*.in"))
    assert slide_scripts == names

    # Each split slide pins a scalar angle (no in-script angle loop).
    slide_30 = (lammps_dir / "slide_a30.in").read_text(encoding="utf-8")
    assert "variable        a equal 30.0" in slide_30
    assert "label           angle_loop" not in slide_30
    assert "variable        a index" not in slide_30

    slide_0 = (lammps_dir / "slide_a0.in").read_text(encoding="utf-8")
    assert "variable        a equal 0.0" in slide_0
    if 60.0 in angles:
        slide_60 = (lammps_dir / "slide_a60.in").read_text(encoding="utf-8")
        assert "variable        a equal 60.0" in slide_60


def test_afm_outer_loop_scan_angle_single_angle_stays_slide_in(tmp_path: Path) -> None:
    """A single angle keeps slide.in so the combined system+slide HPC path applies."""
    config = _make_afm_config(tmp_path, layers=[1])
    config.general.scan_angle = [15.0]
    config.general.outer_loop = "scan_angle"

    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    _prepare_builder_for_slide_write(builder, tmp_path)
    lammps_dir = tmp_path / "out" / "L1" / "lammps"

    assert (lammps_dir / "slide.in").exists()
    assert not list(lammps_dir.glob("slide_a*.in"))


def test_afm_outer_loop_scan_angle_rejects_scan_angle_force(tmp_path: Path) -> None:
    """The split can't honor a force-selective angle filter; reject it clearly.

    scan_angle_force restricts which force value(s) the scan_angle list applies
    to (afm/slide.lmp's angle_loop gate at line ~140). Splitting into one script
    per angle applies each angle to every force value in that script, silently
    dropping the filter -- so reject the combination instead of changing what
    the physics means.
    """
    config = _make_afm_config(tmp_path, layers=[1])
    config.general.force = [2.0, 5.0, 10.0]
    config.general.scan_angle = [0.0, 30.0, 60.0]
    config.general.scan_angle_force = 5.0
    config.general.outer_loop = "scan_angle"

    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    _seed_builder_state(builder, tmp_path)

    with pytest.raises(ValueError, match="scan_angle_force"):
        builder.write_inputs(1)


def test_afm_explicit_tip_x_ignores_tip_x_offset(tmp_path: Path) -> None:
    """Explicit tip_x should be used exactly; tip_x_offset should not be applied."""
    config = _make_afm_config(tmp_path, layers=[1])
    config.tip.tip_x = 33.0
    config.tip.tip_x_offset = 7.5

    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    layer_dir = _prepare_builder_for_slide_write(builder, tmp_path).parent
    system_script = (layer_dir / "system.in").read_text(encoding="utf-8")

    assert "shift 33.0" in system_script


def test_write_provenance_git_failure_falls_back_loudly(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """builders-afm.md finding 4: the git rev-parse/status except was silent.

    An environment where git is absent or the repo is a detached copy (a
    plausible HPC-node scenario) must still produce a complete
    provenance.json (git_commit='unknown', git_dirty=False) -- but must now
    also log why, instead of a provenance record silently missing its two
    identity fields with zero trace in the log.
    """
    def _raise(*_args, **_kwargs):
        raise FileNotFoundError("git: command not found")

    # Object-form (mirrors tests/interfaces/test_atomsk.py's identical
    # subprocess-boundary pattern): patches the same `subprocess` module
    # object base.py's `import subprocess` resolves at call time.
    monkeypatch.setattr(subprocess, "run", _raise)

    config = _make_afm_config(tmp_path, layers=[1])
    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))

    with caplog.at_level(logging.WARNING):
        slide_path = _prepare_builder_for_slide_write(builder, tmp_path)
    layer_dir = slide_path.parent.parent  # lammps/slide.in -> L1

    provenance = json.loads((layer_dir / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["git_commit"] == "unknown"
    assert provenance["git_dirty"] is False
    assert any("git" in rec.message.lower() and "provenance" in rec.message.lower()
               for rec in caplog.records)


def test_afm_explicit_tip_y_ignores_tip_y_offset(tmp_path: Path) -> None:
    """Explicit tip_y should be used exactly; tip_y_offset should not be applied."""
    config = _make_afm_config(tmp_path, layers=[1])
    config.tip.tip_y = 41.0
    config.tip.tip_y_offset = -3.0

    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    layer_dir = _prepare_builder_for_slide_write(builder, tmp_path).parent
    system_script = (layer_dir / "system.in").read_text(encoding="utf-8")

    assert " 41.0 " in system_script


def _freestanding_afm_cfg(tmp_path, layers=(4,)):
    from frictionsim2d.core.config import AFMSimulationConfig, load_settings
    pot = tmp_path / "d.sw"; pot.write_text("# pot", encoding="utf-8")
    cif = tmp_path / "d.cif"; cif.write_text("# cif", encoding="utf-8")
    return AFMSimulationConfig(**{
        "general": {"temp": 300.0, "force": [2.0], "scan_speed": 2.0, "finite_sheet": False},
        "2D": {"mat": "h-MoS2", "pot_type": "sw", "pot_path": str(pot),
               "cif_path": str(cif), "x": 40.0, "y": 40.0, "layers": list(layers)},
        "tip": {"mat": "Si", "pot_type": "sw", "pot_path": str(pot),
                "cif_path": str(cif), "r": 25.0, "amorph": "c"},
        "pes": {"grid_n": 8},
        "settings": load_settings().model_dump(),
    })


def test_provenance_skips_absent_substrate(tmp_path):
    from frictionsim2d.builders.afm import AFMSimulation
    cfg = _freestanding_afm_cfg(tmp_path)
    builder = AFMSimulation(cfg, output_dir=str(tmp_path / "o"))

    # Spy on which components get recorded: the guard must SKIP the absent
    # substrate while still recording the present components. This fails if the
    # guard is removed (i.e. ('sub', None) is passed unconditionally).
    seen = []
    builder._add_component_files_to_provenance = lambda name, config: seen.append(name)

    builder._init_provenance()  # must not raise on a None substrate
    assert "sub" not in seen
    assert {"sheet", "tip"} <= set(seen)

LMP = shutil.which("lmp_serial")


def _afm_provenance(layer_dir: Path) -> dict:
    return json.loads((layer_dir / "provenance.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("method, expected", [
    ("virtual_atom", (8.0 / NM_TO_EV_A2, 37.5)),
    ("smd", (8.0 / NM_TO_EV_A2, 0.0)),
    ("fix_move", (None, None)),
])
def test_afm_provenance_records_the_drive_spring(tmp_path, method, expected):
    config = _make_afm_config(tmp_path, layers=[1])
    config.general.driving_spring = 8.0
    config.tip.r = 25.0
    config.settings.simulation.drive_method = method
    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    layer_dir = _seed_builder_state(builder, tmp_path)
    builder.write_inputs(1)
    prov = _afm_provenance(layer_dir)
    assert prov["drive_k"] == pytest.approx(expected[0])
    assert prov["drive_rest_length"] == pytest.approx(expected[1])
    if method == "virtual_atom":
        # the exact N/m -> eV/A^2 constant, not the old literal 16.02 (0.49938)
        assert prov["drive_k"] == pytest.approx(0.499321, abs=1e-6)


@pytest.mark.skipif(LMP is None, reason="lmp_serial not on PATH")
def test_a_bilayer_with_lat_c_unset_records_the_minimised_value(tmp_path, monkeypatch):
    config = _make_afm_config(tmp_path, layers=[2])
    config.sheet.lat_c = None
    # Real material files so the real build_sheet runs end to end; only the
    # LAMMPS instance that minimises the interlayer distance is faked.
    config.sheet.mat = "h-MoS2"
    config.sheet.pot_path = MOS2_POT
    config.sheet.cif_path = MOS2_CIF
    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))

    config.sheet.x = config.sheet.y = 12.0

    real_create = components.create_lammps_instance

    class _MinimisedLatC:
        """The real LAMMPS instance, except the minimised lat_c is a known value."""

        def __init__(self):
            self._lmp = real_create()

        def extract_variable(self, name, group, vartype):
            if name == "lat_c":
                return 6.15
            return self._lmp.extract_variable(name, group, vartype)

        def __getattr__(self, name):
            return getattr(self._lmp, name)

    monkeypatch.setattr(components, "create_lammps_instance", _MinimisedLatC)
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    builder._build_sheet_for_layers(build_dir, 2)  # pylint: disable=protected-access
    assert builder.lat_c == pytest.approx(6.15)

    # Seed the rest of the state without overwriting lat_c / the unit cell.
    keep = (builder.lat_c, dict(builder.sheet_unit_cell), dict(builder.sheet_dims))
    layer_dir = _seed_builder_state(builder, tmp_path)
    builder.lat_c, builder.sheet_unit_cell, builder.sheet_dims = keep
    builder.sheet_paths[2] = builder.sheet_paths[1]
    builder.sheet_paths[2].write_text("# dummy\n", encoding="utf-8")
    builder.output_dir_layer[2] = layer_dir.parent / "L2"
    builder.relative_run_dir_layer[2] = Path("out") / "L2"
    builder.z_positions[2] = builder.z_positions[1]
    builder.groups[2] = builder.groups[1]
    builder.pm[2] = builder.pm[1]

    contexts = []
    original = builder.render_template

    def spy(name, context):
        contexts.append(context)
        return original(name, context)

    monkeypatch.setattr(builder, "render_template", spy)
    builder.write_inputs(2)

    geometry = _afm_provenance(layer_dir.parent / "L2")["geometry"]
    assert geometry["lat_c"] == pytest.approx(6.15)
    assert geometry["lat_c"] == contexts[0]["lat_c"]
    assert geometry["lat_c_source"] == "minimised"
    # Measured on the real monolayer, so cross-check against the real files.
    assert geometry["cell_a"] == pytest.approx(
        builder.sheet_unit_cell["xhi"] - builder.sheet_unit_cell["xlo"])
    assert geometry["cell_a"] > 0
    assert geometry["atoms_per_layer"] > 0
    assert geometry["layer_thickness"] > 0


def test_a_monolayer_has_no_interlayer_distance(tmp_path):
    config = _make_afm_config(tmp_path, layers=[1])
    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    layer_dir = _seed_builder_state(builder, tmp_path)
    builder.write_inputs(1)
    geometry = _afm_provenance(layer_dir)["geometry"]
    assert geometry["lat_c"] is None
    assert geometry["lat_c_source"] == "not_applicable"
    assert geometry["tip_r"] == 20.0


# --------------------------------------------------------------------------- #
# Interlayer styles between the AFM sheet's own layers (interlayer-potential-
# choice Task 5). data/afm_lj_snapshot/ was captured from examples/afm_config.ini
# at 956989a, before any of this was wired into the AFM family.
# --------------------------------------------------------------------------- #

from tests.helpers.afm import REPO_ROOT, build_example_afm, normalised_lammps_files  # noqa: E402

AFM_LJ_SNAPSHOT = Path(__file__).parent / "data" / "afm_lj_snapshot"


def test_afm_lj_byte_identical(tmp_path, monkeypatch):
    """interlayer_style=lj (the default): every L*/lammps/ file equals the snapshot."""
    got = normalised_lammps_files(
        build_example_afm(tmp_path, monkeypatch, "afm_config.ini"))
    want = {str(p.relative_to(AFM_LJ_SNAPSHOT)): p.read_text(encoding="utf-8")
            for p in sorted(AFM_LJ_SNAPSHOT.rglob("*")) if p.is_file()}
    assert sorted(got) == sorted(want)
    for name, text in want.items():
        assert got[name] == text, name


def _small_afm(tmp_path, monkeypatch, layers, style, builder_cls=AFMSimulation,
               ini="indent_config.ini", **general):
    """examples/indent_config.ini geometry (60x60 sheet, r15 tip) as a plain AFM run."""
    return build_example_afm(
        tmp_path, monkeypatch, ini, builder_cls,
        general={"interlayer_style": style, "force": [5], "outer_loop": None, **general},
        **{"2D": {"layers": layers, "lat_c": 6.15}})


def _settings_lines(out: Path, n: int):
    text = (out / f"L{n}" / "lammps" / "system.in.settings").read_text(encoding="utf-8")
    return text.splitlines()


def _data_atom_types(path: Path) -> int:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().endswith("atom types"):
            return int(line.split()[0])
    raise AssertionError(f"no 'atom types' line in {path}")


def test_afm_ilp_trilayer(tmp_path, monkeypatch):
    """3-layer MoS2 + ilp: ILP over the sheet only, tip/sub NULL, lj/cut to the tip."""
    out = _small_afm(tmp_path, monkeypatch, [3], "ilp")
    lines = _settings_lines(out, 3)
    ilp = [ln for ln in lines if ln.startswith("pair_coeff * * ilp/tmd")]
    assert len(ilp) == 1
    emap = ilp[0].split("#")[0].split()[5:]
    # sub (Si, 3 Langevin types) + tip (Si, 3) and the virtual drive atom ->
    # NULL; the sheet: 3 layers x (Mo, S top, S bottom).
    assert emap[:6] == ["NULL"] * 6
    assert sorted(emap[6:15]) == ["Mo"] * 3 + ["S"] * 6
    assert emap[15:] == ["NULL"] * (len(emap) - 15)
    assert any(ln.startswith("pair_style hybrid/overlay") and "ilp/tmd" in ln
               for ln in lines)
    # The sheet's layers meet through ILP only; tip-sheet and sub-sheet stay lj/cut.
    lj = [ln for ln in lines if " lj/cut " in ln and ln.startswith("pair_coeff")]
    assert not [ln for ln in lj if "(L" in ln]
    tip_ids = set(range(4, 7))
    sheet_ids = set(range(7, 16))

    def _ids(tok):
        lo, _, hi = tok.partition("*")
        return set(range(int(lo), int(hi or lo) + 1))
    assert any(_ids(ln.split()[1]) & tip_ids and _ids(ln.split()[2]) & sheet_ids
               for ln in lj)

    # Data file and potential manager agree on the split types.
    assert _data_atom_types(out / "build" / "h-MoS2_3.lmp") == 9

    system = (out / "L3" / "lammps" / "system.in").read_text(encoding="utf-8")
    slide = (out / "L3" / "lammps" / "slide.in").read_text(encoding="utf-8")
    for script in (system, slide):
        assert "fix             mol_ids all property/atom mol ghost yes" in script
        sets = re.findall(r"^set group (\S+) mol (\d+)$", script, re.M)
        assert sets == [("layer_1", "1"), ("layer_2", "2"), ("layer_3", "3")]
        # Molecule IDs come after the include that defines the layer groups.
        assert script.index("include ") < script.index("fix             mol_ids")
    # load_*.data is read back with a plain read_data: no Molecules section.
    assert re.search(r"^write_data\s+\S+/load_\$\(v_find\)N\.data nofix$", system, re.M)


def test_afm_single_layer_ilp_noop(tmp_path, monkeypatch, caplog):
    """A monolayer has no sheet layers to couple: ilp builds exactly like lj, one log line."""
    lj = normalised_lammps_files(_small_afm(tmp_path / "lj", monkeypatch, [1], "lj"))
    with caplog.at_level(logging.INFO, logger="frictionsim2d.builders.afm.base"):
        ilp_out = _small_afm(tmp_path / "ilp", monkeypatch, [1], "ilp")
    ilp = normalised_lammps_files(ilp_out)
    assert ilp == lj
    notes = [r for r in caplog.records if "single-layer sheet" in r.getMessage()]
    assert len(notes) == 1


@pytest.mark.parametrize("style", ["lj_g", "kc"])
def test_afm_bilayer_other_styles(tmp_path, monkeypatch, style):
    """lj_g keeps the layer lj/cut plus KC/z; kc swaps it for KC-full. Both leave the tip lj/cut."""
    extra = {}
    if style == "kc":
        # No KC-full parametrisation ships for MoS2: the carbon one, relabelled.
        cc = (REPO_ROOT / "frictionsim2d" / "data" / "potentials" / "kc" / "CC.KC-full").read_text(
            encoding="utf-8").splitlines()
        params = next(ln for ln in cc if ln.strip() and not ln.startswith("#")).split()[2:]
        kc = tmp_path / "MoS2.KC-full"
        kc.write_text("".join(f"{a} {b} {' '.join(params)}\n"
                              for a in ("Mo", "S") for b in ("Mo", "S")), encoding="utf-8")
        extra["interlayer_file"] = str(kc)
    out = _small_afm(tmp_path, monkeypatch, [2], style, **extra)
    lines = _settings_lines(out, 2)
    layer_lj = [ln for ln in lines if " lj/cut " in ln and "(L" in ln]
    slide = (out / "L2" / "lammps" / "slide.in").read_text(encoding="utf-8")
    if style == "lj_g":
        assert layer_lj
        assert sum("kolmogorov/crespi/z" in ln for ln in lines if ln.startswith("pair_coeff")) == 3
        assert "mol_ids" not in slide
    else:
        assert not layer_lj
        assert any(ln.startswith("pair_coeff * * kolmogorov/crespi/full") for ln in lines)
        assert "set group layer_2 mol 2" in slide


def test_afm_flake_with_ilp_is_refused(tmp_path, monkeypatch):
    """The flake would get split ilp/tmd types its data file does not have."""
    with pytest.raises(ValueError, match="flake"):
        build_example_afm(
            tmp_path, monkeypatch, "afm_flake_config.ini",
            general={"interlayer_style": "ilp"},
            **{"2D": {"layers": [2], "lat_c": 6.15}})


# --- per-deck dump switches: system.in has its own --------------------------

def _dump_lines(path: Path) -> list:
    return [l for l in path.read_text(encoding="utf-8").splitlines()
            if l.startswith("dump ")]


@pytest.mark.parametrize("dump, freq, system_dump, slide_dump", [
    # Each deck follows its own switch and frequency.
    ({"system_init": False, "slide": True}, {"system_init": 500, "slide": 200},
     None, "200"),
    ({"system_init": True, "slide": False}, {"system_init": 500, "slide": 200},
     "500", None),
    # A settings file without 'system_init' keeps today's decks: it follows 'slide'.
    ({"slide": True}, {"slide": 200}, "200", "200"),
    ({"slide": False}, {"slide": 200}, None, None),
])
def test_afm_system_and_slide_dumps_are_switched_separately(
        tmp_path: Path, dump, freq, system_dump, slide_dump) -> None:
    config = _make_afm_config(tmp_path, layers=[1])
    config.settings.output.dump = dump
    config.settings.output.dump_frequency = freq
    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    lammps_dir = _seed_builder_state(builder, tmp_path) / "lammps"
    builder.write_inputs(1)

    for name, expected in (("system.in", system_dump), ("slide.in", slide_dump)):
        lines = _dump_lines(lammps_dir / name)
        if expected is None:
            assert not lines, f"{name}: {lines}"
        else:
            assert len(lines) == 1 and lines[0].split()[4] == expected, f"{name}: {lines}"


def test_default_dump_frequencies_match() -> None:
    """Both decks default to one frame per 10000 steps (user ruling, 2026-12-04)."""
    from frictionsim2d.core.config import OutputSettings  # pylint: disable=import-outside-toplevel
    assert OutputSettings().dump_frequency == {"system_init": 10000, "slide": 10000}


@pytest.mark.parametrize("tip, expected", [
    ({"dspring": 0.016}, "fix             damp tip_fix viscous 1.0\n"),
    ({"dspring": None, "damping_ratio": 0.1},
     "fix             damp tip_fix viscous $(0.1*2.0*sqrt("),
    ({"dspring": None, "damping_ratio": None}, "fix             damp tip_fix viscous 0.0\n"),
], ids=["absolute", "ratio", "neither"])
def test_tip_damping_follows_whichever_field_is_set(tmp_path, monkeypatch, tip, expected):
    """dspring is an absolute damping, damping_ratio a fraction of critical;
    with neither set the tip is undamped."""
    from tests.helpers.afm import build_example_afm
    out = build_example_afm(tmp_path, monkeypatch, "afm_config.ini", tip=tip,
                            **{"2D": {"layers": [1]}})
    slide = (out / "L1" / "lammps" / "slide.in").read_text(encoding="utf-8")
    assert expected in slide


def test_single_material_matched_substrate_tiles_the_sheet_box(tmp_path, monkeypatch, caplog):
    """[sub] amorph = c, match = true under one sheet material: the crystalline
    substrate is strained onto the periodic sheet box, as in a hetero stack."""
    from tests.helpers.afm import build_example_afm
    from frictionsim2d.builders.utils.lammps_data import get_model_dimensions
    import logging
    with caplog.at_level(logging.INFO):
        out = build_example_afm(tmp_path, monkeypatch, "afm_config.ini",
                                sub={"amorph": "c", "match": True},
                                **{"2D": {"layers": [1]}})
    assert any("crystalline-matched substrate" in r.getMessage() for r in caplog.records)
    build = out / "build"
    sub, sheet = get_model_dimensions(build / "sub.lmp"), None
    sheet_files = [p for p in build.glob("*.lmp") if p.name not in ("sub.lmp",)
                   and not p.name.startswith(("tip", "sub"))]
    sheet = get_model_dimensions(sorted(sheet_files)[0])
    for lo, hi in (("xlo", "xhi"), ("ylo", "yhi")):
        assert sub[hi] - sub[lo] == pytest.approx(sheet[hi] - sheet[lo], abs=1e-3)


def test_afm_outer_loop_scan_speed_splits_slide_per_speed(tmp_path: Path) -> None:
    """outer_loop=scan_speed emits one slide_<v>ms.in per speed, each with a
    scalar speed (no in-script speed loop), sharing system.in."""
    config = _make_afm_config(tmp_path, layers=[1])
    config.general.scan_speed = [2.0, 8.0]
    config.general.outer_loop = "scan_speed"

    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    _prepare_builder_for_slide_write(builder, tmp_path)
    lammps_dir = tmp_path / "out" / "L1" / "lammps"

    assert (lammps_dir / "system.in").exists()
    assert not (lammps_dir / "slide.in").exists()
    assert sorted(p.name for p in lammps_dir.glob("slide_*.in")) == ["slide_2ms.in", "slide_8ms.in"]
    fast = (lammps_dir / "slide_8ms.in").read_text(encoding="utf-8")
    assert "variable        speed equal 8.0" in fast
    assert "label           speed_loop" not in fast


def test_provenance_names_the_amorphous_block_used(tmp_path: Path) -> None:
    """An amorphous substrate's library block is recorded by its quench key,
    the same key the lookup (make_amorphous) used."""
    from frictionsim2d.builders.construction.amorphous import QuenchKey
    config = _make_afm_config(tmp_path, layers=[1])
    config.sub.amorph = "a"
    config.tip.amorph = "c"
    builder = AFMSimulation(config, output_dir=str(tmp_path / "out"))
    blocks = builder._amorphous_blocks()
    key = QuenchKey.from_settings(config.sub.mat, config.sub.pot_path, config.settings.quench)
    assert blocks == {"substrate": {"key8": key.key8, "key_sha256": key.sha256,
                                    "block": f"amor_{config.sub.mat}__{key.key8}.lmp"}}
    config.sub.amorph = "c"
    assert builder._amorphous_blocks() is None
