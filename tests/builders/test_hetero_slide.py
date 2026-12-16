"""Tests for D1 hetero sheet-on-sheet slide assembly helpers."""
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write
from frictionsim2d.core.config import SheetOnSheetSimulationConfig, load_settings
from frictionsim2d.builders.construction.hetero_stack import build_hetero_structure
from frictionsim2d.builders.sheetonsheet.hetero import (
    HeteroSheetOnSheetSimulation,
    compute_layer_zbands,
)
from frictionsim2d.builders.sheetonsheet import SheetOnSheetSimulation
from frictionsim2d.run.hpc_dispatch import generate_hpc_scripts_for_root
from frictionsim2d.run.simulate import _select_sheet_builder_cls
from tests.helpers.hetero import (
    MAT,
    POT,
    _read_friction_records,
    _referenced_input_paths,
    _run_lammps_slide,
    _staged_potential_paths,
)

LMP = shutil.which("lmp_serial")


def _settings():
    """Settings a full ``build()`` can complete on.

    ``hpc.modules`` gates job-script generation, which ``build()`` runs and
    (like every other builder in the package) does not swallow the failure of.
    Same one-liner ``test_hetero_afm`` uses for its full builds.
    """
    settings = load_settings()
    settings.hpc.modules = ["lammps"]
    return settings


def _hetero_2p2_config():
    raw = {
        "general": {"temp": 300, "scan_speed": 1, "hetero_stacking": "grouped"},
        "2D-1": {"mat": "h-MoS2", "cif_path": f"{MAT}/h-MoS2.cif", "pot_path": f"{POT}/mos2_jiang3.sw",
                 "pot_type": "sw/mod", "x": 12.0, "y": 12.0, "layers": [2]},
        "2D-2": {"mat": "h-WS2", "cif_path": f"{MAT}/h-WS2.cif", "pot_path": f"{POT}/sw_lammps/t-WS2.sw",
                 "pot_type": "sw", "x": 12.0, "y": 12.0, "layers": [2]},
    }
    return SheetOnSheetSimulationConfig(**raw, settings=_settings())


def _hetero_config(layers_a, layers_b):
    raw = {
        "general": {"temp": 300, "scan_speed": 1, "hetero_stacking": "grouped"},
        "2D-1": {"mat": "h-MoS2", "cif_path": f"{MAT}/h-MoS2.cif", "pot_path": f"{POT}/mos2_jiang3.sw",
                 "pot_type": "sw/mod", "x": 12.0, "y": 12.0, "layers": [layers_a]},
        "2D-2": {"mat": "h-WS2", "cif_path": f"{MAT}/h-WS2.cif", "pot_path": f"{POT}/sw_lammps/t-WS2.sw",
                 "pot_type": "sw", "x": 12.0, "y": 12.0, "layers": [layers_b]},
    }
    return SheetOnSheetSimulationConfig(**raw, settings=_settings())


@pytest.mark.skipif(LMP is None, reason="lmp_serial not on PATH (build_hetero_structure minimises the interface)")
def test_layer_zbands_partition_all_atoms(tmp_path):
    cfg = _hetero_2p2_config()
    stack = build_hetero_structure(cfg, cfg.settings, workdir=tmp_path)
    bands = compute_layer_zbands(stack.data_path, stack.layers)
    assert [b["idx"] for b in bands] == [1, 2, 3, 4]           # 2+2 -> 4 layers, bottom->top
    # ordered, non-overlapping
    for lo, hi in ((bands[i]["zhi"], bands[i+1]["zlo"]) for i in range(3)):
        assert lo <= hi + 1e-9
    # every atom falls in exactly one band
    z = read(str(stack.data_path), format="lammps-data").get_positions()[:, 2]
    for zi in z:
        hits = [b for b in bands if b["zlo"] <= zi <= b["zhi"]]
        assert len(hits) == 1, f"z={zi} in {len(hits)} bands"

    # Physical correctness: each band must contain exactly the atom count of
    # the layer actually placed at that z-order -- not merely satisfy a
    # contiguous non-overlapping split (any gap-clustering split, including a
    # WRONG one, would still satisfy the assertions above). Bands are ordered
    # bottom->top by layer placement (source native z-range + z-shift), which
    # is exact and independent of gap heuristics -- so this catches silent
    # mis-grouping that gap-clustering could produce for puckered layers
    # (e.g. black phosphorus, GeS) where an intra-layer sub-plane gap exceeds
    # an inter-layer gap.
    native_zrange = {}
    for layer in stack.layers:
        key = str(layer.source)
        if key not in native_zrange:
            zz = read(key, format="lammps-data").get_positions()[:, 2]
            native_zrange[key] = (float(zz.min()), float(zz.max()))
    layers_sorted_by_z = sorted(
        stack.layers,
        key=lambda layer: 0.5 * sum(native_zrange[str(layer.source)]) + layer.z,
    )
    assert len(layers_sorted_by_z) == len(bands)
    for band, layer in zip(bands, layers_sorted_by_z):
        expected = len(read(str(layer.source), format="lammps-data"))
        actual = int(np.sum((band["zlo"] <= z) & (z <= band["zhi"])))
        assert actual == expected, (
            f"band idx={band['idx']} (z=[{band['zlo']:.3f}, {band['zhi']:.3f}]) has "
            f"{actual} atoms, expected {expected} (atom count of the layer placed "
            f"at this z-order, source={layer.source})"
        )


def _write_zcol_atoms(path, zs, cell_xy=(10.0, 10.0)):
    """Write a minimal LAMMPS data file with one atom per given z (fixed xy)."""
    cell3 = np.array([
        [cell_xy[0], 0.0, 0.0],
        [0.0, cell_xy[1], 0.0],
        [0.0, 0.0, 50.0],
    ])
    positions = [[1.0 + 0.1 * i, 1.0, z] for i, z in enumerate(zs)]
    atoms = Atoms(symbols=["H"] * len(zs), positions=positions, cell=cell3, pbc=True)
    write(str(path), atoms, format="lammps-data", atom_style="atomic")
    return path


def test_layer_zbands_catches_puckered_layer_misgrouping(tmp_path):
    """Reviewer's counter-example: a puckered layer (two sub-planes with an
    INTERNAL z-gap larger than the real inter-layer gap) fools gap-clustering
    (the old "(n-1) largest z-gaps" heuristic) into cutting INSIDE the
    puckered layer instead of at the true material boundary -- silently
    mis-grouping atoms. Real puckered 2D materials (black phosphorus, GeS)
    can have exactly this shape. The placement-based fix (known `.source`
    native z-range + `.z` shift) is exact and immune to this, because it
    never looks at gaps at all.

    This test is RED against the old gap-clustering implementation and GREEN
    against the placement-based fix.
    """
    # Layer A: puckered, native atoms at z = 0.0 and 10.0 (internal gap 10.0),
    # placed with no z-shift -> occupies real z in {0.0, 10.0}.
    src_a = _write_zcol_atoms(tmp_path / "puckered_a.lmp", [0.0, 10.0])
    # Layer B: a single atom at native z = 0.0, placed with a 13.0 z-shift ->
    # occupies real z = 13.0. The true inter-layer gap (A's top at 10.0 to B's
    # bottom at 13.0) is only 3.0 -- smaller than A's own internal 10.0 gap.
    src_b = _write_zcol_atoms(tmp_path / "flat_b.lmp", [0.0])

    layers = [
        SimpleNamespace(source=src_a, z=0.0),
        SimpleNamespace(source=src_b, z=13.0),
    ]
    # The assembled structure is literally A's atoms (unshifted) + B's atom
    # shifted by 13.0 -- exactly what `read_data ... shift 0 0 13.0` produces.
    data_path = _write_zcol_atoms(tmp_path / "hetero.lmp", [0.0, 10.0, 13.0])

    bands = compute_layer_zbands(data_path, layers)
    assert [b["idx"] for b in bands] == [1, 2]

    z = read(str(data_path), format="lammps-data").get_positions()[:, 2]
    counts = [int(np.sum((b["zlo"] <= z) & (z <= b["zhi"]))) for b in bands]
    # Band 1 (layer A, the puckered layer) must contain BOTH of A's atoms;
    # band 2 (layer B) must contain exactly B's single atom. The old gap
    # heuristic instead cuts at the largest gap (A's own internal 10.0 gap),
    # yielding counts=[1, 2] -- silently wrong.
    assert counts == [2, 1], f"counts={counts} (old gap-clustering mis-groups this exact case)"


def _minimal_slide_context(layers):
    """Fill every key referenced by ``SheetOnSheetSimulation.write_inputs``'s
    ``base_context`` (frictionsim2d/builders/sheetonsheet.py), plus ``layers`` (Task 1's
    ``compute_layer_zbands`` output), so ``hetero/slide.lmp`` can render
    without hitting an undefined Jinja variable.
    """
    return {
        "temp": 300,
        "xlo": 0.0,
        "xhi": 40.0,
        "ylo": 0.0,
        "yhi": 40.0,
        "zhi": 40.0,
        "data_file": "run/build/hetero.data",
        "potential_file": "run/lammps/system.in.settings",
        "num_atom_types": 4,
        "ngroups": 4,
        "n_layers": 4,
        "constraint_mode": "none",
        "n_bond_types": 0,
        "drive_method": "virtual_atom",
        "thermostat_type": "langevin",
        "atom_style": "atomic",
        "pot_type": "sw",
        "has_internal_lj": True,
        "pressures": 0.0,
        "scan_speed_config": 1,
        "scan_angle_config": 0,
        "scan_angle_force": None,
        "timestep": 0.001,
        "thermo": 1000,
        "run_steps": 10000,
        "min_style": "cg",
        "minimization_command": "minimize 1.0e-8 1.0e-10 10000 100000",
        "neighbor_list": "2.0",
        "neigh_modify_command": "neigh_modify every 1 delay 0 check yes",
        "results_freq": 1000,
        "results_file_pattern": "run/results/friction_p${pressure}_a${a}_s${speed}",
        "dump_enabled": False,
        "dump_freq": 1000,
        "dump_file_pattern": "run/visuals/slide.lammpstrj",
        "driving_spring_ev": 3.121,
        "bond_spring_ev": 4.994,
        "lat_c": 3.16,
        "ev_a_to_nn": 160.2176634,
        "ev_a3_to_gpa": 160.2176634,
        "layers": layers,
    }


def _render_hetero_slide_for_test(context):
    """Render hetero/slide.lmp from a partial context, filling obs_ctx.

    Replaces the production `render_hetero_slide` + `_with_obs_ctx` pair, which
    had no caller outside these tests and was removed (decision row B4-1). The
    obs_ctx built here mirrors `HeteroSheetOnSheetSimulation._build_obs_ctx`:
    sim_type 'hetero', the fallback contact cutoff, and the interlayer filter
    applied UNCONDITIONALLY -- that last point is the property
    `test_hetero_build_obs_ctx_filters_the_interlayer_channels_unconditionally`
    pins against the real builder, so this stays a faithful stand-in rather
    than a second definition that could drift unnoticed.

    Same shape as `tests/builders/test_template_contract.py`'s own
    `_render_hetero_slide`, which has always built its obs_ctx this way.
    """

    from frictionsim2d.builders.afm.base import _CONTACT_CUTOFF_FALLBACK
    from frictionsim2d.builders.utils.obs_ctx import build_obs_ctx
    from frictionsim2d.interfaces.jinja import template_environment

    if "obs_ctx" not in context:
        interlayer = {"E_int_interlayer", "n_contact_il"}
        n_layers = context["n_layers"]
        context = {**context, "obs_ctx": build_obs_ctx(
            sim_type="hetero",
            n_layers=n_layers,
            results_file_pattern=context.get(
                "results_file_pattern", "results/friction.txt"),
            use_langevin=(context.get("thermostat_type") == "langevin"),
            enabled_tiers={"window": True, "raw": True, "peratom": True},
            contact_cutoff=_CONTACT_CUTOFF_FALLBACK,
            results_freq=context.get("results_freq", 1000),
            optional_channels=(),
            interface_layers=(n_layers // 2, n_layers // 2 + 1),
            extra_filter=lambda ob: ob.name not in interlayer,
        )}
    env = template_environment()
    return env.get_template("hetero/slide.lmp").render(context)


def test_hetero_build_obs_ctx_filters_the_interlayer_channels_unconditionally():
    """The builder's own obs_ctx must drop the interlayer channels ALWAYS.

    hetero/slide.lmp's `{% else %}` (non-many-body) branch never defines
    `variable e_int_il equal c_frict` -- only the `{% if has_internal_lj %}`
    branch's sibling variables exist -- so a filter that let E_int_interlayer
    through would hand `fix ave/time` a `v_e_int_il` LAMMPS has no variable
    for, failing at setup.

    Asserted against `HeteroSheetOnSheetSimulation._build_obs_ctx` directly
    rather than through the module-level `render_hetero_slide` helper this test
    used to go through (removed as unused -- decision row B4-1). That is the
    stronger form: the builder method is the only obs_ctx production ever
    builds. By default (every lj run) the filter drops both channels; only
    an ILP/KC run, whose script computes `v_e_int_il_all` from the interlayer
    sub-style, passes `interlayer_energy=True` -- see
    `test_hetero_interlayer_context_ilp`.
    """
    cfg = _hetero_2p2_config()
    sim = HeteroSheetOnSheetSimulation(cfg, "unused")

    obs_ctx = sim._build_obs_ctx(4, "results/friction.txt")

    # `build_obs_ctx` returns a plain dict of rendered LAMMPS text, so assert on
    # the emitted names. E_int_interlayer's native name is v_e_int_il (the token
    # the sheet baseline pins in its fc_pa line); n_contact_il's is v_n_contact_il.
    emitted = " ".join(str(value) for value in obs_ctx.values())
    assert "e_int_il" not in emitted
    assert "n_contact_il" not in emitted
    # The peratom tier's ONLY channel is E_int_interlayer, so filtering it
    # empties the tier and build_obs_ctx's emptiness gate must suppress fc_pa.
    assert obs_ctx["peratom_varlist"] == ""
    assert not obs_ctx["emit_peratom"]


def test_hetero_slide_renders_no_v_e_int_il_for_either_template_branch():
    """The same property at the template level, both branches.

    Complements the obs_ctx test above: that one pins what the builder
    produces, this one pins that neither rendered branch can reference a
    variable the template never defined.
    """
    layers = [{"idx": i, "zlo": 5.0 * i, "zhi": 5.0 * i + 3.0} for i in range(1, 5)]
    for has_internal_lj in (False, True):
        ctx = _minimal_slide_context(layers)
        ctx["has_internal_lj"] = has_internal_lj
        script = _render_hetero_slide_for_test(ctx)

        assert "v_e_int_il" not in script, f"has_internal_lj={has_internal_lj}"
        assert not any(
            line.startswith("fix ") and " fc_pa " in line
            for line in script.split("\n")
        ), f"has_internal_lj={has_internal_lj}"


def test_hetero_slide_defines_layer_groups_by_region():
    layers = [{"idx": i, "zlo": 5.0 * i, "zhi": 5.0 * i + 3.0} for i in range(1, 5)]
    ctx = _minimal_slide_context(layers)
    script = _render_hetero_slide_for_test(ctx)

    # Layer groups defined by region, NOT by `group layer_N type` (hetero
    # layers share atom types, so type-based groups are impossible).
    assert "region          reg_layer_1" in script or "region reg_layer_1" in script
    for i in range(1, 5):
        assert "group" in script and f"layer_{i}" in script
        assert f"group           layer_{i} region reg_layer_{i}" in script
    assert "group layer_1 type" not in script

    # Single read of the already-assembled hetero stack -- no `add append`
    # multi-stack read like the homogeneous template's create_box branch.
    assert script.count("read_data") == 1
    assert "add append" not in script

    # The homogeneous slide body (thermostat, drive, pressure, friction proxy)
    # is reused verbatim.
    assert "center" in script and "fix" in script
    assert "aveforce" in script


@pytest.mark.parametrize("layers", [(1, 1), (1, 2)], ids=["2-layers", "3-layers"])
def test_builder_requires_four_layers(tmp_path, layers):
    cfg = _hetero_config(*layers)  # 2 or 3 layers: both below MIN_LAYERS (4)
    sim = HeteroSheetOnSheetSimulation(cfg, str(tmp_path))
    with pytest.raises(ValueError, match=r"[Aa]t least 4"):
        sim.build()


@pytest.mark.skipif(LMP is None, reason="lmp_serial not on PATH (build_hetero_structure minimises the interface)")
def test_builder_writes_slide_in_referencing_hetero_stack(tmp_path):
    cfg = _hetero_2p2_config()
    sim = HeteroSheetOnSheetSimulation(cfg, str(tmp_path))
    sim.build()

    slide = next(Path(tmp_path).rglob("slide*.in"))
    text = slide.read_text()
    assert "hetero.data" in text                       # sources the assembled stack
    assert "system.in.settings" in text
    assert "group           layer_1 region" in text or "layer_1 region" in text


def _real_atom_types(data_path):
    """Parse the set of integer atom types present in a LAMMPS data file's
    ``Atoms`` section (i.e. the REAL types actually written to ``hetero.data``).

    Robust to the ``Atoms # atomic`` header and any following section
    (``Velocities`` ...): once inside ``Atoms``, data lines start with an
    integer atom id, so the first non-integer-leading line ends the section.
    """
    types = set()
    in_atoms = False
    for raw in Path(data_path).read_text().splitlines():
        s = raw.split("#", 1)[0].strip()
        if not s:
            continue
        if s.startswith("Atoms"):
            in_atoms = True
            continue
        if in_atoms:
            tok = s.split()
            if not tok[0].lstrip("-").isdigit():
                break  # reached the next section header
            if len(tok) >= 2:
                types.add(int(tok[1]))
    return types


@pytest.mark.skipif(LMP is None, reason="lmp_serial not on PATH (build_hetero_structure minimises the interface)")
def test_virtual_atom_drive_reserves_dedicated_nonreal_type(tmp_path):
    """Regression for the D1 CRITICAL bug: the default ``virtual_atom`` hetero
    drive reused ``num_atom_types = total_real_types`` for
    ``create_atoms``/``group virtual type N``, so the group grabbed the WHOLE
    highest-real-type sublattice (spread across the driven top AND the
    thermostatted center layer) and ``fix move`` rigidly dragged those REAL
    atoms -- wrong friction, silent.

    The fix reserves a DEDICATED non-interacting virtual type
    (``N = total_real + 1``, a type no real atom has), reads the data with
    ``extra/atom/types 1`` so the box has room for it, and writes its zero-LJ
    ``pair_coeff`` into ``system.in.settings``.

    RED on the pre-fix code (N == highest real type, IN real_types; no
    ``extra/atom/types``; no virtual pair_coeff), GREEN after.
    """
    cfg = _hetero_2p2_config()
    cfg.settings.simulation.drive_method = "virtual_atom"
    sim = HeteroSheetOnSheetSimulation(cfg, str(tmp_path))
    sim.build()

    slide = next(Path(tmp_path).rglob("slide*.in"))
    run_dir = slide.parent.parent
    data_path = run_dir / "hetero.data"
    settings_path = run_dir / "lammps" / "system.in.settings"

    real_types = _real_atom_types(data_path)
    assert real_types, "no atom types parsed from hetero.data"
    total_real = max(real_types)
    # Real types are a contiguous 1..total_real block (the PM spine).
    assert real_types == set(range(1, total_real + 1)), (
        f"real types {sorted(real_types)} are not the contiguous block "
        f"1..{total_real}"
    )
    n_virtual = total_real + 1
    # (a) The virtual driver is created/grouped on a type NO real atom has.
    assert n_virtual not in real_types
    text = slide.read_text()
    assert re.search(rf"create_atoms\s+{n_virtual}\s+single", text), (
        f"expected create_atoms of the reserved virtual type {n_virtual}; "
        f"slide.in:\n{text}"
    )
    assert re.search(rf"group\s+virtual\s+type\s+{n_virtual}\b", text), (
        f"expected 'group virtual type {n_virtual}' (a non-real type); slide.in "
        f"still groups a real type -> drags a real sublattice"
    )
    # (b) The box reserves the extra type or LAMMPS errors on create_atoms.
    assert "extra/atom/types 1" in text, (
        "read_data must reserve 'extra/atom/types 1' for the virtual type"
    )
    # (c) The settings declare the virtual type + its zero-LJ pair_coeff.
    settings_text = settings_path.read_text()
    assert f"pair_coeff * {n_virtual} lj/cut 1e-100 1e-100" in settings_text, (
        f"system.in.settings must carry the virtual type's zero-LJ pair_coeff "
        f"for type {n_virtual}; got:\n{settings_text}"
    )
    assert "Virtual atom" in settings_text  # mass N 1.0 #Virtual atom


@pytest.mark.skipif(LMP is None, reason="lmp_serial not on PATH (build_hetero_structure minimises the interface)")
def test_non_virtual_drive_reserves_no_virtual_type(tmp_path):
    """Guard the other drives: a ``fix_move`` (non-virtual) hetero slide must
    NOT reserve a virtual type -- no ``extra/atom/types``, no virtual
    ``create_atoms``/``group``, and ``num_atom_types`` stays == the real type
    count (settings declare no type beyond the highest real one).
    """
    cfg = _hetero_2p2_config()
    cfg.settings.simulation.drive_method = "fix_move"
    sim = HeteroSheetOnSheetSimulation(cfg, str(tmp_path))
    sim.build()

    slide = next(Path(tmp_path).rglob("slide*.in"))
    run_dir = slide.parent.parent
    data_path = run_dir / "hetero.data"
    settings_text = (run_dir / "lammps" / "system.in.settings").read_text()
    text = slide.read_text()

    assert "extra/atom/types" not in text
    assert "create_atoms" not in text
    assert not re.search(r"group\s+virtual\b", text)
    assert "1e-100" not in settings_text
    assert "Virtual atom" not in settings_text

    # num_atom_types stayed == total real types: no type beyond the highest
    # real one is declared in the settings spine.
    total_real = max(_real_atom_types(data_path))
    assert f"pair_coeff * {total_real + 1}" not in settings_text


def _single_material_config():
    """A homogeneous config with a single [2D] section -> cfg.sheets has length 1."""
    raw = {
        "general": {"temp": 300, "scan_speed": 1},
        "2D": {"mat": "h-MoS2", "cif_path": f"{MAT}/h-MoS2.cif", "pot_path": f"{POT}/mos2_jiang3.sw",
               "pot_type": "sw/mod", "x": 8, "y": 8, "layers": [4]},
    }
    return SheetOnSheetSimulationConfig(**raw, settings=load_settings())


def test_routing_selects_hetero_for_two_materials():
    assert _select_sheet_builder_cls("sheetonsheet", _hetero_2p2_config()) is HeteroSheetOnSheetSimulation


def test_routing_selects_homogeneous_for_single_material():
    cfg = _single_material_config()
    assert len(cfg.sheets) == 1
    assert _select_sheet_builder_cls("sheetonsheet", cfg) is SheetOnSheetSimulation


def _single_material_twist_config():
    """A single [2D] material with a twist angle -> same-material moiré."""
    raw = {
        "general": {"temp": 300, "scan_speed": 1, "twist_angle": 21.8},
        "2D": {"mat": "h-MoS2", "cif_path": f"{MAT}/h-MoS2.cif", "pot_path": f"{POT}/mos2_jiang3.sw",
               "pot_type": "sw/mod", "x": 4.0, "y": 4.0, "layers": [4]},
    }
    return SheetOnSheetSimulationConfig(**raw, settings=load_settings())


def test_routing_single_material_twist_selects_hetero():
    cfg = _single_material_twist_config()          # single [2D] + general.twist_angle
    assert len(cfg.sheets) == 1
    assert cfg.general.twist_angle is not None
    assert _select_sheet_builder_cls("sheetonsheet", cfg) is HeteroSheetOnSheetSimulation


def test_routing_single_material_no_twist_stays_homogeneous():
    cfg = _single_material_config()                # single [2D], no twist
    assert cfg.general.twist_angle is None
    assert _select_sheet_builder_cls("sheetonsheet", cfg) is SheetOnSheetSimulation


# --- Fix round 1: hetero sheet-on-sheet job names must not collide on material 2 ---

def test_hetero_sheet_job_name_differs_by_full_pair():
    """Two hetero sheet-on-sheet configs sharing material 1 but differing in
    material 2 must NOT produce the same HPC job name. Before the fix this
    builder had no _get_hpc_job_name override at all and fell back to
    SimulationBase's generic single-sheet default (friction_{sheet 1's mat}),
    the same sheet-1-alone collision confirmed on HeteroAFMSimulation."""
    raw_a = {
        "general": {"temp": 300, "scan_speed": 1, "hetero_stacking": "grouped"},
        "2D-1": {"mat": "h-MoS2", "cif_path": f"{MAT}/h-MoS2.cif", "pot_path": f"{POT}/mos2_jiang3.sw",
                 "pot_type": "sw/mod", "x": 12.0, "y": 12.0, "layers": [2]},
        "2D-2": {"mat": "h-WS2", "cif_path": f"{MAT}/h-WS2.cif", "pot_path": f"{POT}/sw_lammps/t-WS2.sw",
                 "pot_type": "sw", "x": 12.0, "y": 12.0, "layers": [2]},
    }
    raw_b = {
        "general": {"temp": 300, "scan_speed": 1, "hetero_stacking": "grouped"},
        "2D-1": {"mat": "h-MoS2", "cif_path": f"{MAT}/h-MoS2.cif", "pot_path": f"{POT}/mos2_jiang3.sw",
                 "pot_type": "sw/mod", "x": 12.0, "y": 12.0, "layers": [2]},
        "2D-2": {"mat": "h-WSe2", "cif_path": f"{MAT}/h-WS2.cif", "pot_path": f"{POT}/sw_lammps/t-WS2.sw",
                 "pot_type": "sw", "x": 12.0, "y": 12.0, "layers": [2]},
    }
    cfg_a = SheetOnSheetSimulationConfig(**raw_a, settings=load_settings())
    cfg_b = SheetOnSheetSimulationConfig(**raw_b, settings=load_settings())
    sim_a = HeteroSheetOnSheetSimulation(cfg_a, "out_a")
    sim_b = HeteroSheetOnSheetSimulation(cfg_b, "out_b")
    name_a, name_b = sim_a._get_hpc_job_name(), sim_b._get_hpc_job_name()
    assert name_a != name_b
    assert name_a == "friction_h-MoS2+h-WS2"
    assert name_b == "friction_h-MoS2+h-WSe2"


# --- HPC job scripts for a hetero run ------------------------------------- #

@pytest.mark.skipif(LMP is None, reason="lmp_serial not on PATH (build_hetero_structure minimises the interface)")
def test_hetero_run_writes_hpc_scripts_whose_paths_resolve(tmp_path):
    """A hetero run must produce submittable job scripts, not a log warning.

    The scripts run LAMMPS from the SIMULATION ROOT (``cd $PBS_O_WORKDIR`` /
    the scratch mirror of it), so every path the hetero slide references has to
    resolve from there. Rendering run-dir-relative paths instead produced a
    script LAMMPS could not open -- and the builder swallowing the generation
    error meant nothing said so.
    """
    root = tmp_path / "simulation_root"
    run_dir = root / "sheetonsheet" / "h-MoS2+h-WS2" / "12x_12y" / "K300"
    cfg = _hetero_2p2_config()

    sim = HeteroSheetOnSheetSimulation(cfg, str(run_dir))
    sim.set_base_output_dir(root)
    sim.build()

    assert generate_hpc_scripts_for_root(root, cfg.settings) is None
    scripts = sorted(p.name for p in (root / "hpc").iterdir())
    assert "run.pbs" in scripts

    slide = (run_dir / "lammps" / "slide.in").read_text()
    referenced = _referenced_input_paths(slide)
    assert referenced, "slide.in references no input files at all"
    for path in referenced:
        assert (root / path).is_file(), (
            f"{path} does not resolve from the simulation root {root}")

    settings_text = (run_dir / "lammps" / "system.in.settings").read_text()
    staged = _staged_potential_paths(settings_text)
    assert staged, "no staged potential files referenced"
    for path in staged:
        assert (root / path).is_file(), (
            f"staged potential {path} does not resolve from {root}")


@pytest.mark.skipif(LMP is None, reason="lmp_serial not on PATH (build_hetero_structure minimises the interface)")
def test_hetero_build_does_not_swallow_hpc_generation_failures(tmp_path):
    """``hpc.modules`` unset is a real, reportable precondition.

    The homogeneous builders raise it out of ``build()``; the hetero one used
    to catch every exception from HPC generation and log a warning, so the same
    misconfiguration produced no scripts and no error.
    """
    cfg = _hetero_2p2_config()
    cfg.settings.hpc.modules = None
    sim = HeteroSheetOnSheetSimulation(cfg, str(tmp_path / "run"))

    with pytest.raises(ValueError, match="modules"):
        sim.build()


# --------------------------------------------------------------------------- #
# End-to-end smoke: build a real 2+2 MoS2/WS2 hetero slide and RUN it in LAMMPS
# --------------------------------------------------------------------------- #

def _twisted_moire_config():
    """A small twisted MoS2/WS2 2+2 moiré slide config.

    The twist is 21.8 deg -- the (1,2) commensurate moiré (achieved ~21.787 deg,
    the clean N=7 case), a CHEAP commensurate cell (the plan's 7 deg has no small
    commensurate cell within max_supercell=12 -> a ~120-cell strained
    approximant). x=y=8 keeps the emitted orthorhombic moiré box edges above the
    hetero cross-LJ cutoff (11 A) so ``comm_style tiled`` does not abort (the
    same box-vs-cutoff constraint the D1 e2e handles with a 14 A cell).
    """
    raw = {
        "general": {"temp": 300, "scan_speed": 100, "hetero_stacking": "grouped",
                    "twist_angle": 21.8},
        "2D-1": {"mat": "h-MoS2", "cif_path": f"{MAT}/h-MoS2.cif", "pot_path": f"{POT}/mos2_jiang3.sw",
                 "pot_type": "sw/mod", "x": 8.0, "y": 8.0, "layers": [2]},
        "2D-2": {"mat": "h-WS2", "cif_path": f"{MAT}/h-WS2.cif", "pot_path": f"{POT}/sw_lammps/t-WS2.sw",
                 "pot_type": "sw", "x": 8.0, "y": 8.0, "layers": [2]},
    }
    return SheetOnSheetSimulationConfig(**raw, settings=_settings())


@pytest.mark.skipif(LMP is None, reason="lmp_serial not on PATH")
def test_twisted_moire_slide_runs_and_logs_angle(tmp_path):
    """Capstone D3 smoke: assemble a real twisted MoS2/WS2 commensurate moiré
    (21.8 deg target -> ~21.787 deg achieved) and actually RUN the slide in
    LAMMPS. Proves the whole twist pipeline end to end: the commensurate-moiré
    search, the rotate-in-cell + orthorhombic-box tiling (emitted box is
    orthogonal), routing to the hetero slide builder, the achieved-angle
    manifest log, and a live drive on the twisted stack.
    """
    cfg = _twisted_moire_config()
    cfg.settings.simulation.slide_run_steps = 4000
    # fix_move drives the top-layer group directly (robust for the offset-placed
    # twisted stack); the virtual_atom drive's create_atoms point can land on the
    # unwrapped COM outside the box for such stacks -- a pre-existing D1 drive
    # placement concern, tracked as a follow-up.
    cfg.settings.simulation.drive_method = "fix_move"

    sim = HeteroSheetOnSheetSimulation(cfg, str(tmp_path))
    sim.build()

    slide = next(Path(tmp_path).rglob("slide*.in"))
    run_dir = slide.parent.parent
    assert (run_dir / "hetero.data").exists()
    assert (run_dir / "lammps" / "system.in.settings").exists()

    # Emitted box is ORTHOGONAL (downstream invariant): no xy tilt in hetero.data.
    at = read(str(run_dir / "hetero.data"), format="lammps-data")
    cell = np.array(at.cell)
    assert abs(cell[1, 0]) < 1e-6 * abs(cell[0, 0])

    proc, out = _run_lammps_slide(run_dir, slide.name)
    assert proc.returncode == 0, f"lmp_serial exited {proc.returncode}:\n{out[-3000:]}"
    assert "Lost atoms" not in out, f"atoms lost during twisted slide:\n{out[-3000:]}"

    # The achieved twist angle + moiré period were logged into the run manifest.
    manifest = next(Path(run_dir).rglob("*manifest*"))
    mtext = manifest.read_text().lower()
    assert "twist" in mtext and "achieved" in mtext, f"manifest missing twist log:\n{mtext}"

    # A non-empty friction results file was written.
    friction = next(run_dir.rglob("friction_*"))
    assert friction.stat().st_size > 0

    # The drive is LIVE: the twisted top layer's in-plane COM moved a nonzero
    # net amount between the first and last record.
    cols, rows = _read_friction_records(friction)
    assert cols is not None and len(rows) >= 2, f"need >=2 records, got {len(rows)}"
    ix, iy = cols.index("v_comx_top"), cols.index("v_comy_top")
    dx, dy = rows[-1][ix] - rows[0][ix], rows[-1][iy] - rows[0][iy]
    assert (dx * dx + dy * dy) ** 0.5 > 0.5, (
        f"twisted top layer barely moved (|d|={(dx*dx+dy*dy)**0.5:.3f} A); drive dead"
    )


@pytest.mark.skipif(LMP is None, reason="lmp_serial not on PATH")
def test_hetero_slide_runs_and_drives_top_layer(tmp_path):
    """Capstone D1 smoke: assemble a real MoS2/WS2 2+2 hetero stack and actually
    RUN the slide in LAMMPS for a few thousand steps (NOT mocked). Proves the
    whole pipeline works end to end: run-dir-relative path resolution (data,
    settings, staged potentials, results), the box + z-vacuum, the z-band layer
    groups, and a live virtual_atom drive on the top layer.
    """
    cfg = _hetero_2p2_config()
    # A tiny driven run for a smoke. The friction fix is
    # ``ave/time 1 1000 {{results_freq}}`` (Nrepeat=1000, Nfreq=results_freq=1000)
    # and is defined AFTER the template's fixed 10000-step equilibration, so its
    # first record lands at step 12000 and one more every 1000 steps thereafter.
    # 4000 driven steps -> records at 12000/13000/14000 (>=2, needed for the
    # displacement check). The whole LAMMPS run is ~5 s at this size (~288 atoms).
    cfg.settings.simulation.slide_run_steps = 4000
    cfg.settings.simulation.drive_method = "virtual_atom"
    # The matched supercell must be larger than the hetero cross-LJ cutoff
    # (``pair_style hybrid ... lj/cut 11.0``) or ``comm_style tiled`` aborts with
    # "Communication cutoff ... cannot exceed periodic box length". The 12 A
    # target of _hetero_2p2_config yields an ~11.04 A box edge (too tight); a
    # 14 A target gives a ~12.7 A min edge, comfortably clear of 11.0 + skin.
    for sheet in cfg.sheets:
        sheet.x = 14.0
        sheet.y = 14.0
    # Drive fast enough that the drive translation dominates thermal COM jitter
    # (speed=100 -> ~1 A/ps -> ~3 A of top-layer travel over the driven run).
    cfg.general.scan_speed = 100

    sim = HeteroSheetOnSheetSimulation(cfg, str(tmp_path))
    sim.build()

    slide = next(Path(tmp_path).rglob("slide*.in"))
    # run dir = the dir that holds lammps/, hetero.data, provenance/, results/
    run_dir = slide.parent.parent
    assert (run_dir / "hetero.data").exists()
    assert (run_dir / "lammps" / "system.in.settings").exists()

    proc, out = _run_lammps_slide(run_dir, slide.name)

    # 1) LAMMPS finished cleanly, with no lost atoms.
    assert proc.returncode == 0, f"lmp_serial exited {proc.returncode}:\n{out[-3000:]}"
    assert "Lost atoms" not in out, f"atoms lost during slide:\n{out[-3000:]}"

    # 1b) The virtual_atom drive attaches to EXACTLY ONE reserved atom -- the
    #     dedicated non-interacting virtual type -- not a whole real sublattice.
    #     Pre-fix, `group virtual type N` used the highest REAL type and grabbed
    #     the entire top-type sublattice (~dozens of atoms across the driven top
    #     AND the thermostatted center layer), silently driving the wrong atoms.
    #     LAMMPS prints "<count> atoms in group virtual"; assert count == 1.
    m = re.search(r"(\d+) atoms in group virtual", out)
    assert m is not None, f"no 'atoms in group virtual' line in output:\n{out[-3000:]}"
    assert m.group(1) == "1", (
        f"group virtual has {m.group(1)} atoms, expected exactly 1 (the reserved "
        f"non-interacting virtual atom); >1 means the drive is dragging a real "
        f"sublattice"
    )

    # 2) A non-empty friction results file was written into results/.
    friction = next(run_dir.rglob("friction_*"))
    assert friction.stat().st_size > 0, f"empty friction file: {friction}"

    # 3) The drive is LIVE: the top layer's in-plane COM moved a nonzero net
    #    amount between the first and last record. A virtual_atom drive at
    #    nonzero speed MUST translate it (here ~3 A along the drive axis, well
    #    above the ~0.5 A thermal COM jitter of a 48-atom layer).
    cols, rows = _read_friction_records(friction)
    assert cols is not None, f"no column header parsed from {friction}"
    assert len(rows) >= 2, f"need >=2 records to measure displacement, got {len(rows)}"
    ix, iy = cols.index("v_comx_top"), cols.index("v_comy_top")
    dx = rows[-1][ix] - rows[0][ix]
    dy = rows[-1][iy] - rows[0][iy]
    disp = (dx * dx + dy * dy) ** 0.5
    assert disp > 0.5, (
        f"top-layer COM barely moved (dx={dx:.3f}, dy={dy:.3f}, |d|={disp:.3f} A); "
        f"virtual_atom drive appears dead"
    )


# --- compute_layer_zbands's fail-loud self-check (finding 10) ----------------

def test_layer_zbands_raises_when_the_data_file_disagrees_with_the_placement(tmp_path):
    """The self-check that makes a silent mis-grouping impossible, tested.

    `compute_layer_zbands` derives its bands from each layer's KNOWN placement
    (`.source` native z-range + `.z` shift) and then verifies every atom in the
    ASSEMBLED file falls in exactly one band. Its docstring calls that "a
    self-check that makes a silent mis-grouping impossible -- it fails loud
    instead"; nothing tripped it. Here the assembled file carries a stray atom
    at z=40 that no layer accounts for, which is exactly the placement/write
    discrepancy the check exists to catch.
    """
    src_a = _write_zcol_atoms(tmp_path / "a.lmp", [0.0])
    src_b = _write_zcol_atoms(tmp_path / "b.lmp", [0.0])
    layers = [SimpleNamespace(source=src_a, z=0.0), SimpleNamespace(source=src_b, z=10.0)]
    # The assembled file has a third atom at z=40 -- in NO band.
    data_path = _write_zcol_atoms(tmp_path / "assembled.lmp", [0.0, 10.0, 40.0])

    with pytest.raises(ValueError, match=r"falls in 0 bands") as exc:
        compute_layer_zbands(data_path, layers)
    assert "40.0" in str(exc.value)          # names the offending atom


def test_layer_zbands_raises_when_two_bands_overlap_an_atom(tmp_path):
    """The other half of the same check: an atom in MORE than one band.

    Two layers placed 0.5 A apart have bands that overlap once PAD=1.0 is added
    on each side, so every atom lands in both -- a mis-grouping that a
    "contiguous and non-overlapping" assertion would not notice.
    """
    src = _write_zcol_atoms(tmp_path / "s.lmp", [0.0])
    layers = [SimpleNamespace(source=src, z=0.0), SimpleNamespace(source=src, z=0.5)]
    data_path = _write_zcol_atoms(tmp_path / "assembled.lmp", [0.0, 0.5])

    with pytest.raises(ValueError, match=r"falls in 2 bands"):
        compute_layer_zbands(data_path, layers)


# --- the hetero layer-count contract (finding 11) ----------------------------

def test_hetero_n_layers_raises_for_multiple_layer_values():
    """The hetero counterpart of `test_n_layers_raises_for_multiple_layer_values`.

    The homogeneous builder has had this guard tested since it was written; the
    hetero one sums `int(sheet.layers[0])` across materials and so must reject a
    layer SWEEP the same way rather than silently using each list's first value.
    """
    cfg = _hetero_2p2_config()
    cfg.sheets[0].layers = [2, 3]
    sim = HeteroSheetOnSheetSimulation(cfg, "unused")

    with pytest.raises(ValueError, match="exactly one value in each material"):
        _ = sim.n_layers


# --------------------------------------------------------------------------- #
# Interlayer styles (spec 2026-11-11, Task 6)
# --------------------------------------------------------------------------- #

HETERO_LJ_SNAPSHOT = Path(__file__).parent / "data" / "hetero_lj_snapshot"
_BANDS = [{"idx": i, "zlo": 5.0 * i, "zhi": 5.0 * i + 3.0} for i in range(1, 5)]


def _hetero_mos2_wse2_config(style="lj", wse2_g=None, **general):
    """MoS2/WSe2 2+2; WSe2's lattice is ~3.8% off MoS2's, hence strain_tol.

    12 x 12, or 20 x 20 under ilp/kc: the build refuses a cell narrower than
    their 16 A cutoff + skin (tests/builders/test_interlayer_box_guard.py).
    """
    from frictionsim2d.core.config import GlobalSettings
    size = 20.0 if style in ("ilp", "kc") else 12.0
    settings = GlobalSettings()
    settings.hpc.modules = ["lammps"]
    raw = {
        "general": {"temp": 300, "scan_speed": 1, "hetero_stacking": "grouped",
                    "pressure": 0.1, "interlayer_style": style, **general},
        "2D-1": {"mat": "h-MoS2", "cif_path": f"{MAT}/h-MoS2.cif",
                 "pot_path": f"{POT}/mos2_jiang3.sw", "pot_type": "sw/mod",
                 "x": size, "y": size, "layers": [2]},
        "2D-2": {"mat": "h-WSe2", "cif_path": f"{MAT}/h-WSe2.cif",
                 "pot_path": f"{POT}/sw_lammps/h-WSe2.sw", "pot_type": "sw",
                 "x": size, "y": size, "layers": [2]},
        "lattice_match": {"strain_tol": 0.04},
    }
    if wse2_g is not None:
        raw["2D-2"]["interlayer_g"] = wse2_g
    return SheetOnSheetSimulationConfig(**raw, settings=settings)


def _hetero_pm(tmp_path, style):
    from frictionsim2d.builders.construction.hetero_stack import register_hetero_potentials
    cfg = _hetero_mos2_wse2_config(style)
    return register_hetero_potentials(cfg.sheets, cfg.settings, tmp_path,
                                      interlayer_general=cfg.general).pm


def test_hetero_interlayer_context_lj_is_todays_branch(tmp_path):
    """lj: the many-body branch exactly as the hardcoded True rendered it."""
    sim = HeteroSheetOnSheetSimulation(_hetero_mos2_wse2_config("lj"), "unused")
    ctx = sim._interlayer_context(_hetero_pm(tmp_path, "lj"), _BANDS)
    assert ctx["has_internal_lj"] is True
    assert ctx["use_group_group"] is False
    assert ctx["needs_molecule_ids"] is False
    assert ctx["interlayer_energy_substyle"] is None
    before = _render_hetero_slide_for_test(_minimal_slide_context(_BANDS))
    after = _render_hetero_slide_for_test({**_minimal_slide_context(_BANDS), **ctx})
    assert after == before


def test_hetero_interlayer_context_ilp(tmp_path):
    """ilp: molecule IDs per z-band layer, reaction force, ILP energy."""
    cfg = _hetero_mos2_wse2_config("ilp")
    sim = HeteroSheetOnSheetSimulation(cfg, "unused")
    ctx = sim._interlayer_context(_hetero_pm(tmp_path, "ilp"), _BANDS)
    assert ctx["has_internal_lj"] is False
    assert ctx["use_group_group"] is False
    assert ctx["molecule_groups"] == ["layer_1", "layer_2", "layer_3", "layer_4"]
    assert ctx["interlayer_energy_substyle"] == "ilp/tmd"

    obs_ctx = sim._build_obs_ctx(4, "results/friction.txt", interlayer_energy=True)
    script = _render_hetero_slide_for_test(
        {**_minimal_slide_context(_BANDS), **ctx, "obs_ctx": obs_ctx})
    lines = script.splitlines()
    for i in range(1, 5):
        assert f"set group layer_{i} mol {i}" in lines
    # IDs after the layer groups exist, before the first minimize
    assert script.index("set group layer_4 mol 4") < script.index("minimize")
    assert script.index("group           layer_4 region") < script.index("fix             mol_ids")
    assert "variable        xfrict equal v_sx" in lines
    assert "compute         e_il all pair ilp/tmd" in lines
    assert "compute         frict" not in script
    assert "Many-body potential" not in script
    assert obs_ctx["peratom_varlist"].split() == ["v_e_int_il_all"]


def test_hetero_interlayer_context_ljg_reaction_force(tmp_path):
    """lj_g: no molecule IDs, reaction force like lj, no energy compute."""
    cfg = _hetero_mos2_wse2_config("lj_g", wse2_g=120.0)
    sim = HeteroSheetOnSheetSimulation(cfg, "unused")
    from frictionsim2d.builders.construction.hetero_stack import register_hetero_potentials
    pm = register_hetero_potentials(cfg.sheets, cfg.settings, tmp_path,
                                    interlayer_general=cfg.general).pm
    ctx = sim._interlayer_context(pm, _BANDS)
    assert (ctx["has_internal_lj"], ctx["use_group_group"],
            ctx["needs_molecule_ids"], ctx["interlayer_energy_substyle"]) == (
                False, False, False, None)
    script = _render_hetero_slide_for_test({**_minimal_slide_context(_BANDS), **ctx})
    assert "variable        xfrict equal v_sx" in script.splitlines()
    assert "mol_ids" not in script


def _normalised(text, root):
    text = text.replace(str(root), "ROOT")
    text = re.sub(r"(velocity        center create \S+ )\d+", r"\1SEED", text)
    return re.sub(r"(langevin \S+ \S+ \S+ )\d+", r"\1SEED", text)


@pytest.mark.skipif(LMP is None, reason="lmp_serial not on PATH (build_hetero_structure minimises the interface)")
def test_hetero_lj_full_build_byte_identical(tmp_path):
    """The whole lj slide.in, seeds and run dir aside. Regenerate (and diff) on a
    deliberate deck change; layer spacings follow the MoS2 potential."""
    out = tmp_path / "run"
    HeteroSheetOnSheetSimulation(_hetero_mos2_wse2_config("lj"), str(out)).build()
    got = _normalised((out / "lammps" / "slide.in").read_text(), out)
    assert got == (HETERO_LJ_SNAPSHOT / "slide.in").read_text()


@pytest.mark.skipif(LMP is None, reason="lmp_serial not on PATH (build_hetero_structure minimises the interface)")
def test_hetero_ilp_full_build_mos2_wse2(tmp_path):
    """ilp end to end: split data types, one ILP map, IDs on every layer."""
    out = tmp_path / "run"
    HeteroSheetOnSheetSimulation(_hetero_mos2_wse2_config("ilp"), str(out)).build()
    settings = (out / "lammps" / "system.in.settings").read_text()
    slide = (out / "lammps" / "slide.in").read_text()
    assert "15 atom types" in (out / "hetero.data").read_text()   # Mo S S + 12 W/Se
    assert "pair_coeff * * ilp/tmd" in settings and "TMD.ILP" in settings
    assert not re.search(r"^pair_coeff \d+\S* \d+\S* lj/cut 0\.0", settings, re.M)
    for i in range(1, 5):
        assert f"set group layer_{i} mol {i}" in slide
    assert "compute         e_il all pair ilp/tmd" in slide
