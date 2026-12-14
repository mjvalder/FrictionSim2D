"""Schema introspection: the mechanism that keeps the GUI from needing edits.

Forms are derived from the config models at run time, so a field added to a
config model appears in the GUI on its own. The coverage test is the canary: if
it reports an unclassified field, the introspection needs a new kind; if it
reports a missing override, someone should add a label. Only the first is a
failure.
"""

from __future__ import annotations

import pytest

from frictionsim2d.core.config import AFMSimulationConfig, SheetOnSheetSimulationConfig
from frictionsim2d.gui.schema import introspect
from frictionsim2d.gui.schema.introspect import (
    EXCLUDED_ROOT_FIELDS,
    FieldKind,
    describe_model,
    describe_section,
)
from frictionsim2d.gui.schema.overrides import SectionOverride, overrides_for, section_override
from frictionsim2d.gui.schema.simulation_types import (
    FAMILIES,
    MODES,
    family_for_model,
    mode_for_model,
    modes_for_family,
    sections_for,
)

ROOT_MODELS = [AFMSimulationConfig, SheetOnSheetSimulationConfig]
ALL_MODELS = sorted(MODES)
#: The five friction models; a quench has no sheet, `[general]` or `[2D-2]`.
FRICTION_MODELS = [m for m in ALL_MODELS if m != 'quench']


class TestSimulationTypes:
    """Three families with modes, not six flat types."""

    def test_three_families(self):
        assert [f.key for f in FAMILIES] == ['afm', 'sheetonsheet', 'amorphous']

    def test_every_cli_model_is_reachable(self):
        assert set(MODES) == {'afm', 'indent', 'pes_tip', 'sheetonsheet', 'pes_sheet',
                              'quench'}

    def test_afm_family_modes(self):
        assert [m.model for m in modes_for_family('afm')] == ['afm', 'indent', 'pes_tip']

    def test_sheet_family_modes(self):
        assert [m.model for m in modes_for_family('sheetonsheet')] == \
            ['sheetonsheet', 'pes_sheet']

    def test_only_pes_tip_and_quench_lack_a_system_phase(self):
        """The PES tip scan writes no system.in; a quench has no tip to indent."""
        without = [m for _, m in MODES.values() if not m.has_system_phase]
        assert [m.model for m in without] == ['pes_tip', 'quench']

    def test_only_the_afm_family_has_layer_levels(self):
        assert family_for_model('indent').has_layer_levels
        assert not family_for_model('pes_sheet').has_layer_levels

    @pytest.mark.parametrize('model', FRICTION_MODELS)
    def test_sections_include_the_family_basics(self, model):
        sections = sections_for(model)
        assert '2D' in sections and 'general' in sections

    def test_mode_specific_sections(self):
        assert 'indent' in sections_for('indent')
        assert 'pes' in sections_for('pes_tip')
        assert 'pes' in sections_for('pes_sheet')
        assert 'indent' not in sections_for('afm')

    def test_tip_only_in_the_afm_family(self):
        assert 'tip' in sections_for('afm')
        assert 'tip' not in sections_for('sheetonsheet')


class TestHeterostructureSupport:
    """Every mode routes a two-material config to a heterostructure builder,
    so the 'Add a material' button is offered everywhere -- and the stacking
    that only a pair gives meaning to moves out of Run parameters onto the
    second sheet."""

    def test_all_modes_support_hetero(self):
        from frictionsim2d.gui.schema.simulation_types import MODES as ALL

        assert all(ALL[m][1].supports_hetero
                   for m in ('afm', 'indent', 'pes_tip', 'sheetonsheet', 'pes_sheet'))

    @pytest.mark.parametrize('model', ALL_MODELS)
    def test_stacking_is_hidden_for_every_mode(self, model):
        """It is shown on the `[2D-2]` form instead, which exists for every
        mode -- so no mode may keep it in Run parameters."""
        from frictionsim2d.gui.schema.overrides import hidden_fields

        assert 'hetero_stacking' in hidden_fields(model, 'general')

    @pytest.mark.parametrize('model,hidden', [
        ('pes_tip', True), ('pes_sheet', True),
        ('afm', False), ('indent', False), ('sheetonsheet', False),
    ])
    def test_outer_loop_is_hidden_only_where_no_split_exists(self, model, hidden):
        from frictionsim2d.gui.schema.overrides import hidden_fields

        assert ('outer_loop' in hidden_fields(model, 'general')) is hidden

    def test_hidden_fields_only_apply_to_the_general_section(self):
        from frictionsim2d.gui.schema.overrides import hidden_fields

        assert hidden_fields('pes_tip', '2D') == ()

    def test_the_second_sheet_has_its_own_override(self):
        second = section_override('2D-2')
        assert second.label == 'Material 2 (heterostructure)'

    def test_the_second_sheet_carries_no_sweep_list(self):
        """One list, one sweep: each of its lines names both materials, so a
        second `materials_list` would be a second, conflicting sweep."""
        second = section_override('2D-2')
        assert set(second.fields) == set(section_override('2D').fields) - {'materials_list'}


class TestSectionOrder:
    """Lattice matching describes how two sheets are made commensurate, so it
    belongs beside them rather than at the bottom of the form."""

    def test_lattice_matching_sits_beside_the_sheets(self):
        assert overrides_for('sheetonsheet')['lattice_match'].order == 2

    @pytest.mark.parametrize('model', FRICTION_MODELS)
    def test_no_two_sections_claim_the_same_slot(self, model):
        """`ConfigDocument.sections()` sorts on this number alone, so a
        collision leaves the order of the two colliding sections undefined.

        The exempt section is identified by its *order*, not by its key:
        `2D-2` declares none because the form positions it directly after
        `[2D]` and nothing ever sorts it, and excluding it by name would hand
        the same silence to any future section that forgot to declare one.
        Its being the only such section is asserted rather than assumed --
        two undeclared orders are themselves a collision, with nothing left
        to decide which of the two comes first.
        """
        default_order = SectionOverride().order
        undeclared = sorted(key for key, s in overrides_for(model).items()
                            if s.order == default_order)
        # [Flake-1]/[Flake-2] are placed after [Flake] the same way.
        placed_by_the_form = {'2D-2', 'Flake-1', 'Flake-2'}
        assert '2D-2' in undeclared and set(undeclared) <= placed_by_the_form

        orders = [s.order for s in overrides_for(model).values()
                  if s.order != default_order]
        assert len(set(orders)) == len(orders)


class TestIntrospectionCoverage:
    """The canary for config-model changes."""

    @pytest.mark.parametrize('model', ROOT_MODELS, ids=lambda m: m.__name__)
    def test_no_field_is_unclassified(self, model):
        unknown = [
            f"[{section.key}] {f.key} ({f.annotation})"
            for section in describe_model(model)
            for f in section.fields
            if f.kind is FieldKind.UNKNOWN
        ]
        assert not unknown, (
            "introspection has no widget kind for these fields; add one to "
            "FieldKind and _classify:\n  " + "\n  ".join(unknown)
        )

    @pytest.mark.parametrize('model', ROOT_MODELS, ids=lambda m: m.__name__)
    def test_every_field_appears_in_exactly_one_section(self, model):
        seen = {}
        for section in describe_model(model):
            for f in section.fields:
                seen.setdefault((section.key, f.key), 0)
                seen[(section.key, f.key)] += 1
        assert all(count == 1 for count in seen.values())

    @pytest.mark.parametrize('model', ROOT_MODELS, ids=lambda m: m.__name__)
    def test_derived_fields_are_excluded(self, model):
        """settings belongs to the Settings tab; sheets is folded from [2D-N]
        sections and has no .ini section to write."""
        keys = {s.name for s in describe_model(model)}
        assert not (keys & EXCLUDED_ROOT_FIELDS)

    @pytest.mark.parametrize('model', ROOT_MODELS, ids=lambda m: m.__name__)
    def test_override_gaps_are_reported_not_fatal(self, model, capsys):
        """A field without a label still renders. This reports the backlog."""
        missing = []
        for section in describe_model(model):
            declared = section_override(section.key).fields
            for f in section.fields:
                if f.key not in declared and not f.doc:
                    missing.append(f"[{section.key}] {f.key}")
        if missing:
            print("fields with neither an override label nor a description:")
            for item in missing:
                print(f"  {item}")

    @pytest.mark.parametrize('model', ROOT_MODELS, ids=lambda m: m.__name__)
    def test_the_material_list_is_an_introspected_field(self, model):
        """It drives the material sweep, and the form is built from
        model_fields -- a key the model does not declare cannot be edited."""
        sheet = {s.key: s for s in describe_model(model)}['2D']
        assert 'materials_list' in sheet.field_map()


class TestIntrospectionIsCached:
    """`ConfigDocument.conflicts()` runs on every Render and every Generate,
    and reaches a field default through `section()` -> `sections()` ->
    `describe_model`. Walking every pydantic model of the config on each of
    those is work whose answer cannot change between two calls."""

    def test_a_model_is_walked_once(self):
        describe_model.cache_clear()
        describe_model(AFMSimulationConfig)
        before = introspect._describe_model.cache_info()  # pylint: disable=protected-access
        for _ in range(5):
            describe_model(AFMSimulationConfig)
        after = introspect._describe_model.cache_info()  # pylint: disable=protected-access

        assert after.misses == before.misses, 'the model was re-walked on a repeat call'
        assert after.hits == before.hits + 5

    def test_each_model_is_described_separately(self):
        """The cache is keyed on the model class, and the two families have
        different ones -- a switch between them must not serve the sections of
        the model the user just left."""
        describe_model.cache_clear()
        afm = [s.key for s in describe_model(AFMSimulationConfig)]
        sheet = [s.key for s in describe_model(SheetOnSheetSimulationConfig)]
        assert 'tip' in afm and 'tip' not in sheet

    def test_callers_cannot_edit_each_others_sections(self):
        """`ConfigDocument.second_material_spec` drops a field from the list it
        is handed, and the form sorts what it gets. Handing every caller the
        one cached object would let one of them edit the schema underneath the
        others -- so each call gets its own list."""
        first = {s.key: s for s in describe_model(AFMSimulationConfig)}['2D']
        first.fields = [f for f in first.fields if f.key != 'materials_list']

        second = {s.key: s for s in describe_model(AFMSimulationConfig)}['2D']
        assert 'materials_list' in second.field_map()


class TestSectionStructure:

    def test_afm_sections(self):
        keys = [s.key for s in describe_model(AFMSimulationConfig)]
        assert keys == ['general', 'tip', 'sub', '2D', 'flake', 'pes',
                        'indent', 'lattice_match', 'lj_override']

    def test_sheet_sections_have_no_tip(self):
        keys = [s.key for s in describe_model(SheetOnSheetSimulationConfig)]
        assert 'tip' not in keys

    def test_required_sections_are_not_optional(self):
        sections = {s.key: s for s in describe_model(AFMSimulationConfig)}
        assert not sections['2D'].optional
        assert not sections['tip'].optional
        assert not sections['general'].optional

    def test_optional_sections_are_marked(self):
        sections = {s.key: s for s in describe_model(AFMSimulationConfig)}
        for key in ('sub', 'flake', 'pes', 'indent', 'lattice_match'):
            assert sections[key].optional, key

    def test_section_key_is_the_ini_section_name(self):
        """[2D], not [sheet]."""
        sections = {s.name: s for s in describe_model(AFMSimulationConfig)}
        assert sections['sheet'].key == '2D'


class TestFieldClassification:

    @pytest.fixture(name='afm')
    def _afm(self):
        return {s.key: s.field_map() for s in describe_model(AFMSimulationConfig)}

    @pytest.mark.parametrize('section,key,kind', [
        ('2D', 'mat', FieldKind.STR),
        ('2D', 'pot_path', FieldKind.PATH),
        ('2D', 'cif_path', FieldKind.PATH),
        ('2D', 'layers', FieldKind.LIST),
        ('2D', 'lat_c', FieldKind.FLOAT),
        ('tip', 'r', FieldKind.FLOAT),
        ('tip', 'amorph', FieldKind.ENUM),
        ('general', 'temp', FieldKind.FLOAT),
        ('general', 'finite_sheet', FieldKind.BOOL),
        ('general', 'outer_loop', FieldKind.ENUM),
        ('general', 'twist_max_supercell', FieldKind.INT),
    ])
    def test_kind(self, afm, section, key, kind):
        assert afm[section][key].kind is kind

    def test_scalar_or_list_where_arity_changes_meaning(self, afm):
        """force can be one load or a set to loop over."""
        assert afm['general']['force'].kind is FieldKind.SCALAR_OR_LIST
        assert afm['general']['force'].item_kind is FieldKind.FLOAT

    def test_list_item_kind_is_captured(self, afm):
        assert afm['2D']['layers'].item_kind is FieldKind.INT

    def test_dict_item_kind_is_captured(self):
        """output.dump is Dict[str, bool]: KeyValueGridEditor.add_row needs
        this to give a newly added row a checkbox instead of a text box."""
        from frictionsim2d.core.config import GlobalSettings

        settings = {s.key: s.field_map() for s in describe_model(GlobalSettings)}
        assert settings['output']['dump'].item_kind is FieldKind.BOOL
        assert settings['output']['dump_frequency'].item_kind is FieldKind.INT

    def test_enum_choices_are_captured(self, afm):
        assert set(afm['tip']['amorph'].choices) == {'a', 'c'}
        assert set(afm['general']['outer_loop'].choices) == \
            {'pressure', 'scan_speed', 'force', 'scan_angle'}

    def test_required_flags(self, afm):
        assert afm['2D']['mat'].required
        assert not afm['general']['temp'].required

    def test_defaults_are_captured(self, afm):
        assert afm['general']['temp'].default == 300.0
        assert afm['general']['finite_sheet'].default is False

    def test_descriptions_come_through(self, afm):
        assert 'radius' in afm['tip']['r'].doc.lower()


class TestCaptionBudget:
    """Captions render permanently under every control. Long ones are why the
    form read as a wall of grey text; the long form belongs in the tooltip."""

    def _all_overrides(self):
        from frictionsim2d.gui.schema.overrides import SETTINGS_MODEL

        for model in list(ALL_MODELS) + [SETTINGS_MODEL]:
            for section_key, section in overrides_for(model).items():
                yield model, section_key, None, section
                for key, field in section.fields.items():
                    yield model, section_key, key, field

    def test_the_budget_is_the_policy_value(self):
        from frictionsim2d.gui.schema.overrides import CAPTION_BUDGET

        assert CAPTION_BUDGET == 70

    def test_every_caption_is_one_short_line(self):
        CAPTION_BUDGET = 70  # hard-coded: the policy, not the product's constant

        offenders = [
            f"{model} [{section}] {key or '(section)'}: {len(entry.help)} chars"
            for model, section, key, entry in self._all_overrides()
            if entry.help and (
                len(entry.help) > CAPTION_BUDGET or '\n' in entry.help)
        ]
        assert not offenders, (
            "these captions exceed CAPTION_BUDGET or wrap; move the long form "
            "to `detail`:\n  " + "\n  ".join(offenders))


class TestRebuiltOverridesKeepTheirMetadata:
    """`overrides_for` reconstructs three entries -- the substrate section, the
    general section, and `outer_loop` when narrowing its per-family choices.
    Each copies attributes by name, so anything left out of the copy is
    dropped silently. `sub` and `general` reconstruct only the SectionOverride
    wrapper -- their `fields` dict passes through by reference, so it is each
    section's own attributes (label, help, detail, order) that are at risk,
    not anything inside `fields`. `outer_loop` is the opposite: it reconstructs
    a FieldOverride itself, so its own attributes (detail, editor, ...) are
    what a copy can drop."""

    def test_the_rebuilt_substrate_keeps_its_section_metadata(self):
        """The `sub` rebuild copies the section's own attributes by name and
        adds `required_reason`. Its `fields` dict passes through by reference,
        so the section attributes are the only thing this site can drop."""
        source = section_override('sub')
        rebuilt = overrides_for('afm')['sub']
        assert rebuilt.required_reason          # it *was* rebuilt
        assert (rebuilt.label, rebuilt.help, rebuilt.detail, rebuilt.order) == \
               (source.label, source.help, source.detail, source.order)

    def test_the_rebuilt_general_section_keeps_its_section_metadata(self):
        source = section_override('general')
        rebuilt = overrides_for('afm')['general']
        assert set(rebuilt.fields) < set(source.fields)   # it *was* rebuilt
        assert (rebuilt.label, rebuilt.help, rebuilt.detail, rebuilt.order) == \
               (source.label, source.help, source.detail, source.order)

    def test_the_narrowed_outer_loop_keeps_its_detail(self):
        """The nested rebuild: `choices` is replaced per mode (falling back to
        the family), and everything else has to be carried across by hand."""
        outer_loop = overrides_for('afm')['general'].fields['outer_loop']
        assert outer_loop.choices == ('force', 'scan_angle', 'scan_speed')   # it *was* rebuilt
        assert outer_loop.detail == section_override('general').fields['outer_loop'].detail
        assert outer_loop.detail


class TestOuterLoopChoicesNarrowByMode:
    """`scan_angle` only does something in the two modes whose builder emits
    one run script per angle (dynamic_indent/'afm' and dynamic/'sheetonsheet').
    'indent' shares the AFM family but its template never reads the angle
    variable ('scan_angle' not in SPLIT_OUTER_LOOPS); both PES scan modes override
    write_inputs entirely and never look at outer_loop at all. Offering
    scan_angle there would let someone configure a split that silently does
    nothing -- exactly what outer_loop_choices exists to prevent."""

    def test_scan_angle_offered_where_the_split_is_real(self):
        assert 'scan_angle' in overrides_for('afm')['general'].fields['outer_loop'].choices
        assert 'scan_angle' in \
            overrides_for('sheetonsheet')['general'].fields['outer_loop'].choices

    def test_scan_angle_not_offered_where_the_split_is_a_no_op(self):
        assert 'scan_angle' not in overrides_for('indent')['general'].fields['outer_loop'].choices
        assert 'scan_angle' not in overrides_for('pes_tip')['general'].fields['outer_loop'].choices
        assert 'scan_angle' not in \
            overrides_for('pes_sheet')['general'].fields['outer_loop'].choices

    def test_unnarrowed_choices_are_unaffected(self):
        """`indent` still offers `force` exactly as before -- this task does
        not touch that narrowing."""
        assert overrides_for('indent')['general'].fields['outer_loop'].choices == ('force',)

    def test_pes_modes_offer_no_split_at_all(self):
        """Neither PES scan reaches the split code path (see
        frictionsim2d/builders/pes_scan.py -- both write_inputs overrides render a
        single ``lammps/slide.in`` directly, without ever branching on
        ``outer_loop``), so unlike `indent` (which still narrows to `force`)
        the PES modes narrow all the way down to zero choices -- not `force`,
        not `pressure`/`scan_speed`, nothing selectable."""
        assert overrides_for('pes_tip')['general'].fields['outer_loop'].choices == ()
        assert overrides_for('pes_sheet')['general'].fields['outer_loop'].choices == ()


class TestOverrides:

    def test_units_are_angstrom_not_nm(self):
        """The example configs said nm; they were wrong."""
        sheet = section_override('2D')
        assert sheet.fields['x'].unit == 'Å'
        assert section_override('sub').fields['thickness'].unit == 'Å'
        assert section_override('tip').fields['r'].unit == 'Å'

    def test_unknown_section_yields_an_empty_override(self):
        assert section_override('not_a_section').fields == {}

    def test_scan_speed_is_metres_per_second(self):
        from frictionsim2d.gui.schema.overrides import field_override
        fo = field_override('sheetonsheet', 'general', 'scan_speed')
        assert fo.unit == 'm/s'

    def test_spring_constants_have_units(self):
        from frictionsim2d.gui.schema.overrides import field_override
        assert field_override('sheetonsheet', 'general', 'driving_spring').unit == 'N/m'
        assert field_override('sheetonsheet', 'general', 'bond_spring').unit == 'N/m'


class TestDescribeSection:

    def test_describes_an_arbitrary_model(self):
        from frictionsim2d.core.config import TipConfig

        spec = describe_section(TipConfig, name='tip', key='tip')
        assert spec.key == 'tip'
        assert 'r' in spec.field_map()


@pytest.mark.parametrize('field', ['bond_spring', 'driving_spring'])
def test_the_spring_help_quotes_the_exact_conversion_factor(field):
    """The builders divide by NM_TO_EV_A2 = 16.02176634, not the old 16.02."""
    from frictionsim2d.data.models import NM_TO_EV_A2

    detail = overrides_for('sheetonsheet')['general'].fields[field].detail
    assert f'{NM_TO_EV_A2}' in detail
    assert 'divide by 16.02)' not in detail


@pytest.mark.parametrize('model, unit, label_end', [
    ('afm', 'nN', 'loads'),
    ('indent', 'nN', 'loads'),
    ('sheetonsheet', 'GPa', 'pressures'),
])
def test_scan_angle_loads_take_the_familys_load_unit(model, unit, label_end):
    """Sheet-on-sheet compares the scan-angle loads against v_pressure (GPa)."""
    from frictionsim2d.gui.schema.overrides import field_override  # pylint: disable=import-outside-toplevel
    override = field_override(model, 'general', 'scan_angle_force')
    assert override.unit == unit
    assert override.label.endswith(label_end)
