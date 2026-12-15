"""What introspection cannot know: labels, units, order and dependencies.

Kept declarative and small on purpose. Introspection supplies structure and
types; this supplies meaning. A field with no entry still renders -- from its
name and its ``Field(description=...)`` -- so an override is an improvement,
never a requirement, and the coverage test reports what is missing rather than
failing.

**Units are Angstrom.** The simulations run in LAMMPS ``metal`` units. Three
example configs commented these fields as nm, which was wrong and has been
corrected; do not take a unit from an example comment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple

from .simulation_types import MODES

__all__ = [
    'FieldOverride', 'SectionOverride', 'overrides_for', 'section_override',
    'override_for_section', 'ENABLED', 'SET', 'field_override',
    'CAPTION_BUDGET', 'gui_text', 'ref_labels', 'SETTINGS_MODEL', 'PLOT_MODEL', 'DOC_PREDICATES',
    'INTERLAYER_STYLE_LABELS', 'interlayer_styles', 'sheet_sections',
]

#: A numbered sheet section as it is written to disk: ``[2D-1]``, ``[2D-2]``,
#: and a hetero flake's ``[Flake-1]``, ``[Flake-2]``.
_NUMBERED_SHEET = re.compile(r'^(2D|Flake)-\d+$')

#: Sentinel for ``enable_if``: the other field just has to hold a truthy value.
#: Wrong for a field whose valid range includes a falsy-but-meaningful value
#: (0 is a real scan angle, a straight-line scan) -- use ``SET`` for those.
ENABLED = object()

#: Sentinel for ``enable_if``: the other field just has to hold a value at
#: all -- not ``None``, not ``''``, not ``[]``. Unlike ``ENABLED`` this does
#: not test truthiness, so 0 / 0.0 count as set.
SET = object()

#: Caption length budget, in characters. Enforced by tests/test_gui_schema.py.
CAPTION_BUDGET = 70


#: The one fold name in use: rarely changed settings.
ADVANCED = 'Advanced'


@dataclass(frozen=True)
class FieldOverride:
    """Display metadata for one field."""

    label: Optional[str] = None
    unit: Optional[str] = None
    help: Optional[str] = None
    #: A fold inside the section, collapsed by default: rarely changed fields
    #: go under one heading (``ADVANCED``) so the section shows what most runs
    #: set. Display only -- a folded field keeps and commits its value.
    group: Optional[str] = None
    order: int = 100
    #: Disable unless another field in the same section is set. Given as
    #: ``(field key, required value)``; ``ENABLED`` means "any truthy value",
    #: ``SET`` means "holds a value at all" (0 / 0.0 count).
    #: A greyed control says "this does nothing yet" far more clearly than a
    #: value that is quietly ignored.
    enable_if: Optional[Tuple[str, object]] = None
    #: Reason shown when the control is disabled by ``enable_if``.
    enable_hint: Optional[str] = None
    #: Restrict an enum's choices below what the model allows.
    choices: Optional[Tuple[object, ...]] = None
    #: Display text for individual enum choices, keyed by the stored value.
    #: A choice absent here still renders (as `str(choice)`, the existing
    #: behaviour) -- this only relabels what is shown, never what is stored.
    #: `_EnumEditor` keeps the item's `itemData` as the real value, so this
    #: is purely cosmetic: the config still reads/writes the original string.
    choice_labels: Optional[Dict[object, str]] = None
    #: Long-form explanation. Tooltip only -- never rendered as a caption,
    #: because a caption under every control is what made the form unreadable.
    detail: Optional[str] = None
    #: Slug requesting a purpose-built editor; see widgets.fields.EDITOR_REGISTRY.
    editor: Optional[str] = None
    #: Overrides the introspected requiredness. ``None`` defers to the
    #: model's own required flag; ``True``/``False`` force it either way --
    #: some fields the builder treats as obligatory even though the Pydantic
    #: model defaults them (e.g. ``temp``), so introspection alone would
    #: never star them.
    required: Optional[bool] = None
    #: The field is only obligatory given another *settings* value (not
    #: another field in the same section -- that is ``enable_if``). Given as
    #: ``('dotted.settings.path', expected value)``; evaluated against the
    #: `GlobalSettings` handed to the form, not the document being edited.
    required_if_settings: Optional[Tuple[str, object]] = None
    #: Whether leaving this starred field empty blocks Generate (True) or
    #: only warns (False). Only meaningful when the field is required (by
    #: either of the two mechanisms above).
    required_blocks: bool = True
    #: Key into the owning SectionOverride's ``gates``: the field is only
    #: shown, pre-filled, and committed while that gate's checkbox is ticked.
    #: Unlike ``enable_if`` (greyed out but still visible and still written),
    #: a gated field is hidden entirely and its key is kept out of the
    #: document while the gate is off -- for fields that are actively
    #: confusing to see unless deliberately in use, not merely inert.
    gate: Optional[str] = None
    #: Name of a predicate in ``DOC_PREDICATES``, evaluated over the whole
    #: document (every section, unlike ``enable_if``): the field is shown
    #: only while it holds. Like ``gate``, a hidden field is kept out of the
    #: document -- e.g. the interlayer style, which does nothing for a sheet
    #: potential that carries its own interlayer term.
    visible_if: Optional[str] = None
    #: Greyed text an empty field shows: what leaving it empty means.
    placeholder: Optional[str] = None


@dataclass(frozen=True)
class SectionOverride:
    """Display metadata for one section."""

    label: Optional[str] = None
    help: Optional[str] = None
    order: int = 100
    fields: Dict[str, FieldOverride] = field(default_factory=dict)
    #: Section cannot be switched off, with a reason, even though the model
    #: marks it optional.
    required_reason: Optional[str] = None
    #: Long-form explanation. Tooltip only, same rationale as FieldOverride.detail.
    detail: Optional[str] = None
    #: Checkbox gates for this section's fields: gate key -> checkbox label.
    #: A field opts in via ``FieldOverride.gate``.
    gates: Dict[str, str] = field(default_factory=dict)


#: Display text for `[general] interlayer_style`, keyed by the stored value.
INTERLAYER_STYLE_LABELS: Dict[str, str] = {
    'lj': 'LJ — UFF mixing, or LJ overrides if set (default)',
    'lj_g': 'LJ + Gaussian (Jiang–Park)',
    'ilp': 'ILP',
    'kc': 'Kolmogorov–Crespi',
}

#: Sheet sections the interlayer style acts between: ``[2D]``, its numbered
#: siblings, and the hetero-flake materials (``[Flake-N]``) -- the same set
#: `frictionsim2d.potentials.interlayer.check_interlayer_choice` reads.
_INTERLAYER_SHEET = re.compile(r'^(2D|2D-\d+|Flake-\d+)$')


def sheet_sections(values: Mapping[str, Any]) -> Tuple[str, ...]:
    """Keys of the sheet sections ``values`` holds, in document order."""
    return tuple(key for key, section in values.items()
                 if _INTERLAYER_SHEET.match(str(key)) and isinstance(section, Mapping))


def _as_list(value: Any) -> Iterable[Any]:
    return value if isinstance(value, (list, tuple)) else [value]


def interlayer_styles(values: Mapping[str, Any]) -> Tuple[str, ...]:
    """The interlayer style(s) ``values`` selects; ``('lj',)`` when unset.

    A list is a sweep (one run per style), so every member counts.
    """
    raw = (values.get('general') or {}).get('interlayer_style')
    styles = tuple(str(s).strip().lower() for s in _as_list(raw)
                   if s not in (None, ''))
    return styles or ('lj',)


def _sheet_needs_external_interlayer(values: Mapping[str, Any]) -> bool:
    """Some sheet's potential has no interlayer term of its own.

    A type nothing decides yet counts: it is not yet known to carry one, and
    hiding the style there would drop it from the document.
    """
    # pylint: disable=import-outside-toplevel
    from ...core.config import section_pot_types
    from ...potentials.utils import POTENTIALS_WITH_INTERNAL_LJ
    for key in sheet_sections(values):
        for pot in section_pot_types(values[key]):
            if str(pot or '').strip().lower() not in POTENTIALS_WITH_INTERNAL_LJ:
                return True
    return False


def _interlayer_needs_file(values: Mapping[str, Any]) -> bool:
    return (_sheet_needs_external_interlayer(values)
            and bool({'ilp', 'kc'} & set(interlayer_styles(values))))


def _interlayer_is_lj_g(values: Mapping[str, Any]) -> bool:
    return (_sheet_needs_external_interlayer(values)
            and 'lj_g' in interlayer_styles(values))


#: Whole-document predicates a ``FieldOverride.visible_if`` may name. Each
#: takes the document's ``values`` (section -> key -> value).
DOC_PREDICATES: Dict[str, Callable[[Mapping[str, Any]], bool]] = {
    'sheet_needs_external_interlayer': _sheet_needs_external_interlayer,
    'interlayer_needs_file': _interlayer_needs_file,
    'interlayer_is_lj_g': _interlayer_is_lj_g,
}

A = 'Å'

_COMPONENT_FIELDS = {
    'mat': FieldOverride(label='Material', order=1, required=False,
                         placeholder='from the structure file name',
                         help='Material name, e.g. h-MoS2. Empty: the CIF file name.'),
    'cif_path': FieldOverride(label='Structure file', order=2,
                              help='CIF describing the crystal structure.'),
    'pot_type': FieldOverride(label='Potential type', order=3, editor='pot_type',
                              required=False,
                              help='Empty: inferred from the potential file '
                                   '(folder, then extension).'),
    'pot_path': FieldOverride(label='Potential file', order=4),
}

#: Field overrides for a sheet section. Shared by `[2D]` and `[2D-2]`: they
#: are the same `SheetConfig`, so restating them would only let the two
#: sheets of one heterostructure drift into different labels and units.
_SHEET_FIELDS = {
    **_COMPONENT_FIELDS,
    # Shifted down from _COMPONENT_FIELDS' shared order (2/3/4) to
    # leave a gap for the material-list block, which SectionForm
    # inserts as its own row right after `mat` -- see
    # SectionForm._insert_material_list_row. Only this section
    # reorders them; tip/sub/flake keep _COMPONENT_FIELDS' order as
    # they have no materials_list field to make room for.
    'cif_path': replace(_COMPONENT_FIELDS['cif_path'], order=3),
    'pot_type': replace(_COMPONENT_FIELDS['pot_type'], order=4),
    'pot_path': replace(_COMPONENT_FIELDS['pot_path'], order=5,
                        detail=('Several files, comma-separated, give one run per '
                                'potential: on [2D] alone, with no second material '
                                'or flake.')),
    'x': FieldOverride(label='Length (x)', unit=A, order=10),
    'y': FieldOverride(label='Width (y)', unit=A, order=11),
    'layers': FieldOverride(label='Layers', order=12),
    'stack_type': FieldOverride(
        label='Stacking', order=13,
        choices=('AA', 'AB', 'ri_min', 'ri_max'),
        choice_labels={'AA': 'AA (aligned)', 'AB': 'AB (fixed shift)',
                       'ri_min': 'Best (lowest registry index)',
                       'ri_max': 'Worst (highest registry index)'},
        help='How the layers sit on each other.',
        detail=("Only affects more than one layer. AA aligns the layers; AB shifts "
                "each by the material's fixed offset. Best/worst scan Hod's "
                "registry index of a layer on a copy of itself and take the "
                "lowest/highest-overlap shift; for identical layers the worst is AA. "
                "In a two-material stack the same choice sets the registry "
                "between the materials."),
    ),
    'lat_c': FieldOverride(group=ADVANCED, label='Interlayer spacing', unit=A, order=14),
    'interlayer_g': FieldOverride(group=ADVANCED, 
        label='Gaussian strength g', unit='meV', order=15,
        visible_if='interlayer_is_lj_g',
        help='Empty: the built-in value for this material.',
        detail=('Strength of the Jiang–Park Gaussian added to the interlayer '
                'LJ. A heterostructure interface uses the geometric mean of '
                'the two materials\' values.'),
    ),
    'materials_list': FieldOverride(
        label='Sweep over materials', order=0, editor='material_list',
        detail=('Each material becomes a separate simulation. The structure '
                'and potential directories decide which are available: a '
                'material needs a file in both.'),
    ),
}

#: Section overrides shared by both families.
_COMMON: Dict[str, SectionOverride] = {
    '2D': SectionOverride(
        label='2D sheet', order=1,
        help='The sheet being slid or indented.',
        fields=dict(_SHEET_FIELDS),
    ),
    # The second sheet of a heterostructure. `ConfigDocument.SECOND_SHEET`
    # spells the same key; it is repeated rather than imported because the
    # document imports this module, not the other way round.
    #
    # No `order`: this section is never sorted. It has no field on the root
    # model at all (the models fold numbered sections into a derived `sheets`
    # list), so it never appears in `ConfigDocument.sections()` -- `ConfigForm`
    # builds it from `second_material_spec()` and inserts it directly after
    # `[2D]`, where a heterostructure's two materials have to be read together.
    '2D-2': SectionOverride(
        label='Material 2 (heterostructure)',
        help='The second material; the two are stacked into one cell.',
        # Minus `materials_list`: only the first sheet carries the sweep list,
        # and each of its lines names *both* materials, so a second list would
        # be a second, conflicting sweep.
        # And without the potential-sweep note: a list sweeps [2D] alone.
        fields={**{key: value for key, value in _SHEET_FIELDS.items()
                   if key != 'materials_list'},
                'pot_path': replace(_SHEET_FIELDS['pot_path'], detail=None)},
    ),
    # Ahead of tip/substrate/run parameters: lattice matching is how the sheets
    # are made commensurate with each other, so it is read with them.
    'lattice_match': SectionOverride(label='Lattice matching', order=2),
    'tip': SectionOverride(
        label='Tip', order=3,
        help='The indenting tip.',
        gates={'tip_position': 'Set tip position'},
        fields={
            **_COMPONENT_FIELDS,
            'r': FieldOverride(
                label='Radius', unit=A, order=10,
                help='Tip radius.',
                detail=('Sheet footprint should be at least twice the tip diameter to '
                        'avoid the tip meeting its own periodic image.'),
            ),
            'amorph': FieldOverride(
                label='Structure', order=11,
                help="'a' melt-quenched amorphous, 'c' crystalline.",
            ),
            'block': FieldOverride(
                label='Amorphous block', order=12, editor='amorphous_block',
                help='The quenched block to cut it from; blank matches the quench settings.',
                detail=('Same quench conditions give a different block each time; '
                        'name one to reuse it exactly. `FrictionSim2D quench list` '
                        'shows them all.'),
            ),
            'dspring': FieldOverride(
                label='Damping coefficient (absolute)', unit='nN·s/m', order=13,
                help='One fixed damping, to rank runs. Or set the ratio, not both.',
                detail='Both empty: the tip is undamped.',
            ),
            'damping_ratio': FieldOverride(
                label='Damping ratio ζ (fraction of critical)', order=14,
                help='Carries across tips and springs. Or the coefficient, not both.',
                detail='Both empty: the tip is undamped.',
            ),
            'tip_x': FieldOverride(
                label='Tip x', unit=A, order=20, gate='tip_position',
                help='Absolute tip x-position in box coordinates.',
            ),
            'tip_y': FieldOverride(
                label='Tip y', unit=A, order=21, gate='tip_position',
                help='Absolute tip y-position in box coordinates.',
            ),
            'tip_x_offset': FieldOverride(
                label='Tip x offset', unit=A, order=22, gate='tip_position',
                help='Used only when tip x is not set.',
            ),
            'tip_y_offset': FieldOverride(
                label='Tip y offset', unit=A, order=23, gate='tip_position',
                help='Used only when tip y is not set.',
            ),
        },
    ),
    'sub': SectionOverride(
        label='Substrate', order=4,
        help='The supporting block beneath the sheet.',
        fields={
            **_COMPONENT_FIELDS,
            'thickness': FieldOverride(label='Thickness', unit=A, order=10),
            'x': FieldOverride(
                label='Length (x)', unit=A, order=11,
                help='Only with a finite sheet (see Run parameters).',
                detail=('Read when {ref:general.finite_sheet} is on; otherwise the '
                        'substrate takes the sheet footprint.'),
            ),
            'y': FieldOverride(label='Width (y)', unit=A, order=12,
                               help='Only with a finite sheet (see Run parameters).',
                               detail='Read when {ref:general.finite_sheet} is on.'),
            'amorph': FieldOverride(label='Structure', order=13),
            'block': FieldOverride(
                label='Amorphous block', order=14, editor='amorphous_block',
                help='The quenched block to cut it from; blank matches the quench settings.',
                detail=('Same quench conditions give a different block each time; '
                        'name one to reuse it exactly. `FrictionSim2D quench list` '
                        'shows them all.'),
            ),
            'match': FieldOverride(
                label='Lattice match', order=15,
                help='Strain the substrate commensurate with the sheet.',
            ),
            'match_strain_tol': FieldOverride(
                label='Match strain tolerance', order=16,
                enable_if=('match', ENABLED),
                enable_hint='Tick "Lattice match" to set a strain tolerance.',
                help='Largest strain accepted when matching.',
            ),
        },
    ),
    'general': SectionOverride(
        label='Run parameters', order=5,
        fields={
            'temp': FieldOverride(label='Temperature', unit='K', order=1, required=True),
            'force': FieldOverride(
                label='Normal load', unit='nN', order=2,
                required=True, required_blocks=True,
                help='Normal load on the tip; a list runs each load in turn.',
                detail=('A blank load is not a zero-load run: the deck needs at '
                        'least one value, so Generate stays blocked until one is set.'),
            ),
            'pressure': FieldOverride(
                label='Pressure', unit='GPa', order=3,
                required=True, required_blocks=True,
                help='Normal pressure on the top sheet; a list runs each in turn.',
                detail=('A blank pressure is not a zero-pressure run: the deck needs '
                        'at least one value, so Generate stays blocked until one is set.'),
            ),
            'scan_speed': FieldOverride(
                label='Scan speed', unit='m/s', order=4, required=True,
                help='A list loops in one script; split by speed for one job each.',
                detail=('Each speed restarts from the same loaded state, so the order '
                        'of a list does not matter. The stored value is metres per '
                        'second; the generated script divides by 100 to get the Å/ps '
                        'LAMMPS drives with (100 m/s = 1 Å/ps).'),
            ),
            'scan_angle': FieldOverride(label='Scan angle', unit='deg', order=5),
            'scan_angle_force': FieldOverride(
                label='Scan angles apply at these loads', unit='nN', order=6,
                enable_if=('scan_angle', SET),
                enable_hint='Set one or more scan angles first.',
                placeholder='all loads',
                help="Empty or 'all': every angle at every load.",
                detail=('Give loads here to pair them with the scan angles instead, in '
                        'the same order.'),
            ),
            'outer_loop': FieldOverride(
                label='Split run phase by', order=7,
                help='One run script per value instead of one in-script loop.',
                detail=('By default every value of a swept parameter -- e.g. every '
                        'scan angle -- loops inside one run script. Choosing a '
                        'parameter here instead emits one run script, and one HPC '
                        'job, per value; this is what multiplies the job count. A '
                        'parameter with only one configured value is never split, '
                        'whether or not it is chosen here.'),
                # Display only -- the stored/written value stays 'scan_angle'
                # (see FieldOverride.choice_labels). run.py's job-count lookup
                # and the builders both key off the literal 'scan_angle'.
                choice_labels={'scan_angle': 'angle', 'scan_speed': 'speed'},
            ),
            'finite_sheet': FieldOverride(
                label='Finite sheet', order=8,
                help='Build free edges rather than a periodic sheet.',
            ),
            'bond_spring': FieldOverride(
                label='Bond spring constant', order=9, unit='N/m',
                help='Spring tying the layers together (bonds or a centre-of-mass spring).',
                detail=('Used when {ref:simulation.constraint_mode} is `atom_bonds` '
                        'or `com_spring`. '
                        'Written to the deck in eV/Å² (1 eV/Å² = 16.02176634 N/m).'),
            ),
            'driving_spring': FieldOverride(
                label='Driving spring constant', order=10, unit='N/m',
                help='Stiffness of the spring dragging the tip or the moving sheet.',
                detail=('Required when {ref:simulation.drive_method=virtual_atom}, '
                        'which pulls through this spring. Written to the deck in '
                        'eV/Å² (1 eV/Å² = 16.02176634 N/m).'),
                required_if_settings=('simulation.drive_method', 'virtual_atom'),
            ),
            'twist_angle': FieldOverride(
                label='Twist angle', unit='deg', order=11,
                help='Relative rotation between the two sheets.',
                detail=('Setting this builds a twisted (moiré) cell and routes the run '
                        'to the heterostructure builder. The achieved angle is the '
                        'nearest commensurate one, not necessarily this target.'),
            ),
            'twist_angle_tol': FieldOverride(group=ADVANCED, 
                label='Twist angle tolerance', unit='deg', order=12,
                enable_if=('twist_angle', ENABLED),
                enable_hint='Set a twist angle first.',
                help='How far the achieved angle may fall from the requested one.',
            ),
            'twist_strain_tol': FieldOverride(group=ADVANCED, 
                label='Twist strain tolerance', order=13,
                enable_if=('twist_angle', ENABLED),
                enable_hint='Set a twist angle first.',
            ),
            'twist_max_supercell': FieldOverride(group=ADVANCED, 
                label='Twist max supercell', order=14,
                enable_if=('twist_angle', ENABLED),
                enable_hint='Set a twist angle first.',
                help='Largest supercell searched for a coincidence cell.',
            ),
            # Written to [general], but shown on the second sheet's section
            # (see `hidden_fields`) -- the label and help below are what that
            # proxy row renders, so this entry is still the single source of
            # both, and `ConfigDocument.comments()` still annotates the written
            # key from it.
            'hetero_stacking': FieldOverride(
                label='Layer stacking', order=15,
                help='How the two materials interleave in the stack.',
                detail=("'grouped' puts every layer of the first material "
                        "below every layer of the second; 'alternating' "
                        "interleaves them. Only affects multi-layer sheets."),
            ),
            'interlayer_style': FieldOverride(
                label='Interlayer interaction', order=16,
                visible_if='sheet_needs_external_interlayer',
                choice_labels=dict(INTERLAYER_STYLE_LABELS),
                help='Between the sheet layers; tip and substrate stay LJ.',
                detail=('Hidden for a sheet potential with its own interlayer '
                        'term (REBOMoS, AIREBO, ReaxFF, COMB). ILP and '
                        'Kolmogorov–Crespi need '
                        '{ref:simulation.constraint_mode=none}.'),
            ),
            'interlayer_file': FieldOverride(group=ADVANCED, 
                label='Interlayer parameter file', order=17,
                visible_if='interlayer_needs_file', editor='path',
                help='Empty: the bundled file for these elements.',
            ),
        },
    ),
    'flake': SectionOverride(
        label='Flake', order=6,
        help='A finite patch placed between tip and sheet.',
        fields={
            **_COMPONENT_FIELDS,
            'size': FieldOverride(
                label='Size', unit=A, order=10, required=True,
                help='Triangle or square: the side. Hexagon: vertex-to-vertex diameter.'),
            'shape': FieldOverride(label='Shape', order=11),
            'x': FieldOverride(group=ADVANCED, 
                label='Supercell x', unit=A, order=12,
                help='Size of the monolayer patch the flake is cut from.',
                detail='Empty: twice the side (a hexagon: its diameter) plus 10 Å.'),
            'y': FieldOverride(group=ADVANCED, 
                label='Supercell y', unit=A, order=13,
                help='Size of the monolayer patch the flake is cut from.',
                detail='Empty: twice the side (a hexagon: its diameter) plus 10 Å.'),
            'center_x': FieldOverride(group=ADVANCED, 
                label='Cut centre x', unit=A, order=14,
                help="Where in the patch the flake is cut.",
                detail="Changes which atoms form the edge, not the flake's position."),
            'center_y': FieldOverride(group=ADVANCED, 
                label='Cut centre y', unit=A, order=15,
                help="Where in the patch the flake is cut.",
                detail="Changes which atoms form the edge, not the flake's position."),
            'corner_hold': FieldOverride(
                label='Hold corners', order=16,
                help='Tether the flake corners in xy while the tip indents it.',
                detail=("On by default: the corners keep the flake's shape under "
                        "the tip during indentation, and are released before "
                        "sliding. Untick to indent a free flake."),
            ),
        },
    ),
    'pes': SectionOverride(
        label='PES scan', order=7,
        help='Static potential-energy-surface scan settings.',
        fields={
            'grid_n': FieldOverride(label='Grid points', order=1),
            'grid_n_refine': FieldOverride(
                label='Refinement grid points', order=2,
                help='Adds a second, finer scan script for a convergence check.',
            ),
        },
    ),
    'indent': SectionOverride(
        label='Indent', order=8,
        help='Hold-and-retract settings for an indent-only run.',
    ),
    'lj_override': SectionOverride(
        label='Lennard-Jones overrides', order=9,
        help='Your own LJ parameters for chosen element pairs, replacing UFF mixing.',
        detail=('Reaches every LJ pair: tip and substrate with the sheet, between '
                'different materials, and between the sheet layers with LJ or '
                'LJ + Gaussian (it sets the LJ part). With ILP or Kolmogorov–Crespi '
                'between the layers, the layers ignore it.'),
    ),
}


#: Display metadata of the ``[quench]`` section of a quench config. The
#: integrity thresholds are deliberately not here (CFG-19): they are a
#: judgement about results, not a condition of the quench.
_QUENCH_LIST_HELP = 'Empty: Settings › Quench (shown greyed). A list makes one block each.'
_QUENCH_RUN: Dict[str, SectionOverride] = {
    'quench': SectionOverride(
        label='Amorphous block', order=1,
        help='What to melt-quench; one block per material and condition.',
        detail=('Every condition left empty comes from Settings › Quench, shown '
                'greyed in the empty field. That group is hidden on the Settings '
                'tab in this mode, since the conditions belong here. A list makes '
                'one block per value; a block is found again only under the same '
                'conditions.'),
        fields={
            'material': FieldOverride(
                label='Material', order=1, required=True,
                help='A list makes one block per material.'),
            'potential': FieldOverride(
                label='Potential file', order=2, editor='path',
                help="'{mat}' is replaced by each material."),
            'pot_type': FieldOverride(
                label='Potential type', order=3, editor='pot_type'),
            'cif': FieldOverride(
                label='Structure file', order=4, editor='path',
                help="Empty: <material>.cif next to the config."),
            'slab': FieldOverride(
                label='Crystal slab', unit=A, order=5, editor='xyz_dims',
                help='Empty: Settings › Quench › Quench slab (shown greyed).'),
            'melt_temp': FieldOverride(
                label='Melt temperature', unit='K', order=6,
                help=_QUENCH_LIST_HELP),
            'quench_temp': FieldOverride(
                label='Quench temperature', unit='K', order=7,
                help=_QUENCH_LIST_HELP),
            'quench_rate': FieldOverride(
                label='Quench rate', unit='K/s', order=8,
                help=_QUENCH_LIST_HELP),
            'timestep': FieldOverride(
                label='Timestep', unit='ps', order=9,
                help=_QUENCH_LIST_HELP),
            'melt_steps': FieldOverride(
                label='Melt steps', order=10, help=_QUENCH_LIST_HELP),
            'equilibrate_steps': FieldOverride(
                label='Equilibrate steps', order=11, help=_QUENCH_LIST_HELP),
        }),
}

#: Model name used by the settings document, so its sections get their own
#: labels rather than falling back to raw field names.
SETTINGS_MODEL = '__settings__'

#: Sentinel model name for the plot editor, like SETTINGS_MODEL. Not a
#: simulation model: `overrides_for` branches on it before consulting MODES.
PLOT_MODEL = '__plot__'

#: Section labels for the plot editor. The fields themselves carry their
#: Field(description=...) from plot_config, so only the sections need naming.
_PLOT: Dict[str, SectionOverride] = {
    'common': SectionOverride(
        label='Common',
        fields={
            'tier': FieldOverride(
                label='Sampling tier', order=1,
                help='Which results tier to plot.',
                detail='"window" is the block-averaged tier every summary '
                       'uses; "raw" is 100 fs samples; "peratom" holds the '
                       'per-atom computes.'),
            'lf_source': FieldOverride(
                label='Lateral-force source', order=2,
                help='Which lateral-force definition to plot.',
                detail='Refused rather than aliased when the dataset does '
                       'not carry it -- an aiida://dataset/ source has one.'),
        }),
    'summary': SectionOverride(label='Summary'),
    'timeseries': SectionOverride(label='Timeseries'),
    'stick_slip_analysis': SectionOverride(label='Stick-slip'),
    'scatter_comparison': SectionOverride(label='Scatter comparison'),
    'rank_friction': SectionOverride(label='Ranking'),
    'correlation': SectionOverride(label='Correlation'),
    'cof_histogram': SectionOverride(label='COF-slope histogram'),
    'stickslip_period_histogram': SectionOverride(label='Stick-slip period histogram'),
    'contact_cof_scatter': SectionOverride(label='Contact vs COF'),
    'sheet_profile': SectionOverride(label='Sheet profile'),
    'integrity_panel': SectionOverride(label='Integrity panel'),
}

#: Settings groups. Only the fields worth explaining are listed; the rest fall
#: back to their model description.
_SETTINGS: Dict[str, SectionOverride] = {
    'hpc': SectionOverride(
        label='HPC',
        help='Cluster and job-script settings.',
        detail='Job scripts are only written when Modules is filled in.',
        fields={
            'modules': FieldOverride(
                label='Modules', order=1,
                help='Required — with this empty, no job scripts are written.',
                detail=('Environment modules your cluster loads before running, comma '
                        'separated, e.g. lammps, openmpi. With this empty no job '
                        'scripts are written at all, whatever the other settings say.'),
            ),
            'scheduler_type': FieldOverride(
                label='Scheduler', order=2,
                help='Which submission system the scripts target.',
            ),
            'queue': FieldOverride(label='Queue', order=3),
            'partition': FieldOverride(label='Partition', order=4),
            'account': FieldOverride(
                label='Account', order=5,
                help='Project or budget code to charge the job to.',
            ),
            'num_nodes': FieldOverride(label='Nodes', order=6),
            'num_cpus': FieldOverride(label='CPUs per node', order=7),
            'memory_gb': FieldOverride(label='Memory', unit='GB', order=8),
            'walltime_hours': FieldOverride(label='Walltime', unit='h', order=9),
            'max_array_size': FieldOverride(
                label='Max array size', order=10,
                help='Longer runs are split across several arrays.',
                detail='Largest job array the scheduler accepts.',
            ),
            'hpc_host': FieldOverride(label='Host', order=11),
            'hpc_home': FieldOverride(
                label='Remote working directory', order=12,
                help='Where the simulation tree will live on the cluster.',
            ),
            'mpi_command': FieldOverride(label='MPI launcher', order=13),
            'conda_env': FieldOverride(
                label='Conda environment', order=14,
                help='Conda prefix put on PATH before running, e.g. $HOME/envs/lammps.',
            ),
            'use_tmpdir': FieldOverride(
                label='Run in scratch', order=15,
                help='Copy the run into node-local scratch and back afterwards.',
            ),
            'scratch_dir': FieldOverride(
                label='Scratch directory', order=16,
                enable_if=('use_tmpdir', ENABLED),
                enable_hint='Enable "Run in scratch" to set this.',
            ),
            'lammps_scripts': FieldOverride(
                label='Scripts to submit', order=17,
                help='Which generated run scripts get job entries.',
            ),
            'preflight': FieldOverride(
                label='Write preflight check', order=18,
                help='Also write hpc/preflight.sh and preflight.pbs (PBS only).',
            ),
        },
    ),
    'quench': SectionOverride(
        label='Quench',
        help='Melt-quench conditions of amorphous blocks.',
        detail=('They key the amorphous block library: a run reuses only a block '
                'made under the same conditions, and never melt-quenches itself.'),
        fields={
            'quench_slab_dims': FieldOverride(
                label='Quench slab', unit=A, order=1, editor='xyz_dims'),
        },
    ),
    'thermostat': SectionOverride(
        label='Thermostat',
        fields={
            'langevin_boundaries': FieldOverride(
                label='Langevin boundaries', order=3,
                editor='langevin_bands',
                help='Fixed and thermostatted bands per component.',
                detail=('Tip bands are absolute Å below the tip top face; '
                        'substrate bands are a fraction of its thickness from '
                        'the bottom.'),
            ),
        },
    ),
    'geometry': SectionOverride(
        label='Geometry',
        fields={
            'flake_corner_radius': FieldOverride(
                label='Flake corner radius', unit=A,
                help="Atoms this close to a flake vertex are its corner atoms."),
            'flake_corner_spring_k': FieldOverride(
                label='Flake corner spring', unit='eV/Å²',
                help='xy tether on the corner atoms: AFM indentation, or Hold corners.'),
        }),
    'simulation': SectionOverride(label='Simulation'),
    'output': SectionOverride(
        label='Output',
        fields={
            'dump': FieldOverride(label='Dump phases', order=1,
                                  editor='key_value'),
            'dump_frequency': FieldOverride(
                label='Dump frequency', order=2, editor='key_value',
                help='Steps between dumps, per phase.'),
            'channels': FieldOverride(
                label='Observable channels', order=3, editor='key_value',
                help='Sampling tiers written as fix ave/time.',
                detail=('"window" is the COF source. "raw" (100 fs '
                        'instantaneous samples) feeds the slip statistics '
                        'and "peratom" (per-atom computes) is plottable by '
                        'column name -- postprocessing reads all three. '
                        'Disabling "peratom" also drops its group/group '
                        'computes, which rebuild a neighbour list per '
                        'invocation.')),
        },
    ),
    'potential': SectionOverride(label='Potential'),
    'aiida': SectionOverride(label='AiiDA'),
    'database': SectionOverride(label='Database'),
}


#: Settings most runs never change, folded under "Advanced" in each group.
_SETTINGS_FOLDS: Dict[str, Tuple[str, ...]] = {
    'simulation': ('thermo', 'min_style', 'minimization_command', 'neighbor_list',
                   'neigh_modify_command', 'halt_temperature_factor',
                   'ramp_max_iterations'),
    'geometry': ('tip_reduction_factor', 'tip_start_clearance', 'lat_c_default',
                 'finite_sheet_edge_width', 'finite_sheet_edge_spring_k',
                 'flake_corner_radius', 'flake_corner_spring_k', 'z_vacuum_margin'),
    'thermostat': ('time_integration', 'langevin_boundaries'),
    'output': ('results_frequency', 'optional_channels'),
    'potential': ('reaxff_safezone', 'reaxff_mincap', 'd3_cutoff', 'd3_cn_cutoff'),
    'hpc': ('log_dir', 'rescue_dir', 'copy_back_margin_minutes', 'max_concurrent',
            'max_array_size', 'extra_directives', 'env_lines', 'mpi_command',
            'preflight', 'lammps_scripts', 'lmp_binary', 'frameworks'),
    'aiida': ('max_stored_file_mb', 'skip_fraction', 'machine'),
}


def _fold_settings() -> None:
    """Put each field of `_SETTINGS_FOLDS` in its group's Advanced fold."""
    for group, keys in _SETTINGS_FOLDS.items():
        entry = _SETTINGS.get(group) or SectionOverride()
        fields = dict(entry.fields)
        for key in keys:
            fields[key] = replace(fields.get(key) or FieldOverride(), group=ADVANCED)
        _SETTINGS[group] = replace(entry, fields=fields)


_fold_settings()


def ref_labels(section: str, key: str) -> Optional[Tuple[str, str]]:
    """The GUI's (section title, field label) for a ``{ref:...}`` marker
    (:mod:`frictionsim2d.core.references`), or None to fall back to words."""
    from ...core.references import SETTINGS_GROUPS  # pylint: disable=import-outside-toplevel
    table = _SETTINGS if section in SETTINGS_GROUPS else _COMMON
    entry = table.get(section)
    if entry is None and section.startswith('2D-'):
        entry = table.get('2D')
    if entry is None:
        return None
    key_override = entry.fields.get(key)
    label = (key_override.label if key_override and key_override.label
             else key.replace('_', ' ').capitalize())
    return (entry.label or section.capitalize(), label)


def gui_text(text: Optional[str]) -> Optional[str]:
    """``text`` with its setting references written the way the GUI names them."""
    from ...core.references import render_refs  # pylint: disable=import-outside-toplevel
    return render_refs(text, audience='gui', labels=ref_labels)


def section_override(section_key: str) -> SectionOverride:
    """Display metadata for a section, empty if none is declared."""
    return _COMMON.get(section_key, SectionOverride())


def override_for_section(model: str, section_key: str) -> Optional[SectionOverride]:
    """The override entry a section takes its labels, units and help from.

    The one rule, for both readers: `widgets.form.SectionForm`, which puts
    that text on screen, and `ConfigDocument.comments()`, which writes the
    same text back into the saved `.ini`. A section with an entry of its own
    uses it -- `[2D-2]` has one, because its field list differs (no
    `materials_list`: one list names both materials of every pair) -- and
    every other numbered sheet folds onto `[2D]`, since `[2D-1]` *is* the
    first sheet under its written name. `frictionsim2d.run.naming.loopability_section` folds
    them the same way for the same reason.

    The two readers used to resolve this separately: the form looked the key
    up directly, `comments()` folded every numbered sheet onto `[2D]`. They
    agreed only because the two entries happen to carry the same text -- an
    override added to `[2D-2]` alone would have rendered on screen and been
    silently dropped from the file.
    """
    table = overrides_for(model)
    if section_key in table:
        return table[section_key]
    if _NUMBERED_SHEET.match(section_key):
        return table.get('2D')
    return None


def field_override(model: str, section: str, key: str) -> Optional[FieldOverride]:
    """Display metadata for one field of one model."""
    return overrides_for(model).get(section, SectionOverride()).fields.get(key)


def overrides_for(model: str) -> Dict[str, SectionOverride]:
    """Section overrides for a simulation model, with per-family adjustments.

    Two things vary by family, both because offering them anyway would let
    someone configure something that has no effect:

    * a substrate-free config is only accepted by the PES tip scan -- every
      other model raises ``FreestandingConfigError`` without ``[sub]``;
    * the AFM templates read a normal load and never a pressure, while the
      sheet-on-sheet templates are the reverse and are the only ones that read
      the two spring constants.
    """
    if model == SETTINGS_MODEL:
        return dict(_SETTINGS)

    if model == PLOT_MODEL:
        return dict(_PLOT)

    entry = MODES.get(model)
    result = dict(_COMMON)

    if entry is None:
        return result

    family, mode = entry

    if family.key == 'amorphous':
        return dict(_QUENCH_RUN)

    if model != 'pes_tip':
        substrate = result.get('sub', SectionOverride())
        result['sub'] = SectionOverride(
            label=substrate.label, help=substrate.help, order=substrate.order,
            fields=substrate.fields, detail=substrate.detail,
            required_reason=(
                'Only the PES tip scan supports a substrate-free (freestanding) '
                'configuration; other models abort without one.'
            ),
        )

    general = result.get('general', SectionOverride())
    fields = {
        key: value for key, value in general.fields.items()
        if family.supports('general', key)
    }
    # The scan-angle loads are compared against the family's own load: a force
    # in nN for the AFM family, v_pressure in GPa for sheet-on-sheet.
    if 'scan_angle_force' in fields and 'force' in family.unsupported_general:
        fields['scan_angle_force'] = replace(
            fields['scan_angle_force'], unit='GPa',
            label='Scan angles apply at these pressures')
    outer_loop_choices = family.outer_loop_choices_for(mode)
    # outer_loop_choices_for always returns a tuple (never None), so an empty
    # tuple here is deliberate -- a mode whose build never reads outer_loop at
    # all (e.g. the PES scans) -- not "leave unrestricted". Narrow whenever
    # the field exists, so that case actually offers zero choices instead of
    # silently falling back to every value the underlying model allows. The
    # zero-choice case renders no row at all (see hidden_fields below): an
    # empty combo reads as a broken control rather than as "not applicable".
    if 'outer_loop' in fields:
        existing = fields['outer_loop']
        fields['outer_loop'] = FieldOverride(
            label=existing.label, unit=existing.unit, help=existing.help,
            order=existing.order, choices=outer_loop_choices,
            detail=existing.detail, editor=existing.editor,
            choice_labels=existing.choice_labels,
        )
    result['general'] = SectionOverride(
        label=general.label, help=general.help, order=general.order, fields=fields,
        detail=general.detail,
    )

    if 'Flake' in mode.sections:
        # The sheet-on-sheet root reads its flake as [Flake] (an alias), never
        # as [flake], and a hetero flake's two materials as [Flake-1]/[Flake-2].
        # Those two, like [2D-2], declare no order: the form places them
        # directly after [Flake].
        flake = result.pop('flake')
        result['Flake'] = replace(
            flake,
            help='A finite flake slid over the sheet (the flake slide).',
            fields={**flake.fields, 'corner_hold': replace(
                flake.fields['corner_hold'],
                help='Tether the flake corners in place while it is driven.',
                detail=("Pins the corner atoms to their starting xy position, so "
                        "the flake cannot translate: only for static studies. Off "
                        "by default, so the flake deforms and moves under its "
                        "drive spring."))},
            detail='With [Flake-1] and [Flake-2] the flake is carved from their '
                   'matched bilayer, and only its shape is read here.')
        sheet = _COMMON['2D']
        for n in (1, 2):
            result[f'Flake-{n}'] = SectionOverride(
                label=f'Flake material {n}', fields=sheet.fields,
                help=f'Layer {n} of a two-material flake, bottom first.')

    return result


def hidden_fields(model: str, section: str) -> Tuple[str, ...]:
    """Keys this model's templates never read, so the form should not offer them.

    ``outer_loop`` joins them for a mode that offers no split at all (both PES
    scans): the combo would render holding nothing but its '(unset)' entry,
    which reads as a broken control rather than as "this mode has nothing to
    split".

    ``hetero_stacking`` is hidden for *every* mode, and for a different reason:
    it is not unsupported, it has simply moved. It orders the layers of a
    two-material stack, so the form shows it on the second sheet's own section
    (``widgets.form.SectionForm``'s stacking proxy), where there is a second
    material for it to order. Left in Run parameters as well it would be the
    same setting in two places, and on a single-material config it would be a
    control that silently does nothing at all.
    """
    entry = MODES.get(model)
    if entry is None or section != 'general':
        return ()
    family, mode = entry
    hidden = tuple(family.unsupported_general) + ('hetero_stacking',)
    if not family.outer_loop_choices_for(mode):
        hidden += ('outer_loop',)
    return hidden
