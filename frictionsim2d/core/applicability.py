"""Which settings apply to which run, and notices for the ones that do not.

One declarative table, :data:`CONFIG_RULES` for the ``.ini`` sections and
:data:`SETTINGS_RULES` for the ``settings.yaml`` groups, says for every field
where it is read. :func:`ignored_settings` walks a run's raw config and its
settings and reports every field set to a non-default value that this run
will not use. The CLI preflight (``run/simulate.py``) and the GUI's
validation (``gui/controllers/document.py``) both ask it, so they refuse and
warn alike.

A notice is one of three kinds (user ruling, 2026-12-09):

- ``wrong_run`` -- an error: the config asks for something this run cannot
  do, so the run would not be the one asked for (``[lattice_match]`` on a
  stack that is never matched).
- ``not_built`` -- a warning: a valid option that does not work yet for this
  kind of run. Accepted, but it has no effect.
- ``not_applicable`` -- a warning: the field belongs to another kind of run
  (AFM-only geometry in a sheet-on-sheet run, MLIP options on an SW sheet).

Every field of every section model is listed, either with a rule or with
:data:`ALWAYS`, so a new field cannot be added without a decision
(``tests/core/test_applicability.py``). Rules read only the raw config dict,
the model name and the settings: this module imports nothing from ``run``,
``potentials`` or ``lattice``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Tuple

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from .config import (FlakeConfig, GeneralConfig, GlobalSettings, IndentConfig,
                     LatticeMatchConfig, PESConfig, SheetConfig, SubstrateConfig,
                     TipConfig)
from .mlip import get_mlip, is_mlip

__all__ = ['Notice', 'NoticeKind', 'RunView', 'run_view', 'ignored_settings',
           'field_objection', 'field_is_restricted', 'section_objection', 'rule_section',
           'CONFIG_RULES', 'SETTINGS_RULES', 'SECTION_MODELS', 'ALWAYS']

NoticeKind = Literal['wrong_run', 'not_built', 'not_applicable']

#: Models of the AFM family and of the sheet-on-sheet family. Mirrors
#: ``run.naming.AFM_LIKE_MODELS``/``SHEET_LIKE_MODELS``, which core cannot import.
AFM_MODELS = frozenset({'afm', 'indent', 'pes_tip'})
SHEET_MODELS = frozenset({'sheetonsheet', 'pes_sheet'})


@dataclass(frozen=True)
class Notice:
    """One field set where this run does not use it."""

    section: str
    key: Optional[str]
    kind: NoticeKind
    message: str

    @property
    def is_error(self) -> bool:
        """``wrong_run`` refuses the run; the other kinds only warn."""
        return self.kind == 'wrong_run'

    @property
    def location(self) -> str:
        return f"[{self.section}] {self.key}" if self.key else f"[{self.section}]"

    def render(self) -> str:
        return f"{self.location}: {self.message}"


@dataclass(frozen=True)
class RunView:
    """What the rules need to know about one run, read from its raw config."""

    model: str
    settings: GlobalSettings
    hetero: bool = False             # two or more [2D-N] materials
    twisted: bool = False            # general.twist_angle set
    flake: bool = False              # a [flake]/[Flake] section
    hetero_flake: bool = False       # [Flake-1] and [Flake-2]
    finite_sheet: bool = False
    amorphous: bool = False          # an amorphous tip or substrate
    pot_types: Tuple[str, ...] = ()  # every component's potential type
    d3: bool = False                 # an MLIP sheet with dispersion = d3

    @property
    def afm(self) -> bool:
        return self.model in AFM_MODELS

    @property
    def sheet(self) -> bool:
        return self.model in SHEET_MODELS

    @property
    def flake_slide(self) -> bool:
        return self.model == 'sheetonsheet' and self.flake

    @property
    def mlip(self) -> bool:
        return any(is_mlip(t) for t in self.pot_types)


def _names(model: type) -> List[str]:
    """The field names of a pydantic model class."""
    return list(model.model_fields)  # pylint: disable=no-member  # pydantic metaclass


def _group_model(group: str) -> type:
    """The model class of one ``GlobalSettings`` group."""
    return GlobalSettings.model_fields[group].annotation  # pylint: disable=unsubscriptable-object


#: A rule: None when the field applies to this run, else (kind, why).
Check = Callable[[RunView, Mapping[str, Any]], Optional[Tuple[NoticeKind, str]]]

#: The field is read by every run that has its section.
ALWAYS: Optional[Check] = None


def only(predicate: Callable[[RunView, Mapping[str, Any]], bool], why: str,
         kind: NoticeKind = 'not_applicable') -> Check:
    """A rule: applies where ``predicate`` holds, else a ``kind`` notice."""
    def check(view: RunView, values: Mapping[str, Any]):
        return None if predicate(view, values) else (kind, why)
    return check


def first(*checks: Check) -> Check:
    """A rule made of several, reporting the first that objects."""
    def check(view: RunView, values: Mapping[str, Any]):
        for one in checks:
            found = one(view, values)
            if found is not None:
                return found
        return None
    return check


@dataclass(frozen=True)
class SectionRules:
    """One section: whether it applies at all, then each of its fields."""

    fields: Dict[str, Optional[Check]]
    #: Checked when the section is present; its notice replaces the fields'.
    section: Optional[Check] = None


def _afm(view, _values):
    return view.afm


def _sheet(view, _values):
    return view.sheet


def _own_pot_type(values) -> str:
    """The section's potential type, stated or read from its file/folder."""
    from .config import section_pot_types  # pylint: disable=import-outside-toplevel
    return str(section_pot_types(values)[0] or '')


def _own_mlip(_view, values):
    return is_mlip(_own_pot_type(values))


def _unbound_possible(_view, values):
    """``allow_unbound`` only matters where :func:`core.mlip.check_bound_stack`
    would refuse: an MLIP that does not bind layers, no D3, more than one layer."""
    pot_type = _own_pot_type(values)
    if not is_mlip(pot_type) or get_mlip(pot_type).binds_interlayer:
        return False
    if str(values.get('dispersion') or 'none').strip().lower() != 'none':
        return False
    return any(int(n) > 1 for n in re.findall(r'\d+', str(values.get('layers', ''))))


_afm_only = only(_afm, 'AFM only: sheet-on-sheet runs never read it.')
_amorphous_only = only(lambda _v, values: str(values.get('amorph') or 'c').strip() == 'a',
                       'only an amorphous (amorph = a) tip or substrate is cut from a '
                       'library block.')
_sheet_only = only(_sheet, 'sheet-on-sheet only: AFM runs never read it.')
_mlip_only = only(_own_mlip, 'MLIP potentials only: this section has none.')
_twist_only = only(lambda v, _: v.twisted,
                   'read only for a twisted stack: set [general] twist_angle.')
_pes_tip_only = only(lambda v, _: v.model == 'pes_tip', 'read by the tip PES scan only.')
_pes_sheet_only = only(lambda v, _: v.model == 'pes_sheet', 'read by the sheet PES scan only.')

#: The ``.ini`` sections, by model field name. ``2D``/``2D-N``/``Flake-N``
#: are ``sheet``; ``flake``/``Flake`` is ``flake`` (see :func:`_section_of`).
CONFIG_RULES: Dict[str, SectionRules] = {
    'general': SectionRules({
        'temp': ALWAYS,
        'force': _afm_only,
        'pressure': _sheet_only,
        'scan_angle': ALWAYS,
        'scan_angle_force': ALWAYS,        # checked by run.expand.outer_loop_conflict
        'scan_speed': ALWAYS,
        'outer_loop': ALWAYS,              # narrowed per mode by the same check
        'bond_spring': _sheet_only,
        # Both families: the sheet drive and the AFM tip's spring (afm/base.py).
        'driving_spring': ALWAYS,
        'finite_sheet': only(lambda v, _: not v.sheet,
                             'a finite sheet is not built for sheet-on-sheet yet: the '
                             'sheets stay periodic.', kind='not_built'),
        'hetero_stacking': only(lambda v, _: v.hetero or v.hetero_flake,
                                'orders the layers of two materials: this run has one.'),
        'interlayer_style': ALWAYS,
        'interlayer_file': ALWAYS,
        'twist_angle': ALWAYS,
        'twist_angle_tol': _twist_only,
        'twist_strain_tol': _twist_only,
        'twist_max_supercell': _twist_only,
    }),
    'sheet': SectionRules({
        **{k: ALWAYS for k in ('mat', 'pot_type', 'pot_path', 'cif_path', 'x', 'y',
                               'layers', 'stack_type', 'lat_c', 'interlayer_g',
                               'materials_list')},
        'dispersion': _mlip_only,
        'precision': _mlip_only,
        'allow_unbound': first(_mlip_only, only(
            _unbound_possible,
            'read only for a multilayer sheet, with no dispersion, on an MLIP that '
            'does not bind layers by itself.')),
    }),
    'tip': SectionRules({**{k: ALWAYS for k in _names(TipConfig)},
                         'block': _amorphous_only},
                        section=_afm_only),
    'sub': SectionRules({
        **{k: ALWAYS for k in ('mat', 'pot_type', 'pot_path', 'cif_path', 'thickness',
                               'x', 'y', 'amorph')},
        'block': _amorphous_only,
        # One material or a hetero stack: the substrate is strained onto the
        # periodic sheet box. A finite single-material sheet sizes its
        # substrate by x/y instead.
        **{k: first(only(lambda v, s: str(s.get('amorph', 'c')).strip() != 'a',
                         'an amorphous substrate is never matched.'),
                    only(lambda v, _: not v.finite_sheet or v.hetero,
                         'a finite sheet sizes its substrate by [sub] x/y.'))
           for k in ('match', 'match_strain_tol')},
    }, section=_afm_only),
    'flake': SectionRules(
        # corner_hold: both read it (AFM during indentation, default on; the
        # flake slide while driven, default off).
        {k: ALWAYS for k in _names(FlakeConfig)},
        section=only(lambda v, _: v.model in ('afm', 'indent', 'pes_tip', 'sheetonsheet'),
                     'the sheet PES scan has no flake.'),
    ),
    'pes': SectionRules(
        {
            'grid_n': ALWAYS, 'z_relax': ALWAYS,
            'grid_n_refine': _pes_sheet_only,
            'tip_load': _pes_tip_only, 'scan_cells': _pes_tip_only,
            'eval_mode': _pes_tip_only, 'md_steps': _pes_tip_only,
        },
        section=only(lambda v, _: v.model in ('pes_tip', 'pes_sheet'),
                     'read by the PES scans only.'),
    ),
    'indent': SectionRules(
        {k: ALWAYS for k in _names(IndentConfig)},
        section=only(lambda v, _: v.model == 'indent', 'read by the indent run only.'),
    ),
    'lattice_match': SectionRules(
        {k: ALWAYS for k in _names(LatticeMatchConfig)},
        section=only(lambda v, _: ((v.hetero and not v.twisted and not v.flake_slide)
                                   or (v.flake_slide and v.hetero_flake)),
                     'no lattice matching happens in this run: only an aligned '
                     'two-material stack ([2D-1] and [2D-2], no twist_angle) or a '
                     'two-material flake ([Flake-1] and [Flake-2]) is matched. '
                     'Remove the section, or add the second material.',
                     kind='wrong_run'),
    ),
}

# The melt-quench deck (builders/construction/amorphous.py::_write_member and
# templates/common/make_amorphous.lmp) reads the four neighbour/minimisation
# settings, settings.quench (a [quench] field left empty) and the job scripts.
_not_quench = only(lambda v, _: v.model != 'quench', 'not read by the melt-quench deck.')

_with_flake = only(lambda v, _: v.flake and v.model != 'pes_sheet',
                   'only for a run with a flake ([Flake]).')

_has_reaxff = only(lambda v, _: 'reaxff' in v.pot_types, 'ReaxFF potentials only.')
_has_d3 = only(lambda v, _: v.d3, 'read only for an MLIP sheet with dispersion = d3.')

#: The ``settings.yaml`` groups, by ``GlobalSettings`` field name.
SETTINGS_RULES: Dict[str, SectionRules] = {
    'geometry': SectionRules({
        'tip_reduction_factor': _afm_only,
        'rigid_tip': _afm_only,
        'tip_start_clearance': _afm_only,
        'lat_c_default': _not_quench,
        'finite_sheet_edge_width': only(
            lambda v, _: v.finite_sheet or (
                v.sheet and v.settings.geometry.finite_sheet_sheetonsheet_edge_mode != 'none'),
            'finite sheets only: set [general] finite_sheet.'),
        'finite_sheet_afm_edge_mode': only(lambda v, _: v.afm and v.finite_sheet,
                                           'finite AFM sheets only.'),
        'finite_sheet_edge_spring_k': only(
            lambda v, _: (v.afm and v.finite_sheet
                          and v.settings.geometry.finite_sheet_afm_edge_mode == 'spring'),
            "finite AFM sheets in 'spring' edge mode only."),
        'finite_sheet_sheetonsheet_edge_mode': first(
            _sheet_only,
            only(lambda *_: False, "'rigid' splits the edge atoms off, but no fix holds "
                 "them yet, so it has no effect.", kind='not_built'),
        ),
        'flake_corner_radius': _with_flake,
        'flake_corner_spring_k': _with_flake,
        'z_vacuum_margin': _not_quench,
    }),
    'thermostat': SectionRules({
        'type': _not_quench, 'time_integration': _not_quench,
        'langevin_boundaries': _afm_only,
    }),
    'simulation': SectionRules({
        **{k: ALWAYS for k in ('min_style', 'minimization_command', 'neighbor_list',
                               'neigh_modify_command')},
        **{k: _not_quench for k in ('timestep', 'thermo', 'slide_run_steps', 'drive_method',
                                    'halt_temperature_factor', 'ramp_max_iterations')},
        'constraint_mode': _sheet_only,
        'sheet_hold_steps': _sheet_only,
    }),
    'quench': SectionRules(
        {k: ALWAYS for k in ('quench_slab_dims', 'quench_rate', 'melt_temp', 'quench_temp',
                             'timestep', 'melt_steps', 'equilibrate_steps')},
        # A quench config holds its own conditions; a field left empty there
        # falls back to these, which the Config tab shows as placeholders.
        section=only(lambda v, _: v.afm and v.amorphous,
                     'read only for an amorphous tip or substrate (amorph = a).'),
    ),
    'output': SectionRules({k: _not_quench for k in ('dump', 'dump_frequency',
                                                      'results_frequency', 'channels',
                                                      'optional_channels')}),
    'potential': SectionRules({
        'lj_cutoff': _not_quench, 'lj_type': _not_quench,
        'reaxff_safezone': _has_reaxff, 'reaxff_mincap': _has_reaxff,
        **{k: _has_d3 for k in ('d3_functional', 'd3_damping', 'd3_cutoff', 'd3_cn_cutoff')},
    }),
    'hpc': SectionRules({
        **{k: ALWAYS for k in _names(_group_model('hpc'))
           if k != 'frameworks'},
        'frameworks': only(lambda v, _: v.mlip, 'MLIP runs only.'),
    }),
    'aiida': SectionRules({k: ALWAYS for k in
                           _names(_group_model('aiida'))}),
    'integrity': SectionRules({k: ALWAYS for k in
                               _names(_group_model('integrity'))}),
}

#: The model each ``CONFIG_RULES`` section describes.
SECTION_MODELS: Dict[str, type] = {
    'general': GeneralConfig, 'sheet': SheetConfig, 'tip': TipConfig,
    'sub': SubstrateConfig, 'flake': FlakeConfig, 'pes': PESConfig,
    'indent': IndentConfig, 'lattice_match': LatticeMatchConfig,
}

_SHEET_KEY = re.compile(r'^(2D|2D-\d+|Flake-\d+)$')


def _section_of(key: str) -> Optional[str]:
    """The ``CONFIG_RULES`` entry an ``.ini`` section key reads from."""
    if _SHEET_KEY.match(key):
        return 'sheet'
    if key in ('flake', 'Flake'):
        return 'flake'
    return key if key in CONFIG_RULES else None


def rule_section(key: str) -> Optional[str]:
    """The rules a section key reads from: an ``.ini`` key (``2D-2``,
    ``Flake``, ``general``) or ``settings.<group>``; None when it has none."""
    if key.startswith('settings.'):
        group = key.split('.', 1)[1]
        return key if group in SETTINGS_RULES else None
    return _section_of(key)


def _rules_for(key: str) -> Optional[SectionRules]:
    section = rule_section(key)
    if section is None:
        return None
    if section.startswith('settings.'):
        return SETTINGS_RULES[section.split('.', 1)[1]]
    return CONFIG_RULES[section]


def section_objection(view: RunView, key: str,
                      values: Mapping[str, Any]) -> Optional[Tuple[NoticeKind, str]]:
    """Why section ``key`` does not apply to this run at all, or None.

    Unlike :func:`ignored_settings`, whatever its values: the GUI asks this to
    decide what to offer, not what to report.
    """
    rules = _rules_for(key)
    if rules is None or rules.section is None:
        return None
    return rules.section(view, values)


def field_is_restricted(section: str, key: str) -> bool:
    """Whether ``key`` of ``section`` has a rule at all (is not ``ALWAYS``)."""
    rules = _rules_for(section)
    if rules is None:
        return False
    if key in rules.fields:
        return rules.fields[key] is not None
    model = (_group_model(section.split('.', 1)[1]) if section.startswith('settings.')
             else SECTION_MODELS[rule_section(section)])
    name = _alias_map(model).get(key)
    return name is not None and rules.fields.get(name) is not None


def field_objection(view: RunView, section: str, key: str,
                    values: Mapping[str, Any]) -> Optional[Tuple[NoticeKind, str]]:
    """Why field ``key`` of ``section`` does not apply to this run, or None."""
    rules = _rules_for(section)
    if rules is None:
        return None
    check = rules.fields.get(key)
    if check is None:
        model = (_group_model(section.split('.', 1)[1]) if section.startswith('settings.')
                 else SECTION_MODELS[rule_section(section)])
        name = _alias_map(model).get(key)
        check = rules.fields.get(name) if name else None
    return None if check is None else check(view, values)


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ('true', '1', 'yes', 'on')
    return bool(value)


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def run_view(config: Mapping[str, Any], model: str,
             settings: Optional[GlobalSettings] = None) -> RunView:
    """The facts the rules read, from one run's raw (``parse_config``) dict."""
    sections = {k: v for k, v in config.items() if isinstance(v, Mapping)}
    general = sections.get('general', {})
    numbered = [k for k in sections if re.match(r'^2D-\d+$', k)]
    flake_sheets = [k for k in sections if re.match(r'^Flake-\d+$', k)]
    sheets = [sections[k] for k in sections if _SHEET_KEY.match(k)]
    components = [v for k, v in sections.items()
                  if _section_of(k) in ('sheet', 'tip', 'sub', 'flake') or k == 'quench']
    from .config import section_pot_types  # pylint: disable=import-outside-toplevel
    pot_types = tuple(sorted({str(t).strip().lower() for c in components
                              for t in section_pot_types(c) if not _blank(t)}))
    return RunView(
        model=model,
        settings=settings if settings is not None else GlobalSettings(),
        # [2D-1]+[2D-2] on disk; the GUI holds the first as [2D] beside [2D-2].
        hetero=len(numbered) + ('2D' in sections) >= 2,
        twisted=not _blank(general.get('twist_angle')),
        flake=any(k in sections for k in ('flake', 'Flake')),
        hetero_flake=len(flake_sheets) >= 2,
        finite_sheet=_truthy(general.get('finite_sheet', False)),
        amorphous=any(str(sections.get(c, {}).get('amorph', '')).strip() == 'a'
                      for c in ('tip', 'sub')),
        pot_types=pot_types,
        d3=any(is_mlip(_own_pot_type(s))
               and str(s.get('dispersion', '')).strip().lower() == 'd3' for s in sheets),
    )


def _default_of(model: type, key: str) -> Any:
    info = model.model_fields[key]
    if info.default_factory is not None:
        return info.default_factory()
    return None if info.default is PydanticUndefined else info.default


def _is_default(value: Any, default: Any) -> bool:
    if value == default:
        return True
    if _blank(value) and default in (None, '', [], {}):
        return True
    if isinstance(default, BaseModel):
        return False
    return str(value).strip().lower() == str(default).strip().lower()


def _alias_map(model: type) -> Dict[str, str]:
    """Written key (alias or name) -> field name."""
    out = {}
    for name, info in model.model_fields.items():
        out[name] = name
        if info.alias:
            out[info.alias] = name
    return out


def _section_notices(label: str, rules: SectionRules, model: type,
                     values: Mapping[str, Any], view: RunView) -> List[Notice]:
    if rules.section is not None:
        found = rules.section(view, values)
        if found is not None:
            return [Notice(label, None, found[0], found[1])]
    notices = []
    names = _alias_map(model)
    for key, value in values.items():
        name = names.get(key)
        check = rules.fields.get(name) if name else None
        if check is None or _is_default(value, _default_of(model, name)):
            continue
        found = check(view, values)
        if found is not None:
            notices.append(Notice(label, key, found[0], found[1]))
    return notices


def ignored_settings(config: Mapping[str, Any], model: str,
                     settings: Optional[GlobalSettings] = None) -> List[Notice]:
    """Every field set (to a non-default value) where this run does not use it.

    Args:
        config: One run's raw config, as ``parse_config`` returns it, after
            sweep expansion. Section keys as written (``2D``, ``2D-2``, ``Flake``).
        model: The simulation model (``afm``, ``sheetonsheet``, ...).
        settings: The run's settings; a non-default value of a group or field
            that does not apply is reported under ``settings.<group>``.
    """
    view = run_view(config, model, settings)
    notices: List[Notice] = []
    for key, values in config.items():
        section = _section_of(key)
        if section is None or not isinstance(values, Mapping):
            continue
        notices += _section_notices(key, CONFIG_RULES[section], SECTION_MODELS[section],
                                    values, view)
    if settings is not None:
        defaults = GlobalSettings()
        for group, rules in SETTINGS_RULES.items():
            model_cls = type(getattr(defaults, group))
            current = getattr(settings, group).model_dump(by_alias=True)
            base = getattr(defaults, group).model_dump(by_alias=True)
            changed = {k: v for k, v in current.items() if v != base.get(k)}
            if not changed:
                continue
            notices += _section_notices(f'settings.{group}', rules, model_cls, changed, view)
    return notices
