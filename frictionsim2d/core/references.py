"""References from one setting's help or error text to another setting.

A note that names another setting says where that setting lives, in the
reader's terms. Text marks a reference ``{ref:section.field}`` or
``{ref:section.field=value}``; :func:`render_refs` writes it out for one
audience:

* ``cli`` (error messages, ``.ini`` comments): ``settings.yaml
  simulation.constraint_mode = none`` for a ``settings.yaml`` key,
  ``[general] outer_loop = scan_speed`` for a run-config key;
* ``gui``: ``Settings › Simulation › Constraint mode = none``, or
  ``Run parameters › Split run phase by``, with the GUI's own labels.

``section`` is a ``settings.yaml`` group (``simulation``, ``geometry``, ...)
or a run-config section (``general``, ``2D``, ``tip``, ``sub``, ...). The GUI
passes its labels in (``labels``); core has no GUI import, so without them a
label is the key in words.
"""
import re
from typing import Callable, Optional, Tuple

#: ``{ref:section.field}`` / ``{ref:section.field=value}``. A section may hold
#: a hyphen (``2D-2``); a value runs to the closing brace.
REF_PATTERN = re.compile(r'\{ref:([A-Za-z0-9_-]+)\.([a-z0-9_]+)(?:=([^}]*))?\}')

#: The ``settings.yaml`` groups (``GlobalSettings`` fields). Restated rather
#: than read off the model so this module stays import-light; a repo test
#: pins it to ``GlobalSettings.model_fields``.
SETTINGS_GROUPS = frozenset({
    'simulation', 'thermostat', 'geometry', 'output', 'potential', 'quench',
    'hpc', 'aiida', 'integrity',
})

#: ``(section, field) -> (section title, field label)``, or None to fall back.
Labels = Callable[[str, str], Optional[Tuple[str, str]]]


def _words(key: str) -> str:
    words = key.replace('_', ' ')
    return words[:1].upper() + words[1:]


def setting_ref(section: str, field: str, value: Optional[str] = None, *,
                audience: str = 'cli', labels: Optional[Labels] = None) -> str:
    """One setting named for ``audience`` (``'cli'`` or ``'gui'``)."""
    is_settings = section in SETTINGS_GROUPS
    if audience == 'gui':
        titles = labels(section, field) if labels else None
        section_title, field_label = titles or (_words(section), _words(field))
        where = (f'Settings › {section_title} › {field_label}' if is_settings
                 else f'{section_title} › {field_label}')
    elif audience == 'cli':
        where = (f'settings.yaml {section}.{field}' if is_settings
                 else f'[{section}] {field}')
    else:
        raise ValueError(f"audience must be 'cli' or 'gui', not {audience!r}")
    return where if value is None else f'{where} = {value.strip()}'


def render_refs(text: Optional[str], *, audience: str = 'cli',
                labels: Optional[Labels] = None) -> Optional[str]:
    """``text`` with every ``{ref:...}`` marker written out for ``audience``."""
    if not text or '{ref:' not in text:
        return text
    return REF_PATTERN.sub(
        lambda m: setting_ref(m.group(1), m.group(2), m.group(3),
                              audience=audience, labels=labels), text)
