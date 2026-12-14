"""Help text names another setting only through a formatted reference.

A bare ``snake_case`` key in a tooltip or a model description tells a GUI user
nothing about where that setting lives. Such a key is written
``{ref:section.field}`` (rendered per audience by
:mod:`frictionsim2d.core.references`); code, file names and literal values go in
backticks.
"""
import inspect
import re

import pytest
from pydantic import BaseModel

#: A snake_case word outside a {ref:...} marker and outside backticks.
_BARE = re.compile(r'[a-z][a-z0-9]*_[a-z0-9_]+')


def _bare_tokens(text: str):
    text = re.sub(r'\{ref:[^}]*\}', '', text)
    text = re.sub(r'`[^`]*`', '', text)
    # Paths, file names and dotted names are not setting keys.
    words = re.findall(r'[\w./<>*-]+', text)
    return [w for w in words if _BARE.fullmatch(w)]


def _model_descriptions():
    import frictionsim2d.core.config as config
    for name, cls in inspect.getmembers(config, inspect.isclass):
        if issubclass(cls, BaseModel) and cls.__module__ == config.__name__:
            for field, info in cls.model_fields.items():
                if info.description:
                    yield f'{name}.{field}', info.description


def _override_texts():
    pytest.importorskip('PySide6')
    from frictionsim2d.gui.schema import overrides
    from frictionsim2d.gui.schema.overrides import FieldOverride, SectionOverride

    def texts(where, obj):
        for attr in ('help', 'detail', 'enable_hint'):
            value = getattr(obj, attr, None)
            if value:
                yield f'{where}.{attr}', value

    for table_name in ('_COMMON', '_SETTINGS'):
        for section, entry in getattr(overrides, table_name).items():
            if isinstance(entry, SectionOverride):
                yield from texts(section, entry)
                for key, field in entry.fields.items():
                    if isinstance(field, FieldOverride):
                        yield from texts(f'{section}.{key}', field)


def test_model_descriptions_reference_settings_by_location():
    offenders = {where: toks for where, text in _model_descriptions()
                 if (toks := _bare_tokens(text))}
    assert not offenders, offenders


def test_gui_help_references_settings_by_location():
    offenders = {where: toks for where, text in _override_texts()
                 if (toks := _bare_tokens(text))}
    assert not offenders, offenders
