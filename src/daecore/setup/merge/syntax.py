"""The text forms a patched host document is stored in.

The patch engine, removal and relocation all judge one plain value tree. A
syntax reads that tree from a host file's text and writes a changed tree back
around what the user wrote, so each caller names a syntax instead of branching
on the file format itself.
"""
from __future__ import annotations

import json
from typing import Protocol

from . import jsonc
from ._json_patch_values import (
    SETUP_CONTENT_HASH_KEY,
    SETUP_HASH_BASIS_KEY,
    SETUP_STRINGS_KEY,
    SETUP_TEMPLATE_HASH_KEY,
    SETUP_VERSION_KEY,
    canonical_json,
)
from .types import SetupError


class DocumentSyntax(Protocol):
    """One text form of a patched host document."""

    label: str
    """What an error calls the format."""

    def loads(self, text: str) -> object:
        """The document's value; `ValueError` when the text is not this format."""

    def dumps(self, value: dict, *, existing: str | None) -> str:
        """Text holding `value`, written around `existing` where the format keeps user text."""

    def keeps_file(self, text: str) -> bool:
        """Whether a document emptied of every value still holds something of the user's."""

    def forget(self, value: dict) -> dict:
        """`value` without what this syntax recorded about setup's own additions."""


def _unique_object(pairs):
    """A duplicate would hide the earlier value from both review and removal."""
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError('Duplicate object key')
    return value


class _Json:
    label = 'JSON'

    def loads(self, text: str) -> object:
        return json.loads(text, object_pairs_hook=_unique_object)

    def dumps(self, value: dict, *, existing: str | None) -> str:
        return canonical_json(value, indent=2) + '\n'

    def keeps_file(self, text: str) -> bool:
        return False

    def forget(self, value: dict) -> dict:
        return value


class _Jsonc(_Json):
    def loads(self, text: str) -> object:
        return jsonc.loads(text)

    def dumps(self, value: dict, *, existing: str | None) -> str:
        if existing is None:
            return super().dumps(value, existing=None)
        return jsonc.rewrite(existing, value)

    def keeps_file(self, text: str) -> bool:
        return jsonc.has_comments(text)


class _Yaml:
    """YAML a host created and keeps rewriting, edited a line at a time.

    Setup's own stamps live under one mapping, never as top-level scalars: a
    host may read each top-level scalar of its configuration as a setting.
    """

    label = 'YAML'
    _STAMPS = '_daecore_setup'
    _TABLES = '_daecore_setup_tables'
    """The top-level tables setup added, so removal takes out only those."""
    _LIFTED = frozenset({SETUP_VERSION_KEY, SETUP_TEMPLATE_HASH_KEY, SETUP_CONTENT_HASH_KEY,
                         SETUP_HASH_BASIS_KEY, SETUP_STRINGS_KEY, _TABLES})

    def loads(self, text: str) -> object:
        from . import yaml_text

        value = yaml_text.loads(text)
        if not isinstance(value, dict):
            return value
        stamps = value.pop(self._STAMPS, {})
        lifted = {f'{self._STAMPS}_{name}': stamp for name, stamp in stamps.items()} if isinstance(stamps, dict) else None
        # Anything else under these names is not setup's record, and reading it as one would lose it.
        if lifted is None or set(lifted) - self._LIFTED or self._LIFTED & set(value):
            raise ValueError(f'`{self._STAMPS}` holds something setup did not write')
        return {**value, **lifted}

    def dumps(self, value: dict, *, existing: str | None) -> str:
        from . import yaml_text

        stored = {key: item for key, item in value.items() if key not in self._LIFTED}
        stamps = {key: item for key, item in value.items() if key in self._LIFTED}
        if stamps:
            before = yaml_text.loads(existing or '')
            added = [key for key, item in stored.items() if isinstance(item, dict) and key not in before]
            tables = [*stamps.pop(self._TABLES, []), *added]
            stored[self._STAMPS] = {
                **{key.removeprefix(self._STAMPS + '_'): item for key, item in stamps.items()},
                **({'tables': tables} if tables else {}),
            }
        try:
            return yaml_text.rewrite(existing or '', stored)
        except ValueError as exc:
            raise SetupError(f'{exc}; add the entry by hand as `daecore setup --guide` shows.') from exc

    def keeps_file(self, text: str) -> bool:
        return True

    def forget(self, value: dict) -> dict:
        for table in value.pop(self._TABLES, []):
            if value.get(table) == {}:
                del value[table]
        return value


JSON: DocumentSyntax = _Json()
JSONC: DocumentSyntax = _Jsonc()
YAML: DocumentSyntax = _Yaml()

_BY_KIND_PREFIX: dict[str, DocumentSyntax] = {'json': JSON, 'jsonc': JSONC, 'yaml': YAML}
_BY_SUFFIX: dict[str, DocumentSyntax] = {'.json': JSONC, '.jsonc': JSONC, '.yaml': YAML, '.yml': YAML}


def syntax_of(kind: str) -> DocumentSyntax | None:
    """The syntax a `<syntax>-<operation>` artifact or removal kind names, if it names one."""
    return _BY_KIND_PREFIX.get(kind.partition('-')[0])


def syntax_for_suffix(suffix: str) -> DocumentSyntax | None:
    """The syntax that reads a host file with this suffix as a value tree, if one does."""
    return _BY_SUFFIX.get(suffix)


__all__ = ['JSON', 'JSONC', 'YAML', 'DocumentSyntax', 'syntax_for_suffix', 'syntax_of']
