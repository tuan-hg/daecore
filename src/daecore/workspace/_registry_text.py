"""The workspace list as TOML: read strictly, and written the one way Daecore writes it."""
from __future__ import annotations

import json
import re
import tomllib
from dataclasses import fields

from daecore.workspace._registry_entries import (
    REGISTRY_VERSION,
    Registry,
    WorkspaceEntry,
    is_text,
    validate_registry_integrity,
)

_REGISTRY_KEYS = frozenset({'registry_version', 'workspaces'})
_WORKSPACE_KEYS = frozenset({
    'workspace_id', 'display_name', 'root_path', 'git_remote', 'added_at', 'disabled', 'source_ref',
    'availability', 'missing_since', 'root_identity', 'availability_revision',
})
_PLACE = re.compile(r'\((at (?:line \d+, column \d+|end of document))\)$')
_HEADER = (
    '# Daecore writes this list of the folders you added. Change it with `daecore add` and `daecore remove`.',
    '# A list that Daecore cannot read is replaced by the last good copy, workspaces.toml.last-valid.',
    '',
)


class OtherRegistryVersion(ValueError):
    """Another release wrote the list. That is no damage: it may hold what this release cannot know."""


def parse_registry(payload: bytes) -> Registry:
    """The list in a file's bytes. Raises ValueError for anything that no Daecore wrote. It names the place or the key
    and never quotes a value."""
    try:
        data = tomllib.loads(payload.decode('utf-8'))
    except UnicodeDecodeError as exc:
        raise ValueError('it is not UTF-8 text') from exc
    except tomllib.TOMLDecodeError as exc:
        place = _PLACE.search(str(exc))  # The rest of the decoder's message can quote what was written.
        raise ValueError(f'it is not valid TOML {place[1]}' if place else 'it is not valid TOML') from exc
    except RecursionError as exc:
        raise ValueError('it is nested too deeply') from exc
    _check_version(data)
    rows = data.get('workspaces', [])
    if not isinstance(rows, list):
        raise ValueError('workspaces is not an array of tables')
    registry = Registry(tuple(_entry(row, f'workspaces[{index}]') for index, row in enumerate(rows)))
    validate_registry_integrity(registry)
    return registry


def _check_version(data: dict) -> None:
    version = data.get('registry_version')
    if type(version) is not int:
        raise ValueError('registry_version is missing or not a whole number')
    # Before the keys, because another release can have added some.
    if version != REGISTRY_VERSION:
        raise OtherRegistryVersion(f'has registry_version={version}; this Daecore expects {REGISTRY_VERSION}')
    _refuse_unknown(data, _REGISTRY_KEYS, 'the file')


def _refuse_unknown(table: dict, known: frozenset[str], where: str) -> None:
    if unknown := sorted(set(table) - known):
        raise ValueError(f'{where} has unknown keys: ' + ', '.join(unknown))


def _entry(row: object, where: str) -> WorkspaceEntry:
    if not isinstance(row, dict):
        raise ValueError(f'{where} is not a table')
    _refuse_unknown(row, _WORKSPACE_KEYS, where)
    for field in ('workspace_id', 'root_path', 'source_ref'):
        if not is_text(row.get(field)):
            raise ValueError(f'{where}.{field} is missing or not text')
    for field in ('display_name', 'git_remote', 'added_at'):
        if not isinstance(row.get(field), str | None):
            raise ValueError(f'{where}.{field} is not text')
    if type(row.get('disabled', False)) is not bool:
        raise ValueError(f'{where}.disabled is not true or false')
    named = {'display_name': row.get('display_name') or row['workspace_id'], 'git_remote': row.get('git_remote') or None}
    try:
        return WorkspaceEntry(**(row | named))
    except ValueError as exc:
        raise ValueError(f'{where}: {exc}') from exc


def registry_bytes(registry: Registry) -> bytes:
    """The whole file. A field that is empty or holds its default is left out."""
    lines = [*_HEADER, f'registry_version = {registry.registry_version}', '']
    for entry in registry.workspaces:
        written = [(field.name, getattr(entry, field.name)) for field in fields(entry)
                   if getattr(entry, field.name) not in (field.default, '')]
        lines += ['[[workspaces]]', *(f'{name} = {_toml(value)}' for name, value in written), '']
    return '\n'.join(lines).encode('utf-8')


def _toml(value: str | float) -> str:
    if isinstance(value, str):
        # A JSON string is a TOML string, control characters and Unicode included, but for DEL.
        return json.dumps(value, ensure_ascii=False).replace('\x7f', '\\u007f')
    return str(value).lower() if isinstance(value, bool) else repr(value)


__all__ = ['OtherRegistryVersion', 'parse_registry', 'registry_bytes']
