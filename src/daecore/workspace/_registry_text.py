"""The workspace list as TOML: read strictly, and written the one way Daecore writes it."""
from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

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
_HEADER = (
    '# daecore global workspace registry. Managed by `daecore add`.',
    '# Presence of this file enables global multi-workspace mode: one',
    '# ~/.daecore/index.db tagged by workspace_id across every absorbed repo.',
    '',
)


def registry_from_toml(data: dict, path: Path) -> Registry:
    """The list that the parsed file holds. ``path`` names the file in a refusal of anything Daecore did not write."""
    where = f'daecore registry at {path}'
    _check_version(data, where)
    rows = data.get('workspaces', [])
    if not isinstance(rows, list):
        raise ValueError(f'{where} requires workspaces to be an array of tables')
    registry = Registry(tuple(_entry(row, f'{where} requires workspaces[{index}]') for index, row in enumerate(rows)))
    validate_registry_integrity(registry)
    return registry


def _check_version(data: dict, where: str) -> None:
    if unknown := sorted(set(data) - _REGISTRY_KEYS):
        raise ValueError(f'{where} carries unsupported top-level key(s) ' + ', '.join(unknown))
    if 'registry_version' not in data:
        raise ValueError(f'{where} requires explicit registry_version={REGISTRY_VERSION}')
    version = data['registry_version']
    if type(version) is not int:
        raise ValueError(f'{where} requires registry_version to be an integer')
    if version != REGISTRY_VERSION:
        raise ValueError(f'{where} has registry_version={version}; this Daecore expects {REGISTRY_VERSION}')


def _entry(row: object, where: str) -> WorkspaceEntry:
    if not isinstance(row, dict):
        raise ValueError(f'{where} to be a table')
    if unknown := sorted(set(row) - _WORKSPACE_KEYS):
        raise ValueError(f'{where} to carry only current fields; unsupported key(s) ' + ', '.join(unknown))
    _require_text(row, 'workspace_id', where)
    _require_text(row, 'root_path', where)
    for field in ('display_name', 'git_remote', 'added_at', 'source_ref'):
        if not isinstance(row.get(field), str | None):
            raise ValueError(f'{where}.{field} to be a string')
    _require_text(row, 'source_ref', where)
    if type(row.get('disabled', False)) is not bool:
        raise ValueError(f'{where}.disabled to be true or false')
    named = {'display_name': row.get('display_name') or row['workspace_id'], 'git_remote': row.get('git_remote') or None}
    return WorkspaceEntry(**(row | named))


def _require_text(row: dict, field: str, where: str) -> None:
    if not is_text(row.get(field)):
        raise ValueError(f'{where}.{field} to be a non-empty string')


def registry_text(registry: Registry) -> str:
    """The whole file. A field that is empty or holds its default is left out."""
    lines = [*_HEADER, f'registry_version = {registry.registry_version}', '']
    for entry in registry.workspaces:
        written = [(field.name, getattr(entry, field.name)) for field in fields(entry)
                   if getattr(entry, field.name) not in (field.default, '')]
        lines += ['[[workspaces]]', *(f'{name} = {_toml(value)}' for name, value in written), '']
    return '\n'.join(lines)


def _toml(value: str | float) -> str:
    if isinstance(value, str):
        # A JSON string is a TOML string, control characters and Unicode included, but for DEL.
        return json.dumps(value, ensure_ascii=False).replace('\x7f', '\\u007f')
    return str(value).lower() if isinstance(value, bool) else repr(value)


__all__ = ['registry_from_toml', 'registry_text']
