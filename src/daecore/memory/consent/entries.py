"""What one saved agent-memory connection may contain, and the states it goes through."""
from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from daecore.memory.native_providers import validate_provider_identity
from daecore.source_identity import is_native_source_id
from daecore.time_utils import parse_time
from daecore.workspace.identity import root_key

LIFECYCLE_CURRENT = 'current'
LIFECYCLE_PENDING = 'pending'
LIFECYCLE_DISCONNECTING = 'disconnecting'
LIFECYCLE_DISCONNECTED = 'disconnected'

_GRANTED = frozenset({LIFECYCLE_CURRENT, LIFECYCLE_PENDING})
_LIFECYCLES = _GRANTED | {LIFECYCLE_DISCONNECTING, LIFECYCLE_DISCONNECTED}
_REQUIRED = frozenset({
    'consent_key', 'consented_at', 'enabled', 'kind', 'lifecycle', 'source_id', 'source_paths', 'source_ref',
    'source_segments', 'updated_at', 'workspace_id',
})
_OPTIONAL = frozenset({'disconnected_at', 'imported_count', 'last_indexed_at'})


def validated_entries(entries: object) -> dict[str, dict[str, Any]]:
    """The saved connections by key. ValueError names the first thing no Daecore could have written."""
    if not isinstance(entries, list):
        raise ValueError('must contain a sources array')
    valid = {}
    for index, entry in enumerate(entries):
        validate_entry(entry, subject=f'source {index}')
        _require(entry['consent_key'] not in valid, f'contains duplicate key {entry["consent_key"]!r}')
        valid[entry['consent_key']] = entry
    require_distinct_sources(valid.values())
    return valid


def require_distinct_sources(entries: Collection[Mapping[str, Any]]) -> None:
    for field, name in (('source_ref', 'references'), ('source_id', 'identities')):
        _require(len({entry[field] for entry in entries}) == len(entries), f'contains duplicate source {name}')


def validate_entry(entry: object, *, subject: str) -> None:
    """Raise ValueError unless ``entry`` is a complete connection, naming ``subject`` and what is wrong."""
    try:
        _require(isinstance(entry, dict), 'must be an object')
        _require_fields(entry)
        _require_identity(entry)
        _require_lifecycle(entry)
        _require_folders(entry)
        _require_times(entry)
        _require_receipt(entry)
    except ValueError as exc:
        raise ValueError(f'{subject} {exc}') from exc


def _require(valid: bool, problem: str) -> None:
    if not valid:
        raise ValueError(problem)


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _require_fields(entry: Mapping[str, Any]) -> None:
    _require(_is_text(entry.get('consent_key')), 'has no consent_key')
    _require(_is_text(entry.get('kind')), 'has no provider kind')
    unknown = sorted(set(entry) - _REQUIRED - _OPTIONAL)
    _require(not unknown, 'has unsupported field(s): ' + ', '.join(unknown))
    missing = sorted(_REQUIRED - set(entry))
    _require(not missing, 'is missing field(s): ' + ', '.join(missing))


def _require_identity(entry: Mapping[str, Any]) -> None:
    source_id, workspace_id, source_ref = entry['source_id'], entry['workspace_id'], entry['source_ref']
    try:
        provider = validate_provider_identity(entry['kind'], entry['consent_key'])
    except ValueError as exc:
        raise ValueError(f'is invalid: {exc}') from exc
    _require(is_native_source_id(source_id), 'has a source identity that was not minted here')
    _require(workspace_id is None or _is_text(workspace_id), 'has an invalid workspace identity')
    _require(isinstance(source_ref, str) and provider.valid_source_ref(
        source_ref, source_id=source_id, workspace_id=workspace_id), 'has an invalid source reference')


def _require_lifecycle(entry: Mapping[str, Any]) -> None:
    lifecycle = entry['lifecycle']
    _require(type(entry['enabled']) is bool, 'requires enabled=true or false')
    _require(isinstance(lifecycle, str) and lifecycle in _LIFECYCLES, 'has an invalid lifecycle')
    _require(entry['enabled'] == (lifecycle in _GRANTED), 'has inconsistent enabled and lifecycle state')


def _require_folders(entry: Mapping[str, Any]) -> None:
    paths, segments = entry['source_paths'], entry['source_segments']
    # A source may be disconnected without ever having been found here, so only a granted one must name its folders.
    _require(isinstance(paths, list) and all(map(_is_text, paths)) and len(paths) == len(set(paths))
             and bool(paths or entry['lifecycle'] not in _GRANTED), 'has invalid source paths')
    _require(len(set(map(root_key, paths))) == len(paths), 'has source paths that alias the same location')
    _require(isinstance(segments, dict) and set(segments) == set(paths)
             and all(isinstance(segment, str) for segment in segments.values()), 'has invalid source segments')


def _require_times(entry: Mapping[str, Any]) -> None:
    for field in ('consented_at', 'updated_at'):
        _require(parse_time(entry[field]) is not None, f'has an invalid {field}')
    for field in ('disconnected_at', 'last_indexed_at'):
        _require(entry.get(field) is None or parse_time(entry[field]) is not None, f'has an invalid {field}')
    disconnected, dated = entry['lifecycle'] == LIFECYCLE_DISCONNECTED, entry.get('disconnected_at') is not None
    _require(dated or not disconnected, 'requires disconnected_at')
    _require(disconnected or not dated, 'has disconnected_at outside disconnected state')


def _require_receipt(entry: Mapping[str, Any]) -> None:
    """Refuse a count or state no import could have left."""
    count, lifecycle = entry.get('imported_count'), entry['lifecycle']
    _require(count is None or type(count) is int and count >= 0, 'has an invalid imported_count')
    _require(lifecycle != LIFECYCLE_CURRENT or entry.get('last_indexed_at') is not None,
             'is current without a completed mirror receipt')
    _require(lifecycle != LIFECYCLE_DISCONNECTED or not count, 'is disconnected with mirrored records counted')


__all__ = [
    'LIFECYCLE_CURRENT',
    'LIFECYCLE_DISCONNECTED',
    'LIFECYCLE_DISCONNECTING',
    'LIFECYCLE_PENDING',
    'require_distinct_sources',
    'validate_entry',
    'validated_entries',
]
