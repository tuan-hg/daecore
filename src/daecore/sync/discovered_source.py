"""One agent memory source as a scan found it, and its row in the saved scan record."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from typing import Any

from daecore.memory.native_providers import validate_provider_identity
from daecore.source_identity import is_native_source_id
from daecore.time_utils import parse_time
from daecore.workspace.identity import root_key


@dataclass(frozen=True)
class DiscoveredNativeSource:
    source_id: str
    source_ref: str
    kind: str
    consent_key: str
    paths: tuple[str, ...]
    segments: tuple[tuple[str, str], ...]
    workspace_id: str | None
    file_count: int | None
    readable: bool
    scan_complete: bool
    discovered_at: str
    # What the source's folders hold that no store rule covers.
    unrecognized: tuple[str, ...] = ()

    def payload(self) -> dict[str, Any]:
        """The row as the record stores it."""
        row = {field.name: getattr(self, field.name) for field in fields(self)}
        return {**row, 'paths': list(self.paths), 'segments': dict(self.segments),
                'unrecognized': list(self.unrecognized)}

    @classmethod
    def from_payload(cls, row: object) -> DiscoveredNativeSource:
        """Read one stored row; a value no scan could have written raises."""
        if not isinstance(row, dict):
            raise TypeError('discovery row must be an object')
        if set(row) != {field.name for field in fields(cls)}:
            raise TypeError('discovery row fields do not match the current schema')
        _require_values(row)
        _require_folders(row['paths'], row['segments'])
        _require_identity(row)
        return cls(**{**row, 'paths': tuple(row['paths']), 'segments': tuple(sorted(row['segments'].items())),
                      'unrecognized': tuple(row['unrecognized'])})


def _require(valid: bool, problem: str) -> None:
    if not valid:
        raise TypeError(problem)


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _are_texts(values: object) -> bool:
    return isinstance(values, list) and all(map(_is_text, values))


def _all_distinct(values: Iterable[str]) -> bool:
    values = list(values)
    return len(values) == len(set(values))


def _require_values(row: Mapping[str, Any]) -> None:
    for field in ('source_id', 'source_ref', 'kind', 'consent_key', 'discovered_at'):
        _require(_is_text(row[field]), f'{field} must be a non-empty string')
    for field in ('readable', 'scan_complete'):
        _require(type(row[field]) is bool, f'{field} must be true or false')
    count, workspace_id = row['file_count'], row['workspace_id']
    _require(count is None or type(count) is int and count >= 0, 'file_count must be an integer or null')
    _require(workspace_id is None or _is_text(workspace_id), 'workspace_id must be a string or null')
    _require(_are_texts(row['unrecognized']), 'unrecognized must be a string array')
    _require(parse_time(row['discovered_at']) is not None,
             'discovered_at must be a timezone-qualified timestamp')


def _require_folders(paths: object, segments: object) -> None:
    _require(_are_texts(paths) and bool(paths) and _all_distinct(paths), 'paths must be a non-empty string array')
    _require(_all_distinct(map(root_key, paths)), 'paths must not repeat one filesystem root')
    _require(isinstance(segments, dict) and set(segments) == set(paths)
             and all(isinstance(segment, str) for segment in segments.values()),
             'segments must map every source path to a string')


def _require_identity(row: Mapping[str, Any]) -> None:
    provider = validate_provider_identity(row['kind'], row['consent_key'])
    _require(is_native_source_id(row['source_id']), 'source_id is not a valid locally minted identity')
    _require(provider.valid_source_ref(row['source_ref'], source_id=row['source_id'], workspace_id=row['workspace_id']),
             'source_ref does not belong to the native provider')
