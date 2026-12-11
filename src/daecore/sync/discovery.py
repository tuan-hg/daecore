"""Persisted native-memory discovery evidence.

Installation, daemon startup, watchers, and explicit catch-up may refresh
this file. ``sources`` may only read it. A missing file is empty
evidence, not a live scan.
"""
from __future__ import annotations

import json
import threading
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore._atomic_file import atomic_write_bytes
from daecore.memory.native_folders import waiting_folders
from daecore.memory.native_providers import validate_provider_identity
from daecore.paths import home
from daecore.sync.identity import consent_identity_fields
from daecore.time_utils import parse_time, utc_now

DISCOVERY_SCHEMA_VERSION = 3
DISCOVERY_FILENAME = 'native-discovery.json'
FULL_DISCOVERY_INTERVAL_SECONDS = 24 * 60 * 60
_DISCOVERY_WRITE_LOCK = threading.RLock()


class NativeDiscoveryError(RuntimeError):
    """Persisted native discovery cannot be trusted."""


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


@dataclass(frozen=True)
class NativeDiscoveryState:
    sources: tuple[DiscoveredNativeSource, ...]
    last_complete_scan_at: str | None


def discovery_path() -> Path:
    return home() / DISCOVERY_FILENAME


def read_native_discovery() -> tuple[DiscoveredNativeSource, ...]:
    """Read persisted discovery. Missing or another version's state is empty; corrupt state fails."""
    return read_native_discovery_state().sources


def read_native_discovery_state() -> NativeDiscoveryState:
    """Read sources and the durable full-catalog discovery watermark."""
    path = discovery_path()
    try:
        raw = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return NativeDiscoveryState((), None)
    except (OSError, UnicodeError) as exc:
        raise NativeDiscoveryError(
            f'native discovery is unreadable at {path}: '
            f'{exception_text.reason(exc)}'
        ) from exc
    try:
        payload = json.loads(raw)
        expected_keys = {
            'schema_version',
            'updated_at',
            'last_complete_scan_at',
            'sources',
        }
        if not isinstance(payload, dict):
            raise ValueError('discovery document must be an object')
        version = payload.get('schema_version')
        if type(version) is int and version != DISCOVERY_SCHEMA_VERSION:
            # Scan results another version wrote are discarded; the next scan replaces them.
            return NativeDiscoveryState((), None)
        if set(payload) != expected_keys:
            raise ValueError('discovery document fields do not match the current schema')
        if type(version) is not int:
            raise ValueError('unsupported schema version')
        if parse_time(payload.get('updated_at')) is None:
            raise ValueError('updated_at must be a timezone-qualified timestamp')
        last_complete_scan_at = payload.get('last_complete_scan_at')
        if last_complete_scan_at is not None and parse_time(last_complete_scan_at) is None:
            raise ValueError('last_complete_scan_at must be a timezone-qualified timestamp')
        rows = payload.get('sources')
        if not isinstance(rows, list):
            raise TypeError('sources must be an array')
        parsed = tuple(_row_from_payload(row) for row in rows)
        if len({row.consent_key for row in parsed}) != len(parsed):
            raise ValueError('sources contain duplicate consent keys')
        if len({row.source_id for row in parsed}) != len(parsed):
            raise ValueError('sources contain duplicate source identities')
        return NativeDiscoveryState(parsed, last_complete_scan_at)
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        raise NativeDiscoveryError(
            f'native discovery is unreadable at {path}: {exc}'
        ) from exc


def seconds_until_native_discovery(*, now: datetime | None = None) -> float:
    """Return the restart-stable delay until the next full provider scan."""
    state = read_native_discovery_state()
    if state.last_complete_scan_at is None:
        return 0.0
    completed = parse_time(state.last_complete_scan_at)
    if completed is None:  # read_native_discovery_state already refuses this
        raise NativeDiscoveryError('native discovery watermark is invalid')
    current = now or utc_now()
    elapsed = (current - completed).total_seconds()
    return max(0.0, FULL_DISCOVERY_INTERVAL_SECONDS - elapsed)


def persist_native_discovery(
    sources: Iterable[Any],
    *,
    complete_scan: bool,
    workspace_display: dict[str, str] | None = None,
    touch_unchanged: bool = True,
) -> tuple[DiscoveredNativeSource, ...]:
    """Publish one serialized discovery update under configuration authority."""
    from daecore.memory.consent import (
        consent_state,
        consent_write_guard,
        state_write_guard,
    )
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    source_rows = tuple(sources)
    if not complete_scan or not touch_unchanged:
        existing_state = read_native_discovery_state()
        existing_rows = existing_state.sources
        preview = _project_discovery_rows(
            source_rows,
            complete_scan=complete_scan,
            workspace_display=workspace_display,
            existing_consent=consent_state(),
            existing_rows=existing_rows,
        )
        if preview == existing_rows and (not complete_scan or existing_state.last_complete_scan_at is not None):
            return preview

    path = discovery_path()
    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Consent is the identity authority once granted. Serialize the
        # discovery/consent handoff so concurrent first writers cannot mint
        # different identities for one source. Neither lock covers the scan.
        with consent_write_guard(), state_write_guard(path, _DISCOVERY_WRITE_LOCK):
            return _persist_native_discovery_locked(
                source_rows,
                complete_scan=complete_scan,
                workspace_display=workspace_display,
                existing_consent=consent_state(),
                touch_unchanged=touch_unchanged,
            )


def _persist_native_discovery_locked(
    sources: Iterable[Any],
    *,
    complete_scan: bool,
    workspace_display: dict[str, str] | None,
    existing_consent: dict[str, dict[str, Any]] | None,
    touch_unchanged: bool = True,
) -> tuple[DiscoveredNativeSource, ...]:
    now = utc_now().isoformat()
    existing_state = read_native_discovery_state()
    existing_rows = existing_state.sources
    rows = _project_discovery_rows(
        sources,
        complete_scan=complete_scan,
        workspace_display=workspace_display,
        existing_consent=existing_consent,
        existing_rows=existing_rows,
        discovered_at=now,
    )
    if rows == existing_rows and (
        not complete_scan or not touch_unchanged and existing_state.last_complete_scan_at is not None
    ):
        return rows
    _write_discovery(rows, now=now,
                     last_complete_scan_at=now if complete_scan else existing_state.last_complete_scan_at)
    return rows


def rename_discovered_source(consent_key: str, *, source_id: str, source_ref: str) -> None:
    """Name one discovered source by the identity its consent records; the caller holds the consent lock."""
    from daecore.memory.consent import state_write_guard
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
        with state_write_guard(discovery_path(), _DISCOVERY_WRITE_LOCK):
            state = read_native_discovery_state()
            rows = tuple(
                replace(row, source_id=source_id, source_ref=source_ref) if row.consent_key == consent_key else row
                for row in state.sources
            )
            if rows != state.sources:
                _write_discovery(rows, now=utc_now().isoformat(), last_complete_scan_at=state.last_complete_scan_at)


def _write_discovery(
    rows: tuple[DiscoveredNativeSource, ...], *, now: str, last_complete_scan_at: str | None,
) -> None:
    path = discovery_path()
    payload = {
        'schema_version': DISCOVERY_SCHEMA_VERSION,
        'updated_at': now,
        'last_complete_scan_at': last_complete_scan_at,
        'sources': [
            {
                'source_id': row.source_id,
                'source_ref': row.source_ref,
                'kind': row.kind,
                'consent_key': row.consent_key,
                'paths': list(row.paths),
                'segments': dict(row.segments),
                'workspace_id': row.workspace_id,
                'file_count': row.file_count,
                'readable': row.readable,
                'scan_complete': row.scan_complete,
                'discovered_at': row.discovered_at,
                'unrecognized': list(row.unrecognized),
            }
            for row in rows
        ],
    }
    encoded = (
        json.dumps(payload, sort_keys=True, separators=(',', ':')) + '\n'
    ).encode('utf-8')
    if not atomic_write_bytes(path, encoded):
        raise NativeDiscoveryError(f'could not persist native discovery at {path}')


def _project_discovery_rows(
    sources: Iterable[Any],
    *,
    complete_scan: bool,
    workspace_display: dict[str, str] | None,
    existing_consent: dict[str, dict[str, Any]] | None,
    existing_rows: tuple[DiscoveredNativeSource, ...],
    discovered_at: str | None = None,
) -> tuple[DiscoveredNativeSource, ...]:
    """The scan record these sources give: one row per source, beside the rows a partial scan did not visit."""
    now = discovered_at or utc_now().isoformat()
    names = workspace_display or {}
    consent = existing_consent or {}
    existing_by_key = {row.consent_key: row for row in existing_rows}
    grouped: dict[str, list[Any]] = {}
    for source in sources:
        grouped.setdefault(source.consent_key, []).append(source)
    rows: list[DiscoveredNativeSource] = []
    for consent_key, source_group in grouped.items():
        prior = existing_by_key.get(consent_key)
        entry = consent.get(consent_key, {})
        row = _scanned_row(
            consent_key, source_group, entry=entry, prior=prior, names=names, now=now, complete_scan=complete_scan,
        )
        if not complete_scan and prior is not None:
            row = _beside_earlier_scan(row, prior, entry.get('source_segments'))
        if prior is not None and replace(row, discovered_at=prior.discovered_at) == prior:
            row = replace(row, discovered_at=prior.discovered_at)
        rows.append(row)
    if not complete_scan:
        merged = {row.consent_key: row for row in existing_rows}
        merged.update({row.consent_key: row for row in rows})
        rows = list(merged.values())
    rows.sort(key=lambda row: (row.kind, row.source_ref, row.source_id))
    return tuple(rows)


def _scanned_row(
    consent_key: str,
    source_group: list[Any],
    *,
    entry: dict[str, Any],
    prior: DiscoveredNativeSource | None,
    names: dict[str, str],
    now: str,
    complete_scan: bool,
) -> DiscoveredNativeSource:
    """One source's row from the folders this scan read, under the identity already on record for it."""
    source = source_group[0]
    if any(
        item.kind != source.kind or item.workspace_id != source.workspace_id
        for item in source_group[1:]
    ):
        raise NativeDiscoveryError(
            f'native source {consent_key!r} spans incompatible source identities'
        )
    # Consent keeps a source's identity once granted, and the row follows it, as after a reconnected source took
    # back the identity its kept memory carries; before a grant the earlier scan keeps it.
    identity = consent_identity_fields(
        kind=source.kind,
        consent_key=consent_key,
        workspace_display=names.get(source.workspace_id or ''),
        workspace_id=source.workspace_id,
        existing=entry or (
            {'source_id': prior.source_id, 'source_ref': prior.source_ref} if prior is not None else {}
        ),
    )
    if not validate_provider_identity(source.kind, consent_key).valid_source_ref(
            identity['source_ref'], source_id=identity['source_id'], workspace_id=source.workspace_id):
        # Published, the row would make the whole file unreadable.
        raise NativeDiscoveryError(
            f"native source {consent_key!r} is named {identity['source_ref']!r}, which its scanned workspace "
            'cannot carry'
        )
    file_count = sum(len(item.files) for item in source_group)
    segments = _folder_segments(source_group)
    unseen = complete_scan and _connected_folder_unseen(entry.get('source_segments'), segments)
    return DiscoveredNativeSource(
        source_id=identity['source_id'],
        source_ref=identity['source_ref'],
        kind=source.kind,
        consent_key=consent_key,
        paths=tuple(sorted(segments)),
        segments=tuple(sorted(segments.items())),
        workspace_id=source.workspace_id,
        file_count=file_count,
        readable=any(
            bool(getattr(item, 'readable', True)) for item in source_group
        ),
        scan_complete=all(
            bool(getattr(item, 'scan_complete', True)) for item in source_group
        ) and not unseen,
        discovered_at=now,
        unrecognized=tuple(sorted({
            name for item in source_group for name in getattr(item, 'unrecognized', ())
        })),
    )


def _folder_segments(source_group: list[Any]) -> dict[str, str]:
    """Each scanned folder's segment by its path; two spellings of one folder are refused."""
    from daecore.workspace.identity import root_key

    segments: dict[str, str] = {}
    segment_owners: dict[str, str] = {}
    for item in source_group:
        path = str(item.path)
        segment = str(getattr(item, 'segment_key', ''))
        key = root_key(path)
        if key in segment_owners:
            raise NativeDiscoveryError(
                f'native source path {path!r} duplicates '
                f'{segment_owners[key]!r}'
            )
        segment_owners[key] = path
        segments[path] = segment
    return segments


def _connected_folder_unseen(persisted_segments: object, segments: dict[str, str]) -> bool:
    """Whether a full scan missed a folder the connection lists, other than one already counting down."""
    from daecore.workspace.identity import root_key

    if not isinstance(persisted_segments, dict):
        return False
    discovered_keys = {
        root_key(path)
        for path in segments
    }
    # A folder proved gone is already accounted for, and it owes no catch-up.
    waiting = waiting_folders(persisted_segments)
    return any(
        root_key(path) not in discovered_keys and path not in waiting
        for path in persisted_segments
    )


def _beside_earlier_scan(
    row: DiscoveredNativeSource,
    prior: DiscoveredNativeSource,
    persisted_segments: object,
) -> DiscoveredNativeSource:
    """A partial scan's row with the folders it did not visit kept from the earlier scan."""
    from daecore.workspace.identity import root_key

    current_segments = dict(row.segments)
    current_keys = {
        root_key(path) for path in current_segments
    }
    merged_segments = {
        path: segment
        for path, segment in prior.segments
        if root_key(path) not in current_keys
    }
    merged_segments.update(current_segments)
    # Every consented path counts, including one a full scan found missing.
    consented_keys = (
        {root_key(path) for path in persisted_segments}
        if isinstance(persisted_segments, dict)
        else set()
    )
    all_observed = (
        {root_key(path) for path in merged_segments} | consented_keys
    ) <= current_keys
    return replace(
        row,
        paths=tuple(sorted(merged_segments)),
        segments=tuple(sorted(merged_segments.items())),
        workspace_id=row.workspace_id or prior.workspace_id,
        file_count=row.file_count if all_observed else None,
        readable=row.readable or prior.readable,
        # A scan that re-read every path of the source judges it whole.
        scan_complete=row.scan_complete and (all_observed or prior.scan_complete),
        # Only a full scan looks beside the folders, so only it clears a name.
        unrecognized=tuple(sorted({*row.unrecognized, *prior.unrecognized})),
    )


def _row_from_payload(row: object) -> DiscoveredNativeSource:
    if not isinstance(row, dict):
        raise TypeError('discovery row must be an object')
    expected_keys = {
        'source_id',
        'source_ref',
        'kind',
        'consent_key',
        'paths',
        'segments',
        'workspace_id',
        'file_count',
        'readable',
        'scan_complete',
        'discovered_at',
        'unrecognized',
    }
    if set(row) != expected_keys:
        raise TypeError('discovery row fields do not match the current schema')
    file_count = row.get('file_count')
    if file_count is not None and (
        type(file_count) is not int or file_count < 0
    ):
        raise TypeError('file_count must be an integer or null')
    workspace_id = row.get('workspace_id')
    if workspace_id is not None and (
        not isinstance(workspace_id, str) or not workspace_id
    ):
        raise TypeError('workspace_id must be a string or null')
    for field in ('source_id', 'source_ref', 'kind', 'consent_key', 'discovered_at'):
        if not isinstance(row.get(field), str) or not row[field]:
            raise TypeError(f'{field} must be a non-empty string')
    if type(row.get('readable')) is not bool:
        raise TypeError('readable must be true or false')
    if type(row.get('scan_complete')) is not bool:
        raise TypeError('scan_complete must be true or false')
    unrecognized = row.get('unrecognized')
    if not isinstance(unrecognized, list) or any(
        not isinstance(name, str) or not name for name in unrecognized
    ):
        raise TypeError('unrecognized must be a string array')
    paths = row.get('paths')
    if (
        not isinstance(paths, list)
        or not paths
        or any(not isinstance(path, str) or not path for path in paths)
        or len(paths) != len(set(paths))
    ):
        raise TypeError('paths must be a non-empty string array')
    from daecore.workspace.identity import root_key

    path_keys = [root_key(path) for path in paths]
    if len(path_keys) != len(set(path_keys)):
        raise TypeError('paths must not repeat one filesystem root')
    segments = row.get('segments')
    if (
        not isinstance(segments, dict)
        or set(segments) != set(paths)
        or any(
            not isinstance(path, str)
            or not path
            or not isinstance(segment, str)
            for path, segment in segments.items()
        )
    ):
        raise TypeError('segments must map every source path to a string')
    kind = str(row['kind'])
    consent_key = str(row['consent_key'])
    provider = validate_provider_identity(kind, consent_key)
    from daecore.source_identity import is_native_source_id

    if not is_native_source_id(row['source_id']):
        raise TypeError('source_id is not a valid locally minted identity')
    if parse_time(row['discovered_at']) is None:
        raise TypeError('discovered_at must be a timezone-qualified timestamp')
    if not provider.valid_source_ref(
        str(row['source_ref']),
        source_id=str(row['source_id']),
        workspace_id=workspace_id,
    ):
        raise TypeError('source_ref does not belong to the native provider')
    return DiscoveredNativeSource(
        source_id=str(row['source_id']),
        source_ref=str(row['source_ref']),
        kind=kind,
        consent_key=consent_key,
        paths=tuple(paths),
        segments=tuple(sorted(segments.items())),
        workspace_id=workspace_id,
        file_count=file_count,
        readable=row['readable'],
        scan_complete=row['scan_complete'],
        discovered_at=str(row['discovered_at']),
        unrecognized=tuple(unrecognized),
    )


__all__ = [
    'DISCOVERY_FILENAME',
    'DISCOVERY_SCHEMA_VERSION',
    'FULL_DISCOVERY_INTERVAL_SECONDS',
    'DiscoveredNativeSource',
    'NativeDiscoveryState',
    'NativeDiscoveryError',
    'discovery_path',
    'persist_native_discovery',
    'read_native_discovery',
    'read_native_discovery_state',
    'seconds_until_native_discovery',
]
