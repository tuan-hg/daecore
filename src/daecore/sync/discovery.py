"""The saved record of the last scan for agent memory, `native-discovery.json`.

Installation, daemon startup, watchers, and explicit catch-up may refresh
this file. ``sources`` may only read it. A missing file is empty
evidence, not a live scan.
"""
from __future__ import annotations

import json
import threading
from collections.abc import Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore._atomic_file import atomic_write_bytes
from daecore.file_replace import read_while_replaced
from daecore.paths import home
from daecore.sync.discovered_source import DiscoveredNativeSource
from daecore.sync.scan_rows import NativeDiscoveryError, ScanContext, scanned_rows
from daecore.time_utils import parse_time, utc_now

DISCOVERY_SCHEMA_VERSION = 3
DISCOVERY_FILENAME = 'native-discovery.json'
FULL_DISCOVERY_INTERVAL_SECONDS = 24 * 60 * 60
_DISCOVERY_WRITE_LOCK = threading.RLock()


class DamagedDiscoveryError(NativeDiscoveryError):
    """The scan record holds what no scan could have written. It keeps no decision, so a full scan replaces it."""


@dataclass(frozen=True)
class NativeDiscoveryState:
    sources: tuple[DiscoveredNativeSource, ...] = ()
    last_complete_scan_at: str | None = None


def discovery_path() -> Path:
    return home() / DISCOVERY_FILENAME


def read_native_discovery() -> tuple[DiscoveredNativeSource, ...]:
    """Read persisted discovery. Missing or another version's state is empty; damaged state fails."""
    return read_native_discovery_state().sources


def recorded_connections() -> dict[str, dict[str, Any]]:
    """The sources of the last scan in the shape of connections, for when the connections themselves cannot be read.
    They keep each folder with its source, and say nothing about what the user chose."""
    try:
        rows = read_native_discovery()
    except DamagedDiscoveryError:
        return {}
    return {
        row.consent_key: {'kind': row.kind, 'workspace_id': row.workspace_id, 'source_segments': dict(row.segments),
                          'enabled': True}
        for row in rows
    }


def read_native_discovery_state() -> NativeDiscoveryState:
    """Read sources and the durable full-catalog discovery watermark."""
    path = discovery_path()
    try:
        raw = read_while_replaced(path)
    except FileNotFoundError:
        return NativeDiscoveryState()
    except OSError as exc:
        raise NativeDiscoveryError(
            f'the agent memory scan record cannot be read at {path}: {exception_text.reason(exc)}') from exc
    try:
        return _parsed(json.loads(raw.decode('utf-8')))
    except (TypeError, ValueError, RecursionError) as exc:
        raise DamagedDiscoveryError(
            f'the agent memory scan record is damaged at {path}: {exc}', repair='daecore sync') from exc


def _state_to_update(*, complete_scan: bool) -> NativeDiscoveryState:
    try:
        return read_native_discovery_state()
    except DamagedDiscoveryError:
        if complete_scan:
            return NativeDiscoveryState()
        raise


def _parsed(payload: object) -> NativeDiscoveryState:
    if not isinstance(payload, dict):
        raise ValueError('discovery document must be an object')
    version = payload.get('schema_version')
    if type(version) is int and version != DISCOVERY_SCHEMA_VERSION:
        # Scan results another version wrote are discarded; the next scan replaces them.
        return NativeDiscoveryState()
    if set(payload) != {'schema_version', 'updated_at', 'last_complete_scan_at', 'sources'}:
        raise ValueError('discovery document fields do not match the current schema')
    if type(version) is not int:
        raise ValueError('unsupported schema version')
    _require_time(payload, 'updated_at')
    if payload['last_complete_scan_at'] is not None:
        _require_time(payload, 'last_complete_scan_at')
    if not isinstance(payload['sources'], list):
        raise TypeError('sources must be an array')
    rows = tuple(map(DiscoveredNativeSource.from_payload, payload['sources']))
    if len({row.consent_key for row in rows}) != len(rows):
        raise ValueError('sources contain duplicate consent keys')
    if len({row.source_id for row in rows}) != len(rows):
        raise ValueError('sources contain duplicate source identities')
    return NativeDiscoveryState(rows, payload['last_complete_scan_at'])


def _require_time(payload: Mapping[str, Any], field: str) -> None:
    if parse_time(payload[field]) is None:
        raise ValueError(f'{field} must be a timezone-qualified timestamp')


def seconds_until_native_discovery(*, now: datetime | None = None) -> float:
    """Return the restart-stable delay until the next full provider scan."""
    last = read_native_discovery_state().last_complete_scan_at
    if last is None:
        return 0.0
    elapsed = ((now or utc_now()) - parse_time(last)).total_seconds()
    return max(0.0, FULL_DISCOVERY_INTERVAL_SECONDS - elapsed)


def persist_native_discovery(
    sources: Iterable[Any],
    *,
    complete_scan: bool,
    workspace_display: dict[str, str] | None = None,
    touch_unchanged: bool = True,
) -> tuple[DiscoveredNativeSource, ...]:
    """Publish one serialized discovery update under configuration authority."""
    from daecore.memory.consent import consent_state, consent_write_guard

    folders = tuple(sources)

    def compared() -> tuple[NativeDiscoveryState, NativeDiscoveryState]:
        """The record as saved, and as this scan leaves it."""
        saved, now = _state_to_update(complete_scan=complete_scan), utc_now().isoformat()
        rows = scanned_rows(folders, ScanContext(
            complete_scan, consent_state(), saved.sources, now, names=workspace_display or {}))
        dated = complete_scan and (touch_unchanged or saved.last_complete_scan_at is None or rows != saved.sources)
        return saved, NativeDiscoveryState(rows, now if dated else saved.last_complete_scan_at)

    if not (complete_scan and touch_unchanged):
        saved, updated = compared()
        if updated == saved:
            return saved.sources
    # Consent is the identity authority once granted. Serialize the
    # discovery/consent handoff so concurrent first writers cannot mint
    # different identities for one source. Neither lock covers the scan.
    with _publishing(consent_write_guard()):
        saved, updated = compared()
        if updated != saved:
            _write(updated)
        return updated.sources


def rename_discovered_source(consent_key: str, *, source_id: str, source_ref: str) -> None:
    """Name one discovered source by the identity its consent records; the caller holds the consent lock."""
    with _publishing():
        state = read_native_discovery_state()
        rows = tuple(
            replace(row, source_id=source_id, source_ref=source_ref) if row.consent_key == consent_key else row
            for row in state.sources
        )
        if rows != state.sources:
            _write(replace(state, sources=rows))


@contextmanager
def _publishing(*outer) -> Iterator[None]:
    """Hold the record's write lock, inside any ``outer`` one, with the authority to change it."""
    from daecore.memory.consent import state_write_guard
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    path = discovery_path()
    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ), ExitStack() as locks:
        require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
        path.parent.mkdir(parents=True, exist_ok=True)
        for lock in (*outer, state_write_guard(path, _DISCOVERY_WRITE_LOCK)):
            locks.enter_context(lock)
        yield


def _write(state: NativeDiscoveryState) -> None:
    path = discovery_path()
    payload = {
        'schema_version': DISCOVERY_SCHEMA_VERSION,
        'updated_at': utc_now().isoformat(),
        'last_complete_scan_at': state.last_complete_scan_at,
        'sources': [row.payload() for row in state.sources],
    }
    encoded = (json.dumps(payload, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')
    if not atomic_write_bytes(path, encoded):
        raise NativeDiscoveryError(f'could not save the agent memory scan record at {path}')


__all__ = [
    'DamagedDiscoveryError',
    'DISCOVERY_FILENAME',
    'DISCOVERY_SCHEMA_VERSION',
    'FULL_DISCOVERY_INTERVAL_SECONDS',
    'NativeDiscoveryError',
    'NativeDiscoveryState',
    'discovery_path',
    'persist_native_discovery',
    'read_native_discovery',
    'read_native_discovery_state',
    'recorded_connections',
    'rename_discovered_source',
    'seconds_until_native_discovery',
]
