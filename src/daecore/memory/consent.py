"""Native-memory consent: the ledger and its serialized writer, recall eligibility,
the per-source transition guard, and the consent lifecycle vocabulary."""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import exception_text, read_posture
from daecore.memory.native_providers import validate_provider_identity
from daecore.paths import home
from daecore.time_utils import parse_time, utc_now

if TYPE_CHECKING:
    from daecore.memory.native_import import (
        NativeMemorySource,
    )


CONSENT_FILENAME = 'external_imports.json'
# Native-source consent describes the sources this installation can read on
# this machine. Nothing else writes it: continuity transfer converts another
# device's native memory into owned memory and leaves this ledger untouched.
CONSENT_SCHEMA_VERSION = 3

# The lifecycle a consent entry records.
LIFECYCLE_CURRENT = 'current'
LIFECYCLE_PENDING = 'pending'
LIFECYCLE_DISCONNECTING = 'disconnecting'
LIFECYCLE_DISCONNECTED = 'disconnected'


class NativeConsentError(RuntimeError):
    """The persisted native-source consent ledger cannot be trusted."""


_CONSENT_ENTRY_KEYS = frozenset({
    'consent_key',
    'consented_at',
    'disconnected_at',
    'enabled',
    'imported_count',
    'kind',
    'last_indexed_at',
    'lifecycle',
    'source_id',
    'source_paths',
    'source_ref',
    'source_segments',
    'updated_at',
    'workspace_id',
})
_CONSENT_REQUIRED_ENTRY_KEYS = frozenset({
    'consent_key',
    'consented_at',
    'enabled',
    'kind',
    'lifecycle',
    'source_id',
    'source_paths',
    'source_ref',
    'source_segments',
    'updated_at',
    'workspace_id',
})
_CONSENT_LIFECYCLES = frozenset({
    LIFECYCLE_CURRENT,
    LIFECYCLE_DISCONNECTED,
    LIFECYCLE_DISCONNECTING,
    LIFECYCLE_PENDING,
})
_CONSENT_WRITE_LOCK = threading.RLock()
_CONSENT_LOCK_TIMEOUT_SECONDS = 5.0


def utc_timestamp() -> str:
    return utc_now().isoformat(timespec='seconds').replace('+00:00', 'Z')


def consent_state() -> dict[str, dict[str, Any]]:
    """Return consent entries; a present but unreadable ledger fails closed."""
    view = read_posture.current()
    if view is not None:
        return view.consent
    path = consent_path()
    try:
        raw = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError) as exc:
        raise NativeConsentError(
            f'native-memory consent is unreadable at {path}: '
            f'{exception_text.reason(exc)}'
        ) from exc
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise NativeConsentError(
            f'native-memory consent is unreadable at {path}: {exc}'
        ) from exc
    if not isinstance(data, dict) or set(data) != {'schema_version', 'sources'}:
        raise NativeConsentError(
            f'native-memory consent at {path} does not match the current document schema'
        )
    if type(data.get('schema_version')) is not int:
        raise NativeConsentError(
            f'native-memory consent at {path} has an unsupported schema'
        )
    stored_schema = data['schema_version']
    if stored_schema != CONSENT_SCHEMA_VERSION:
        raise NativeConsentError(
            f'native-memory consent at {path} has unsupported schema '
            f'{stored_schema}; '
            f'this Daecore expects {CONSENT_SCHEMA_VERSION}'
        )
    return _validate_consent_entries(data.get('sources'), subject=str(path))


def _validate_consent_entries(
    entries: object,
    *,
    subject: str,
) -> dict[str, dict[str, Any]]:
    """Validate one complete source array, including document-wide uniqueness."""
    if not isinstance(entries, list):
        raise NativeConsentError(f'native-memory consent at {subject} must contain a sources array')
    out: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(entries):
        key = _validate_consent_entry(entry, subject=f'source {index}')
        if key in out:
            raise NativeConsentError(
                f'native-memory consent contains duplicate key {key!r}'
            )
        out[key] = entry
    refs = [entry['source_ref'] for entry in out.values()]
    if len(refs) != len(set(refs)):
        raise NativeConsentError(
            'native-memory consent contains duplicate source references'
        )
    identities = [entry['source_id'] for entry in out.values()]
    if len(identities) != len(set(identities)):
        raise NativeConsentError('native-memory consent contains duplicate source identities')
    return out


def _validate_consent_entry(entry: object, *, subject: str) -> str:
    from daecore.source_identity import is_native_source_id

    if not isinstance(entry, dict):
        raise NativeConsentError(f'native-memory consent {subject} must be an object')
    key = entry.get('consent_key')
    kind = entry.get('kind')
    if not isinstance(key, str) or not key:
        raise NativeConsentError(f'native-memory consent {subject} has no consent_key')
    if not isinstance(kind, str) or not kind:
        raise NativeConsentError(f'native-memory consent {subject} has no provider kind')
    unknown = sorted(set(entry) - _CONSENT_ENTRY_KEYS)
    if unknown:
        raise NativeConsentError(
            f'native-memory consent {subject} has unsupported field(s): '
            + ', '.join(unknown)
        )
    missing = sorted(_CONSENT_REQUIRED_ENTRY_KEYS - set(entry))
    if missing:
        raise NativeConsentError(
            f'native-memory consent {subject} is missing field(s): '
            + ', '.join(missing)
        )
    source_id = entry.get('source_id')
    lifecycle = entry.get('lifecycle')
    try:
        provider = validate_provider_identity(kind, key)
        if not is_native_source_id(source_id):
            raise ValueError('source identity is not a valid locally minted identity')
    except ValueError as exc:
        raise NativeConsentError(
            f'native-memory consent {subject} is invalid: {exc}'
        ) from exc
    workspace_id = entry.get('workspace_id')
    if workspace_id is not None and (
        not isinstance(workspace_id, str) or not workspace_id
    ):
        raise NativeConsentError(
            f'native-memory consent {subject} has an invalid workspace identity'
        )
    source_ref = entry.get('source_ref')
    if not isinstance(source_ref, str) or not provider.valid_source_ref(
        source_ref,
        source_id=source_id,
        workspace_id=workspace_id,
    ):
        raise NativeConsentError(
            f'native-memory consent {subject} has an invalid source reference'
        )
    if type(entry.get('enabled')) is not bool:
        raise NativeConsentError(
            f'native-memory consent {subject} requires enabled=true or false'
        )
    enabled = entry['enabled']
    if not isinstance(lifecycle, str) or lifecycle not in _CONSENT_LIFECYCLES:
        raise NativeConsentError(
            f'native-memory consent {subject} has an invalid lifecycle'
        )
    if enabled != (lifecycle in {'current', 'pending'}):
        raise NativeConsentError(
            f'native-memory consent {subject} has inconsistent enabled and lifecycle state'
        )
    source_paths = entry.get('source_paths')
    # A source may be disconnected without ever having been discovered here,
    # so the disconnect states may be pathless; every granting state binds
    # real paths.
    pathless_allowed = lifecycle in {'disconnecting', 'disconnected'}
    if (
        not isinstance(source_paths, list)
        or (not source_paths and not pathless_allowed)
        or any(not isinstance(path, str) or not path for path in source_paths)
        or len(source_paths) != len(set(source_paths))
    ):
        raise NativeConsentError(
            f'native-memory consent {subject} has invalid source paths'
        )
    from daecore.workspace.identity import root_key

    path_keys = [root_key(path) for path in source_paths]
    if len(path_keys) != len(set(path_keys)):
        raise NativeConsentError(
            f'native-memory consent {subject} has source paths that alias the same location'
        )
    source_segments = entry.get('source_segments')
    if (
        not isinstance(source_segments, dict)
        or set(source_segments) != set(source_paths)
        or any(not isinstance(segment, str) for segment in source_segments.values())
    ):
        raise NativeConsentError(
            f'native-memory consent {subject} has invalid source segments'
        )
    for field in ('consented_at', 'updated_at'):
        if parse_time(entry.get(field)) is None:
            raise NativeConsentError(
                f'native-memory consent {subject} has an invalid {field}'
            )
    for field in ('disconnected_at', 'last_indexed_at'):
        value = entry.get(field)
        if value is not None and parse_time(value) is None:
            raise NativeConsentError(
                f'native-memory consent {subject} has an invalid {field}'
            )
    disconnected_at = entry.get('disconnected_at')
    if lifecycle == 'disconnected' and disconnected_at is None:
        raise NativeConsentError(
            f'native-memory consent {subject} requires disconnected_at'
        )
    if lifecycle != 'disconnected' and disconnected_at is not None:
        raise NativeConsentError(
            f'native-memory consent {subject} has disconnected_at outside disconnected state'
        )
    imported_count = entry.get('imported_count')
    if imported_count is not None and (
        type(imported_count) is not int or imported_count < 0
    ):
        raise NativeConsentError(
            f'native-memory consent {subject} has an invalid imported_count'
        )
    if lifecycle == 'current' and entry.get('last_indexed_at') is None:
        raise NativeConsentError(
            f'native-memory consent {subject} is current without a completed mirror receipt'
        )
    if lifecycle == 'disconnected' and imported_count not in {None, 0}:
        raise NativeConsentError(
            f'native-memory consent {subject} is disconnected with mirrored records counted'
        )
    return key


def entry_segments(consent_key: str, entry: dict[str, Any]) -> dict[str, Any]:
    """One entry's folders, each with the segment that keeps its record identities apart."""
    segments = entry.get('source_segments')
    if not isinstance(segments, dict):
        raise NativeConsentError(
            f'native source {consent_key!r} has no segment identity map'
        )
    return segments


def record_import_complete(
    sources: Sequence[NativeMemorySource],
    *,
    imported_count: int,
    complete_source_set: bool = True,
    departed: frozenset[str] | set[str] = frozenset(),
) -> bool:
    """Update one source after a complete scan or one partial route refresh.

    ``departed`` holds the ``root_key`` of each folder that outlived its wait
    and leaves the connection here.
    """
    from daecore.workspace.identity import root_key

    if not sources:
        raise ValueError('native import completion requires at least one source directory')
    source = sources[0]
    if any(item.consent_key != source.consent_key for item in sources[1:]):
        raise ValueError('native import completion sources must share one consent key')
    if type(imported_count) is not int or imported_count < 0:
        raise ValueError('native import completion count must be a non-negative integer')
    with consent_write_guard():
        entries = consent_state()
        entry = entries.get(source.consent_key)
        if not entry:
            return False
        entry = dict(entry)
        if (
            entry.get('enabled') is not True
            or entry.get('lifecycle') in {'disconnecting', 'disconnected'}
        ):
            return False
        entry['last_indexed_at'] = utc_timestamp()
        entry['updated_at'] = entry['last_indexed_at']
        # One watcher route cannot complete a pending whole-source replay.
        if complete_source_set or entry.get('lifecycle') != 'pending':
            entry['lifecycle'] = 'current'
        entry['imported_count'] = imported_count
        refreshed_segments = {
            str(item.path): item.segment_key
            for item in sorted(sources, key=lambda item: str(item.path))
            if root_key(item.path) not in departed
        }
        if complete_source_set:
            saved_segments = refreshed_segments
        else:
            saved_segments = {
                str(path): str(segment)
                for path, segment in entry['source_segments'].items()
            }
            refreshed_keys = {root_key(item.path) for item in sources}
            saved_segments = {
                path: segment
                for path, segment in saved_segments.items()
                if root_key(path) not in refreshed_keys
            }
            saved_segments.update(refreshed_segments)
        entry['source_paths'] = sorted(saved_segments)
        entry['source_segments'] = {
            path: saved_segments[path]
            for path in entry['source_paths']
        }
        if source.workspace_id is not None:
            entry['workspace_id'] = source.workspace_id
        entries[source.consent_key] = entry
        save_consent_entries(entries)
        return True


def save_consent_entries(entries: dict[str, dict[str, Any]]) -> None:
    from daecore._atomic_file import atomic_write_bytes
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    refs: set[str] = set()
    for key, entry in entries.items():
        if entry.get('consent_key') != key:
            raise NativeConsentError(
                f'native-memory consent entry {key!r} has a mismatched key'
            )
        validated_key = _validate_consent_entry(entry, subject=f'entry {key!r}')
        if validated_key != key:
            raise NativeConsentError(
                f'native-memory consent entry {key!r} has a mismatched key'
            )
        source_ref = str(entry['source_ref'])
        if source_ref in refs:
            raise NativeConsentError(
                f'native-memory consent contains duplicate source_ref {source_ref!r}'
            )
        refs.add(source_ref)

    path = consent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'schema_version': CONSENT_SCHEMA_VERSION,
        'sources': sorted(entries.values(), key=lambda item: str(item.get('consent_key', ''))),
    }
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + '\n').encode('utf-8')
    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
        if not atomic_write_bytes(path, encoded):
            raise OSError(f'could not atomically publish native-memory consent at {path}')


@contextmanager
def consent_write_guard():
    """Serialize consent read/modify/write across threads and processes."""
    with state_write_guard(consent_path(), _CONSENT_WRITE_LOCK):
        yield


@contextmanager
def state_write_guard(path: Path, thread_lock: AbstractContextManager):
    """Serialize one native-import sidecar across threads and processes."""
    from daecore.held_lock import acquire_held_lock

    with thread_lock:
        lock_path = path.with_suffix('.lock')
        deadline = time.monotonic() + _CONSENT_LOCK_TIMEOUT_SECONDS
        held = acquire_held_lock(lock_path)
        while held is None and time.monotonic() < deadline:
            time.sleep(0.01)
            held = acquire_held_lock(lock_path)
        if held is None:
            raise TimeoutError(
                f'timed out waiting for native-memory consent lock {lock_path}'
            )
        with held:
            yield


def consent_path() -> Path:
    return home() / CONSENT_FILENAME


class SourceConsentError(ValueError):
    """A connect or disconnect plan cannot be formed or applied."""


_SOURCE_TRANSITION_LOCKS_GUARD = threading.Lock()
_SOURCE_TRANSITION_LOCKS: dict[str, threading.RLock] = {}
_SOURCE_TRANSITION_LOCAL = threading.local()


def _consent_entry_is_eligible(entry: dict[str, Any] | None) -> bool:
    return (
        entry is not None and entry.get('enabled') is True
        and entry.get('lifecycle') not in {LIFECYCLE_DISCONNECTING, LIFECYCLE_DISCONNECTED}
    )


def eligible_consent_keys(state: dict[str, dict[str, Any]]) -> tuple[str, ...]:
    """Resolve a consent snapshot once for a native population query."""
    return tuple(key for key, entry in state.items() if _consent_entry_is_eligible(entry))


def imported_record_is_eligible(record: Any, state: dict[str, dict[str, Any]] | None = None) -> bool:
    """Recall eligibility for one imported record follows current consent."""
    from daecore.memory.records.coordinates import Origin

    if getattr(record, 'origin', None) is not Origin.IMPORTED:
        return True
    metadata = getattr(record, 'metadata', None) or {}
    consent_key = metadata.get('_daecore_source_consent_key')
    if not isinstance(consent_key, str) or not consent_key:
        return False
    entry = (state if state is not None else consent_state()).get(consent_key)
    return (
        _consent_entry_is_eligible(entry)
        and metadata.get('_daecore_source_id') == entry['source_id']
    )


class SourceTransitionBusy(RuntimeError):
    """An admitted background unit must give up its turn before waiting for a source."""


@contextmanager
def _try_transition_lock(thread_lock: threading.RLock):
    if not thread_lock.acquire(blocking=False):
        raise SourceTransitionBusy
    try:
        yield
    finally:
        thread_lock.release()


@contextmanager
def source_transition_guard(source_id: str):
    """Serialize one source transition, including nested importer calls."""
    from daecore.operations.context import current_operation_context
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    depths = getattr(_SOURCE_TRANSITION_LOCAL, 'depths', None)
    if depths is None:
        depths = {}
        _SOURCE_TRANSITION_LOCAL.depths = depths
    depth = int(depths.get(source_id, 0))
    if depth:
        depths[source_id] = depth + 1
        try:
            yield
        finally:
            depths[source_id] -= 1
        return

    lock_path = home() / 'native-source-transitions' / f'{source_id}.state'
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SourceConsentError(
            f'native source {source_id} is busy or unavailable: {exc}'
        ) from exc
    with _SOURCE_TRANSITION_LOCKS_GUARD:
        thread_lock = _SOURCE_TRANSITION_LOCKS.setdefault(
            source_id,
            threading.RLock(),
        )
    # A full import holds this guard between file-sized mutation units. Waiting for it
    # inside an admitted watcher or disconnection would prevent maintenance from
    # draining that unit while the full import waits for admission to reopen.
    current = current_operation_context()
    sync = BACKGROUND_ENTRYPOINT_OPERATION_TYPES['native-memory-sync']
    admitted = current is not None and current.descriptor.operation_type == sync
    guard = _try_transition_lock(thread_lock) if admitted else thread_lock
    entered = False
    try:
        with state_write_guard(lock_path, guard):
            entered = True
            depths[source_id] = 1
            try:
                yield
            finally:
                depths.pop(source_id, None)
    except (OSError, TimeoutError) as exc:
        if entered:
            raise
        raise SourceConsentError(
            f'native source {source_id} is busy or unavailable: {exc}'
        ) from exc


__all__ = [
    'CONSENT_FILENAME',
    'CONSENT_SCHEMA_VERSION',
    'LIFECYCLE_CURRENT',
    'LIFECYCLE_DISCONNECTED',
    'LIFECYCLE_DISCONNECTING',
    'LIFECYCLE_PENDING',
    'NativeConsentError',
    'SourceConsentError',
    'SourceTransitionBusy',
    'consent_path',
    'consent_state',
    'consent_write_guard',
    'eligible_consent_keys',
    'entry_segments',
    'imported_record_is_eligible',
    'record_import_complete',
    'save_consent_entries',
    'source_transition_guard',
    'state_write_guard',
    'utc_timestamp',
]
