"""Native-import consent state and its serialized writer boundary."""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore.paths import home
from daecore.time_utils import parse_time

if TYPE_CHECKING:
    from daecore.memory.native_import import (
        NativeMemorySource,
    )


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
    'transferred_at',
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
    'current',
    'disconnected',
    'disconnecting',
    'pending',
    'transferred',
})
LIFECYCLE_TRANSFERRED = 'transferred'
_CONSENT_WRITE_LOCK = threading.RLock()
_CONSENT_LOCK_TIMEOUT_SECONDS = 5.0


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec='seconds').replace('+00:00', 'Z')


def consent_state() -> dict[str, dict[str, Any]]:
    """Return consent entries; a present but unreadable ledger fails closed."""
    import daecore.memory.native_import as _pkg
    path = _consent_path()
    try:
        raw = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise NativeConsentError(
            f'native-memory consent is unreadable at {path}: '
            f'{type(exc).__name__}: {exc}'
        ) from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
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
    if stored_schema != _pkg.CONSENT_SCHEMA_VERSION:
        # The one-time converter binds schema 2 to the current schema; any
        # other stamp has no supported path and is refused as unsupported.
        if stored_schema == 2:
            raise NativeConsentError(
                f'native-memory consent at {path} uses schema 2; convert the '
                'installation native-source state before opening it with this '
                'runtime. The file was left unchanged'
            )
        raise NativeConsentError(
            f'native-memory consent at {path} has unsupported schema '
            f'{stored_schema}; '
            f'this Daecore expects {_pkg.CONSENT_SCHEMA_VERSION}'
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
    return out


def _validate_consent_entry(entry: object, *, subject: str) -> str:
    import daecore.memory.native_import as _pkg
    from daecore.sync.identity import (
        is_transferred_family_key,
        native_source_id,
        validate_transferred_family_identity,
    )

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
    historical = is_transferred_family_key(key)
    try:
        if historical:
            if lifecycle not in {
                LIFECYCLE_TRANSFERRED,
                'disconnecting',
                'disconnected',
            }:
                raise ValueError(
                    'a transferred family key cannot enter a live-source lifecycle'
                )
            provider = _pkg.provider_for_kind(kind)
            validate_transferred_family_identity(
                kind=kind,
                consent_key=key,
                source_id=source_id,
                source_ref=str(entry.get('source_ref') or ''),
            )
        else:
            provider = _pkg.validate_provider_identity(kind, key)
            if source_id != native_source_id(key):
                raise ValueError('source identity does not derive from its consent key')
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
    if not isinstance(source_ref, str) or (
        not historical
        and not provider.valid_source_ref(
            source_ref,
            source_id=source_id,
            workspace_id=workspace_id,
        )
    ):
        raise NativeConsentError(
            f'native-memory consent {subject} has an invalid source reference'
        )
    if type(entry.get('enabled')) is not bool:
        raise NativeConsentError(
            f'native-memory consent {subject} requires enabled=true or false'
        )
    enabled = entry['enabled']
    if lifecycle not in _CONSENT_LIFECYCLES:
        raise NativeConsentError(
            f'native-memory consent {subject} has an invalid lifecycle'
        )
    if enabled != (lifecycle in {'current', 'pending'}):
        raise NativeConsentError(
            f'native-memory consent {subject} has inconsistent enabled and lifecycle state'
        )
    transferred_at = entry.get('transferred_at')
    if historical and parse_time(transferred_at) is None:
        raise NativeConsentError(
            f'native-memory consent {subject} is historical without transferred_at'
        )
    if not historical and transferred_at is not None:
        raise NativeConsentError(
            f'native-memory consent {subject} has transferred_at outside historical state'
        )
    if historical and workspace_id is not None:
        raise NativeConsentError(
            f'native-memory consent {subject} is historical but carries workspace attribution'
        )
    source_paths = entry.get('source_paths')
    # A transferred family has no local path by definition, and it may be
    # disconnected without ever being discovered here, so the disconnect
    # states inherit that possibility; every granting state binds real paths.
    pathless_allowed = historical or lifecycle in {'disconnecting', 'disconnected'}
    if (
        not isinstance(source_paths, list)
        or (not source_paths and not pathless_allowed)
        or (source_paths and historical)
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


def has_consent(source: NativeMemorySource, state: dict[str, dict[str, Any]] | None = None) -> bool:
    entry = (state if state is not None else consent_state()).get(source.consent_key)
    return bool(entry and entry.get('enabled') is True)


def record_import_complete(
    sources: Sequence[NativeMemorySource],
    *,
    imported_count: int,
    complete_source_set: bool = True,
) -> bool:
    """Update one source after a complete scan or one partial route refresh."""
    if not sources:
        raise ValueError('native import completion requires at least one source directory')
    source = sources[0]
    if any(item.consent_key != source.consent_key for item in sources[1:]):
        raise ValueError('native import completion sources must share one consent key')
    if type(imported_count) is not int or imported_count < 0:
        raise ValueError('native import completion count must be a non-negative integer')
    with _consent_write_guard():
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
        entry['last_indexed_at'] = _utc_now()
        entry['updated_at'] = entry['last_indexed_at']
        entry['lifecycle'] = 'current'
        entry['imported_count'] = imported_count
        refreshed_segments = {
            str(item.path): item.segment_key
            for item in sorted(sources, key=lambda item: str(item.path))
        }
        if complete_source_set:
            saved_segments = refreshed_segments
        else:
            saved_segments = {
                str(path): str(segment)
                for path, segment in entry['source_segments'].items()
            }
            from daecore.workspace.identity import root_key

            refreshed_keys = {
                root_key(path): path for path in refreshed_segments
            }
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
        _save_consent_entries(entries)
        return True


def record_transferred_families(
    families: Sequence[dict[str, Any]],
    *,
    now: str | None = None,
) -> tuple[str, ...]:
    """Record source families that arrived through continuity transfer.

    The source's consent key and workspace attribution never cross the wire.
    Each family arrives under an opaque history identity, remains searchable,
    and never reconnects to a destination-native source. A newly discovered
    source is consented and mirrored as a separate family.
    """
    from daecore.sync.identity import validate_transferred_family_identity

    stamp = now or _utc_now()
    with _consent_write_guard():
        entries = consent_state()
        refs: list[str] = []
        for family in families:
            consent_key = str(family['consent_key'])
            existing = entries.get(consent_key)
            if existing is not None and existing.get('lifecycle') != 'disconnected':
                raise NativeConsentError(
                    f'native-memory consent already holds {consent_key!r} in '
                    f'lifecycle {existing.get("lifecycle")!r}'
                )
            kind = str(family['kind'])
            source_id = str(family['source_id'])
            source_ref = str(family['source_ref'])
            validate_transferred_family_identity(
                kind=kind,
                consent_key=consent_key,
                source_id=source_id,
                source_ref=source_ref,
            )
            entries[consent_key] = {
                'consent_key': consent_key,
                'kind': kind,
                'source_id': source_id,
                'source_ref': source_ref,
                'lifecycle': LIFECYCLE_TRANSFERRED,
                'enabled': False,
                'workspace_id': None,
                'source_paths': [],
                'source_segments': {},
                'consented_at': str(family['consented_at']),
                'updated_at': stamp,
                'last_indexed_at': family.get('last_indexed_at'),
                'imported_count': int(family['imported_count']),
                'transferred_at': stamp,
            }
            refs.append(source_ref)
        _save_consent_entries(entries)
    return tuple(refs)


def _save_consent_entries(entries: dict[str, dict[str, Any]]) -> None:
    import daecore.memory.native_import as _pkg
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

    path = _consent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'schema_version': _pkg.CONSENT_SCHEMA_VERSION,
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
def _consent_write_guard():
    """Serialize consent read/modify/write across threads and processes."""
    with _state_write_guard(_consent_path(), _CONSENT_WRITE_LOCK):
        yield


@contextmanager
def _state_write_guard(path: Path, thread_lock: threading.RLock):
    """Serialize one native-import sidecar across threads and processes."""
    from daecore.daemon.filelock import acquire_held_lock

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


def _consent_path() -> Path:
    import daecore.memory.native_import as _pkg
    return home() / _pkg.CONSENT_FILENAME
