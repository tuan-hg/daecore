"""Native-import consent and tombstone state.

Module of the :mod:`daecore.memory.native_import` package. The facade
re-exports every function defined here, and bodies resolve the patched
collaborator seams back through ``daecore.memory.native_import`` at call
time, so patches applied to the facade keep intercepting.
"""
from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore.memory.coordinates import Origin
from daecore.memory.schema import MemoryRecord
from daecore.observability.rotate import read_rotated_lines, serialized_path
from daecore.paths import home

if TYPE_CHECKING:
    from daecore.memory.native_import import (
        NativeMemorySource,
    )


def consent_state() -> dict[str, dict[str, Any]]:
    """Return consent entries keyed by consent_key."""
    import daecore.memory.native_import as _pkg
    path = _consent_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {}
    if (
        not isinstance(data, dict)
        or type(data.get('schema_version')) is not int
        or data['schema_version'] != _pkg.CONSENT_SCHEMA_VERSION
    ):
        return {}
    entries = data.get('sources') if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        key = entry.get('consent_key')
        if isinstance(key, str) and key:
            out[key] = entry
    return out


def has_consent(source: NativeMemorySource, state: dict[str, dict[str, Any]] | None = None) -> bool:
    entry = (state or consent_state()).get(source.consent_key)
    return bool(entry and entry.get('enabled') is True)


def record_consent(source: NativeMemorySource, *, enabled: bool = True) -> None:
    """Persist user consent for one native-memory source."""
    import daecore.memory.native_import as _pkg
    with _consent_write_guard():
        entries = consent_state()
        now = _pkg._utc_now()
        previous = entries.get(source.consent_key, {})
        entries[source.consent_key] = {
            **previous,
            'kind': source.kind,
            'enabled': bool(enabled),
            'source_path': str(source.path),
            'workspace_id': source.workspace_id,
            'consent_key': source.consent_key,
            'consented_at': previous.get('consented_at') or now,
            'updated_at': now,
        }
        _save_consent_entries(entries)


def record_import_complete(source: NativeMemorySource) -> None:
    """Update last_indexed_at after an import pass."""
    import daecore.memory.native_import as _pkg
    with _consent_write_guard():
        entries = consent_state()
        entry = entries.get(source.consent_key)
        if not entry:
            return
        entry = dict(entry)
        entry['last_indexed_at'] = _pkg._utc_now()
        entry['source_path'] = str(source.path)
        if source.workspace_id is not None:
            entry['workspace_id'] = source.workspace_id
        entries[source.consent_key] = entry
        _save_consent_entries(entries)


def read_import_tombstones() -> list[dict[str, Any]]:
    """Read import tombstones from ``~/.daecore/import_tombstones.jsonl``."""
    path = _import_tombstone_path()
    records: list[dict[str, Any]] = []
    try:
        for _segment, _line_number, line in read_rotated_lines(path):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                records.append(payload)
    except OSError:
        pass
    return records


def write_import_tombstone(
    *,
    source_path: str,
    content_hash: str,
    provenance: str,
    reason: str,
) -> bool:
    """Persist one operator-delete tombstone unless it already exists."""
    import daecore.memory.native_import as _pkg

    return bool(_append_import_tombstones([{
        'source_path': source_path,
        'source_basename': Path(source_path).name,
        'content_hash': content_hash,
        'deleted_at': _pkg._utc_now(),
        'hash_algo': 'sha256',
        'provenance': provenance,
        'reason': reason,
    }]))


def write_import_tombstones_for_records(
    records: list[MemoryRecord],
    *,
    reason: str,
) -> int:
    """Tombstone imported records removed by an explicit operator forget."""
    import daecore.memory.native_import as _pkg

    entries: list[dict[str, Any]] = []
    identities: set[tuple[str, str]] = set()
    for record in records:
        if record.origin is not Origin.IMPORTED:
            continue
        metadata = record.metadata or {}
        source_path = str(metadata.get('_daecore_source_path') or '')
        content_hash = str(metadata.get('_daecore_content_hash') or '')
        identity = (source_path, content_hash)
        if not source_path or not content_hash or identity in identities:
            continue
        identities.add(identity)
        entries.append({
            'source_path': source_path,
            'source_basename': Path(source_path).name,
            'content_hash': content_hash,
            'deleted_at': _pkg._utc_now(),
            'hash_algo': 'sha256',
            'provenance': str(
                metadata.get('_daecore_provenance')
                or f'imported:{record.origin_subtype or "unknown"}'
            ),
            'reason': reason,
        })
    return _append_import_tombstones(entries)


def _append_import_tombstones(entries: list[dict[str, Any]]) -> int:
    import daecore.memory.native_import as _pkg
    if not entries:
        return 0
    path = _import_tombstone_path()
    with _state_write_guard(path, _pkg._TOMBSTONE_WRITE_LOCK):
        existing = {
            (str(item.get('source_path') or ''), str(item.get('content_hash') or ''))
            for item in read_import_tombstones()
        }
        additions = [
            entry
            for entry in entries
            if (entry['source_path'], entry['content_hash']) not in existing
        ]
        if not additions:
            return 0
        path.parent.mkdir(parents=True, exist_ok=True)
        # These are authoritative deletion fences, not disposable telemetry:
        # rotating old rows away would allow forgotten imported content to
        # reappear. Preserve any historical rolls on reads, but append the
        # durable active ledger without retention loss going forward.
        with serialized_path(path):
            with path.open('a', encoding='utf-8') as handle:
                handle.write(
                    ''.join(
                        json.dumps(entry, sort_keys=True) + '\n'
                        for entry in additions
                    ),
                )
        return len(additions)


def is_import_tombstoned(source_path: str, content_hash: str) -> bool:
    """Return True when the same source path and content hash were tombstoned."""
    for entry in read_import_tombstones():
        if entry.get('source_path') == source_path and entry.get('content_hash') == content_hash:
            return True
    return False


def _save_consent_entries(entries: dict[str, dict[str, Any]]) -> None:
    import daecore.memory.native_import as _pkg
    from daecore._atomic_file import atomic_write_bytes

    path = _consent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'schema_version': _pkg.CONSENT_SCHEMA_VERSION,
        'sources': sorted(entries.values(), key=lambda item: str(item.get('consent_key', ''))),
    }
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + '\n').encode('utf-8')
    if not atomic_write_bytes(path, encoded):
        raise OSError(f'could not atomically publish native-memory consent at {path}')


@contextmanager
def _consent_write_guard():
    """Serialize consent read/modify/write across threads and processes."""
    import daecore.memory.native_import as _pkg

    with _state_write_guard(_consent_path(), _pkg._CONSENT_WRITE_LOCK):
        yield


@contextmanager
def _state_write_guard(path: Path, thread_lock: threading.RLock):
    """Serialize one native-import sidecar across threads and processes."""
    import daecore.memory.native_import as _pkg
    from daecore.daemon.filelock import acquire_held_lock

    with thread_lock:
        lock_path = path.with_suffix('.lock')
        deadline = time.monotonic() + _pkg._CONSENT_LOCK_TIMEOUT_SECONDS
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


def _import_tombstone_path() -> Path:
    import daecore.memory.native_import as _pkg
    return home() / _pkg.IMPORT_TOMBSTONES_FILENAME
