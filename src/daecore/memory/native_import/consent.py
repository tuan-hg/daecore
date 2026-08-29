"""Native-import consent state.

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
