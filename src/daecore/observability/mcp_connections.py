"""Best-effort MCP connection lifecycle tracking.

The append-only ``mcp_events.jsonl`` records every proxy open/close/failure.
``mcp_connections.json`` is a convenience state file for current active
connections plus a small recent history; the event log remains authoritative.
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from daecore.observability.event_log import append_mcp_event
from daecore.observability.rotate import serialized_path
from daecore.paths import home

_STATE_FILE = 'mcp_connections.json'
_RECENT_LIMIT = 100


class ContinuityKind(str, Enum):
    """Source-level MCP continuity facts."""

    DETACHED = 'detached'
    OUTAGE = 'outage'
    PLANNED = 'planned'
    RECOVERED = 'recovered'


def state_path() -> Path:
    """Return the connection state-file path under DAECORE_HOME."""
    return home() / _STATE_FILE


def record_connection_opened(
    connection_id: str,
    *,
    url: str,
    launcher_pid: int | None = None,
) -> None:
    """Record one launcher proxy connection becoming active."""
    opened_at = _utc_now()
    pid = launcher_pid if launcher_pid is not None else os.getpid()
    row = {
        'connection_id': connection_id,
        'url': url,
        'launcher_pid': pid,
        'opened_at': opened_at,
    }

    def _update(state: dict[str, Any]) -> None:
        _prune_dead_active(state, closed_at=opened_at)
        state.setdefault('active', {})[connection_id] = row

    _mutate_state(_update)
    append_mcp_event(
        'mcp_connection_opened',
        'info',
        connection_id=connection_id,
        url=url,
        launcher_pid=pid,
    )


def record_connection_closed(
    connection_id: str,
    *,
    reason: str,
    level: str = 'info',
    error: str | None = None,
    duration_ms: float | None = None,
) -> None:
    """Record one launcher proxy connection closing or failing."""
    closed_at = _utc_now()

    def _update(state: dict[str, Any]) -> None:
        active = state.setdefault('active', {})
        row = active.pop(connection_id, {'connection_id': connection_id})
        row.update({
            'closed_at': closed_at,
            'reason': reason,
            'level': level,
        })
        if error is not None:
            row['error'] = error
        if duration_ms is not None:
            row['duration_ms'] = round(duration_ms, 1)
        recent = state.setdefault('recent', [])
        recent.append(row)
        del recent[:-_RECENT_LIMIT]

    _mutate_state(_update)
    kind = 'mcp_connection_failed' if level == 'error' else 'mcp_connection_closed'
    fields: dict[str, Any] = {
        'connection_id': connection_id,
        'reason': reason,
    }
    if error is not None:
        fields['error'] = error
    if duration_ms is not None:
        fields['duration_ms'] = round(duration_ms, 1)
    append_mcp_event(kind, level, **fields)


def record_continuity_event(
    kind: ContinuityKind,
    *,
    correlation_id: str | None = None,
    maintenance_correlation_id: str | None = None,
    reason: str | None = None,
) -> bool:
    """Append one explicitly correlated MCP continuity fact.

    Connection lifecycle rows remain verbose telemetry. These narrower rows
    carry the minimum lineage needed to distinguish a normal host detach from
    a planned stop, an outage episode, and its recovery.
    """
    if not isinstance(kind, ContinuityKind):
        raise TypeError('continuity kind must be a ContinuityKind')
    if correlation_id is not None and not correlation_id.strip():
        raise ValueError('continuity correlation must be non-empty')
    if maintenance_correlation_id is not None and not maintenance_correlation_id.strip():
        raise ValueError('maintenance correlation must be non-empty')
    if reason is not None and not reason.strip():
        raise ValueError('continuity reason must be non-empty')

    if kind is ContinuityKind.DETACHED:
        if maintenance_correlation_id is not None or reason is not None:
            raise ValueError('detach accepts only an optional continuity correlation')
    elif kind is ContinuityKind.RECOVERED:
        if correlation_id is None:
            raise ValueError('recovery requires a continuity correlation')
        if maintenance_correlation_id is not None or reason is not None:
            raise ValueError('recovery accepts only a continuity correlation')
    elif kind is ContinuityKind.OUTAGE:
        if correlation_id is None or reason is None:
            raise ValueError('outage requires a continuity correlation and reason')
        if maintenance_correlation_id is not None:
            raise ValueError('outage cannot carry a maintenance correlation')
    elif kind is ContinuityKind.PLANNED:
        if correlation_id is None or reason is None:
            raise ValueError('planned close requires a continuity correlation and reason')
        if maintenance_correlation_id is None:
            raise ValueError('planned close requires a maintenance correlation')

    fields: dict[str, str] = {}
    if correlation_id is not None:
        fields['correlation_id'] = correlation_id
    if maintenance_correlation_id is not None:
        fields['maintenance_correlation_id'] = maintenance_correlation_id
    if reason is not None:
        fields['reason'] = reason
    return append_mcp_event(f'mcp_continuity.{kind.value}', 'info', **fields)


def read_state() -> dict[str, Any]:
    """Read the best-effort connection state file."""
    path = state_path()
    if not path.exists():
        return _normalise_state({})
    try:
        with serialized_path(path):
            state = _normalise_state(_read_json(path))
            if _prune_dead_active(state):
                _write_json(path, state)
            return state
    except OSError:
        return _normalise_state(_read_json(path))


def _mutate_state(mutator) -> None:
    path = state_path()
    try:
        with serialized_path(path):
            state = _normalise_state(_read_json(path))
            mutator(state)
            _write_json(path, state)
    except OSError:
        pass


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f'.{path.name}-',
            suffix='.tmp',
            dir=str(path.parent),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        tmp_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding='utf-8',
        )
        os.replace(tmp_path, path)
    except OSError:
        pass
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _normalise_state(raw: dict[str, Any]) -> dict[str, Any]:
    active = raw.get('active')
    recent = raw.get('recent')
    return {
        'active': active if isinstance(active, dict) else {},
        'recent': recent if isinstance(recent, list) else [],
    }


def _prune_dead_active(state: dict[str, Any], *, closed_at: str | None = None) -> bool:
    """Move active rows whose launcher PID no longer exists into recent."""
    active = state.setdefault('active', {})
    recent = state.setdefault('recent', [])
    if not isinstance(active, dict) or not isinstance(recent, list):
        return False
    closed = closed_at or _utc_now()
    changed = False
    for connection_id, row in list(active.items()):
        if not isinstance(row, dict):
            active.pop(connection_id, None)
            changed = True
            continue
        pid = row.get('launcher_pid')
        if not isinstance(pid, int) or pid <= 0:
            continue
        if _pid_alive(pid):
            continue
        closed_row = dict(row)
        closed_row.setdefault('connection_id', connection_id)
        closed_row.update({
            'closed_at': closed,
            'reason': 'launcher_pid_dead',
            'level': 'warn',
        })
        active.pop(connection_id, None)
        recent.append(closed_row)
        changed = True
    if changed:
        del recent[:-_RECENT_LIMIT]
    return changed


def _pid_alive(pid: int) -> bool:
    if os.name == 'nt':
        return _pid_alive_windows(pid)
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _pid_alive_windows(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    open_process = kernel32.OpenProcess
    open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    open_process.restype = wintypes.HANDLE
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL

    process_query_limited_information = 0x1000
    handle = open_process(process_query_limited_information, False, pid)
    if not handle:
        return False
    try:
        query_full_process_image_name = kernel32.QueryFullProcessImageNameW
        query_full_process_image_name.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        query_full_process_image_name.restype = wintypes.BOOL
        size = wintypes.DWORD(32768)
        buffer = ctypes.create_unicode_buffer(size.value)
        if not query_full_process_image_name(handle, 0, buffer, ctypes.byref(size)):
            return False
        image_name = Path(buffer.value).name.lower()
        return image_name in {'daecore-mcp.exe', 'daecore.exe', 'python.exe', 'pythonw.exe'}
    finally:
        close_handle(handle)


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec='seconds')


__all__ = [
    'ContinuityKind',
    'read_state',
    'record_connection_closed',
    'record_connection_opened',
    'record_continuity_event',
    'state_path',
]
