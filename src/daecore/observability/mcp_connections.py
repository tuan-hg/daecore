"""Best-effort MCP connection lifecycle tracking.

The append-only ``mcp_events.jsonl`` records every proxy open/close/failure.
``mcp_connections.json`` is a convenience state file for current active
connections plus a small recent history; the event log remains authoritative.
"""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore.observability.event_log import append_mcp_event
from daecore.paths import home

_STATE_FILE = 'mcp_connections.json'
_RECENT_LIMIT = 100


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
    _mutate_state(lambda state: state.setdefault('active', {}).__setitem__(connection_id, row))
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


def read_state() -> dict[str, Any]:
    """Read the best-effort connection state file."""
    return _normalise_state(_read_json(state_path()))


def _mutate_state(mutator) -> None:
    path = state_path()
    state = _normalise_state(_read_json(path))
    mutator(state)
    _write_json(path, state)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')
        tmp.replace(path)
    except OSError:
        pass


def _normalise_state(raw: dict[str, Any]) -> dict[str, Any]:
    active = raw.get('active')
    recent = raw.get('recent')
    return {
        'active': active if isinstance(active, dict) else {},
        'recent': recent if isinstance(recent, list) else [],
    }


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec='seconds')


__all__ = [
    'read_state',
    'record_connection_closed',
    'record_connection_opened',
    'state_path',
]
