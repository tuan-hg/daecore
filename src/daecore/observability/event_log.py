"""Structured event log writer for Daecore observability.

Appends NDJSON records to per-purpose log files under ~/.daecore/.
All writes go through ``append_with_rotation`` so logs are bounded.

Schema for every event record
------------------------------
  timestamp  ISO-8601 UTC string
  kind       short camel-case event classifier (e.g. "read_audit", "version_mismatch")
  level      "debug" | "info" | "warn" | "error"
  action_hint  optional human-readable next-action string

Additional caller-supplied fields are merged in verbatim.

Log file layout
---------------
  ~/.daecore/mcp_events.jsonl      — MCP tool call audit trail
  ~/.daecore/daemon_events.jsonl   — daemon lifecycle events
  ~/.daecore/reindex_events.jsonl  — index rebuild / live-reindex events

All three are tailed by ``daecore doctor`` with ``level >= "error"`` filtering.
"""
from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

from daecore import exception_text, path_lock, read_posture
from daecore.observability.rotate import append_with_rotation, read_rotated_lines
from daecore.observability.semconv import runtime_issues_for_path
from daecore.relay_support.diagnostics import stderr_note

# Log file names rooted under DAECORE_HOME.
_MCP_EVENTS = "mcp_events.jsonl"
DAEMON_EVENTS_FILENAME = "daemon_events.jsonl"
_REINDEX_EVENTS = "reindex_events.jsonl"

_DEFAULT_MAX_BYTES = 10 * 1024 * 1024  # 10 MiB per log file

# A producer whose event the registry rejects is a bug. One note per log file
# and event name per process makes it visible without repeating on every emit.
_REJECTION_NOTED: set[tuple[str, str]] = set()
_REJECTION_LOCK = threading.Lock()


def _daecore_home() -> Path:
    from daecore.paths import home
    return home()


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")


def _count_fault(kind: str) -> None:
    """Count one rejected event or failed write in health's fault window."""
    from daecore.observability.rolling import FAULTS

    FAULTS.record(kind)


def append_event(
    path: Path,
    kind: str,
    level: str,
    *,
    action_hint: str | None = None,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    lock_timeout_seconds: float = path_lock.DEFAULT_LOCK_TIMEOUT_SECONDS,
    **fields,
) -> bool:
    """Append one structured event record to *path*.

    Parameters
    ----------
    path:
        Destination NDJSON file. Created (with parents) if absent.
    kind:
        Short camel-case classifier — e.g. ``"read_audit"`` or
        ``"version_mismatch"``.
    level:
        Severity string: ``"debug"``, ``"info"``, ``"warn"``, ``"error"``.
    action_hint:
        Optional human-readable guidance surfaced by ``daecore doctor``
        next to the error line — e.g. ``"run daecore refresh to rebuild"``.
    lock_timeout_seconds:
        How long to wait for the log's lock before the row is lost; a
        reply's path passes ``path_lock.SERVING_LOCK_TIMEOUT_SECONDS``.
    **fields:
        Any additional key-value pairs to merge into the record.

    Returns ``True`` when the event was appended. Events targeting a known
    Daecore log file are validated against the semantic-convention registry;
    unknown event names or invalid payloads are dropped with one stderr note
    per log file and event name per process. Each rejected event, and each
    write that fails at any step, counts as one fault; an event withheld on
    purpose does not.
    """
    if read_posture.active():
        return False
    record: dict = {
        "timestamp": _utc_now(),
        "kind": kind,
        "level": level,
    }
    if action_hint is not None:
        record["action_hint"] = action_hint
    record.update(fields)
    issues = runtime_issues_for_path(path, record)
    if issues:
        noted = (path.name, str(kind))
        with _REJECTION_LOCK:
            first = noted not in _REJECTION_NOTED
            _REJECTION_NOTED.add(noted)
        if first:
            stderr_note(f'daecore event_log: dropped a {kind} event for {path.name}: {issues[0].message}',
                        bounded=True)
        _count_fault('event_log:rejected')
        return False
    line = json.dumps(record, default=str) + "\n"
    try:
        from daecore.operations.context import diagnostic_log_write

        with diagnostic_log_write() as allowed:
            if not allowed:
                return False
            append_with_rotation(path, line, max_bytes=max_bytes, lock_timeout_seconds=lock_timeout_seconds)
            if path.name == _MCP_EVENTS and kind in {'read_audit', 'write_audit'}:
                from daecore.observability.usage import record_usage

                record_usage(path.parent, record)
            if path.name == DAEMON_EVENTS_FILENAME and record.get('operation_initiator') == 'cli':
                from daecore.observability.operation_status import record_command_event

                record_command_event(path.parent, record)
    except OSError as exc:
        # Telemetry must not turn a healthy tool call, daemon transition, or
        # connection close into an operational failure. Most callers cannot
        # consume the False return, so stderr keeps the loss operationally
        # visible without changing their control flow.
        stderr_note(
            f'daecore event_log: append failed '
            f'({exception_text.reason(exc)})',
            bounded=True,
        )
        # Whether the row landed is not knowable here: a lock, handle or admission release after
        # the write can fail too, and then the call's usage counts are missing as well.
        _count_fault('event_log:write_failed')
        return False
    return True


def append_mcp_event(kind: str, level: str, *, action_hint: str | None = None, **fields) -> bool:
    """Convenience wrapper that targets ``mcp_events.jsonl``.

    Every row here is written on a tool reply's or the relay's path, so it
    waits for the log's lock only as long as a reply can afford.
    """
    return append_event(_daecore_home() / _MCP_EVENTS, kind, level, action_hint=action_hint,
                        lock_timeout_seconds=path_lock.SERVING_LOCK_TIMEOUT_SECONDS, **fields)


def append_daemon_event(
    kind: str,
    level: str,
    *,
    action_hint: str | None = None,
    lock_timeout_seconds: float = path_lock.DEFAULT_LOCK_TIMEOUT_SECONDS,
    **fields,
) -> bool:
    """Convenience wrapper that targets ``daemon_events.jsonl``."""
    return append_event(_daecore_home() / DAEMON_EVENTS_FILENAME, kind, level, action_hint=action_hint,
                        lock_timeout_seconds=lock_timeout_seconds, **fields)


def append_reindex_event(kind: str, level: str, *, action_hint: str | None = None, **fields) -> bool:
    """Convenience wrapper that targets ``reindex_events.jsonl``."""
    return append_event(_daecore_home() / _REINDEX_EVENTS, kind, level, action_hint=action_hint, **fields)


# MCP client names (as telemetry spells them) of hosts that send their model
# with every tool call.
_MODEL_EVIDENCE_CLIENT_PREFIXES = ("codex",)
# The audit log's most recent rows; writes are a small share of tool calls.
_EVIDENCE_TAIL_LINES = 4_096


def sends_model_evidence(agent_runtime: object) -> bool:
    """Whether a host's calls carry their model, so a write without it is a fault."""
    return isinstance(agent_runtime, str) and agent_runtime.startswith(_MODEL_EVIDENCE_CLIENT_PREFIXES)


def recent_model_evidence(home: Path) -> list[bool]:
    """Whether each recent write from a host that sends its model carried it, oldest first.

    Read from the write audit rows in ``home``'s plaintext event log. Rows
    written before writes recorded their attribution say nothing and are skipped.
    """
    try:
        lines = read_rotated_lines(home / _MCP_EVENTS, tail=_EVIDENCE_TAIL_LINES, errors="replace")
    except OSError:
        return []
    reported: list[bool] = []
    for _path, _number, line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if (isinstance(row, dict) and row.get("kind") == "write_audit"
                and isinstance(row.get("attribution_source"), str)
                and sends_model_evidence(row.get("requester"))):
            reported.append(row["attribution_source"] == "host_reported")
    return reported


__all__ = [
    "append_event",
    "append_mcp_event",
    "append_daemon_event",
    "append_reindex_event",
    "recent_model_evidence",
    "sends_model_evidence",
    "_MCP_EVENTS",
    "DAEMON_EVENTS_FILENAME",
    "_REINDEX_EVENTS",
    "_daecore_home",
]
