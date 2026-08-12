"""Event-log error surfacing and MCP rate-limit anomaly checks.

Reads the rotated ``mcp_events`` / ``daemon_events`` / ``reindex_events``
logs and surfaces only currently-actionable errors under the latching /
transient suppression policy documented on :data:`_LATCHING_RECOVERY`.

The MCP traffic composite parses one bounded event tail and derives both rate
signals from that same immutable window.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime

from daecore import envconf
from daecore.doctor.checks._common import (
    DoctorFinding,
    _is_current_actionable_event,
    _parse_event_datetime,
    _path_mtime_utc,
    doctor_status_rank,
)
from daecore.paths import home

# Error-event suppression policy for default ``daecore doctor`` output.
#
# Latching faults fire once and never re-emit on their own (the watcher thread
# dies and stays dead; an explicit update fails and the daemon stays on the
# old version). An unresolved one therefore means "still broken" and must stay
# visible until a matching recovery event proves it resolved — with no age
# cutoff. Recovery is matched within the same log by append order: a recovery
# counts only when it follows the error, so a re-failure after a recovery
# (error -> recovery -> error) stays visible.
#
# Transient faults re-emit while the condition persists, so the most recent one
# always lands inside the recency window when the problem is ongoing; an old
# isolated one is genuinely past and ages out. Unrecognised error kinds stay
# visible (fail toward over-surfacing) so a newly added latching fault is never
# silently aged out before it is classified here.
_LATCHING_RECOVERY: dict[str, frozenset[str]] = {
    'watcher_failed': frozenset({'watcher_started'}),
}
_RECOVERY_KINDS: frozenset[str] = frozenset(
    kind for kinds in _LATCHING_RECOVERY.values() for kind in kinds
)
# Substring pre-filter for the full-log latching scan: only JSON-parse lines
# that could carry a latching error or its recovery, so scanning a high-volume
# log in full stays cheap.
_LATCHING_SCAN_TOKENS: tuple[str, ...] = tuple(set(_LATCHING_RECOVERY) | _RECOVERY_KINDS)
_TRANSIENT_ERROR_KINDS: frozenset[str] = frozenset({
    'mcp_tool_timed_out',
    'mcp_tool_timeout_hard_exit',
    'mcp_tool_config_error',
    'mcp_tool_busy',
    'mcp_connection_failed',
    'operation.failed',
    'error',  # per-file reindex failure: re-fires on the next edit of the file
})
_TELEMETRY_ONLY_KINDS: frozenset[str] = frozenset({
    # A relay records this while intentionally replacing an old MCP session.
    # The row may carry warn-level detail about the transport that ended, but
    # it does not prove the reconnect failed.  Connection continuity belongs
    # to live/status telemetry until a recovery-aware SLO owns that verdict.
    'mcp_connection_closed',
})


def _is_error_row(row: dict) -> bool:
    """True for an event-log row representing an error.

    Matches an explicit ``level == "error"`` or a bare ``error`` field — the
    reindex/watcher events carry the message there without a ``level``.
    """
    return str(row.get('level', '')).lower() == 'error' or 'error' in row


def _event_log_errors(n_lines: int = 500) -> list[dict]:
    """Return currently-actionable error records from the three event logs.

    Scans ``mcp_events.jsonl``, ``daemon_events.jsonl``, and
    ``reindex_events.jsonl``. Latching faults are resolved against the FULL log
    (they fire once and never re-emit, so an unresolved one must stay visible
    even when it sits beyond the tail window). Transient and unrecognised errors
    are taken from the last ``n_lines`` only — they re-fire while live, so recency
    captures them and the tail keeps high-volume logs cheap. See the
    suppression-policy note above. Raw logs retain full history for manual audit.
    """
    try:
        from daecore.observability.event_log import _DAEMON_EVENTS, _MCP_EVENTS, _REINDEX_EVENTS
    except ImportError:
        _MCP_EVENTS = 'mcp_events.jsonl'
        _DAEMON_EVENTS = 'daemon_events.jsonl'
        _REINDEX_EVENTS = 'reindex_events.jsonl'
    root = home()
    now = datetime.now(UTC)
    results: list[dict] = []
    from daecore.observability.rotate import read_rotated_lines, rotated_log_paths

    for fname in (_MCP_EVENTS, _DAEMON_EVENTS, _REINDEX_EVENTS):
        path = root / fname
        if not rotated_log_paths(path):
            continue
        try:
            rows = read_rotated_lines(path, errors='replace')
        except OSError:
            continue
        lines = [raw for _segment, _line_number, raw in rows]
        file_mtime = max(
            (
                mtime
                for mtime in (_path_mtime_utc(segment) for segment, _n, _raw in rows)
                if mtime is not None
            ),
            default=None,
        )
        results.extend(_unresolved_latching(lines, fname, file_mtime))
        tail = [
            (raw, _path_mtime_utc(segment))
            for segment, _line_number, raw in rows[-n_lines:]
        ]
        results.extend(_unresolved_transient(tail, fname, now=now))
    return results


def _unresolved_latching(lines: list[str], fname: str, file_mtime: datetime | None) -> list[dict]:
    """Latching faults from the FULL log, kept until a later recovery clears them.

    A latching fault (watcher death, failed explicit update) fires once and
    never re-emits, so its record can sit arbitrarily far back; truncating to the
    tail before resolving latch state would drop a still-unresolved fault and
    report a false OK. The substring pre-filter keeps the full scan from
    JSON-parsing every line of a high-volume log. Recovery is matched by append
    order, so a re-failure after a recovery stays visible. Only the latest error
    per kind is surfaced — one signal per ongoing condition.
    """
    last_error: dict[str, tuple[int, dict]] = {}
    last_recovery_index: dict[str, int] = {}
    for index, raw in enumerate(lines):
        if not any(token in raw for token in _LATCHING_SCAN_TOKENS):
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        kind = row.get('kind')
        if not isinstance(kind, str):
            continue
        if kind in _LATCHING_RECOVERY:
            row['_file'] = fname
            if file_mtime is not None:
                row['_file_mtime'] = file_mtime
            last_error[kind] = (index, row)
        elif kind in _RECOVERY_KINDS:
            last_recovery_index[kind] = index
    unresolved: list[dict] = []
    for kind, (err_index, row) in last_error.items():
        recovered = any(
            last_recovery_index.get(recovery, -1) > err_index
            for recovery in _LATCHING_RECOVERY[kind]
        )
        if not recovered:
            unresolved.append(row)
    return unresolved


def _unresolved_transient(
    lines: list[tuple[str, datetime | None]], fname: str, *, now: datetime,
) -> list[dict]:
    """Transient + unrecognised error rows from the tail window.

    Latching kinds are handled by :func:`_unresolved_latching` (full-log) and are
    skipped here to avoid double-reporting. Transient kinds are kept only inside
    the recency window; unrecognised error kinds always stay visible.
    """
    unresolved: list[dict] = []
    for raw, file_mtime in lines:
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict) or not _is_error_row(row):
            continue
        kind = row.get('kind') if isinstance(row.get('kind'), str) else None
        if kind == 'operation.failed' and row.get('error_type') == 'SystemExit':
            # Argparse help/usage exits are command outcomes, not evidence that
            # the installed system is unhealthy. Older runtimes traced both as
            # failures and did not record the exit code, so suppress the class.
            continue
        if kind in _TELEMETRY_ONLY_KINDS:
            continue
        if kind in _LATCHING_RECOVERY:
            continue
        row['_file'] = fname
        if file_mtime is not None:
            row['_file_mtime'] = file_mtime
        if kind in _TRANSIENT_ERROR_KINDS:
            if _is_current_actionable_event(row, now=now):
                unresolved.append(row)
        else:
            unresolved.append(row)
    return unresolved


def _check_event_log_errors() -> DoctorFinding:
    """Healthy-silent event-log error check.

    Tails the three Daecore event logs and surfaces only errors that are still
    actionable: unresolved latching faults (kept until a recovery event) and
    recent transient faults. When none remain, returns OK with a minimal
    message (healthy = silent). Surfaced errors include their ``action_hint``
    when present. See ``_event_log_errors`` for the suppression policy.
    """
    errors = _event_log_errors()
    if not errors:
        return DoctorFinding('event-log-errors', 'OK', 'no errors currently in event logs')
    # Compact summary: three samples inline; the remainder count reflects
    # exactly what is NOT shown, and the fuller list (capped at 10) rides on
    # `detail` for --verbose / --json.
    lines = []
    for rec in errors[:10]:
        kind = rec.get('kind', '?')
        ts = rec.get('timestamp') or rec.get('ts', '?')
        hint = rec.get('action_hint', '')
        msg = f"[{ts}] {kind}"
        if kind == 'operation.failed':
            operation = rec.get('operation_type')
            error_type = rec.get('error_type')
            if operation or error_type:
                msg += (
                    f" — {operation or 'unknown operation'}"
                    f" ({error_type or 'unknown error'})"
                )
        if hint:
            msg += f" — {hint}"
        lines.append(msg)
    total = len(errors)
    inline = lines[:3]
    tail = f" (+{total - len(inline)} more)" if total > len(inline) else ""
    detail = None
    if total > len(inline):
        detail = '; '.join(lines)
        if total > len(lines):
            detail += f' (+{total - len(lines)} more)'
    return DoctorFinding(
        'event-log-errors',
        'WARN',
        f"{total} error event(s){tail}: {'; '.join(inline)}",
        detail=detail,
    )


@dataclass(frozen=True, slots=True)
class _McpTrafficSnapshot:
    log_exists: bool
    rows: tuple[dict, ...] = ()
    read_error: OSError | None = None


def _capture_mcp_traffic_snapshot(n_lines: int = 1000) -> _McpTrafficSnapshot:
    """Read and parse one current MCP event window for both traffic arms."""
    try:
        from daecore.observability.event_log import _MCP_EVENTS
    except ImportError:
        _MCP_EVENTS = 'mcp_events.jsonl'

    path = home() / _MCP_EVENTS
    from daecore.observability.rotate import read_rotated_lines, rotated_log_paths

    if not rotated_log_paths(path):
        return _McpTrafficSnapshot(log_exists=False)

    try:
        lines = read_rotated_lines(path, tail=n_lines, errors='replace')
    except OSError as exc:
        return _McpTrafficSnapshot(log_exists=True, read_error=exc)

    now = datetime.now(UTC)
    current: list[dict] = []
    for segment, _line_number, line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        kind = obj.get('kind')
        if kind not in {'read_audit', 'rate_limited'}:
            continue
        file_mtime = _path_mtime_utc(segment)
        if file_mtime is not None:
            obj['_file_mtime'] = file_mtime
        if not _is_current_actionable_event(obj, now=now):
            continue
        current.append(obj)
    return _McpTrafficSnapshot(log_exists=True, rows=tuple(current))


def _mcp_rate_limit_finding(snapshot: _McpTrafficSnapshot) -> DoctorFinding:
    """Warn when over-cap MCP events exceed 5% of current audited calls."""
    if snapshot.read_error is not None:
        return DoctorFinding(
            'mcp-traffic', 'SKIP',
            f'could not read mcp_events.jsonl: {snapshot.read_error}',
        )
    if not snapshot.log_exists:
        return DoctorFinding('mcp-traffic', 'OK', 'no mcp_events.jsonl')

    total = len(snapshot.rows)
    rate_limited = sum(1 for row in snapshot.rows if row.get('kind') == 'rate_limited')

    if total == 0:
        return DoctorFinding('mcp-traffic', 'OK', 'no current MCP read/rate-limit events')
    ratio = rate_limited / total
    if ratio > 0.05:
        cap = envconf.get('DAECORE_MCP_RATE_LIMIT_PER_MIN')
        return DoctorFinding(
            'mcp-traffic',
            'WARN',
            f'mcp_rate_limit_rate_anomaly: {rate_limited}/{total} recent MCP '
            f'events were rate_limited ({ratio:.1%}; threshold=5%). '
            'Possible runaway agent loop or a cap that is too low for the '
            f'current workload. Current cap={cap}/min; inspect '
            'mcp_events.jsonl, stop the retrying client, or tune '
            'DAECORE_MCP_RATE_LIMIT_PER_MIN.',
        )
    return DoctorFinding(
        'mcp-traffic',
        'OK',
        f'rate_limited events: {rate_limited}/{total} ({ratio:.1%})',
    )


def _read_audit_rate_finding(snapshot: _McpTrafficSnapshot) -> DoctorFinding:
    """Surface a per-minute read-audit bucket above 100 current calls."""
    if snapshot.read_error is not None:
        return DoctorFinding(
            'mcp-traffic', 'SKIP',
            f'could not read mcp_events.jsonl: {snapshot.read_error}',
        )
    if not snapshot.log_exists:
        return DoctorFinding('mcp-traffic', 'OK', 'no mcp_events.jsonl')

    buckets: dict[str, int] = {}
    for row in snapshot.rows:
        if row.get('kind') != 'read_audit':
            continue
        timestamp = row.get('timestamp', '')
        minute = _parse_event_datetime(timestamp)
        key = minute.strftime('%Y-%m-%dT%H:%M') if minute else 'unknown'
        buckets[key] = buckets.get(key, 0) + 1

    if not buckets:
        return DoctorFinding('mcp-traffic', 'OK', 'no current read_audit events')
    max_per_min = max(buckets.values())
    if max_per_min > 100:
        return DoctorFinding(
            'mcp-traffic',
            'INFO',
            f'read_audit_rate_anomaly: {max_per_min} read_audit calls in one minute '
            '(threshold=100). Possible agent loop or misconfigured recall.',
        )
    return DoctorFinding('mcp-traffic', 'OK', f'max read_audit rate: {max_per_min}/min')

def _check_mcp_traffic() -> DoctorFinding:
    """Limiter pressure and read-audit volume from one MCP event tail.

    Both facts come from the same ``mcp_events.jsonl`` window — the share of
    audited calls the rate limiter refused, and the per-minute read-audit
    peak — so one row carries them. The worst probe status wins; INFO
    (audit volume) never outranks WARN (limiter pressure).
    """
    snapshot = _capture_mcp_traffic_snapshot()
    limiter = _mcp_rate_limit_finding(snapshot)
    audit = _read_audit_rate_finding(snapshot)
    arms = (limiter, audit)
    worst = max(arms, key=lambda f: doctor_status_rank(f.status))
    if doctor_status_rank(worst.status) >= doctor_status_rank('INFO'):
        parts = [
            finding.message
            for finding in arms
            if doctor_status_rank(finding.status) >= doctor_status_rank('INFO')
        ]
        return DoctorFinding('mcp-traffic', worst.status, '; '.join(parts))
    if worst.status == 'SKIP':
        return DoctorFinding('mcp-traffic', 'SKIP', limiter.message)
    ok_source = limiter if limiter.status == 'OK' else audit
    return DoctorFinding('mcp-traffic', 'OK', ok_source.message)
