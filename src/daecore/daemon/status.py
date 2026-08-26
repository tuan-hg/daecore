"""Daemon operational snapshot for ``daecore status --live``.

Reads the daemon's HTTP `/health` endpoint when it is reachable and
falls back to on-disk artifacts the daemon maintains during its
lifecycle — pidfile (`~/.daecore/daemon.pid`), heartbeat
(`daemon.last_seen`), update/event logs, and MCP connection telemetry.

Three layers stay separate so each is unit-testable:

  - ``build_snapshot``   — pure dict; no Rich, no HTTP
  - ``render_snapshot``  — Rich Table from the dict
  - ``run_live``         — Rich Live loop (top-level CLI entry)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from daecore.term import format_duration_ms_with_seconds

HEARTBEAT_FRESH_SEC: float = 300.0
"""Heartbeat-staleness threshold.  Daemon writes ``daemon.last_seen``
every 60 s; older than 5 × that suggests the daemon died and the file
is a stale tombstone."""

_EVENT_LOGS: tuple[str, ...] = (
    'mcp_events.jsonl',
    'daemon_events.jsonl',
    'reindex_events.jsonl',
)

_LEVEL_RANK: dict[str, int] = {
    'debug': 0,
    'info': 1,
    'warn': 2,
    'error': 3,
}


def default_daecore_home() -> Path:
    from daecore.paths import home
    return home()


def build_snapshot(*, daecore_home: Path | None = None, now: float | None = None) -> dict:
    """Compose the live snapshot dict from on-disk artifacts.

    Returns a dict with the documented fields even when artifacts are
    absent — the caller renders missing values as placeholders rather
    than handling each absence inline.
    """
    home = daecore_home if daecore_home is not None else default_daecore_home()
    now = now if now is not None else time.time()
    pid_data = _read_pidfile(home)
    last_seen = _read_last_seen(home)
    last_update = _read_last_update(home)
    mcp_connections = _read_mcp_connections(home)
    event_summary = _read_event_summary(home)
    from daecore.daemon.maintenance.status import read_maintenance_status

    maintenance = read_maintenance_status().as_dict()

    pid = pid_data.get('pid') if pid_data else None
    started_at = pid_data.get('started_at') if pid_data else None
    version = pid_data.get('version') if pid_data else None
    host = pid_data.get('host') if pid_data else None
    port = pid_data.get('port') if pid_data else None
    runtime_fingerprint = pid_data.get('runtime_fingerprint') if pid_data else None
    in_flight = None
    drain_state = None
    last_index_duration_ms = None
    health = None
    health_error = None
    models_warm = None
    model_residency = None
    accelerator = None
    execution_profile = None
    attachments = None
    readiness = None
    locked = None
    live_updates = None

    uptime_sec: float | None = None
    started_at_value = _coerce_float(started_at)
    if started_at_value is not None:
        started_at = started_at_value
        uptime_sec = max(0.0, now - started_at_value)

    heartbeat_age_sec: float | None = None
    alive = False
    if last_seen is not None:
        heartbeat_age_sec = max(0.0, now - float(last_seen))
        # Liveness: pidfile present + heartbeat fresh enough.  Pidfile-
        # alone is unreliable (daemon may have crashed without cleanup).
        alive = pid_data is not None and heartbeat_age_sec < HEARTBEAT_FRESH_SEC

    if host is not None and port is not None:
        try:
            health = _fetch_health(str(host), int(port))
        except Exception as exc:  # noqa: BLE001 — status must not crash when daemon is down.
            health_error = f'{type(exc).__name__}: {exc}'

    if isinstance(health, dict):
        from daecore.scripts.mcp_launcher import health_identifies_daecore

        raw_health_pid = health.get('pid')
        expected_pid = (
            pid
            if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0
            else None
        )
        if (
            not health_identifies_daecore(health)
            or (
                expected_pid is not None
                and raw_health_pid != expected_pid
            )
        ):
            health_error = (
                'endpoint did not identify the same Daecore process as '
                'the local pidfile'
            )
            # A fresh heartbeat is only fallback evidence when the endpoint
            # cannot be reached. A live response that contradicts the
            # pidfile is stronger negative evidence and must not leave the
            # disk fallback reporting this daemon as alive.
            alive = False
            health = None

    if isinstance(health, dict):
        alive = True
        version = health.get('version') or version
        runtime_fingerprint = health.get('runtime_fingerprint') or runtime_fingerprint
        health_started_at = _coerce_float(health.get('started_at'))
        if health_started_at is not None:
            started_at = health_started_at
        uptime_sec = _coerce_float(health.get('uptime_sec'))
        if uptime_sec is None and started_at is not None:
            uptime_sec = max(0.0, now - started_at)
        in_flight = health.get('in_flight')
        drain = health.get('drain')
        if isinstance(drain, dict):
            drain_state = drain.get('state')
        last_index_duration_ms = health.get('last_index_duration_ms')
        if isinstance(health.get('last_update'), dict):
            last_update = health['last_update']
        # Visibility fields — present in daemon builds that support them.
        _models_warm_raw = health.get('models_warm')
        if _models_warm_raw is not None:
            models_warm = bool(_models_warm_raw)
        # Component residency booleans (explanatory only; never a capacity
        # signal). ``searcher`` is retained as the recall-readiness component;
        # the human model count uses embedder/reranker/write-classifier only.
        # Absent on daemons that predate the field → stays None.
        _mr_raw = health.get('model_residency')
        if isinstance(_mr_raw, dict):
            model_residency = {
                'embedder': bool(_mr_raw.get('embedder')),
                'reranker': bool(_mr_raw.get('reranker')),
                'searcher': bool(_mr_raw.get('searcher')),
                'write_classifier': bool(_mr_raw.get('write_classifier')),
            }
        _accel_raw = health.get('accelerator')
        if isinstance(_accel_raw, dict):
            accelerator = _accel_raw
        _profile_raw = health.get('execution_profile')
        if isinstance(_profile_raw, dict):
            execution_profile = _profile_raw
        _attachments_raw = health.get('attachments')
        if isinstance(_attachments_raw, dict):
            attachments = _attachments_raw
        _readiness_raw = health.get('readiness')
        if isinstance(_readiness_raw, dict):
            readiness = _readiness_raw
        _locked_raw = health.get('locked')
        if isinstance(_locked_raw, dict):
            locked = _locked_raw
        _live_updates_raw = health.get('live_updates')
        if isinstance(_live_updates_raw, dict):
            live_updates = _live_updates_raw

    if execution_profile is None:
        # The daemon is down or predates the field: the persisted record is
        # still the authority and status must keep showing it (without any
        # live breaker state, which only the serving process knows).
        try:
            from daecore.inference.profile import status_snapshot

            execution_profile = status_snapshot(home, include_live=False)
        except Exception:  # noqa: BLE001 — status must not crash on state faults
            execution_profile = None

    return {
        'version': version,
        'runtime_fingerprint': runtime_fingerprint,
        'pid': pid,
        'host': host,
        'port': port,
        'alive': alive,
        'started_at': started_at,
        'uptime_sec': uptime_sec,
        'in_flight': in_flight,
        'drain_state': drain_state,
        'last_index_duration_ms': last_index_duration_ms,
        'last_seen': last_seen,
        'heartbeat_age_sec': heartbeat_age_sec,
        'health_error': health_error,
        'last_update': last_update,
        'mcp_connections': mcp_connections,
        'event_summary': event_summary,
        'daecore_home': str(home),
        'models_warm': models_warm,
        'model_residency': model_residency,
        'accelerator': accelerator,
        'execution_profile': execution_profile,
        'attachments': attachments,
        'readiness': readiness,
        'locked': locked,
        'live_updates': live_updates,
        'maintenance': maintenance,
    }


def _fetch_health(host: str, port: int) -> dict | None:
    from urllib.request import Request, urlopen

    from daecore._http_endpoint import http_url

    request = Request(http_url(host, port, '/health'), method='GET')
    with urlopen(request, timeout=1.0) as response:  # noqa: S310 - localhost daemon.
        payload = json.loads(response.read(65536).decode('utf-8'))
    return payload if isinstance(payload, dict) else None


def _read_pidfile(home: Path) -> dict | None:
    # One schema-aware parser: every classified shape (schema-2, pre-schema
    # dict, legacy bare integer) yields a fields dict; refused shapes are
    # None.
    from daecore.daemon.pidfile import read_pidfile

    try:
        record = read_pidfile(home / 'daemon.pid')
    except OSError:
        return None
    return None if record is None else dict(record.fields)


def _read_last_seen(home: Path) -> float | None:
    path = home / 'daemon.last_seen'
    try:
        text = path.read_text(encoding='utf-8').strip()
    except (FileNotFoundError, OSError):
        return None
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _read_last_update(home: Path) -> dict | None:
    path = home / 'daemon_events.jsonl'
    from daecore.observability.rotate import read_rotated_lines

    try:
        rows = read_rotated_lines(path)
    except OSError:
        return None
    last: dict | None = None
    for _segment, _line_number, raw in rows:
        line = raw.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and str(record.get('kind', '')).startswith('update.'):
            last = record
    return last


def _read_mcp_connections(home: Path) -> dict:
    data = _read_json_dict(home / 'mcp_connections.json')
    active_raw = data.get('active')
    recent_raw = data.get('recent')
    active_map = active_raw if isinstance(active_raw, dict) else {}
    recent_rows = [row for row in recent_raw if isinstance(row, dict)] if isinstance(recent_raw, list) else []

    active_rows = []
    for connection_id, row in active_map.items():
        if isinstance(row, dict):
            item = dict(row)
            item.setdefault('connection_id', str(connection_id))
        else:
            item = {'connection_id': str(connection_id)}
        active_rows.append(item)
    active_rows.sort(key=lambda item: str(item.get('opened_at') or item.get('connection_id') or ''))

    recent_failures = sum(
        1 for row in recent_rows
        if row.get('level') == 'error' or 'fail' in str(row.get('reason', '')).lower()
    )
    return {
        'active_count': len(active_rows),
        'recent_count': len(recent_rows),
        'recent_failures': recent_failures,
        'active': active_rows,
        'recent': recent_rows[-10:],
    }


def _read_event_summary(home: Path, *, limit: int = 5) -> list[dict]:
    records: list[dict] = []
    warn_rank = _LEVEL_RANK['warn']
    for fname in _EVENT_LOGS:
        for record in _read_jsonl_tail(home / fname, n=250):
            level = str(record.get('level') or 'debug')
            if _LEVEL_RANK.get(level, 0) < warn_rank:
                continue
            row = {
                'source': fname,
                'timestamp': record.get('timestamp') or record.get('ts'),
                'kind': record.get('kind', '?'),
                'level': level,
            }
            if record.get('action_hint'):
                row['action_hint'] = record.get('action_hint')
            records.append(row)
    records.sort(key=lambda item: str(item.get('timestamp') or ''))
    return records[-limit:]


def _read_jsonl_tail(path: Path, *, n: int) -> list[dict]:
    from daecore.observability.rotate import read_rotated_lines

    try:
        lines = read_rotated_lines(path, tail=n, errors='replace')
    except OSError:
        return []
    rows: list[dict] = []
    for _segment, _line_number, raw in lines:
        line = raw.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            rows.append(record)
    return rows


def _read_json_dict(path: Path) -> dict:
    try:
        text = path.read_text(encoding='utf-8')
    except (FileNotFoundError, OSError):
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def render_snapshot(snapshot: dict) -> Any:
    """Build a Rich Table from a snapshot dict.

    Returns the Rich Table object; the caller decides whether to print
    it once or feed it into ``rich.live.Live`` for refresh.
    """
    from daecore import term

    alive = snapshot.get('alive')
    alive_label = '[green]alive[/green]' if alive else '[red]down[/red]'
    rows = [
        ('state', alive_label),
        ('version', _fmt_str(snapshot.get('version'))),
        ('runtime fingerprint', _fmt_str(snapshot.get('runtime_fingerprint'))),
        ('pid', _fmt_int(snapshot.get('pid'))),
        ('bind', _fmt_bind(snapshot.get('host'), snapshot.get('port'))),
        ('uptime', _fmt_duration(snapshot.get('uptime_sec'))),
        ('heartbeat age', _fmt_duration(snapshot.get('heartbeat_age_sec'))),
        ('in-flight', _fmt_int(snapshot.get('in_flight'))),
        ('drain', _fmt_str(snapshot.get('drain_state'))),
        ('last index duration', _fmt_duration_ms(snapshot.get('last_index_duration_ms'))),
    ]

    _mw = snapshot.get('models_warm')
    rows.append(('recall path', 'ready' if _mw else ('cold' if _mw is not None else '-')))
    rows.append(('readiness', _fmt_readiness(snapshot.get('readiness'))))
    rows.append(('model residency', _fmt_model_residency(snapshot.get('model_residency'))))
    rows.append(('accelerator', _fmt_accelerator(snapshot.get('accelerator'))))
    rows.append((
        'execution profile',
        _fmt_execution_profile(snapshot.get('execution_profile')),
    ))
    rows.append(('attachments', _fmt_attachments(snapshot.get('attachments'))))
    rows.append(('lifetime', _fmt_lifetime(snapshot.get('attachments'))))
    locked = snapshot.get('locked')
    if isinstance(locked, dict) and locked.get('active'):
        rows.append((
            'store',
            '[red]locked[/red] — master key unavailable; run `daecore doctor`',
        ))

    health_error = snapshot.get('health_error')
    if health_error:
        rows.append(('health', f'[yellow]{term.escape_markup(health_error)}[/yellow]'))

    update = snapshot.get('last_update') or {}
    rows.append(('last update', _fmt_update(update)))

    rows.append(('mcp clients', _fmt_mcp_connections(snapshot.get('mcp_connections'))))
    rows.append(('recent events', _fmt_event_summary(snapshot.get('event_summary'))))

    maintenance = snapshot.get('maintenance')
    if isinstance(maintenance, dict) and maintenance.get('active'):
        rows.append(('maintenance', _fmt_maintenance(maintenance)))

    rows.append(('daecore_home', _fmt_str(snapshot.get('daecore_home'))))
    return term.rich_table(
        title='daecore status',
        columns=(
            ('Field', {'style': 'cyan', 'no_wrap': True}),
            ('Value', {}),
        ),
        rows=rows,
    )


def _fmt_str(value: Any) -> str:
    return str(value) if value is not None else '—'


def _fmt_readiness(block: Any) -> str:
    """Readiness boundary: phase and posture, or the failure and its repair.

    A terminal ``failed`` readiness refuses every recall, so the row must
    carry the exact repair command — without it the operator's only path to
    the repair string is the raw ``/health`` endpoint.
    """
    if not isinstance(block, dict):
        return '—'
    phase = block.get('phase')
    if not isinstance(phase, str) or not phase:
        return '—'
    if phase == 'failed':
        failure = block.get('failure_class') or 'failed'
        rendered = f'failed ({failure})'
        repair = block.get('repair')
        if repair:
            rendered += f' — run `{repair}`'
        return rendered
    posture = block.get('posture')
    return f'{phase} ({posture})' if posture else phase


def _fmt_attachments(block: Any) -> str:
    """Compact demand summary: live lease counts plus in-flight requests."""
    if not isinstance(block, dict):
        return '—'
    counts = block.get('attachments')
    parts = []
    if isinstance(counts, dict):
        parts = [f'{kind} {count}' for kind, count in sorted(counts.items()) if count]
    active = block.get('active_requests')
    if isinstance(active, int) and active:
        parts.append(f'requests {active}')
    return ', '.join(parts) if parts else 'none'


def _fmt_lifetime(block: Any) -> str:
    """Demand-lifetime posture: resident, held, in grace, or shutting down."""
    if not isinstance(block, dict):
        return '—'
    if block.get('shutdown_pending'):
        return 'shutting down'
    if block.get('keep_running'):
        return 'resident (keep_running)'
    grace = block.get('grace_remaining_sec')
    if isinstance(grace, int | float):
        return f'final-detach grace ({grace:.0f}s remaining)'
    counts = block.get('attachments')
    active = block.get('active_requests')
    if (
        isinstance(counts, dict)
        and not any(counts.values())
        and not active
    ):
        # Nothing holds the daemon and the grace is not yet armed (the
        # evaluator arms it within its next tick): 'demand-held' would
        # contradict the adjacent 'attachments: none' row.
        return 'idle (grace arming)'
    return 'demand-held'


def _fmt_model_residency(mr: Any) -> str:
    """Compact warm/cold breakdown of the daemon's per-model residency.

    ``—`` when absent (a daemon predating the /health field); otherwise ``N/3``
    across the actual inference models: embedder, reranker, and write
    classifier. ``searcher`` is deliberately excluded: it is an index/session
    owner used by the separate recall-readiness flag, not a model.
    """
    if not isinstance(mr, dict):
        return '—'
    order = (
        ('embedder', 'embedder'),
        ('reranker', 'reranker'),
        ('write_classifier', 'write-classifier'),
    )
    warm = [label for key, label in order if mr.get(key)]
    total = len(order)
    if not warm:
        return f'0/{total} (all cold)'
    if len(warm) == total:
        return f'{total}/{total} (all warm)'
    return f'{len(warm)}/{total} ({", ".join(warm)})'


def _fmt_execution_profile(profile: Any) -> str:
    """One-line profile summary: identity, then anything demanding attention.

    Healthy record: just the label and id. Floor provenances, a pending
    rebuild, a suspect marker, or unfinished acceleration append their state
    so degradation is never hidden behind a green-looking identity.
    """
    if not isinstance(profile, dict):
        return '-'
    label = str(profile.get('label') or profile.get('active_profile') or '-')
    identity = str(profile.get('active_profile') or '')
    line = f'{label} ({identity})' if identity and identity != label else label
    flags = []
    provenance = profile.get('provenance')
    if provenance and provenance != 'record':
        flags.append(f'{provenance}: serving the CPU floor')
    if profile.get('pending'):
        flags.append('pending rebuild — run `daecore refresh`')
    suspect = profile.get('suspect')
    if isinstance(suspect, dict) and suspect:
        # One entry per degraded scope (roles and/or the whole profile).
        flags.extend(
            f"suspect {scope}: {(marker or {}).get('reason')}"
            for scope, marker in sorted(suspect.items())
        )
    unfinished = profile.get('acceleration_unfinished')
    if isinstance(unfinished, dict):
        flags.append(
            f"acceleration unfinished — {unfinished.get('repair')}"
        )
    live = profile.get('live')
    if isinstance(live, dict) and live:
        degraded = ', '.join(
            f"{role} {entry.get('state')}" for role, entry in live.items()
        )
        flags.append(f'degraded roles: {degraded}')
    if flags:
        from daecore import term

        detail = term.escape_markup(f"{line} — {'; '.join(flags)}")
        return f"[yellow]{detail}[/yellow]"
    return line


def _fmt_accelerator(accel: Any) -> str:
    """Format the accelerator dict from /health into a short label.

    Returns the label field when present (e.g. 'DirectML', 'CUDA'),
    falls back to joining provider names, and returns '-' when absent.
    """
    if not isinstance(accel, dict):
        return '-'
    label = accel.get('label')
    if label:
        return str(label)
    providers = accel.get('providers')
    if isinstance(providers, list) and providers:
        return ', '.join(str(p) for p in providers)
    return 'CPU'


def _fmt_int(value: Any) -> str:
    if value is None:
        return '—'
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value)


def _fmt_bind(host: Any, port: Any) -> str:
    if host is None or port is None:
        return '—'
    return f'{host}:{port}'


def _fmt_duration(seconds: Any) -> str:
    if seconds is None:
        return '—'
    try:
        s = float(seconds)
    except (TypeError, ValueError):
        return '—'
    if s < 60:
        return f'{s:.1f}s'
    if s < 3600:
        return f'{int(s // 60)}m {int(s % 60)}s'
    if s < 86400:
        return f'{int(s // 3600)}h {int((s % 3600) // 60)}m'
    return f'{int(s // 86400)}d {int((s % 86400) // 3600)}h'


def _fmt_duration_ms(ms: Any) -> str:
    return format_duration_ms_with_seconds(ms, placeholder='—')


def _fmt_update(update: dict) -> str:
    if not update:
        return '—'
    kind = update.get('kind', 'update')
    ver = update.get('target_version') or update.get('version') or '?'
    ts = update.get('timestamp', '?')
    return f'{kind} {ver} @ {ts}'


def _fmt_mcp_connections(summary: Any) -> str:
    if not isinstance(summary, dict):
        return '—'
    active = summary.get('active_count', 0)
    recent = summary.get('recent_count', 0)
    failures = summary.get('recent_failures', 0)
    if not active and not recent:
        return 'none'
    return f'{active} active, {recent} recent, {failures} failed'


def _fmt_event_summary(events: Any) -> str:
    if not isinstance(events, list) or not events:
        return 'none'
    parts = []
    for event in events[:3]:
        if not isinstance(event, dict):
            continue
        kind = event.get('kind', '?')
        level = event.get('level', '?')
        hint = event.get('action_hint')
        item = f'{level} {kind}'
        if hint:
            item += f' ({hint})'
        parts.append(item)
    if len(events) > 3:
        parts.append(f'+{len(events) - 3} more')
    return '; '.join(parts) if parts else 'none'


def _fmt_maintenance(status: dict[str, Any]) -> str:
    operation = status.get('operation') or 'unknown operation'
    phase = status.get('phase') or 'unknown'
    integrity = status.get('integrity') or 'unknown'
    if integrity != 'ok':
        return f'[red]invalid[/red] — {operation}; {status.get("detail") or phase}'
    return f'[yellow]{operation}[/yellow] — {phase}'



def run_live(*, refresh_sec: float = 1.0, daecore_home: Path | None = None) -> int:
    """Live refresh loop using ``rich.live.Live``.

    Runs until interrupted (Ctrl-C).  Returns exit code 0 on clean
    termination; any unexpected exception propagates so the operator
    sees the traceback.
    """
    from daecore import term

    return term.live_loop(
        lambda: render_snapshot(build_snapshot(daecore_home=daecore_home)),
        refresh_sec=refresh_sec,
    )


__all__ = [
    'HEARTBEAT_FRESH_SEC',
    'build_snapshot',
    'default_daecore_home',
    'render_snapshot',
    'run_live',
]
