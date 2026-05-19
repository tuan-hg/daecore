"""Live operational snapshot for ``daecore status --live``.

Reads on-disk artifacts the daemon maintains during its lifecycle —
pidfile (`~/.daecore/daemon.pid`), heartbeat (`daemon.last_seen`),
upgrade event log (`daemon_events.jsonl`).  The HTTP `/health` endpoint
carries strictly more live data (in-flight count, monotonic uptime) but
the on-disk surface is enough for an htop-style "is the daemon alive
and which version" view, and it works when the daemon is between
respawns or hasn't bound its port yet.

Three layers stay separate so each is unit-testable:

  - ``build_snapshot``   — pure dict; no Rich, no HTTP
  - ``render_snapshot``  — Rich Table from the dict
  - ``run_live``         — Rich Live loop (top-level CLI entry)
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


HEARTBEAT_FRESH_SEC: float = 300.0
"""Heartbeat-staleness threshold.  Daemon writes ``daemon.last_seen``
every 60 s; older than 5 × that suggests the daemon died and the file
is a stale tombstone."""


def default_daecore_home() -> Path:
    home = os.environ.get('DAECORE_HOME')
    if home:
        return Path(home).expanduser()
    return Path.home() / '.daecore'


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
    last_upgrade = _read_last_upgrade(home)
    scope_state = _read_scope_state(home)

    pid = pid_data.get('pid') if pid_data else None
    started_at = pid_data.get('started_at') if pid_data else None
    version = pid_data.get('version') if pid_data else None
    host = pid_data.get('host') if pid_data else None
    port = pid_data.get('port') if pid_data else None

    uptime_sec: float | None = None
    if started_at is not None:
        uptime_sec = max(0.0, now - float(started_at))

    heartbeat_age_sec: float | None = None
    alive = False
    if last_seen is not None:
        heartbeat_age_sec = max(0.0, now - float(last_seen))
        # Liveness: pidfile present + heartbeat fresh enough.  Pidfile-
        # alone is unreliable (daemon may have crashed without cleanup).
        alive = pid_data is not None and heartbeat_age_sec < HEARTBEAT_FRESH_SEC

    return {
        'version': version,
        'pid': pid,
        'host': host,
        'port': port,
        'alive': alive,
        'started_at': started_at,
        'uptime_sec': uptime_sec,
        'last_seen': last_seen,
        'heartbeat_age_sec': heartbeat_age_sec,
        'last_upgrade': last_upgrade,
        'scope_state': scope_state,
        'daecore_home': str(home),
    }


def _read_pidfile(home: Path) -> dict | None:
    path = home / 'daemon.pid'
    try:
        text = path.read_text(encoding='utf-8')
    except (FileNotFoundError, OSError):
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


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


def _read_last_upgrade(home: Path) -> dict | None:
    path = home / 'daemon_events.jsonl'
    try:
        text = path.read_text(encoding='utf-8')
    except (FileNotFoundError, OSError):
        return None
    last: dict | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and str(record.get('kind', '')).startswith('upgrade.'):
            last = record
    return last


def _read_scope_state(home: Path) -> dict | None:
    path = home / 'scope_state.json'
    try:
        text = path.read_text(encoding='utf-8')
    except (FileNotFoundError, OSError):
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def render_snapshot(snapshot: dict) -> Any:
    """Build a Rich Table from a snapshot dict.

    Returns the Rich Table object; the caller decides whether to print
    it once or feed it into ``rich.live.Live`` for refresh.
    """
    from rich.table import Table

    table = Table(title='daecore status', show_header=True, header_style='bold')
    table.add_column('Field', style='cyan', no_wrap=True)
    table.add_column('Value')

    alive = snapshot.get('alive')
    alive_label = '[green]alive[/green]' if alive else '[red]down[/red]'
    table.add_row('state', alive_label)
    table.add_row('version', _fmt_str(snapshot.get('version')))
    table.add_row('pid', _fmt_int(snapshot.get('pid')))
    table.add_row('bind', _fmt_bind(snapshot.get('host'), snapshot.get('port')))
    table.add_row('uptime', _fmt_duration(snapshot.get('uptime_sec')))
    table.add_row('heartbeat age', _fmt_duration(snapshot.get('heartbeat_age_sec')))

    upgrade = snapshot.get('last_upgrade') or {}
    table.add_row('last upgrade', _fmt_upgrade(upgrade))

    scope_state = snapshot.get('scope_state') or {}
    mode = scope_state.get('mode') if isinstance(scope_state, dict) else None
    table.add_row('scope mode', _fmt_str(mode))

    table.add_row('daecore_home', _fmt_str(snapshot.get('daecore_home')))
    return table


def _fmt_str(value: Any) -> str:
    return str(value) if value is not None else '—'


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


def _fmt_upgrade(upgrade: dict) -> str:
    if not upgrade:
        return '—'
    ver = upgrade.get('target_version', '?')
    ts = upgrade.get('timestamp', '?')
    return f'{ver} @ {ts}'


def run_live(*, refresh_sec: float = 1.0, daecore_home: Path | None = None) -> int:
    """Live refresh loop using ``rich.live.Live``.

    Runs until interrupted (Ctrl-C).  Returns exit code 0 on clean
    termination; any unexpected exception propagates so the operator
    sees the traceback.
    """
    from rich.console import Console
    from rich.live import Live

    console = Console()
    try:
        with Live(
            render_snapshot(build_snapshot(daecore_home=daecore_home)),
            console=console,
            refresh_per_second=max(1.0, 1.0 / refresh_sec),
            screen=False,
        ) as live:
            while True:
                time.sleep(refresh_sec)
                live.update(render_snapshot(build_snapshot(daecore_home=daecore_home)))
    except KeyboardInterrupt:
        return 0


__all__ = [
    'HEARTBEAT_FRESH_SEC',
    'build_snapshot',
    'default_daecore_home',
    'render_snapshot',
    'run_live',
]
