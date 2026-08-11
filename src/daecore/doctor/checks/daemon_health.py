"""Daemon pidfile and localhost /health doctor checks.

These surface the daemon-side failure modes that produce silent /mcp
reconnect failures (-32000) without any clear operator signal.

The composite captures socket, pidfile, and HTTP state once, then derives both
arms from that immutable view.  A single doctor row therefore cannot combine
two different daemon moments or pay for duplicate TCP probes.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from daecore.daemon.identity import runtime_fingerprint
from daecore.doctor.checks._common import DoctorFinding, doctor_status_rank
from daecore.paths import home


@dataclass(frozen=True, slots=True)
class _DaemonSnapshot:
    host: str
    port: int
    tcp_alive: bool
    pidfile: Path
    pidfile_exists: bool = False
    pidfile_raw: str | None = None
    pidfile_error: OSError | None = None
    health_payload: object | None = None
    health_error: BaseException | None = None
    current_fingerprint: str | None = None


def _capture_daemon_snapshot() -> _DaemonSnapshot:
    """Read the live daemon boundary once for the composite check."""
    import socket
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    try:
        from daecore import envconf as _envconf
        port = int(_envconf.get('DAECORE_DAEMON_PORT'))
    except Exception:
        port = 7424

    host = '127.0.0.1'
    pidfile = home() / 'daemon.pid'
    try:
        with socket.create_connection((host, port), timeout=1.0):
            pass
    except OSError:
        return _DaemonSnapshot(host, port, False, pidfile)

    exists = pidfile.exists()
    raw = None
    pidfile_error = None
    if exists:
        try:
            raw = pidfile.read_text(encoding='utf-8').strip()
        except OSError as exc:
            pidfile_error = exc

    payload = None
    health_error = None
    request = Request(f'http://{host}:{port}/health', method='GET')
    try:
        with urlopen(request, timeout=2.0) as response:  # noqa: S310 - localhost daemon
            payload = json.loads(response.read(65536).decode('utf-8'))
    except (HTTPError, OSError, TimeoutError, URLError, ValueError) as exc:
        health_error = exc

    return _DaemonSnapshot(
        host=host,
        port=port,
        tcp_alive=True,
        pidfile=pidfile,
        pidfile_exists=exists,
        pidfile_raw=raw,
        pidfile_error=pidfile_error,
        health_payload=payload,
        health_error=health_error,
        current_fingerprint=runtime_fingerprint(),
    )


def _daemon_pidfile_finding(snapshot: _DaemonSnapshot) -> DoctorFinding:
    """Surface a bound-but-no-pidfile gap before it breaks MCP launchers.

    The launcher relies on ``daemon.pid`` to verify process ownership
    before proxying. A daemon that is TCP-bound but whose pidfile is
    missing or unparseable means the pidfile writer crashed or never ran.
    Launchers will refuse to proxy and ``/mcp`` reconnect will fail with
    -32000 until the daemon is restarted or ``DAECORE_DAEMON_URL`` is set
    explicitly to bypass the ownership check.
    """
    if not snapshot.tcp_alive:
        return DoctorFinding('daemon', 'OK', 'no daemon listening; pidfile state n/a')

    pidfile = snapshot.pidfile
    if not snapshot.pidfile_exists:
        return DoctorFinding(
            'daemon', 'WARN',
            f'daemon listening on {snapshot.host}:{snapshot.port} but {pidfile} is missing. '
            'MCP launchers cannot verify ownership and will refuse to proxy. '
            'Restart the daemon or set DAECORE_DAEMON_URL explicitly to bypass '
            'the ownership check.',
        )

    # Pidfile present — confirm it is parseable (both legacy int and JSON forms).
    if snapshot.pidfile_error is not None:
        exc = snapshot.pidfile_error
        return DoctorFinding(
            'daemon', 'WARN',
            f'{pidfile} exists but cannot be read ({exc.__class__.__name__}: {exc}). '
            'Remove the file and restart the daemon.',
        )

    raw = snapshot.pidfile_raw or ''
    if not raw:
        return DoctorFinding(
            'daemon', 'WARN',
            f'{pidfile} is empty. Remove the file and restart the daemon.',
        )

    # Try legacy bare-integer form first, then JSON form.
    recorded_pid: int | None = None
    try:
        recorded_pid = int(raw)
    except ValueError:
        pass

    if recorded_pid is None:
        try:
            data = json.loads(raw)
            recorded_pid = int(data.get('pid', 0))
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            return DoctorFinding(
                'daemon', 'WARN',
                f'{pidfile} exists but is unparseable ({exc.__class__.__name__}). '
                'Remove the file and restart the daemon.',
            )

    return DoctorFinding('daemon', 'OK', f'daemon.pid present (pid={recorded_pid})')


_HOST_ALIGN_MARKER_TTL_SEC = 24 * 3600  # 24h — generous enough to survive
# a manually-paced operator workflow without permanently silencing the
# WARN.


def _host_align_marker_fresh(current_fingerprint: str) -> bool:
    """Return True when ``daecore runtime hosts --apply`` ran recently.

    Used by the ``daemon`` composite to auto-clear its stale-fingerprint WARN
    once the operator has aligned host configs. Stays conservative:
    requires the marker's fingerprint to match the current runtime
    fingerprint AND the marker to be within the TTL window.
    """
    try:
        from daecore.operations.host_align import read_align_marker
    except Exception:  # noqa: BLE001 - import errors degrade to "stale"
        return False
    marker = read_align_marker()
    if not isinstance(marker, dict):
        return False
    if marker.get("fingerprint") != current_fingerprint:
        return False
    epoch = marker.get("epoch")
    if not isinstance(epoch, int):
        return False
    age = int(time.time()) - epoch
    return 0 <= age <= _HOST_ALIGN_MARKER_TTL_SEC


def _daemon_http_health_finding(snapshot: _DaemonSnapshot) -> DoctorFinding:
    """Probe the daemon's localhost /health endpoint, not just TCP/pidfile."""
    if not snapshot.tcp_alive:
        return DoctorFinding('daemon', 'OK', 'no daemon listening; /health n/a')

    if snapshot.health_error is not None:
        exc = snapshot.health_error
        return DoctorFinding(
            'daemon',
            'WARN',
            f'daemon is listening on {snapshot.host}:{snapshot.port} but /health did not return '
            f'a Daecore health payload ({exc.__class__.__name__}: {exc}). '
            'The launcher will replace this daemon on the next MCP start; '
            'restart the MCP host if the current tool transport is already closed.',
        )
    payload = snapshot.health_payload
    if isinstance(payload, dict) and isinstance(payload.get('version'), str) and isinstance(payload.get('drain'), dict):
        current_fingerprint = snapshot.current_fingerprint
        daemon_fingerprint = payload.get('runtime_fingerprint')
        if daemon_fingerprint != current_fingerprint:
            marker_note = ''
            if _host_align_marker_fresh(current_fingerprint):
                marker_note = (
                    ' A current host-align marker is present, but the stale '
                    'daemon is still listening and must be stopped.'
                )
            # A running daemon serving the wrong runtime fingerprint is the
            # daemon's genuine APPLICABLE-but-DEGRADED case: the layer is live
            # but stale, so it must read loud (exit-1), not as a non-blocking
            # WARN. (A *cold* daemon stays OK above — it is lazily started by
            # the MCP launcher, so "not listening" during a standalone doctor
            # run is normal, not an inactive-applicable feature.)
            return DoctorFinding(
                'daemon',
                'ACTIVATION',
                'daemon /health responsive but stale runtime fingerprint detected. '
                'Run `daecore doctor --fix` or restart/reconnect the MCP host so '
                f'the launcher can replace the old daemon.{marker_note}',
            )
        return DoctorFinding('daemon', 'OK', f"/health responsive (version={payload.get('version')})")
    return DoctorFinding(
        'daemon',
        'WARN',
        f'daemon /health returned an unexpected payload shape: {type(payload).__name__}',
    )

def _check_daemon(_config=None) -> DoctorFinding:
    """One verdict for the daemon: liveness, pidfile ownership, /health.

    The pidfile and /health probes previously rendered two rows whose
    healthy cold-daemon messages both read as failures ("no daemon
    listening; … n/a"). One row composes them: a cold daemon is a normal
    launcher-started state, a live daemon reports its health and ownership
    together, and the worst arm status (ACTIVATION over WARN) wins.
    """
    snapshot = _capture_daemon_snapshot()
    pidfile = _daemon_pidfile_finding(snapshot)
    health = _daemon_http_health_finding(snapshot)
    arms = (health, pidfile)
    worst = max(arms, key=lambda f: doctor_status_rank(f.status))
    if worst.status != 'OK':
        other_causes = [
            finding.message
            for finding in arms
            if finding is not worst and finding.status != 'OK'
        ]
        details = [part for part in (worst.detail, *other_causes) if part]
        return DoctorFinding(
            'daemon', worst.status, worst.message,
            detail='; '.join(dict.fromkeys(details)) or None,
        )
    if 'no daemon listening' in health.message:
        return DoctorFinding(
            'daemon', 'OK',
            'no daemon listening — the MCP launcher starts it on demand',
        )
    return DoctorFinding('daemon', 'OK', f'{health.message}; {pidfile.message}')
