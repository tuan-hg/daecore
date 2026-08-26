"""Daemon pidfile and localhost health repair probes.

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

from daecore.assurance.repair.probes.findings import ProbeFinding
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

    from daecore.daemon.identity import runtime_fingerprint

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
    from daecore._http_endpoint import http_url

    request = Request(http_url(host, port, '/health'), method='GET')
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


def _daemon_pidfile_finding(snapshot: _DaemonSnapshot) -> ProbeFinding:
    """Surface a bound-but-no-pidfile gap before it breaks MCP launchers.

    The launcher relies on ``daemon.pid`` to verify process ownership
    before proxying. A daemon that is TCP-bound but whose pidfile is
    missing or unparseable means the pidfile writer crashed or never ran.
    Launchers will refuse to proxy and ``/mcp`` reconnect will fail with
    -32000 until the daemon is restarted or ``DAECORE_DAEMON_URL`` is set
    explicitly to bypass the ownership check.
    """
    if not snapshot.tcp_alive:
        return ProbeFinding('daemon', 'OK', 'no daemon listening; pidfile state n/a')

    pidfile = snapshot.pidfile
    if not snapshot.pidfile_exists:
        return ProbeFinding(
            'daemon', 'WARN',
            f'daemon listening on {snapshot.host}:{snapshot.port} but {pidfile} is missing. '
            'MCP launchers cannot obtain the per-run attachment token or prove '
            'ownership. Run `daecore doctor --fix` to stop this listener; the '
            'next MCP demand will start a clean daemon and publish the complete '
            'identity.',
        )

    # Pidfile present — confirm it is parseable (both legacy int and JSON forms).
    if snapshot.pidfile_error is not None:
        exc = snapshot.pidfile_error
        return ProbeFinding(
            'daemon', 'WARN',
            f'{pidfile} exists but cannot be read ({exc.__class__.__name__}: {exc}). '
            'Remove the file and restart the daemon.',
        )

    raw = snapshot.pidfile_raw or ''
    if not raw:
        return ProbeFinding(
            'daemon', 'WARN',
            f'{pidfile} is empty. Remove the file and restart the daemon.',
        )

    # One schema-aware parser classifies every shape (schema-2 current,
    # pre-schema dict, legacy bare integer); anything it refuses is
    # unparseable by definition, with no hand-rolled fallback to drift.
    from daecore.daemon.pidfile import parse_pidfile_document

    record = parse_pidfile_document(raw)
    if record is None:
        return ProbeFinding(
            'daemon', 'WARN',
            f'{pidfile} exists but is unparseable. '
            'Remove the file and restart the daemon.',
        )
    if record.pid is None or record.pid <= 0:
        return ProbeFinding(
            'daemon', 'WARN',
            f'{pidfile} is parseable but has no valid process id. '
            'Restart the daemon so it can publish a complete identity record.',
        )
    if record.kind == 'current' and (
        not record.complete_current_identity
        or record.state == 'shutdown-incomplete'
    ):
        return ProbeFinding(
            'daemon', 'WARN',
            f'{pidfile} does not carry a complete attachable daemon identity. '
            'Run `daecore doctor --fix` to replace the listener cleanly.',
        )

    return ProbeFinding('daemon', 'OK', f'daemon.pid present (pid={record.pid})')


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


def _daemon_http_health_finding(snapshot: _DaemonSnapshot) -> ProbeFinding:
    """Probe the daemon's localhost /health endpoint, not just TCP/pidfile."""
    if not snapshot.tcp_alive:
        return ProbeFinding('daemon', 'OK', 'no daemon listening; /health n/a')

    if snapshot.health_error is not None:
        exc = snapshot.health_error
        return ProbeFinding(
            'daemon',
            'WARN',
            f'daemon is listening on {snapshot.host}:{snapshot.port} but /health did not return '
            f'a Daecore health payload ({exc.__class__.__name__}: {exc}). '
            'The launcher will replace this daemon on the next MCP start; '
            'restart the MCP host if the current tool transport is already closed.',
        )
    payload = snapshot.health_payload
    from daecore.scripts.mcp_launcher import health_identifies_daecore

    if health_identifies_daecore(payload):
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
            return ProbeFinding(
                'daemon',
                'ACTIVATION',
                'daemon /health responsive but stale runtime fingerprint detected. '
                'Run `daecore doctor --fix` or restart/reconnect the MCP host so '
                f'the launcher can replace the old daemon.{marker_note}',
            )
        return ProbeFinding('daemon', 'OK', f"/health responsive (version={payload.get('version')})")
    return ProbeFinding(
        'daemon',
        'WARN',
        f'daemon /health returned an unexpected payload shape: {type(payload).__name__}',
    )
