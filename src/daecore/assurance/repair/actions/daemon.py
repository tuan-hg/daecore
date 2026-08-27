"""Stale-daemon and pidfile actions with frozen resolve/apply plans.

The probe helpers (`_daemon_port`, `_daemon_port_bound`,
`_daemon_health_payload`, `_find_pid_owning_port`) resolve through the
actions package at call time: tests patch them on the package to script
listener and health states without real sockets.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

from daecore.assurance.repair.actions.contracts import (
    RemediationContext,
    RemediationOutcome,
)
from daecore.subprocesses import no_window_kwargs


class StaleDaemonPidUnavailable(RuntimeError):
    """A stale daemon is listening, but repair could not map it to a PID."""


@dataclass(frozen=True)
class _DaemonPidfilePlan:
    host: str
    port: int
    pidfile: Any
    owning_pid: int | None
    health_generation: tuple[int, object, object] | None
    outcome: RemediationOutcome | None = None


@dataclass(frozen=True)
class _DaemonHealthPlan:
    stale_pid: int | None
    outcome: RemediationOutcome | None = None


def _daemon_port() -> int:
    try:
        from daecore.envconf import get as envconf_get
        return int(envconf_get('DAECORE_DAEMON_PORT'))
    except Exception:
        return 7424


def _daemon_port_bound(host: str, port: int) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def _daemon_health_payload(host: str, port: int) -> dict | None:
    import json
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    if not _daemon_port_bound(host, port):
        return None

    from daecore._http_endpoint import http_url

    request = Request(http_url(host, port, '/health'), method='GET')
    try:
        with urlopen(request, timeout=2.0) as response:  # noqa: S310 - localhost daemon
            payload = json.loads(response.read(65536).decode('utf-8'))
    except (HTTPError, OSError, TimeoutError, URLError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _current_stale_daemon_pid() -> int | None:
    """Return the PID for a listening stale daemon, or None when current/absent."""
    from daecore.daemon.identity import runtime_fingerprint
    host = '127.0.0.1'
    port = _daemon_port()
    if not _daemon_port_bound(host, port):
        return None
    payload = _daemon_health_payload(host, port)
    from daecore.scripts.mcp_launcher import health_identifies_daecore

    if not health_identifies_daecore(payload):
        raise StaleDaemonPidUnavailable(
            f'daemon is listening on {host}:{port}, but /health did not return '
            'a Daecore health payload; refusing marker-only remediation',
        )
    current_fingerprint = runtime_fingerprint()
    daemon_fingerprint = payload.get('runtime_fingerprint')
    if daemon_fingerprint == current_fingerprint:
        return None
    pid = _find_pid_owning_port(host, port)
    if pid is None:
        raise StaleDaemonPidUnavailable(
            f'stale daemon is listening on {host}:{port} '
            f'(daemon fingerprint={daemon_fingerprint!r}, '
            f'current fingerprint={current_fingerprint!r}) but no owning PID '
            'could be determined',
        )
    health_pid = payload['pid']
    if health_pid != pid:
        raise StaleDaemonPidUnavailable(
            f'stale Daecore health identified pid {health_pid}, but the '
            f'operating-system listener owner is pid {pid}; refusing '
            'automatic replacement',
        )
    return pid


def _pid_exists(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == 'win32':
        try:
            out = subprocess.run(
                ['tasklist', '/FI', f'PID eq {pid}', '/NH'],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
                **no_window_kwargs(),
            )
        except (subprocess.SubprocessError, OSError):
            return True
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _terminate_pid(pid: int, timeout: float = 5.0) -> None:
    """Terminate an observed stale daemon process and wait for it to exit."""
    if pid == os.getpid():
        raise RuntimeError('refusing to terminate the current process')
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_exists(pid):
            return
        time.sleep(0.1)

    if sys.platform == 'win32':
        subprocess.run(
            ['taskkill', '/PID', str(pid), '/T', '/F'],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
            **no_window_kwargs(),
        )
    else:
        try:
            os.kill(pid, getattr(signal, 'SIGKILL', signal.SIGTERM))
        except ProcessLookupError:
            return

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_exists(pid):
            return
        time.sleep(0.1)
    raise RuntimeError(f'PID {pid} did not exit after termination request')


def _remediate_daemon_health_stale_fp(ctx: RemediationContext) -> RemediationOutcome:
    """Clear the daemon's stale-fingerprint arm by replacing the live process.

    Replacement is version-gated before the listener is stopped, so an older
    Doctor cannot terminate a newer daemon and silently downgrade the next
    demand start. Host-configuration drift is a different finding with a
    different owner: `daecore setup` repairs it.
    """
    return _apply_daemon_health_plan(ctx, _resolve_daemon_health_plan(ctx))


def _resolve_daemon_health_plan(ctx: RemediationContext) -> _DaemonHealthPlan:
    """Freeze the observed stale listener PID, or a terminal outcome."""
    del ctx
    try:
        stale_pid = _current_stale_daemon_pid()
    except StaleDaemonPidUnavailable as exc:
        return _DaemonHealthPlan(
            None,
            RemediationOutcome('prompt-required', str(exc)),
        )
    except Exception as exc:  # noqa: BLE001
        return _DaemonHealthPlan(
            None,
            RemediationOutcome(
                'error', f'stale daemon probe failed: {type(exc).__name__}: {exc}',
            ),
        )
    if stale_pid is None:
        return _DaemonHealthPlan(
            None,
            RemediationOutcome(
                'noop', 'no stale daemon is listening; nothing to replace',
            ),
        )
    return _DaemonHealthPlan(stale_pid)


def _apply_daemon_health_plan(
    ctx: RemediationContext,
    plan: _DaemonHealthPlan,
) -> RemediationOutcome:
    """Validate and apply the frozen stale-daemon plan."""
    if plan.outcome is not None:
        return plan.outcome
    try:
        observed_pid = _current_stale_daemon_pid()
    except StaleDaemonPidUnavailable as exc:
        return RemediationOutcome('prompt-required', str(exc))
    except Exception as exc:  # noqa: BLE001 - applicability validation fails closed
        return RemediationOutcome(
            'error', f'stale daemon revalidation failed: {type(exc).__name__}: {exc}',
        )
    if observed_pid is None:
        return RemediationOutcome(
            'noop', 'the stale daemon exited before the repair ran',
        )
    if observed_pid != plan.stale_pid:
        return RemediationOutcome(
            'error', 'stale daemon owner changed after remediation planning',
        )
    if ctx.dry_run:
        return RemediationOutcome(
            'fixed',
            f'[dry-run] would request version-gated replacement of stale '
            f'daemon PID {observed_pid}; no process was terminated',
        )
    try:
        refusal = _request_versioned_daemon_replacement(
            '127.0.0.1', _daemon_port(),
        )
        if refusal is not None:
            return refusal
        _terminate_pid(observed_pid)
    except Exception as exc:  # noqa: BLE001
        return RemediationOutcome(
            'error',
            f'failed to replace stale daemon PID {observed_pid}: '
            f'{type(exc).__name__}: {exc}',
        )
    return RemediationOutcome(
        'fixed',
        f'stopped stale daemon PID {observed_pid}; the next demand start '
        'launches the current runtime',
    )


def _request_versioned_daemon_replacement(
    host: str,
    port: int,
) -> RemediationOutcome | None:
    """Ask the daemon to drain only when this runtime is not older.

    ``None`` means the request did not refuse replacement. The caller still
    owns exact PID/generation validation and bounded termination because the
    administrative request is deliberately best-effort when the proven
    listener cannot answer it.
    """
    from daecore.scripts.mcp_launcher import (
        _launcher_package_version,
        _request_daemon_replace,
    )

    candidate_version = _launcher_package_version()
    if candidate_version is None:
        return RemediationOutcome(
            'error',
            'the active runtime version could not be verified; no process '
            'was terminated. Run `daecore update`',
        )
    drain = _request_daemon_replace(
        host, port, target_version=candidate_version,
    )
    if drain == 'refused':
        return RemediationOutcome(
            'error',
            'the running daemon is newer than the active runtime; '
            'replacement was refused. Run `daecore update` to converge them',
        )
    return None


def _find_pid_owning_port(host: str, port: int) -> int | None:
    """Return the PID owning the TCP listener on host:port, or None.

    Windows: parse ``netstat -ano`` output. POSIX: run ``lsof``.
    Returns None on any failure rather than raising so the caller can
    degrade gracefully.
    """
    import subprocess
    import sys as _sys

    if _sys.platform == 'win32':
        try:
            out = subprocess.run(
                ['netstat', '-ano', '-p', 'TCP'],
                capture_output=True, text=True, timeout=5.0, check=False,
                **no_window_kwargs(),
            )
            for line in out.stdout.splitlines():
                # Format: "  TCP    127.0.0.1:<port>   ...  LISTENING   <pid>"
                parts = line.split()
                if (
                    len(parts) >= 5
                    and parts[0] == 'TCP'
                    and parts[1].endswith(f':{port}')
                    and parts[3] == 'LISTENING'
                ):
                    try:
                        return int(parts[4])
                    except ValueError:
                        return None
        except (subprocess.SubprocessError, OSError):
            return None
        return None

    # POSIX
    try:
        out = subprocess.run(
            ['lsof', '-i', f':{port}', '-t', '-sTCP:LISTEN'],
            capture_output=True, text=True, timeout=5.0, check=False,
            **no_window_kwargs(),
        )
        first_lines = out.stdout.strip().splitlines()
        if first_lines:
            return int(first_lines[0])
    except (subprocess.SubprocessError, OSError, ValueError):
        return None
    return None


def _remediate_daemon_pidfile(ctx: RemediationContext) -> RemediationOutcome:
    """Replace a Daecore listener that cannot republish its own pidfile.

    The attachment token is process-private and only the daemon can publish a
    usable schema-2 record. Synthesizing a tokenless pidfile would make the
    launcher appear repaired while conversation leases still could not attach.
    The safe repair therefore proves the listener through ``/health`` and its
    owning PID, stops that exact process, and leaves demand-start to launch a
    clean successor that publishes the complete identity itself.
    """
    return _apply_daemon_pidfile_plan(ctx, _resolve_daemon_pidfile_plan())


def _resolve_daemon_pidfile_plan() -> _DaemonPidfilePlan:
    """Freeze the observed listener PID and exact pidfile record."""
    from daecore.envconf import get as envconf_get
    from daecore.paths import home

    port = int(envconf_get('DAECORE_DAEMON_PORT'))
    host = '127.0.0.1'
    pidfile = home() / 'daemon.pid'
    if not _daemon_port_bound(host, port):
        return _DaemonPidfilePlan(
            host, port, pidfile, None, None,
            RemediationOutcome('skipped', 'daemon no longer bound; pidfile irrelevant'),
        )
    if pidfile.exists():
        return _DaemonPidfilePlan(
            host, port, pidfile, None, None,
            RemediationOutcome(
                'skipped', f'{pidfile} reappeared between check and fix',
            ),
        )
    try:
        owning_pid = _find_pid_owning_port(host, port)
    except Exception:  # noqa: BLE001 - PID discovery fails closed below
        owning_pid = None
    if owning_pid is None:
        return _DaemonPidfilePlan(
            host, port, pidfile, None, None,
            RemediationOutcome(
                'prompt-required',
                f'Cannot determine PID owning {host}:{port} automatically. '
                f'Run `Get-NetTCPConnection -LocalPort {port}` (Windows) or '
                f'`lsof -i:{port}` (POSIX), then stop the daemon so the '
                f'launcher can respawn cleanly with a fresh pidfile.',
            ),
        )
    health = _daemon_health_payload(host, port)
    from daecore.scripts.mcp_launcher import health_identifies_daecore

    if not health_identifies_daecore(health):
        return _DaemonPidfilePlan(
            host, port, pidfile, owning_pid, None,
            RemediationOutcome(
                'prompt-required',
                f'A listener owns {host}:{port}, but /health did not prove it '
                'is Daecore. Refusing to stop an unidentified process.',
            ),
        )
    health_pid = health['pid']
    if health_pid != owning_pid:
        return _DaemonPidfilePlan(
            host, port, pidfile, owning_pid, None,
            RemediationOutcome(
                'prompt-required',
                'The listener PID and Daecore health PID disagree; refusing '
                'automatic replacement.',
            ),
        )
    generation = (
        health_pid,
        health.get('started_at'),
        health.get('runtime_fingerprint'),
    )
    return _DaemonPidfilePlan(host, port, pidfile, owning_pid, generation)


def _apply_daemon_pidfile_plan(
    ctx: RemediationContext,
    plan: _DaemonPidfilePlan,
) -> RemediationOutcome:
    """Validate and replace the exact listener frozen by the plan."""
    if plan.outcome is not None:
        return plan.outcome
    if plan.pidfile.exists():
        return RemediationOutcome(
            'error', f'{plan.pidfile} appeared after remediation planning',
        )
    if not _daemon_port_bound(plan.host, plan.port):
        return RemediationOutcome('skipped', 'daemon no longer bound; pidfile irrelevant')
    try:
        current_pid = _find_pid_owning_port(plan.host, plan.port)
    except Exception:  # noqa: BLE001 - applicability validation fails closed
        current_pid = None
    if current_pid != plan.owning_pid:
        return RemediationOutcome(
            'error',
            'daemon listener ownership changed after remediation planning',
        )
    health = _daemon_health_payload(plan.host, plan.port)
    try:
        generation = (
            int(health['pid']),
            health.get('started_at'),
            health.get('runtime_fingerprint'),
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        generation = None
    if generation != plan.health_generation:
        return RemediationOutcome(
            'error', 'daemon health identity changed after remediation planning',
        )
    if ctx.dry_run:
        return RemediationOutcome(
            'fixed',
            f'[dry-run] would stop daemon pid {plan.owning_pid}; the next MCP '
            'demand would start a clean daemon and publish a complete pidfile',
        )
    try:
        # Graceful drain is best-effort; the PID/generation proofs above are
        # the authority for the bounded termination fallback. The replacement
        # the next MCP demand spawns is this runtime, so its version rides
        # the request; a refusal means the running daemon is newer than this
        # repair's own code, and terminating it would downgrade the service.
        refusal = _request_versioned_daemon_replacement(plan.host, plan.port)
        if refusal is not None:
            return refusal
        _terminate_pid(plan.owning_pid)
    except Exception as exc:  # noqa: BLE001 - surface the exact repair failure
        return RemediationOutcome(
            'error',
            f'failed to stop daemon pid {plan.owning_pid}: '
            f'{type(exc).__name__}: {exc}',
        )
    if _daemon_port_bound(plan.host, plan.port):
        return RemediationOutcome(
            'error', f'{plan.host}:{plan.port} remained bound after replacement',
        )
    if plan.pidfile.exists():
        from daecore.daemon.pidfile import read_pidfile, remove_pidfile

        record = read_pidfile(plan.pidfile)
        if record is None or record.pid != plan.owning_pid or _pid_exists(plan.owning_pid):
            return RemediationOutcome(
                'error',
                f'{plan.pidfile} reappeared with an unproven identity; left untouched',
            )
        try:
            removed = remove_pidfile(plan.pidfile, expected_pid=plan.owning_pid)
        except OSError as exc:
            return RemediationOutcome(
                'error', f'could not remove the stopped daemon pidfile: {exc}',
            )
        if not removed:
            return RemediationOutcome(
                'error', 'the stopped daemon pidfile changed ownership during cleanup',
            )
    return RemediationOutcome(
        'fixed',
        f'stopped daemon pid {plan.owning_pid}; the next MCP demand will '
        'start a clean daemon with a complete pidfile',
    )
