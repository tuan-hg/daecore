"""Stale-daemon and pidfile remediations with frozen resolve/apply plans.

The probe helpers (`_daemon_port`, `_daemon_port_bound`,
`_daemon_health_payload`, `_find_pid_owning_port`) resolve through the
remediation package at call time: tests patch them on the package to script
listener and health states without real sockets.
"""
from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

from daecore.doctor.remediation._common import (
    RemediationContext,
    RemediationOutcome,
)


class StaleDaemonPidUnavailable(RuntimeError):
    """A stale daemon is listening, but doctor could not map it to a PID."""


@dataclass(frozen=True)
class _DaemonPidfilePlan:
    host: str
    port: int
    pidfile: Any
    owning_pid: int | None
    payload: bytes | None
    outcome: RemediationOutcome | None = None


@dataclass(frozen=True)
class _DaemonHealthPlan:
    current_fingerprint: str | None
    stale_pid: int | None
    config_paths: tuple[Any, ...]
    preimages: tuple[tuple[Any, bool, str | None], ...]
    canonical_command: str | None
    canonical_args: tuple[str, ...]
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

    from daecore.doctor import remediation as _pkg

    if not _pkg._daemon_port_bound(host, port):
        return None

    request = Request(f'http://{host}:{port}/health', method='GET')
    try:
        with urlopen(request, timeout=2.0) as response:  # noqa: S310 - localhost daemon
            payload = json.loads(response.read(65536).decode('utf-8'))
    except (HTTPError, OSError, TimeoutError, URLError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _current_stale_daemon_pid() -> int | None:
    """Return the PID for a listening stale daemon, or None when current/absent."""
    from daecore.daemon.identity import runtime_fingerprint
    from daecore.doctor import remediation as _pkg

    host = '127.0.0.1'
    port = _pkg._daemon_port()
    if not _pkg._daemon_port_bound(host, port):
        return None
    payload = _pkg._daemon_health_payload(host, port)
    if not (
        isinstance(payload, dict)
        and isinstance(payload.get('version'), str)
        and isinstance(payload.get('drain'), dict)
    ):
        raise StaleDaemonPidUnavailable(
            f'daemon is listening on {host}:{port}, but /health did not return '
            'a Daecore health payload; refusing marker-only remediation',
        )
    current_fingerprint = runtime_fingerprint()
    daemon_fingerprint = payload.get('runtime_fingerprint')
    if daemon_fingerprint == current_fingerprint:
        return None
    pid = _pkg._find_pid_owning_port(host, port)
    if pid is None:
        raise StaleDaemonPidUnavailable(
            f'stale daemon is listening on {host}:{port} '
            f'(daemon fingerprint={daemon_fingerprint!r}, '
            f'current fingerprint={current_fingerprint!r}) but no owning PID '
            'could be determined',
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
        raise RuntimeError('refusing to terminate the current doctor process')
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
    """Clear the daemon's stale-fingerprint arm by replacing the live process."""
    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail=(
                'dry-run: would stop any stale daemon listener, run '
                '`daecore runtime hosts --apply`, and refresh the fingerprint marker'
            ),
        )
    return _apply_daemon_health_plan(ctx, _resolve_daemon_health_plan(ctx))


def _resolve_daemon_health_plan(ctx: RemediationContext) -> _DaemonHealthPlan:
    """Freeze the stale PID, canonical invocation, and every host preimage."""
    try:
        from daecore.daemon.identity import runtime_fingerprint
        from daecore.operations.host_align import (
            _canonical_mcp_invocation,
            default_host_config_paths,
            read_align_marker,
        )
    except Exception as exc:  # noqa: BLE001
        return _DaemonHealthPlan(
            None, None, (), (), None, (),
            RemediationOutcome(
                'error', f'host_align import failed: {type(exc).__name__}: {exc}',
            ),
        )
    current_fp = runtime_fingerprint()
    # The stale-PID probe resolves through the package at call time; tests
    # patch `remediation._current_stale_daemon_pid` to script daemon states.
    from daecore.doctor import remediation as _pkg

    try:
        stale_pid = _pkg._current_stale_daemon_pid()
    except StaleDaemonPidUnavailable as exc:
        return _DaemonHealthPlan(
            current_fp, None, (), (), None, (),
            RemediationOutcome('prompt-required', str(exc)),
        )
    except Exception as exc:  # noqa: BLE001
        return _DaemonHealthPlan(
            current_fp, None, (), (), None, (),
            RemediationOutcome(
                'error', f'stale daemon probe failed: {type(exc).__name__}: {exc}',
            ),
        )
    marker = read_align_marker()
    if stale_pid is None and isinstance(marker, dict) and marker.get('fingerprint') == current_fp:
        return _DaemonHealthPlan(
            current_fp, None, (), (), None, (),
            RemediationOutcome(
                'noop', 'host-align marker already pinned to current fingerprint',
            ),
        )
    paths = tuple(default_host_config_paths(ctx.project_root))
    try:
        command, args = _canonical_mcp_invocation()
        preimages: list[tuple[Any, bool, str | None]] = []
        for path in paths:
            try:
                payload = path.read_bytes()
            except FileNotFoundError:
                preimages.append((path, False, None))
            else:
                preimages.append((path, True, hashlib.sha256(payload).hexdigest()))
    except Exception as exc:  # noqa: BLE001 - planning fails closed
        return _DaemonHealthPlan(
            current_fp, stale_pid, paths, (), None, (),
            RemediationOutcome(
                'error', f'host alignment planning failed: {type(exc).__name__}: {exc}',
            ),
        )
    return _DaemonHealthPlan(
        current_fp,
        stale_pid,
        paths,
        tuple(preimages),
        command,
        tuple(args),
    )


def _apply_daemon_health_plan(
    ctx: RemediationContext,
    plan: _DaemonHealthPlan,
) -> RemediationOutcome:
    """Validate and apply the frozen stale-daemon/host-alignment plan."""
    if plan.outcome is not None:
        return plan.outcome
    for path, expected_exists, expected_hash in plan.preimages:
        try:
            payload = path.read_bytes()
        except FileNotFoundError:
            payload = None
        except OSError as exc:
            return RemediationOutcome(
                'error', f'host config preimage validation failed: {path}: {exc}',
            )
        if (payload is not None) != expected_exists:
            return RemediationOutcome(
                'error', f'host config existence changed after planning: {path}',
            )
        actual_hash = hashlib.sha256(payload).hexdigest() if payload is not None else None
        if actual_hash != expected_hash:
            return RemediationOutcome(
                'error', f'host config content changed after planning: {path}',
            )
    from daecore.doctor import remediation as _pkg

    try:
        observed_pid = _pkg._current_stale_daemon_pid()
    except StaleDaemonPidUnavailable as exc:
        return RemediationOutcome('prompt-required', str(exc))
    except Exception as exc:  # noqa: BLE001 - applicability validation fails closed
        return RemediationOutcome(
            'error', f'stale daemon revalidation failed: {type(exc).__name__}: {exc}',
        )
    if observed_pid not in {None, plan.stale_pid}:
        return RemediationOutcome(
            'error', 'stale daemon owner changed after remediation planning',
        )
    stopped_pid: int | None = None
    if observed_pid is not None:
        try:
            _pkg._terminate_pid(observed_pid)
        except Exception as exc:  # noqa: BLE001
            return RemediationOutcome(
                'error',
                f'failed to stop stale daemon PID {observed_pid}: '
                f'{type(exc).__name__}: {exc}',
            )
        stopped_pid = observed_pid

    try:
        from daecore.operations.host_align import _write_align_marker, align_hosts

        report = align_hosts(
            list(plan.config_paths),
            canonical_command=plan.canonical_command,
            canonical_args=list(plan.canonical_args),
            apply=True,
            restart_daemon_fn=lambda: False,
            write_marker_fn=lambda _changed, _fingerprint: None,
        )
        _write_align_marker(report.changed, plan.current_fingerprint)
    except Exception as exc:  # noqa: BLE001 - alignment failure is explicit
        return RemediationOutcome(
            'error', f'host alignment failed: {type(exc).__name__}: {exc}',
        )
    if report.changed == 0:
        detail = 'no host config changes were needed; marker refreshed for fingerprint pin'
        if stopped_pid is not None:
            detail = f'stopped stale daemon PID {stopped_pid}; {detail}'
        return RemediationOutcome('fixed', detail)
    detail = f'aligned {report.changed} host config(s); fingerprint marker refreshed'
    if stopped_pid is not None:
        detail = f'stopped stale daemon PID {stopped_pid}; {detail}'
    return RemediationOutcome('fixed', detail)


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
        )
        first_lines = out.stdout.strip().splitlines()
        if first_lines:
            return int(first_lines[0])
    except (subprocess.SubprocessError, OSError, ValueError):
        return None
    return None


def _remediate_daemon_pidfile(ctx: RemediationContext) -> RemediationOutcome:
    """Write daemon.pid from the bound port's observed PID (best-effort).

    Discovers the PID owning the configured port via ``netstat``/``lsof``
    and writes a recovery entry to ``~/.daecore/daemon.pid``. The written
    file carries ``_recovered=True`` so operators can identify it, and
    ``python_executable=None`` so ``_pidfile_claims_daemon`` treats the
    interpreter field as unrecorded (match-all). If PID discovery fails,
    surfaces operator instructions rather than writing an empty file.
    """
    return _apply_daemon_pidfile_plan(ctx, _resolve_daemon_pidfile_plan())


def _resolve_daemon_pidfile_plan() -> _DaemonPidfilePlan:
    """Freeze the observed listener PID and exact pidfile payload."""
    import json

    from daecore.doctor import remediation as _pkg
    from daecore.envconf import get as envconf_get
    from daecore.paths import home

    port = int(envconf_get('DAECORE_DAEMON_PORT'))
    host = '127.0.0.1'
    pidfile = home() / 'daemon.pid'
    if not _pkg._daemon_port_bound(host, port):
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
        owning_pid = _pkg._find_pid_owning_port(host, port)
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
    payload = json.dumps({
        'pid': owning_pid,
        'host': host,
        'port': port,
        'started_at': None,
        'idle_timeout_sec': None,
        'version': None,
        'python_executable': None,
        'config': None,
        '_recovered': True,
        '_recovered_at': time.time(),
    }, indent=2, default=str).encode('utf-8')
    return _DaemonPidfilePlan(host, port, pidfile, owning_pid, payload)


def _apply_daemon_pidfile_plan(
    ctx: RemediationContext,
    plan: _DaemonPidfilePlan,
) -> RemediationOutcome:
    """Validate and publish the frozen daemon pidfile plan."""
    from daecore.doctor import remediation as _pkg

    if plan.outcome is not None:
        return plan.outcome
    if plan.pidfile.exists():
        return RemediationOutcome(
            'error', f'{plan.pidfile} appeared after remediation planning',
        )
    if not _pkg._daemon_port_bound(plan.host, plan.port):
        return RemediationOutcome('skipped', 'daemon no longer bound; pidfile irrelevant')
    try:
        current_pid = _pkg._find_pid_owning_port(plan.host, plan.port)
    except Exception:  # noqa: BLE001 - applicability validation fails closed
        current_pid = None
    if current_pid != plan.owning_pid:
        return RemediationOutcome(
            'error',
            'daemon listener ownership changed after remediation planning',
        )
    if ctx.dry_run:
        return RemediationOutcome(
            'fixed',
            f'[dry-run] would write {plan.pidfile} with pid={plan.owning_pid}',
        )
    from daecore._atomic_file import atomic_write_bytes

    try:
        plan.pidfile.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return RemediationOutcome('error', f'failed to create pidfile directory: {exc}')
    if plan.payload is None or not atomic_write_bytes(plan.pidfile, plan.payload):
        return RemediationOutcome('error', f'failed to write {plan.pidfile}')
    return RemediationOutcome(
        'fixed', f'wrote {plan.pidfile} from observed PID {plan.owning_pid}',
    )

def _remediate_daemon(ctx: RemediationContext) -> RemediationOutcome:
    """Composite repair for the merged ``daemon`` row.

    Re-probes each arm's own precondition at fix time and runs only the
    applicable sub-repairs: pidfile recovery when the pidfile arm is not
    healthy, stale-daemon replacement when /health is degraded. Each
    sub-repair additionally re-verifies reality itself, so a condition
    that cleared between check and fix lands on 'skipped'.
    """
    from daecore.doctor.checks.daemon_health import (
        _capture_daemon_snapshot,
        _daemon_http_health_finding,
        _daemon_pidfile_finding,
    )

    outcomes: list[tuple[str, RemediationOutcome]] = []
    try:
        snapshot = _capture_daemon_snapshot()
        pidfile_status = _daemon_pidfile_finding(snapshot).status
    except Exception as exc:  # noqa: BLE001 - a broken probe must surface, not crash
        return RemediationOutcome(
            'error', f'daemon pidfile probe failed: {type(exc).__name__}: {exc}',
        )
    if pidfile_status != 'OK':
        outcomes.append(('pidfile', _remediate_daemon_pidfile(ctx)))
    try:
        health_status = _daemon_http_health_finding(snapshot).status
    except Exception as exc:  # noqa: BLE001 - a broken probe must surface, not crash
        return RemediationOutcome(
            'error', f'daemon health probe failed: {type(exc).__name__}: {exc}',
        )
    if health_status != 'OK':
        outcomes.append(('health', _remediate_daemon_health_stale_fp(ctx)))
    if not outcomes:
        return RemediationOutcome(
            'skipped', 'no daemon condition present at fix time',
        )
    detail = '; '.join(
        f'{label}: {outcome.detail}' for label, outcome in outcomes
    )
    for status in ('error', 'prompt-required', 'fixed'):
        if any(outcome.status == status for _label, outcome in outcomes):
            return RemediationOutcome(status, detail)
    return RemediationOutcome('skipped', detail)
