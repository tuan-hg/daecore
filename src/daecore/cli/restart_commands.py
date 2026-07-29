"""`daecore restart` — swap the daemon in place; connected hosts stay attached.

Host MCP sessions terminate at the relay (the stdio<->HTTP proxy), never at
the daemon itself, so replacing the daemon does not invalidate any host
connection. Relays running the reconnect loop ride the swap and the next
tool call lands on the fresh daemon — no `/mcp` reconnect, no host restart.

The verb composes the launcher's own lifecycle primitives (graceful drain
request, pidfile-proven termination, spawn-with-backoff, fingerprint-validated
health) so restart can never drift from what the launcher itself trusts when
it decides whether a daemon is healthy.
"""
from __future__ import annotations

import sys

from daecore import term
from daecore.cli import exit_codes


def _fingerprint_tag(payload: dict | None) -> str:
    if not isinstance(payload, dict):
        return 'unreachable'
    fingerprint = payload.get('runtime_fingerprint')
    version = payload.get('version')
    tag = str(fingerprint)[:8] if fingerprint else 'unknown'
    return f'{tag} (v{version})' if version else tag


def cmd_restart(args, *, flow=None) -> int:
    """Render the connected lifecycle register around a daemon replacement."""
    if flow is not None:
        return _cmd_restart(args, flow=flow, finish=False)
    with term.lifecycle('daecore restart', stream=sys.stdout) as owned_flow:
        rc = _cmd_restart(args, flow=owned_flow, finish=True)
        if not owned_flow.finished:
            owned_flow.finish(
                'complete' if rc == exit_codes.OK else 'failed',
                detail='restart did not reach verified daemon health',
            )
        return rc


def _cmd_restart(args, *, flow, finish: bool) -> int:
    """Drain and terminate the running daemon, spawn a fresh one, and verify
    the new runtime fingerprint answers on /health. A daemon that is not
    running is simply started — restart is idempotent toward 'running'."""
    import time

    from daecore.daemon.spawn_guard import (
        daemon_spawn_refusal,
        render_daemon_spawn_refusal,
    )
    from daecore.scripts.mcp_launcher import (
        _health_claims_daecore,
        _pidfile_claims_daemon,
        _pidfile_daemon_pid,
        _pidfile_path,
        _read_daemon_health,
        _request_daemon_replace,
        _resolve_daemon_url,
        _spawn_and_wait_with_backoff,
        _tcp_alive,
        _terminate_pid,
        _wait_for_tcp_down,
    )

    url, host, port, explicit_url = _resolve_daemon_url()
    refusal = daemon_spawn_refusal()
    if refusal is not None:
        flow.stage(
            'failed',
            'Restart refused',
            detail='restart refused while lifecycle maintenance is active',
        )
        render_daemon_spawn_refusal(refusal)
        return exit_codes.FAILED
    old_health = _read_daemon_health(host, port)
    flow.stage(
        'resolved',
        'Resolved daemon replacement',
        detail=f'{host}:{port}; current={_fingerprint_tag(old_health)}',
    )
    flow.stage('preflight', 'Daemon ownership', detail='verify before termination')
    term.step('info', 'running', detail=_fingerprint_tag(old_health), stream=sys.stdout)

    t_start = time.monotonic()

    if _tcp_alive(host, port):
        # Termination needs PROOF the port belongs to this process: either the health
        # endpoint answers as Daecore, or the pidfile passes the launcher's
        # full identity check (interpreter, config, runtime fingerprint).
        # A bare host/port pidfile match is not proof — a stale file plus a
        # recycled PID would have restart killing an unrelated process.
        claims_daecore = _health_claims_daecore(old_health)
        if not claims_daecore and not _pidfile_claims_daemon(host, port):
            term.step(
                'fail', 'daemon ownership not proven',
                detail=(
                    f'{host}:{port} is bound, but neither /health nor a trusted '
                    'pidfile identifies Daecore; no process was terminated. Stop '
                    'the process manually or choose a free DAECORE_DAEMON_PORT'
                ),
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        flow.stage('apply', 'Drain and stop daemon', detail=f'{host}:{port}')
        with term.task('drain and stop daemon', stream=sys.stdout) as step:
            stop_detail = None
            if claims_daecore:
                _request_daemon_replace(host, port)
            pid = _pidfile_daemon_pid(host, port)
            if pid is None:
                stop_detail = (
                    'no live pidfile claims this port; ownership depends on the '
                    'port reaching the stopped state'
                )
            if pid is not None and not _terminate_pid(pid):
                step.stop('fail', detail='did not terminate')
                term.step(
                    'fail', f'daemon pid {pid} did not terminate',
                    detail='the existing daemon state is unchanged', stream=sys.stderr,
                )
                return exit_codes.FAILED
            if not _wait_for_tcp_down(host, port):
                step.stop('fail', detail='port still bound')
                term.step(
                    'fail', f'{host}:{port} is still bound after termination',
                    detail='another process may own the port; no replacement was spawned',
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
            try:
                _pidfile_path().unlink(missing_ok=True)
            except OSError:
                pass
            step.stop('ok', detail=stop_detail)
    else:
        # Not wrapped in `with`: render the skip line directly rather than
        # entering a live task just to skip it.
        term.step('skip', 'drain and stop daemon', detail='not running',
                  stream=sys.stdout)

    flow.stage('apply', 'Spawn replacement daemon', detail=f'{host}:{port}')
    with term.task('spawn daemon', stream=sys.stdout) as step:
        if not _spawn_and_wait_with_backoff(host, port, explicit_url):
            step.stop('fail', detail='never became healthy')
            term.step(
                'fail', 'replacement daemon did not become healthy',
                detail=(
                    f'{host}:{port}; check ~/.daecore/daemon-boot.log for the '
                    'spawn failure, then re-run `daecore restart`'
                ),
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        step.stop('ok')

    new_health = _read_daemon_health(host, port)
    flow.stage(
        'verify',
        'Verify runtime fingerprint',
        detail=f'{_fingerprint_tag(old_health)} -> {_fingerprint_tag(new_health)}',
    )
    elapsed = time.monotonic() - t_start
    term.step('info', 'was', detail=_fingerprint_tag(old_health), stream=sys.stdout)
    term.step('ok', 'now', detail=_fingerprint_tag(new_health), stream=sys.stdout)
    _reattach_note = (
        'connected hosts reattach through their relay on the next tool call'
    )
    term.step('info', _reattach_note, stream=sys.stdout)
    if finish:
        flow.finish(
            'ready',
            detail=(
                f'restarted in {elapsed:.1f}s; connected relays reattach on the '
                'next tool call'
            ),
        )
    return exit_codes.OK


__all__ = ['cmd_restart']
