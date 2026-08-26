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

#: Wait budget for the port going down after termination could not be
#: confirmed. A host slow enough to lose the process-exit race is slow enough
#: that the default probe window is the wrong thing to judge it by.
_DEGRADED_TCP_DOWN_TIMEOUT_SEC = 15.0

#: Exit budget for the PROCESS after its port already went down. The port
#: going down proves the listener is gone, not the process: a replacement
#: spawned beside a still-live daemon races it for the store and index, with
#: the survivor no longer tracked by any pidfile. Teardown on a loaded host
#: takes seconds; a process still alive after this budget is stuck, and stuck
#: is a failure the operator must see, never a caveat.
_DEGRADED_PROCESS_EXIT_TIMEOUT_SEC = 10.0


def cmd_restart(args, *, flow=None) -> int:
    """Render the connected lifecycle register around a daemon replacement."""
    if flow is not None:
        return _cmd_restart(args, flow=flow, finish=False)
    with term.lifecycle('Daemon restart', stream=sys.stdout) as owned_flow:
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
        _launcher_package_version,
        _pidfile_daemon_pid,
        _pidfile_path,
        _read_daemon_health,
        _request_daemon_replace,
        _resolve_daemon_url,
        _spawn_and_wait_with_backoff,
        _tcp_alive,
        _terminate_pid,
        _wait_for_process_down,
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
        detail=f'{host}:{port}',
    )
    flow.stage('preflight', 'Verifying daemon ownership', detail='before termination')

    t_start = time.monotonic()
    # A process that outlived its own termination poll is the one fact a
    # successful restart still owes the operator: the rail collapses its
    # intermediate lines on success, so the caveat has to ride the verdict.
    lingering_pid: int | None = None

    if _tcp_alive(host, port):
        # Destructive control requires two observations of the same process:
        # the endpoint must answer as Daecore and the trusted local pidfile
        # must name that health response's PID. Either observation alone can
        # be stale or can refer to another machine.
        claims_daecore = _health_claims_daecore(old_health)
        pid = (
            _pidfile_daemon_pid(host, port, health=old_health)
            if claims_daecore
            else None
        )
        if pid is None:
            term.step(
                'fail', 'daemon ownership not proven',
                detail=(
                    f'{host}:{port} is bound, but /health and this '
                    'installation pidfile do not identify the same Daecore '
                    'process; no process was terminated. Inspect `daecore '
                    'status` or choose a free DAECORE_DAEMON_PORT'
                ),
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        flow.stage('apply', 'Draining and stopping daemon', detail=f'{host}:{port}')
        with term.task('Draining and stopping daemon', stream=sys.stdout) as step:
            stop_detail = None
            candidate_version = _launcher_package_version()
            if candidate_version is None:
                step.stop('fail', detail='runtime version unavailable')
                term.step(
                    'fail',
                    'the active runtime version could not be verified',
                    detail='no process was terminated; run `daecore update`',
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
            drain = _request_daemon_replace(
                host, port, target_version=candidate_version,
            )
            if drain == 'refused':
                # The daemon proved it is newer than the runtime this restart
                # would spawn. Terminating it would downgrade the serving
                # code; converging the pointer belongs to the update owner.
                step.stop('fail', detail='replacement refused')
                term.step(
                    'fail',
                    'the running daemon is newer than the active runtime',
                    detail=(
                        'no process was terminated; run `daecore update` to '
                        'converge the runtime and daemon'
                    ),
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
            # A termination the poll budget could not confirm is not yet a
            # reason to abandon the restart: rebinding needs the port free,
            # and a loaded host can release the listener well before the
            # process finishes tearing down. Ask the port with a wider budget
            # and let it settle the verdict.
            terminated = _terminate_pid(pid)
            if not terminated:
                lingering_pid = pid
                stop_detail = (
                    f'pid {pid} exited after its own termination poll timed '
                    'out; the exit was confirmed before any replacement spawned'
                )
            port_down = (
                _wait_for_tcp_down(host, port)
                if terminated
                else _wait_for_tcp_down(host, port, _DEGRADED_TCP_DOWN_TIMEOUT_SEC)
            )
            if not port_down:
                step.stop('fail', detail='port still bound')
                term.step(
                    'fail',
                    f'{host}:{port} is still bound after termination'
                    + ('' if terminated else f' and daemon pid {pid} did not terminate'),
                    detail='another process may own the port; no replacement was spawned',
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
            if not terminated and not _wait_for_process_down(
                pid, _DEGRADED_PROCESS_EXIT_TIMEOUT_SEC,
            ):
                # The port settled but the process did not: this is the one
                # shape where proceeding would leave two daemons against the
                # same store with the survivor untracked. The pidfile stays —
                # it is the only remaining handle on that process.
                step.stop('fail', detail=f'pid {pid} is still alive')
                term.step(
                    'fail',
                    f'daemon pid {pid} released {host}:{port} but did not exit',
                    detail=(
                        'no replacement was spawned and the pidfile was kept; '
                        f'stop pid {pid} manually, then re-run `daecore restart`'
                    ),
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
            try:
                from daecore.daemon.pidfile import remove_pidfile

                if not remove_pidfile(_pidfile_path(), expected_pid=pid):
                    step.stop('fail', detail='pidfile ownership changed')
                    term.step(
                        'fail',
                        'daemon stopped, but its pidfile changed ownership',
                        detail='no replacement was spawned; retry after inspection',
                        stream=sys.stderr,
                    )
                    return exit_codes.FAILED
            except OSError as exc:
                step.stop('fail', detail='pidfile cleanup failed')
                term.step(
                    'fail',
                    'daemon stopped, but its pidfile could not be removed',
                    detail=str(exc),
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
            step.stop('ok', detail=stop_detail)
    else:
        # Not wrapped in `with`: render the skip line directly rather than
        # entering a live task just to skip it.
        term.step('skip', 'Daemon stop', detail='not running',
                   stream=sys.stdout)

    flow.stage('apply', 'Spawning replacement daemon', detail=f'{host}:{port}')
    with term.task('Spawning daemon', stream=sys.stdout) as step:
        if not _spawn_and_wait_with_backoff(host, port, explicit_url):
            try:
                from daecore.config.application import inspect_config_application

                application = inspect_config_application(daemon_running=False)
            except Exception:  # noqa: BLE001 - preserve the original spawn failure
                application = None
            if (
                application is not None
                and application.hard_refresh_required is True
            ):
                step.stop('fail', detail='refresh required')
                term.step(
                    'fail',
                    'requested index/model configuration is not published',
                    detail=(
                        'run `daecore refresh` before starting the daemon; '
                        'the last published generation remains intact'
                    ),
                    stream=sys.stderr,
                )
            else:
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

    flow.stage(
        'verify',
        'Verifying replacement daemon',
        detail='health endpoint confirmed the new runtime',
    )
    elapsed = time.monotonic() - t_start
    if lingering_pid is not None:
        term.step(
            'info', f'old pid {lingering_pid} was slow to exit',
            detail='its exit was confirmed before the replacement spawned',
            stream=sys.stdout,
        )
    if finish:
        detail = (
            f'daemon restarted and verified in {elapsed:.1f}s; connected '
            'relays reattach on the next tool call'
        )
        if lingering_pid is not None:
            detail += (
                f'; old pid {lingering_pid} was slow to exit (exit confirmed '
                'before the replacement spawned)'
            )
        flow.finish('ready', detail=detail)
    return exit_codes.OK


__all__ = ['cmd_restart']
