"""`daecore restart` — swap the daemon in place; connected hosts stay attached.

Host MCP sessions terminate at the relay (the stdio<->HTTP proxy), never at
the daemon itself, so replacing the daemon does not invalidate any host
connection. Relays running the reconnect loop ride the swap and the next
tool call lands on the fresh daemon — no `/mcp` reconnect, no host restart.

The verb composes the launcher's own lifecycle primitives (graceful drain
request, pidfile-proven termination, abandoned-start settlement,
spawn-with-backoff, fingerprint-validated health) so restart can never drift
from what the launcher itself trusts when it decides whether a daemon is
healthy.
"""
from __future__ import annotations

import sys

from daecore import exit_codes, term
from daecore.relay_support import processes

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
    # A restart takes seconds and acts on no target worth naming: no header.
    with term.lifecycle(None, stream=sys.stdout) as owned_flow:
        rc = _cmd_restart(args, flow=owned_flow, finish=True)
        if not owned_flow.finished:
            owned_flow.finish(
                'complete' if rc == exit_codes.OK else 'failed',
                detail='restart did not confirm Daecore is healthy',
            )
        return rc


def _cmd_restart(args, *, flow, finish: bool) -> int:
    """Drain and terminate the running daemon, spawn a fresh one, and verify
    the new runtime fingerprint answers on /health. A daemon that is not
    running is simply started — restart is idempotent toward 'running'."""
    from daecore.daemon import replacement, spawning, trust
    from daecore.daemon.spawn_guard import (
        daemon_spawn_refusal,
        is_peer_startup,
        render_daemon_spawn_refusal,
    )
    from daecore.relay_support import identity, spawn_tracking

    url, host, port, explicit_url = trust.resolve_endpoint()
    refusal = daemon_spawn_refusal()
    peer_starting = is_peer_startup(refusal)
    if refusal is not None and not peer_starting:
        flow.stage(
            'failed',
            'Restart refused',
            detail='restart refused while lifecycle maintenance is active',
        )
        render_daemon_spawn_refusal(refusal)
        return exit_codes.FAILED
    flow.stage(
        'resolved',
        'Resolved the Daecore endpoint',
        detail=f'{host}:{port}',
    )
    flow.stage('preflight', 'Verifying Daecore ownership', detail='before termination')

    # A process that outlived its own termination poll is the one fact a
    # successful restart still owes the operator: the flow collapses its
    # intermediate lines on success, so the caveat has to ride the verdict.
    lingering_pid: int | None = None
    was_running = False

    def peer_replaced_daemon() -> bool:
        # Once the old PID is confirmed gone, a peer can bind and publish
        # before our port poll or expected-PID cleanup. Never erase its record.
        decision = daemon_spawn_refusal()
        if decision is not None:
            return is_peer_startup(decision)
        return trust.daemon_trusted(host, port, explicit_url=explicit_url)

    pid: int | None = None
    if not peer_starting and trust.endpoint_taken(host, port):
        was_running = True
        # Destructive control requires two observations of the same process:
        # the endpoint must answer as Daecore and the trusted local pidfile
        # must name that health response's PID. The replacement request must
        # then authenticate that same PID before it can be signalled.
        old_health = trust.proof_health(host, port)
        claims_daecore = identity.health_identifies_daecore(old_health)
        pid = (
            trust.owned_daemon_pid(host, port, health=old_health)
            if claims_daecore
            else None
        )
        # Without that proof, only the spawn election's settlement may stop
        # a process: one an abandoned start left without a published identity.
        if pid is None and not spawning.settle_abandoned_start(host, port):
            term.step(
                'fail', 'Daecore ownership not proven',
                detail=(
                    f'{host}:{port} is bound, but /health and this '
                    'installation pidfile do not identify the same Daecore '
                    'process, and no abandoned Daecore start holds it; no '
                    'process was terminated. '
                    + (
                        "If it is this installation's Daecore, run `daecore "
                        'disable`, then `daecore enable`'
                        if claims_daecore
                        else 'Stop the program using it, or set a free '
                        '[setup.daemon] port in daecore.toml and run `daecore setup`'
                    )
                ),
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        if pid is None:
            term.step(
                'info', 'Stopped a Daecore start that never published its identity',
                detail=f'{host}:{port} is free', stream=sys.stdout,
            )

    if peer_starting:
        term.step('info', 'Another Daecore start is in progress', stream=sys.stdout)
    elif pid is not None:
        start = trust.published_start_token(pid)
        flow.stage('apply', 'Draining and stopping Daecore', detail=f'{host}:{port}')
        with term.task('Draining and stopping Daecore', stream=sys.stdout) as step:
            stop_detail = None
            candidate_version = trust.serving_version()
            if candidate_version is None:
                step.stop('fail', detail='runtime version unavailable')
                term.step(
                    'fail',
                    'The active runtime version could not be verified',
                    detail='no process was terminated; run `daecore update`',
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
            drain = replacement.request_replacement(
                host, port, expected_pid=pid, target_version=candidate_version,
            )
            if drain == 'unproven':
                step.stop('fail', detail='identity unproven')
                term.step(
                    'fail', 'Daecore identity could not be authenticated',
                    detail='no process was terminated; inspect `daecore status`',
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
            if drain == 'refused':
                # The daemon proved it is newer than the runtime this restart
                # would spawn. Terminating it would downgrade the serving
                # code; converging the pointer belongs to the update owner.
                step.stop('fail', detail='replacement refused')
                term.step(
                    'fail',
                    'The running Daecore is newer than the active runtime',
                    detail=(
                        'no process was terminated; run `daecore update` to '
                        'bring the runtime up to date'
                    ),
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
            # A termination the poll budget could not confirm is not yet a
            # reason to abandon the restart: rebinding needs the port free,
            # and a loaded host can release the listener well before the
            # process finishes tearing down. Ask the port with a wider budget
            # and let it settle the verdict.
            terminated = replacement.stop_drained_daemon(host, port, pid, start)
            old_exit_confirmed = terminated
            if not terminated:
                lingering_pid = pid
                stop_detail = (
                    f'pid {pid} exited after its own termination poll timed '
                    'out; the exit was confirmed before restart completed'
                )
            port_down = (
                replacement.wait_for_endpoint_down(host, port)
                if terminated
                else replacement.wait_for_endpoint_down(host, port, _DEGRADED_TCP_DOWN_TIMEOUT_SEC)
            )
            if not port_down:
                if not old_exit_confirmed:
                    old_exit_confirmed = processes.wait_for_process_exit(
                        pid, _DEGRADED_PROCESS_EXIT_TIMEOUT_SEC,
                    )
                if old_exit_confirmed and peer_replaced_daemon():
                    peer_starting = True
                else:
                    step.stop('fail', detail='port still bound')
                    term.step(
                        'fail',
                        f'{host}:{port} is still bound after termination'
                        + ('' if old_exit_confirmed else f' and Daecore pid {pid} did not exit'),
                        detail='another process may own the port; no replacement was spawned',
                        stream=sys.stderr,
                    )
                    return exit_codes.FAILED
            if not old_exit_confirmed and not processes.wait_for_process_exit(
                pid, _DEGRADED_PROCESS_EXIT_TIMEOUT_SEC,
            ):
                # The port settled but the process did not: this is the one
                # shape where proceeding would leave two daemons against the
                # same store with the survivor untracked. The pidfile stays —
                # it is the only remaining handle on that process.
                step.stop('fail', detail=f'pid {pid} is still alive')
                term.step(
                    'fail',
                    f'Daecore pid {pid} released {host}:{port} but did not exit',
                    detail=(
                        'no replacement was spawned and the pidfile was kept; '
                        f'stop pid {pid} manually, then re-run `daecore restart`'
                    ),
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
            try:
                from daecore.daemon.pidfile import remove_pidfile

                if not remove_pidfile(trust.pidfile_path(), expected_pid=pid):
                    if peer_replaced_daemon():
                        peer_starting = True
                    else:
                        step.stop('fail', detail='pidfile ownership changed')
                        term.step(
                            'fail',
                            'Daecore stopped, but its pidfile changed ownership',
                            detail='no replacement was spawned; retry after inspection',
                            stream=sys.stderr,
                        )
                        return exit_codes.FAILED
            except OSError as exc:
                step.stop('fail', detail='pidfile cleanup failed')
                term.step(
                    'fail',
                    'Daecore stopped, but its pidfile could not be removed',
                    detail=term.reason(exc),
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
            step.stop('ok', detail=stop_detail)

    start_label = 'Waiting for another Daecore start' if peer_starting else 'Starting Daecore'
    flow.stage('apply', start_label, detail=f'{host}:{port}')
    with term.task(start_label, stream=sys.stdout) as step:
        ready = (
            spawning.wait_for_peer_daemon(host, port, explicit_url=explicit_url)
            if peer_starting else spawning.spawn_and_wait(host, port, explicit_url)
        )
        if not ready:
            from daecore.paths import home

            if spawn_tracking.pending_spawn_message(home()):
                # The coordinator already named the earlier start and its
                # remaining wait. Preserve that cause instead of replacing it.
                step.stop('fail', detail='an earlier start is still in progress')
                return exit_codes.FAILED
            if peer_starting:
                step.stop('fail', detail='the other start did not become healthy')
                return exit_codes.FAILED
            try:
                from daecore.config import inspect_config_application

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
                    'Requested index/model configuration is not published',
                    detail=(
                        'run `daecore refresh` before starting Daecore; '
                        'the last published generation remains intact'
                    ),
                    stream=sys.stderr,
                )
            else:
                step.stop('fail', detail='never became healthy')
                term.step(
                    'fail', 'Daecore did not become healthy',
                    detail=(
                        f'{host}:{port}; check ~/.daecore/daemon-boot.log for the '
                        'startup error, then re-run `daecore restart`'
                    ),
                    stream=sys.stderr,
                )
            return exit_codes.FAILED
        step.stop('ok')

    return _report_verified(flow, was_running=was_running, lingering_pid=lingering_pid, finish=finish)


def _report_verified(flow, *, was_running: bool, lingering_pid: int | None, finish: bool) -> int:
    """Report the new Daecore as verified, and close the flow when this command owns it."""
    flow.stage(
        'verify',
        'Verifying Daecore health',
        detail='health endpoint confirmed the new runtime',
    )
    if lingering_pid is not None:
        term.step(
            'info', f'Old pid {lingering_pid} was slow to exit',
            detail='its exit was confirmed before restart completed',
            stream=sys.stdout,
        )
    if finish:
        detail = (
            f'Daecore {"restarted" if was_running else "started"} and verified; '
            'connected agents reconnect on their next tool call'
        )
        if lingering_pid is not None:
            detail += (
                f'; old pid {lingering_pid} was slow to exit (exit confirmed '
                'before restart completed)'
            )
        flow.finish('ready', detail=detail)
    return exit_codes.OK


__all__ = ['cmd_restart']
