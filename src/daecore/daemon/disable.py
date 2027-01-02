"""Identity-safe process shutdown under the installation disable fence."""
from __future__ import annotations

from dataclasses import dataclass

from daecore import envconf
from daecore.daemon import replacement, spawning, trust
from daecore.relay_support import processes


@dataclass(frozen=True)
class DaemonControlResult:
    """Outcome of the singleton-daemon leg of a lifecycle transition."""

    status: str
    detail: str


#: Wait budget for the port going down after termination could not be
#: confirmed. A host slow enough to lose the process-exit race is slow enough
#: that the default probe window is the wrong thing to judge it by.
_DEGRADED_TCP_DOWN_TIMEOUT_SEC = 15.0
#: A disable sentinel can make Daecore release its listener between the first
#: TCP probe and the health/pidfile ownership reads. Give that narrow race one
#: short settle window without making a genuinely foreign port stall the CLI.
_IDENTITY_SETTLE_TIMEOUT_SEC = 1.0


#: Exit budget for the PROCESS after its port already went down. The port
#: going down proves the listener is gone, not the process; a daemon reported
#: 'stopped' while provably alive would leave it untracked once the pidfile
#: clears. Restart separately owns its process-exit budget.
_DEGRADED_PROCESS_EXIT_TIMEOUT_SEC = 10.0

#: How long to wait for the lease after a hanging start was stopped.
_SETTLED_LEASE_TIMEOUT_SEC = 5.0


def _drop_stale_pidfile() -> None:
    """Remove a pidfile whose recorded process is provably gone.

    A pidfile outliving its daemon is not inert: pids are reused, so a later
    lifecycle command can read it, find the recycled pid alive, and treat an
    unrelated process as the daemon. Only a pid proven dead is cleared --
    anything unreadable or still running is left exactly as found.
    """
    try:
        pidfile = trust.pidfile_record()
        if pidfile is None:
            return
        pid = pidfile.pid
        if pid is None:
            return
    except (KeyError, TypeError, ValueError, OSError):
        return
    if processes.pid_is_alive(pid):
        return
    try:
        from daecore.daemon.pidfile import remove_pidfile

        remove_pidfile(trust.pidfile_path(), expected_pid=pid)
    except OSError:
        pass


def _preserve_shutdown_identity(*, pid: int, host: str, port: int) -> None:
    """Retain a durable handle when an owned daemon released its listener but lived.

    The serving process removes the ordinary pidfile when its HTTP main thread
    unwinds.  Watchdog or another non-daemon worker can still keep the process
    alive after that cleanup.  Re-publishing the captured identity under the
    lifecycle lease prevents an exit-1 stop from losing the only actionable
    process handle; the disable sentinel simultaneously prevents a replacement
    daemon from racing this recovery record.
    """
    from daecore.daemon.pidfile import (
        PIDFILE_SCHEMA,
        STATE_SHUTDOWN_INCOMPLETE,
        write_pidfile,
    )

    path = trust.pidfile_path()
    payload = {
        'schema': PIDFILE_SCHEMA,
        'state': STATE_SHUTDOWN_INCOMPLETE,
        'host': host,
        'pid': int(pid),
        'port': int(port),
    }
    try:
        write_pidfile(path, payload)
    except OSError:
        # The returned error still names the captured PID. Persistence is
        # defense-in-depth and must never hide the primary shutdown verdict.
        pass


def stop_disabled_daemon() -> DaemonControlResult:
    """Stop the owned singleton and hold off racing daemon startups."""
    from daecore.lifecycle_gate import (
        LifecycleGateError,
        LifecycleMode,
        acquire_lifecycle_lease,
    )
    from daecore.relay_support import identity

    def acquire(seconds):
        return acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='disable', timeout_sec=seconds)

    try:
        attempt = acquire(float(envconf.get('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC')))
        # A service that is still starting stops by itself after its current step. If it hangs in that step, stop it here.
        if attempt.lease is None and spawning.settle_abandoned_start(*trust.resolve_endpoint()[1:3]):
            attempt = acquire(_SETTLED_LEASE_TIMEOUT_SEC)
    except (LifecycleGateError, OSError, TypeError, ValueError) as exc:
        from daecore.term import reason

        return DaemonControlResult('error', f'could not acquire lifecycle control: {reason(exc)}')
    if attempt.lease is None:
        return DaemonControlResult(
            'error',
            attempt.decision.reason or 'another lifecycle operation is active',
        )

    lease = attempt.lease
    try:
        _url, host, port, _explicit_url = trust.resolve_endpoint()
        if not identity.tcp_alive(host, port):
            _drop_stale_pidfile()
            return DaemonControlResult('absent', f'{host}:{port} was not running')

        health = trust.proof_health(host, port)
        health_owned = identity.health_identifies_daecore(health)
        pid = (
            trust.owned_daemon_pid(host, port, health=health)
            if health_owned
            else None
        )
        if pid is None:
            if spawning.settle_abandoned_start(host, port):
                _drop_stale_pidfile()
                return DaemonControlResult(
                    'stopped',
                    f'{host}:{port} is down; a Daecore start that never '
                    'published its identity was stopped',
                )
            if replacement.wait_for_endpoint_down(
                host, port, _IDENTITY_SETTLE_TIMEOUT_SEC,
            ):
                _drop_stale_pidfile()
                return DaemonControlResult(
                    'absent',
                    f'{host}:{port} went away before ownership could be verified',
                )
            return DaemonControlResult(
                'unowned',
                f'the listener on {host}:{port} was not proven to be the '
                'same Daecore process named by this installation pidfile and '
                'was left running',
            )

        # Freeze the owned process identity, its PID and published start
        # token, before graceful drain.  The drain can unwind the HTTP main
        # thread, whose finally block removes daemon.pid, while
        # watchdog/native workers still keep Python alive.  Reading the
        # pidfile after drain turns that dangerous half-shutdown into
        # ``pid is None``, which no longer proves anything about the process
        # and therefore cannot close out a shutdown.
        start = trust.published_start_token(pid)
        drain = replacement.request_replacement(host, port, expected_pid=pid)
        if drain == 'unproven':
            # The disable fence can make the captured daemon exit between
            # discovery and authentication. Observe absence without gaining
            # permission to signal a process or rewrite its identity record.
            if (replacement.wait_for_endpoint_down(host, port, _IDENTITY_SETTLE_TIMEOUT_SEC)
                    and processes.wait_for_process_exit(pid, _IDENTITY_SETTLE_TIMEOUT_SEC)):
                return DaemonControlResult(
                    'absent',
                    f'Daecore pid {pid} exited and {host}:{port} closed '
                    'before shutdown authentication completed',
                )
            return DaemonControlResult(
                'unowned',
                f'the listener on {host}:{port} could not be authenticated '
                'as the captured Daecore process and was left running',
            )
        if drain == 'refused':
            return DaemonControlResult(
                'error', 'Daecore refused shutdown and was left running',
            )
        # A termination that could not be confirmed inside its own poll budget
        # is not yet a failure: a loaded host can take longer to tear a process
        # down than to release its listener, so the port is asked -- with a
        # wider budget -- before the process is re-polled below. The port going
        # down is a precondition for a clean stop, never the proof of one.
        terminated = replacement.stop_drained_daemon(host, port, pid, start)
        port_down = (
            replacement.wait_for_endpoint_down(host, port)
            if terminated
            else replacement.wait_for_endpoint_down(
                host, port, _DEGRADED_TCP_DOWN_TIMEOUT_SEC
            )
        )
        if not port_down:
            if not terminated:
                return DaemonControlResult(
                    'error',
                    f'Daecore pid {pid} did not exit and {host}:{port} is '
                    f'still reachable',
                )
            return DaemonControlResult(
                'error',
                f'{host}:{port} remained reachable after shutdown',
            )
        if not terminated and not processes.wait_for_process_exit(
            pid, _DEGRADED_PROCESS_EXIT_TIMEOUT_SEC,
        ):
            # The port settled but the process did not. Reporting 'stopped'
            # here would exit 0 with a live daemon, and clearing the pidfile
            # would discard the only remaining handle on it — the exact state
            # `_drop_stale_pidfile` promises never to create. The pidfile
            # stays and the operator gets the pid.
            _preserve_shutdown_identity(pid=pid, host=host, port=port)
            return DaemonControlResult(
                'error',
                f'Daecore pid {pid} released {host}:{port} but did not exit; '
                f'the pidfile was kept or restored as a recovery identity — '
                f'stop pid {pid} manually, then re-run',
            )
        try:
            from daecore.daemon.pidfile import remove_pidfile

            if not remove_pidfile(trust.pidfile_path(), expected_pid=pid):
                return DaemonControlResult(
                    'error',
                    'Daecore stopped, but its pidfile changed ownership before '
                    'cleanup and was left untouched',
                )
        except OSError:
            return DaemonControlResult(
                'error', 'Daecore stopped, but its pidfile could not be removed',
            )
        if not terminated:
            return DaemonControlResult(
                'stopped',
                f'{host}:{port} is down; pid {pid} exited after its own '
                f'termination poll timed out',
            )
        return DaemonControlResult('stopped', f'{host}:{port} is down')
    except Exception as exc:  # noqa: BLE001 - convert process faults to CLI state
        from daecore.term import reason

        return DaemonControlResult('error', f'Daecore shutdown failed: {reason(exc)}')
    finally:
        lease.release()
