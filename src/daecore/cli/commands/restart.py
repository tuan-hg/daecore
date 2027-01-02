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

import contextlib
import io
import sys

from daecore import exit_codes, term
from daecore.relay_support import processes

PORT_SECONDS = 15.0
"""How long the port may stay taken after a stop that could not be confirmed: such a machine is slow."""
EXIT_SECONDS = 10.0
"""How long the process may outlive its port. A replacement started beside it would race it for the store and the index,
and no pidfile would name it any more."""


class NotRestarted(Exception):
    """Daecore did not restart. One row tells why: what happened, and what to do about it."""

    def __init__(self, label: str, detail: str | None = None, fix: str | None = None) -> None:
        super().__init__(label)
        self.detail, self.fix = detail, fix


def cmd_restart(args, *, flow=None) -> int:
    """Replace the running Daecore, or start it when none runs. A larger command passes its ``flow`` and tells the
    result itself."""
    if flow is not None:
        return exit_codes.FAILED if _restarted(flow) is None else exit_codes.OK
    # A restart takes seconds and acts on no target worth naming: no header.
    with term.lifecycle(None, stream=sys.stdout) as own:
        done = _restarted(own)
        if done is None:
            own.finish('failed', title='Daecore did not restart')
            return exit_codes.FAILED
        own.finish('ready', title=f'Daecore {done.did}', detail=done.note)
        return exit_codes.OK


def _restarted(flow) -> Restart | None:
    """The finished restart, or ``None`` once the row of its failure is written."""
    restart = Restart(flow)
    try:
        restart.run()
    except NotRestarted as problem:
        term.step('fail', str(problem), detail=problem.detail, fix=problem.fix, stream=sys.stderr)
        return None
    return restart


class Restart:
    """One replacement of the running Daecore: prove which process it is, stop it, then start a fresh one."""

    def __init__(self, flow) -> None:
        from daecore.daemon import trust

        self._flow = flow
        _url, self._host, self._port, self._explicit_url = trust.resolve_endpoint()
        self.was_running = False
        self._peer_starting = False
        self._slow_pid: int | None = None

    @property
    def did(self) -> str:
        return 'restarted' if self.was_running else 'started'

    @property
    def note(self) -> str:
        """What to know with the result. An old process that was slow to end is worth telling, because a stuck one is a
        failure."""
        note = 'open agent sessions reconnect by themselves'
        return note if self._slow_pid is None else f'{note}; the old process {self._slow_pid} was slow to exit'

    @property
    def _address(self) -> str:
        return f'{self._host}:{self._port}'

    def run(self) -> None:
        """Do it, or raise :class:`NotRestarted`."""
        from daecore.daemon.spawn_guard import (
            daemon_spawn_refusal,
            describe_spawn_refusal,
            is_peer_startup,
        )

        refusal = daemon_spawn_refusal()
        self._peer_starting = is_peer_startup(refusal)
        if refusal is not None and not self._peer_starting:
            raise NotRestarted('Daecore cannot start now', describe_spawn_refusal(refusal))
        if not self._peer_starting:
            self._flow.stage('preflight', 'Checking the running Daecore')
            pid = self._proven_pid()
            if pid is not None:
                self._stop(pid)
        self._start()

    def _proven_pid(self) -> int | None:
        """The process to stop, or ``None`` when nothing holds the port any more."""
        from daecore.daemon import spawning, trust
        from daecore.relay_support import identity

        if not trust.endpoint_taken(self._host, self._port):
            return None
        self.was_running = True
        # Destructive control requires two observations of the same process:
        # the endpoint must answer as Daecore and the trusted local pidfile
        # must name that health response's PID. The replacement request must
        # then authenticate that same PID before it can be signalled.
        health = trust.proof_health(self._host, self._port)
        answers = identity.health_identifies_daecore(health)
        pid = trust.owned_daemon_pid(self._host, self._port, health=health) if answers else None
        # Without that proof, only the spawn election's settlement may stop
        # a process: one an abandoned start left without a published identity.
        if pid is None and not spawning.settle_abandoned_start(self._host, self._port):
            raise self._unproven(answers)
        return pid

    def _unproven(self, answers: bool) -> NotRestarted:
        if answers:
            return NotRestarted(f'The Daecore at {self._address} could not be proven to be this one',
                                'nothing was stopped', fix='run `daecore disable`, then `daecore enable`')
        return NotRestarted(f'Another program uses {self._address}', 'nothing was stopped',
                            fix='stop that program, or set a free [setup.daemon] port in daecore.toml and run `daecore setup`')

    def _stop(self, pid: int) -> None:
        from daecore.daemon import replacement, trust

        start = trust.published_start_token(pid)
        self._flow.stage('apply', 'Stopping Daecore')
        self._request_stop(pid)
        exited = replacement.stop_drained_daemon(self._host, self._port, pid, start)
        if not exited:
            self._slow_pid = pid
        self._await_exit(pid, exited)
        self._remove_record(pid)

    def _request_stop(self, pid: int) -> None:
        """Ask the running Daecore to finish its work and let this version take over."""
        from daecore.daemon import replacement, trust

        version = trust.serving_version()
        if version is None:
            raise NotRestarted('The installed version could not be read', 'nothing was stopped', fix='daecore update')
        answer = replacement.request_replacement(self._host, self._port, expected_pid=pid, target_version=version)
        if answer == 'unproven':
            raise NotRestarted('The running Daecore did not prove its identity', 'nothing was stopped', fix='daecore status')
        if answer == 'refused':
            # It proved to be newer than the runtime that would start, so ending it would go back to older code.
            raise NotRestarted('The running Daecore is newer than the installed one', 'nothing was stopped',
                               fix='daecore update')

    def _await_exit(self, pid: int, exited: bool) -> None:
        """Wait until the port is free and the process gone. A stop that could not be confirmed is no failure yet: a busy
        machine can free the port well before the process ends."""
        from daecore.daemon import replacement

        patience = () if exited else (PORT_SECONDS,)
        if not replacement.wait_for_endpoint_down(self._host, self._port, *patience):
            exited = exited or processes.wait_for_process_exit(pid, EXIT_SECONDS)
            if not (exited and self._replaced_by_peer()):
                survivor = '' if exited else f', and process {pid} did not exit'
                raise NotRestarted(f'{self._address} is still in use{survivor}', 'no new Daecore was started',
                                   fix='stop the program that uses it, then run `daecore restart`')
            self._peer_starting = True
        if not exited and not processes.wait_for_process_exit(pid, EXIT_SECONDS):
            # The pidfile stays: it is the only remaining handle on that process.
            raise NotRestarted(f'Daecore stopped answering, but its process {pid} did not exit',
                               'no new Daecore was started', fix=f'stop process {pid}, then run `daecore restart`')

    def _remove_record(self, pid: int) -> None:
        from daecore.daemon import trust
        from daecore.daemon.pidfile import remove_pidfile

        try:
            removed = remove_pidfile(trust.pidfile_path(), expected_pid=pid)
        except OSError as exc:
            raise NotRestarted('Daecore stopped, but its pidfile could not be removed', term.reason(exc),
                               fix='daecore restart') from exc
        if not removed:
            if not self._replaced_by_peer():
                raise NotRestarted('Daecore stopped, but another process wrote its pidfile', 'no new Daecore was started',
                                   fix='daecore restart')
            self._peer_starting = True

    def _replaced_by_peer(self) -> bool:
        """Whether another command started Daecore meanwhile. Once the old process is gone, it can take the port and write
        its record first, which must never be erased."""
        from daecore.daemon import trust
        from daecore.daemon.spawn_guard import daemon_spawn_refusal, is_peer_startup

        decision = daemon_spawn_refusal()
        if decision is not None:
            return is_peer_startup(decision)
        return trust.daemon_trusted(self._host, self._port, explicit_url=self._explicit_url)

    def _start(self) -> None:
        from daecore.daemon import spawning

        self._flow.stage('apply', 'Waiting for another Daecore start' if self._peer_starting else 'Starting Daecore')
        # A start writes raw notes for a log. Here one row tells the failure.
        with contextlib.redirect_stderr(io.StringIO()):
            ready = self._peer_starting and spawning.wait_for_peer_daemon(
                self._host, self._port, explicit_url=self._explicit_url)
            # If the other start was not ready in time, stop it and start again.
            if not ready and (not self._peer_starting or spawning.settle_abandoned_start(self._host, self._port)):
                ready = spawning.spawn_and_wait(self._host, self._port, self._explicit_url)
        if not ready:
            raise NotRestarted('Daecore did not start', *self._cause())

    def _cause(self) -> tuple[str, str | None]:
        """Why the start failed, and what to do about it."""
        from daecore.daemon.spawn_guard import (
            daemon_spawn_refusal,
            describe_spawn_refusal,
            is_peer_startup,
        )
        from daecore.paths import home
        from daecore.relay_support import runtime_selection, spawn_tracking

        refusal = daemon_spawn_refusal()
        if refusal is not None and not is_peer_startup(refusal):
            return describe_spawn_refusal(refusal), None
        pending = spawn_tracking.pending_spawn_message(home())
        if pending:
            return pending.removeprefix('daecore: '), None
        if self._peer_starting:
            return 'the start that another command began did not finish', 'daecore restart'
        installed = runtime_selection.select_runtime(home())
        if installed.managed and installed.target is None:
            return f"no installed version is intact: {'; '.join(installed.problems)}", 'daecore update'
        if _waits_for_a_refresh():
            return 'the index does not match the settings yet; the last good one is kept', 'daecore refresh'
        return 'its log is ~/.daecore/daemon-boot.log', 'read the last error there, then run `daecore restart`'


def _waits_for_a_refresh() -> bool:
    """Whether the settings ask for an index that no build has published."""
    from daecore.config import inspect_config_application

    try:
        return inspect_config_application(daemon_running=False).hard_refresh_required is True
    except Exception:  # noqa: BLE001 - the failed start is the problem to tell
        return False


__all__ = ['EXIT_SECONDS', 'PORT_SECONDS', 'NotRestarted', 'Restart', 'cmd_restart']
