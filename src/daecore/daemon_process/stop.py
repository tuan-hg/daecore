"""Stopping the daemon process: the routine every planned stop goes through, the short one for the end of the
user's session, and the record both leave."""
from __future__ import annotations

import daecore
from daecore import term
from daecore.daemon.identity import runtime_fingerprint
from daecore.daemon_process.notes import daemon_note

# The longest an ending session waits for the service. Windows allows 5 seconds and the macOS kernel 3.
SESSION_END_SECONDS = 2.5


class _ShutdownAdmission:
    """One attempt's drain and quiescence. Putting the stop off restores only these: an adopted drain is its caller's."""

    def __init__(self, controller):
        self.controller = controller
        self.owned = False
        self.quiescence = None
        self.quiescence_error = None

    def begin(self, adopt):
        self.owned = self.controller.request_drain()
        if not self.owned:
            return adopt
        self._publish_state(draining=True)
        return True

    def drained(self):
        from daecore.daemon.drain import DrainState

        return self.controller.wait_for_drain() is DrainState.DRAINED

    def quiesce(self, reason):
        try:
            from daecore.daemon.quiescence import get_quiescence_controller

            self.quiescence = get_quiescence_controller()
            self.quiescence.request_quiescence(f'daemon shutdown: {reason}')
            return self.quiescence.wait_for_quiescence(timeout_sec=30.0)
        except Exception as exc:  # noqa: BLE001 - restore admission after a failed attempt
            self.quiescence_error = term.reason(exc)
            return False

    def active_work(self):
        try:
            active_units = self.quiescence.snapshot().active_units if self.quiescence is not None else ()
        except Exception:  # noqa: BLE001 - diagnostics must not block restoration
            active_units = ()
        active = ', '.join(f'{name}={count}' for name, count in active_units)
        return active or self.quiescence_error or 'unknown work'

    def defer(self, detail):
        # A planned stop never kills admitted work. The process serves on and tries again later.
        self._restore_admission()
        daemon_note('warn', 'daemon shutdown deferred', detail=detail)
        return False

    def _restore_admission(self):
        if not self.owned:
            return
        if self.quiescence is not None:
            try:
                self.quiescence.reopen_after_failed_maintenance()
            except Exception:  # noqa: BLE001 - drain restoration still must run
                pass
        if self.controller.reopen_after_failed_maintenance():
            self._publish_state(draining=False)

    @staticmethod
    def _publish_state(*, draining):
        try:
            from daecore.server import maintenance

            publish = maintenance.publish_pidfile_state_draining if draining else maintenance.publish_pidfile_state_running
            publish()
        except Exception:  # noqa: BLE001 - advisory publication cannot block shutdown or restoration
            pass


def drain_and_exit(pidfile, *, reason: str, exit_process=None, adopt: bool = False) -> bool:
    """Stop as planned: let admitted requests and background work finish, close what serves them, and exit.

    False when that work took too long. The process then serves on, and a later attempt can stop it.
    ``adopt`` completes a drain that the authenticated caller already holds and restores itself.
    """
    from daecore.daemon.drain import get_controller

    successor = (
        '; a new attachment will demand-start a successor'
        if reason == 'final-detach' else ''
    )
    daemon_note(
        'info', 'daemon shutting down',
        detail=f'{reason}{successor}',
    )
    admission = _ShutdownAdmission(get_controller())
    if not admission.begin(adopt):
        return False
    if not admission.drained():
        return admission.defer('an admitted request did not finish inside the drain budget')
    if not admission.quiesce(reason):
        return admission.defer(admission.active_work())
    started_mono = None
    try:
        from daecore.server.lifecycle import close_serving, existing_context

        serving = existing_context()
        if serving is not None:
            started_mono = serving.snapshot().started_mono
        close_serving()
    except Exception as exc:  # noqa: BLE001 - quiescence already protected writes; report cleanup and finish exit
        daemon_note('warn', 'daemon resource cleanup incomplete', detail=str(exc))
    _leave(pidfile, reason, started_mono=started_mono, exit_process=exit_process)
    return True


def end_with_session(pidfile, *, exit_process=None) -> None:
    """Close memory and exit before the system ends this process together with the user's session.

    A planned stop waits for other work, or gives up and tries again later. Here there is no later. So this closes only
    memory, which spares the next start a check of every row, and leaves the rest as a crash would. When the time runs
    out the process ends without a record, and the next start checks memory first.
    """
    import os as _os
    import threading as _threading

    from daecore.server.lifecycle import existing_context

    limit = _threading.Timer(SESSION_END_SECONDS, exit_process or _os._exit, (0,))
    limit.daemon = True
    limit.start()
    daemon_note('info', 'daemon shutting down', detail='session end')
    serving, started_mono = existing_context(), None
    if serving is not None:
        started_mono = serving.snapshot().started_mono
        try:
            _close_memory(serving)
        except Exception as exc:  # noqa: BLE001 - without the record the next start checks memory first
            daemon_note('warn', 'memory was not closed', detail=term.reason(exc))
    _leave(pidfile, 'session end', started_mono=started_mono, exit_process=exit_process)
    limit.cancel()


def _close_memory(serving) -> None:
    """Close a store this service has checked, and leave the next start its record."""
    import time as _time

    from daecore.daemon.drain import get_controller
    from daecore.daemon.quiescence import get_quiescence_controller
    from daecore.server.lifecycle import close_serving
    from daecore.server.work import ServingClosed

    get_controller().request_drain()
    get_quiescence_controller().request_quiescence('daemon shutdown: session end')
    try:
        with serving.inspection_store() as store:
            if store is None or not store.database.checked:
                return
            while not store.empty_write_log():
                _time.sleep(.02)
    except ServingClosed:
        close_serving(timeout=SESSION_END_SECONDS)  # A planned stop is closing memory. Wait for it.
        return
    serving.discard_store(store)
    store.close()  # A planned stop may have taken the store by now. The record is only for a closed one.
    store.record_planned_stop()


def _leave(pidfile, reason: str, *, started_mono, exit_process) -> None:
    """Unpublish the daemon, record the stop and exit. ``os._exit``, as nothing here can join the web server's threads."""
    import os as _os

    try:
        from daecore.daemon.pidfile import remove_pidfile

        remove_pidfile(pidfile, expected_pid=_os.getpid())
    except OSError:
        pass
    _record_daemon_stopped(reason, started_mono=started_mono)
    (exit_process or _os._exit)(0)


def _record_daemon_stopped(reason: str, *, started_mono: float | None = None) -> None:
    """Record why the daemon stopped, how long it ran and how long nobody was attached. No failure here stops the exit."""
    import os as _os
    import time as _time

    try:
        from daecore.observability.event_log import append_daemon_event

        fields: dict = {
            'pid': _os.getpid(),
            'reason': str(reason),
            'version': str(daecore.__version__),
            'runtime_fingerprint': str(runtime_fingerprint()),
        }
        try:
            from daecore.daemon.attachments import get_registry

            detached = get_registry().detached_duration_sec()
        except Exception:  # noqa: BLE001 - no registry outside a serve context
            detached = None
        if detached is not None:
            fields['detached_duration_ms'] = round(detached * 1000.0, 1)
        if isinstance(started_mono, int | float) and not isinstance(started_mono, bool):
            fields['uptime_ms'] = round((_time.monotonic() - started_mono) * 1000.0, 1)
        append_daemon_event('lifecycle.stopped', 'info', **fields)
    except Exception:  # noqa: BLE001 - telemetry never blocks shutdown
        pass


_lifecycle_indeterminate_warned = False


def shutdown_daemon_if_lifecycle_fenced(pidfile, *, exit_process=None) -> bool:
    """Drain and exit once the user has disabled Daecore; False while the daemon should go on serving.

    A switch that cannot be read, behind an antivirus lock for example, keeps it up. Background work is refused
    meanwhile, and an exit would lose buffered watcher work over one failed read.
    """
    from daecore.enablement import sentinel_state

    global _lifecycle_indeterminate_warned
    try:
        state = sentinel_state(scope='user')
    except Exception:  # noqa: BLE001 - an unreadable lifecycle fence reads as indeterminate
        state = 'indeterminate'
    if state != 'disabled':
        if state == 'indeterminate':
            if not _lifecycle_indeterminate_warned:
                _lifecycle_indeterminate_warned = True
                daemon_note(
                    'warn', 'lifecycle sentinel unreadable',
                    detail='background mutations stay fenced until it can be read',
                )
        else:
            _lifecycle_indeterminate_warned = False
        return False

    return drain_and_exit(
        pidfile, reason='user disable sentinel', exit_process=exit_process,
    )
