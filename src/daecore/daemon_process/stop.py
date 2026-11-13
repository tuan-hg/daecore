"""Stopping the daemon process: the one shutdown routine every planned stop goes through, and the record
it leaves."""
from __future__ import annotations

import daecore
from daecore import term
from daecore.daemon.identity import runtime_fingerprint
from daecore.daemon_process.notes import daemon_note


class _ShutdownAdmission:
    """One shutdown attempt owns its provisional drain and quiescence fences.

    An adopted drain belongs to its caller. Both deferral paths restore only
    this attempt's admission, in quiescence-before-drain order.
    """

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
        # Demand shutdown is not an emergency kill. Leave a retryable process
        # after admitted work misses its budget, without taking another owner's drain.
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
    """One shutdown routine: drain, stop watchers, unpublish, exit.

    Every planned self-stop — the final-detach expiry, the lifecycle fence
    and an authenticated stop request — routes here so shutdown always passes
    through the ordinary drain/quiescence machinery. In-flight tool requests
    drain first (the drain gate refuses new public work with a structured
    retryable result, which a client resolves by demand-starting a
    successor), then the file watchers and their change queues stop so no
    queue worker dies mid-delta, then the pidfile is unpublished.
    ``os._exit`` is last because resident non-daemon threads (the uvicorn
    loop included) cannot be joined from a watcher thread; every side effect
    that matters happens before it.

    ``adopt`` completes a drain the authenticated caller already holds. Such
    an attempt restores only what it started; the caller owns the rest.
    """
    import os as _os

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
    try:
        from daecore.daemon.pidfile import remove_pidfile

        remove_pidfile(pidfile, expected_pid=_os.getpid())
    except OSError:
        pass
    _record_daemon_stopped(reason, started_mono=started_mono)
    (exit_process or _os._exit)(0)
    return True


def _record_daemon_stopped(reason: str, *, started_mono: float | None = None) -> None:
    """One content-free ``lifecycle.stopped`` record before the process exits.

    Carries the stop reason, how long demand had been at zero when the stop
    fired (the detached duration the final-detach grace measures), the
    process uptime, and the runtime identity. Telemetry only; every failure
    here is swallowed so shutdown always reaches the exit.
    """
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
    """Drain and exit a running singleton when the user kill switch appears.

    Returns ``False`` while the daemon should keep serving. Only a positively
    observed ``disabled`` sentinel terminates: in-flight tool operations are
    drained, the file watchers and their change queues are stopped (their
    drain runs the queue callbacks, which DROP under the disabled sentinel —
    the documented dropped-admission behavior), the diagnostic pidfile is
    removed, and the whole process exits so resident watcher threads cannot
    survive as an untracked headless process.

    ``indeterminate`` (a transient sentinel read failure — an antivirus file
    lock, a briefly unavailable network home) keeps the daemon up in a
    degraded posture: every background mutation unit already refuses admission
    while the state is unreadable, so the fence holds without an ``os._exit``
    that would discard buffered watcher work over a one-poll blip.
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
