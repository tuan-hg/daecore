"""Published daemon state and reversible maintenance quiescence."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from daecore import file_probe
from daecore.relay_support.protocol import LIFECYCLE_MAINTENANCE_KIND


def publish_pidfile_state_draining() -> None:
    """Advertise the drain in the pidfile without losing identity fields."""
    _publish_pidfile_state('draining')


def publish_pidfile_state_running() -> None:
    """Restore the running pidfile state after a cancelled provisional drain."""
    _publish_pidfile_state('running')


# The pidfile this daemon actually published. `serve` binds it before boot so
# state transitions follow a `--pidfile` override instead of writing drain
# states into the default location (which may not be this daemon's record).
_PIDFILE_PATH: Path | None = None
_PIDFILE_READERS: tuple[str, ...] = ()


def set_pidfile_path(path: Path | None, *, readers=()) -> None:
    """Bind or release the daemon's published pidfile for state transitions."""
    global _PIDFILE_PATH, _PIDFILE_READERS
    _PIDFILE_PATH = path
    _PIDFILE_READERS = tuple(readers)


def _publish_pidfile_state(state: str) -> None:
    try:
        import os as _os

        from daecore.daemon.pidfile import transition_state
        from daecore.paths import home

        path = _PIDFILE_PATH if _PIDFILE_PATH is not None else home() / 'daemon.pid'
        if not file_probe.path_exists(path):
            # Not yet published: the bind-time writer thread is the only
            # first publisher, and it re-checks the drain state after
            # writing, so a pre-publication drain is not lost.
            return
        transition_state(path, state, pid=_os.getpid(), readers=_PIDFILE_READERS)
    except Exception:  # noqa: BLE001 — advisory state, never a drain failure
        pass


def maintenance_admission_refusal() -> dict[str, object] | None:
    """Return a structured content-admission refusal for durable maintenance."""
    from daecore.daemon.spawn_guard import maintenance_artifact_spawn_refusal

    decision = maintenance_artifact_spawn_refusal()
    if decision is None:
        return None
    return {
        "kind": LIFECYCLE_MAINTENANCE_KIND,
        "error": "installation maintenance is active",
        **decision.as_dict(),
    }


_maintenance_quiesce_lock = threading.Lock()

# Set by a reopen request to pre-empt an in-flight quiesce's waits: the
# reopen POST arrives precisely when the quiesce outcome is unknown to the
# coordinator, and its short client timeout must not expire against a lock
# held across the full drain + quiescence budget — that would escalate a
# clean provisional abort into an armed maintenance fence.
_maintenance_quiesce_cancel = threading.Event()


def _quiesce_for_maintenance_unlocked(
    payload: dict,
    *,
    controller=None,
    quiescence_controller=None,
    timeout_sec: float = 30.0,
) -> tuple[dict, int]:
    """Close admission and prove daemon background mutation is quiescent."""
    from daecore.daemon.drain import DrainState, get_controller
    from daecore.daemon.maintenance.intent import (
        MaintenanceIntentIntegrityError,
        read_maintenance_intent,
    )
    from daecore.daemon.maintenance.manifest import (
        MaintenanceManifestIntegrityError,
        read_maintenance_manifest,
    )
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.daemon.quiescence import get_quiescence_controller

    drain = controller or get_controller()
    quiescence = quiescence_controller or get_quiescence_controller()
    started_at = time.monotonic()
    if not isinstance(payload, dict):
        payload = {}
    expected_hash = payload.get('intent_hash')
    expected_correlation = payload.get('correlation_id')
    try:
        intent = read_maintenance_intent()
    except MaintenanceIntentIntegrityError as exc:
        return ({
            'quiesced': False,
            'error': 'maintenance intent is invalid',
            'reason': str(exc),
        }, 409)
    if intent is None:
        return ({
            'quiesced': False,
            'error': 'maintenance intent is missing',
        }, 409)
    try:
        manifest = read_maintenance_manifest()
    except MaintenanceManifestIntegrityError as exc:
        return ({
            'quiesced': False,
            'error': 'maintenance manifest is invalid',
            'reason': str(exc),
        }, 409)
    if manifest is None:
        return ({
            'quiesced': False,
            'error': 'maintenance manifest is missing',
        }, 409)
    if (
        manifest.intent_hash != intent.intent_hash
        or manifest.intent_correlation_id != intent.correlation_id
    ):
        return ({
            'quiesced': False,
            'error': 'maintenance manifest is not an exact entering operation',
        }, 409)
    if (
        expected_hash != intent.intent_hash
        or expected_correlation != intent.correlation_id
    ):
        return ({
            'quiesced': False,
            'error': 'maintenance intent identity mismatch',
        }, 409)

    if manifest.phase is not MaintenancePhase.ENTERING:
        from daecore.server.lifecycle import get_context

        # A negotiated window may leave a retained daemon after its updater
        # dies. Recovery must close that exact pin before stopping the daemon;
        # it never reopens normal admission or revives the old capability.
        if not get_context().update_window.close_for_maintenance(
                intent, manifest, timeout=max(0.0, timeout_sec - (time.monotonic() - started_at))):
            return ({'quiesced': False, 'error': 'maintenance manifest is not an exact entering operation'}, 409)

    triggered = drain.request_drain()
    if triggered:
        # Same advisory publication as /admin/replace: the pidfile must not
        # keep saying 'running' while the drain gate refuses every request.
        publish_pidfile_state_draining()
    final = drain.wait_for_drain(
        timeout_sec=timeout_sec,
        cancel_event=_maintenance_quiesce_cancel,
    )
    if final is not DrainState.DRAINED:
        if triggered and drain.reopen_after_failed_maintenance():
            publish_pidfile_state_running()
        return ({
            'quiesced': False,
            'drain_state': final.value,
            'triggered': triggered,
            'error': (
                'quiescence cancelled by a reopen request'
                if _maintenance_quiesce_cancel.is_set()
                else 'accepted content calls did not drain'
            ),
        }, 409)

    quiescence.request_quiescence(f'{intent.operation} ({intent.correlation_id})')
    remaining = max(0.0, timeout_sec - (time.monotonic() - started_at))
    quiesced = quiescence.wait_for_quiescence(
        timeout_sec=remaining, cancel_event=_maintenance_quiesce_cancel,
    )
    snapshot = quiescence.snapshot()
    body = {
        'quiesced': quiesced,
        'drain_state': final.value,
        'triggered': triggered,
        'operation': intent.operation,
        'correlation_id': intent.correlation_id,
        'active_background_units': [
            {'name': name, 'count': count}
            for name, count in snapshot.active_units
        ],
    }
    if not quiesced:
        body['error'] = (
            'quiescence cancelled by a reopen request'
            if _maintenance_quiesce_cancel.is_set()
            else 'background mutation did not quiesce'
        )
        quiescence.reopen_after_failed_maintenance()
        if triggered and drain.reopen_after_failed_maintenance():
            publish_pidfile_state_running()
        return body, 409
    from daecore.relay_support.protocol import UPDATE_WINDOW_CAPABILITY, UPDATE_WINDOW_VERSION
    from daecore.server.lifecycle import get_context

    get_context().update_window.record_quiescence(intent, manifest)
    body['capabilities'] = {UPDATE_WINDOW_CAPABILITY: UPDATE_WINDOW_VERSION}
    return body, 200


def quiesce_for_maintenance(
    payload: dict,
    *,
    controller=None,
    quiescence_controller=None,
    timeout_sec: float = 30.0,
) -> tuple[dict, int]:
    """Serialize maintenance quiescence against a concurrent cancellation."""
    with _maintenance_quiesce_lock:
        # A fresh quiesce owns the window: a cancel flag left over from an
        # earlier reopen (its target quiesce already unwound) is stale.
        _maintenance_quiesce_cancel.clear()
        return _quiesce_for_maintenance_unlocked(
            payload,
            controller=controller,
            quiescence_controller=quiescence_controller,
            timeout_sec=timeout_sec,
        )


def _reopen_after_failed_maintenance_unlocked(
    payload: dict,
    *,
    controller=None,
    quiescence_controller=None,
) -> tuple[dict, int]:
    """Cancel only the exact provisional quiescence for an entering operation."""
    from daecore.daemon.drain import get_controller
    from daecore.daemon.maintenance.intent import (
        MaintenanceIntentIntegrityError,
        read_maintenance_intent,
    )
    from daecore.daemon.maintenance.manifest import (
        MaintenanceManifestIntegrityError,
        read_maintenance_manifest,
    )
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.daemon.quiescence import get_quiescence_controller

    drain = controller or get_controller()
    quiescence = quiescence_controller or get_quiescence_controller()
    if not isinstance(payload, dict):
        payload = {}
    try:
        intent = read_maintenance_intent()
        manifest = read_maintenance_manifest()
    except (MaintenanceIntentIntegrityError, MaintenanceManifestIntegrityError) as exc:
        return ({
            'reopened': False,
            'error': 'maintenance artifacts are invalid',
            'reason': str(exc),
        }, 409)
    if intent is None or manifest is None:
        return ({
            'reopened': False,
            'error': 'maintenance intent and manifest are required',
        }, 409)
    if (
        payload.get('intent_hash') != intent.intent_hash
        or payload.get('correlation_id') != intent.correlation_id
        or manifest.intent_hash != intent.intent_hash
        or manifest.intent_correlation_id != intent.correlation_id
    ):
        return ({
            'reopened': False,
            'error': 'maintenance artifact identity mismatch',
        }, 409)
    # A quiesce is provisional exactly while no frozen identity has been
    # sealed: ENTERING is the live case, RECOVERY_REQUIRED the durably
    # marked one after a failed entry. Once an identity is frozen, real
    # maintenance owns the installation and the drain must stand.
    if (
        manifest.phase not in {
            MaintenancePhase.ENTERING,
            MaintenancePhase.RECOVERY_REQUIRED,
        }
        or manifest.frozen_identity is not None
    ):
        return ({
            'reopened': False,
            'error': 'only provisional maintenance quiescence can be cancelled',
        }, 409)
    quiescence.reopen_after_failed_maintenance()
    if drain.reopen_after_failed_maintenance():
        publish_pidfile_state_running()
    return ({
        'reopened': True,
        'operation': intent.operation,
        'correlation_id': intent.correlation_id,
    }, 200)


def reopen_after_failed_maintenance(
    payload: dict,
    *,
    controller=None,
    quiescence_controller=None,
) -> tuple[dict, int]:
    """Cancel an in-flight quiesce, then serialize the state restoration."""
    # Pre-empt rather than queue: signal any in-flight quiesce to abort its
    # waits so the lock frees within a poll slice, keeping this handler well
    # inside the coordinator's short reopen timeout.
    _maintenance_quiesce_cancel.set()
    try:
        with _maintenance_quiesce_lock:
            return _reopen_after_failed_maintenance_unlocked(
                payload,
                controller=controller,
                quiescence_controller=quiescence_controller,
            )
    finally:
        _maintenance_quiesce_cancel.clear()
