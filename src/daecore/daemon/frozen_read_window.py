"""Frozen reads from the daemon an update keeps paused, until the fence needs it gone."""

from __future__ import annotations

from typing import Any

from daecore.daemon.maintenance.intent import MaintenanceIntent
from daecore.daemon.maintenance.records import MaintenanceManifest, MaintenancePhase
from daecore.daemon.maintenance.verification import installation_identity_sha256
from daecore.daemon.maintenance_client import (
    MaintenanceFenceError,
    QuiescedDaemon,
    daemon_lock_context,
    stop_quiesced_daemon,
)


def _read_binding(config, manifest, intent, events, result) -> dict | None:
    """What this update asks the daemon to pin, or None when it should not ask."""
    from daecore.daemon.maintenance.events import measured_update_retry_seconds
    from daecore.daemon.maintenance.identity import frozen_read_sources
    from daecore.relay_support import protocol

    estimate = measured_update_retry_seconds(events, result)
    if estimate is None:
        return None
    try:
        sources = frozen_read_sources(config)
    except (OSError, RuntimeError):
        return None
    if (sources['index_generation'] != manifest.frozen_identity.index_generation
            or sources['config_signature'] != manifest.frozen_identity.config_index_signature):
        return None
    return {
        'version': protocol.UPDATE_WINDOW_VERSION,
        'operation_id': manifest.operation_id,
        'manifest_hash': manifest.manifest_hash,
        'intent_hash': intent.intent_hash,
        'correlation_id': intent.correlation_id,
        'retry_after_sec': estimate,
        'sources': sources,
    }


def _is_original_fenced_update(manifest: MaintenanceManifest) -> bool:
    return (manifest.operation_type == 'daecore.internal.runtime.update'
            and manifest.phase is MaintenancePhase.FENCED
            and manifest.frozen_identity is not None and not manifest.recovery_lineage)


def _answers_binding(answer: dict, binding: dict) -> bool:
    """Whether the answer speaks this window version and names this update's own operation."""
    from daecore.relay_support import protocol

    return (type(answer.get('version')) is int
            and answer['version'] == protocol.UPDATE_WINDOW_VERSION
            and all(answer.get(key) == binding[key] for key in (
                'operation_id', 'manifest_hash', 'intent_hash', 'correlation_id')))


def _acknowledges_pin(answer: dict, frozen, estimate: int) -> bool:
    """Whether the daemon opened exactly the frozen view this update asked for."""
    from daecore.relay_support import protocol

    return (answer.get('state') == 'open'
            and answer.get('snapshot_sha256') == installation_identity_sha256(frozen)
            and protocol.parse_time(answer.get('frozen_at')) == protocol.parse_time(frozen.captured_at)
            and type(answer.get('retry_after_sec')) is int
            and answer['retry_after_sec'] == estimate
            and (answer.get('forget_at') is None or protocol.parse_time(answer['forget_at']) is not None))


class FrozenReadWindow:
    """The retained daemon, the reads negotiated with it, and the lock owed once it stops.

    Closing has three stages, and each survives a failure of the next, so a
    retry resumes where the last attempt stopped: release the readers, stop
    that exact process, then take the daemon lock it was holding off.
    """

    def __init__(self, daemon: QuiescedDaemon | None = None) -> None:
        self._daemon = daemon
        self._pin: tuple[str, int, dict] | None = None
        self._lock_owed = False

    @property
    def pinned(self) -> bool:
        """Whether readers may still hold the frozen view."""
        return self._pin is not None

    @property
    def retained_pid(self) -> int | None:
        """The paused daemon's process, until the window stops it."""
        return None if self._daemon is None else self._daemon.pid

    def open(
        self, host: str, port: int, *, config: Any, manifest: MaintenanceManifest, intent: MaintenanceIntent,
        events, result, timeout_sec: float,
    ) -> dict | None:
        """Negotiate after quiescence and fenced capture, before candidate work.

        Normal updates retain a capable predecessor through entry. Every
        authority transition closes the view and stops that exact process
        before loading models or changing the selected installation. None
        means no reads were opened, and the caller must close this window
        before going on offline.
        """
        if not _is_original_fenced_update(manifest):
            raise MaintenanceFenceError('only the original fenced update may negotiate frozen reads')
        binding = _read_binding(config, manifest, intent, events, result)
        if binding is None:
            return None
        if self._pin not in (None, (host, port, binding)):
            raise MaintenanceFenceError('a different frozen read negotiation is already owned')
        self._pin = host, port, binding
        try:
            return self._negotiate(manifest.frozen_identity, binding['retry_after_sec'], timeout_sec=timeout_sec)
        except Exception:  # noqa: BLE001 - optional availability falls back only after proven release
            # A response may be lost after capture. Cancellation must settle
            # before offline fallback; a timeout is never evidence of release.
            return None

    def _negotiate(self, frozen, estimate: int, *, timeout_sec: float) -> dict | None:
        answer = self._request('open', timeout_sec=timeout_sec)
        # A predecessor without this route, or one refusing, stays offline.
        if answer is None or answer.get('state') == 'closed':
            self._pin = None
            return None
        if not _acknowledges_pin(answer, frozen, estimate):
            raise MaintenanceFenceError('Daecore returned an unbound frozen read acknowledgement')
        return answer

    def close(self, intent: MaintenanceIntent, *, timeout_sec: float):
        """Finish whatever remains, and return the daemon lock if this call took it."""
        if self._pin is not None:
            answer = self._request('close', timeout_sec=timeout_sec)
            if answer is None or answer.get('state') != 'closed':
                raise MaintenanceFenceError('Daecore has not released its frozen readers')
            self._pin = None
        if self._daemon is not None:
            stop_quiesced_daemon(self._daemon, intent)
            self._lock_owed = True
            self._daemon = None
        if not self._lock_owed:
            return None
        daemon_lock = daemon_lock_context()
        daemon_lock.__enter__()
        self._lock_owed = False
        return daemon_lock

    def _request(self, action, *, timeout_sec) -> dict | None:
        """The daemon's bound acknowledgement, or None from a predecessor without this route."""
        from daecore.daemon import admin_request
        from daecore.relay_support import protocol

        host, port, binding = self._pin
        reply = admin_request.send(
            host, port, protocol.UPDATE_WINDOW_ROUTE, {**binding, 'action': action, 'timeout_sec': timeout_sec},
            expected_pid=self.retained_pid, timeout=timeout_sec + 1,
        )
        if reply.unproven:
            raise MaintenanceFenceError('Daecore identity is not proven for frozen reads')
        if action == 'open' and reply.status == 404:
            return None
        if not reply.succeeded:
            raise MaintenanceFenceError('Daecore did not acknowledge frozen read release or capture')
        if not _answers_binding(reply.body, binding):
            raise MaintenanceFenceError('Daecore returned an invalid frozen read acknowledgement')
        return reply.body
