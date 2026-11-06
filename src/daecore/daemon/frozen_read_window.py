"""Frozen reads from the daemon an update keeps paused, until the fence needs it gone."""

from __future__ import annotations

import json
from typing import Any

from daecore.daemon.maintenance.intent import MaintenanceIntent
from daecore.daemon.maintenance.records import MaintenanceManifest, MaintenancePhase
from daecore.daemon.maintenance.verification import installation_identity_sha256
from daecore.daemon.maintenance_client import (
    MaintenanceFenceError,
    QuiescedDaemon,
    admin_credential,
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
        if (manifest.operation_type != 'daecore.internal.runtime.update'
                or manifest.phase is not MaintenancePhase.FENCED
                or manifest.frozen_identity is None or manifest.recovery_lineage):
            raise MaintenanceFenceError('only the original fenced update may negotiate frozen reads')
        binding = _read_binding(config, manifest, intent, events, result)
        if binding is None:
            return None
        if self._pin is not None and self._pin != (host, port, binding):
            raise MaintenanceFenceError('a different frozen read negotiation is already owned')
        self._pin = host, port, binding
        try:
            answer = self._request('open', timeout_sec=timeout_sec)
            # A predecessor without this route, or one refusing, stays offline.
            if answer is None or answer.get('state') == 'closed':
                self._pin = None
                return None
            if not _acknowledges_pin(answer, manifest.frozen_identity, binding['retry_after_sec']):
                raise MaintenanceFenceError('Daecore returned an unbound frozen read acknowledgement')
            return answer
        except Exception:  # noqa: BLE001 - optional availability falls back only after proven release
            # A response may be lost after capture. Cancellation must settle
            # before offline fallback; a timeout is never evidence of release.
            return None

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

    def _request(self, action, *, timeout_sec):
        from urllib.error import HTTPError
        from urllib.request import Request

        from daecore.relay_support import protocol
        from daecore.relay_support.identity import urlopen

        host, port, binding = self._pin
        credential = admin_credential(host, port, timeout=min(5.0, timeout_sec), attempts=3)
        if credential is None:
            raise MaintenanceFenceError('Daecore identity is not proven for frozen reads')
        request = Request(
            protocol.http_url(host, port, protocol.UPDATE_WINDOW_ROUTE),
            data=json.dumps({**binding, 'action': action, 'timeout_sec': timeout_sec}).encode('utf-8'),
            headers={'Content-Type': 'application/json', **credential}, method='POST')
        try:
            with urlopen(request, timeout=timeout_sec + 1) as response:  # noqa: S310
                answer = json.loads(response.read(65536))
                status = response.status
        except HTTPError as exc:
            if action == 'open' and exc.code == 404:
                return None
            raise MaintenanceFenceError('Daecore did not acknowledge frozen read release or capture') from exc
        if (status != 200 or not isinstance(answer, dict)
                or type(answer.get('version')) is not int
                or answer['version'] != protocol.UPDATE_WINDOW_VERSION
                or any(answer.get(key) != binding[key] for key in (
                    'operation_id', 'manifest_hash', 'intent_hash', 'correlation_id'))):
            raise MaintenanceFenceError('Daecore returned an invalid frozen read acknowledgement')
        return answer
