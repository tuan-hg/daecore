"""Authenticated capture and release of one update's frozen serving view.

The existing quiesce endpoint drains requests and background mutation first.
The coordinator then holds exclusive operation admission and seals FENCED.
Only that exact, still-live owner may ask this handler to pin the view. The
quiescence identity also lets recovery stop a retained predecessor when its
updater died before sending the capture request.
"""
from __future__ import annotations

import threading
import time

from daecore import exception_text
from daecore._exclusive_lock import LockFault
from daecore.daemon import drain, quiescence
from daecore.daemon.maintenance.intent import read_maintenance_intent
from daecore.daemon.maintenance.manifest import read_maintenance_manifest
from daecore.daemon.maintenance.records import MaintenancePhase
from daecore.daemon.maintenance.verification import installation_identity_sha256
from daecore.lifecycle_gate import LifecycleMode, read_lifecycle_decision
from daecore.memory.forget import unresolved_forget_requests
from daecore.operations.frozen_read import FrozenReadCapability, FrozenReadRefused
from daecore.operations.lease import exclusive_admission_held
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.relay_support import protocol
from daecore.time_utils import format_time, utc_now


class UpdateReadWindow:
    """Serving owns the snapshot and its closed tombstone until shutdown."""

    def __init__(self, serving):
        self._serving = serving
        self._lock = threading.Lock()
        self._binding = None
        self._view = None
        self._capability = None
        self._sources = None
        self._quiesced_operation = None

    def record_quiescence(self, intent, manifest):
        if manifest.operation_type == INTERNAL_OPERATION_TYPES['runtime-update']:
            with self._lock:
                self._quiesced_operation = (manifest.operation_id, intent.intent_hash, intent.correlation_id)

    def _owner(self, binding):
        intent, manifest = read_maintenance_intent(), read_maintenance_manifest()
        owner = read_lifecycle_decision()
        if owner.fault is not None:
            raise owner.fault  # A lease that could not be checked proves nothing; the operator repairs it.
        if (intent is None or manifest is None
                or manifest.operation_type != INTERNAL_OPERATION_TYPES['runtime-update']
                or manifest.phase is not MaintenancePhase.FENCED or manifest.recovery_lineage
                or manifest.frozen_identity is None
                or binding != {
                    'operation_id': manifest.operation_id,
                    'manifest_hash': manifest.manifest_hash,
                    'intent_hash': intent.intent_hash,
                    'correlation_id': intent.correlation_id,
                }
                or manifest.intent_hash != intent.intent_hash
                or manifest.intent_correlation_id != intent.correlation_id
                or not owner.active or owner.mode is not LifecycleMode.MAINTENANCE
                or owner.operation != manifest.operation_type
                or owner.owner_pid != manifest.original_owner_pid
                or owner.owner_start_identity != manifest.original_owner_start_identity
                or owner.correlation_id != manifest.intent_correlation_id
                or not exclusive_admission_held()):
            raise RuntimeError('the exact fenced update owner is not proven')
        background = quiescence.get_quiescence_controller().snapshot()
        if (drain.get_controller().state is not drain.DrainState.DRAINED
                or not background.requested or background.active_units):
            raise RuntimeError('content calls and background mutation have not drained')
        return manifest

    def _answer(self, state):
        result = {'version': protocol.UPDATE_WINDOW_VERSION, 'state': state, **self._binding}
        if self._capability is not None:
            cap = self._capability
            result.update(snapshot_sha256=cap.snapshot_sha256, frozen_at=format_time(cap.frozen_at),
                          forget_at=format_time(cap.forget_at) if cap.forget_at else None,
                          retry_after_sec=cap.retry_after_sec)
        return result

    def _close(self, timeout):
        if self._capability is not None:
            self._capability.close()
        if self._view is not None:
            self._view.close(timeout=timeout)
        return self._answer('closed'), 200

    def handle(self, payload, *, view_factory, timeout_sec=30.0):
        """Capture once, replay the same grant, or prove its readers released.

        A failed capture never authorizes a read. A failed release retains its
        closed view and returns no success acknowledgement; the caller must
        not load models or change authority on the strength of that reply.
        The HTTP composition boundary supplies the facade constructor, so this
        resource owner does not depend on the tool handlers it keeps alive.
        """
        if (not isinstance(payload, dict) or type(payload.get('version')) is not int
                or payload['version'] != protocol.UPDATE_WINDOW_VERSION
                or not isinstance(payload.get('action'), str)
                or payload.get('action') not in {'open', 'close'}):
            return {'error': 'unsupported update read-window request'}, 400
        if payload['action'] == 'open' and not isinstance(payload.get('sources'), dict):
            return {'error': 'update read-window sources are missing'}, 400
        binding = {key: payload.get(key) for key in (
            'operation_id', 'manifest_hash', 'intent_hash', 'correlation_id')}
        if not all(isinstance(value, str) and value for value in binding.values()):
            return {'error': 'update read-window identity is missing'}, 400
        deadline = time.monotonic() + timeout_sec
        if not self._lock.acquire(timeout=timeout_sec):
            return {'error': 'update read-window transition is still running'}, 409
        def remaining():
            return max(0.0, deadline - time.monotonic())

        try:
            if self._binding is not None and binding != self._binding:
                return {'error': 'another update owns the read window'}, 409
            if payload['action'] == 'close':
                # Even a lost owner may release its exact pin. A close before
                # a delayed open leaves a tombstone, so the late open cannot
                # recreate a view after the coordinator received this proof.
                if self._binding is None:
                    self._owner(binding)
                    self._binding = binding
                return self._close(remaining())
            manifest = self._owner(binding)
            if self._binding is not None:
                if self._view is None:
                    return self._answer('closed'), 200
                try:
                    self._capability.read_time('health', now=utc_now())
                except RuntimeError:
                    return self._close(remaining())
                if payload['sources'] != self._sources:
                    return {'error': 'the update read-window sources changed'}, 409
                return self._answer('open'), 200
            protocol.update_window_refusal(payload.get('retry_after_sec'))
            config = self._serving.config()
            requests = unresolved_forget_requests(config)
            forget_at = min((row.execute_after for row in requests), default=None)
            if any(row.status == 'executing' for row in requests):
                forget_at = utc_now()
            self._binding = binding
            self._capability = FrozenReadCapability.negotiate(
                {protocol.UPDATE_WINDOW_CAPABILITY: protocol.UPDATE_WINDOW_VERSION},
                operation_id=manifest.operation_id,
                snapshot_sha256=installation_identity_sha256(manifest.frozen_identity),
                frozen_at=protocol.parse_time(manifest.frozen_identity.captured_at),
                forget_at=forget_at, retry_after_sec=payload['retry_after_sec'])
            if self._capability is None:
                return self._answer('closed'), 200
            self._capability.read_time('health', now=utc_now())
            self._serving.prepare_frozen_reads(timeout=remaining())
            self._view = view_factory(self._serving, self._capability,
                                      owner_check=lambda: self._owner(binding))
            self._view.start(timeout=remaining())
            if self._view.sources(timeout=remaining()) != payload['sources']:
                raise RuntimeError('the pinned readers differ from the fenced sources')
            self._sources = dict(payload['sources'])
            self._owner(binding)
            return self._answer('open'), 200
        except Exception as exc:  # noqa: BLE001 - authenticated request boundary retains failed pins
            if self._binding == binding:
                try:
                    body, status = self._close(remaining())
                except Exception:  # noqa: BLE001 - incomplete cleanup cannot acknowledge closure
                    return {'error': 'the update read window has not finished closing'}, 409
                body['reason'] = exception_text.type_name(exc)
                return body, status
            return {'error': 'the update read window is not eligible', 'reason': exception_text.type_name(exc)}, 409
        finally:
            self._lock.release()

    def view(self):
        """Return the eligible owned view for HTTP admission; never construct one."""
        with self._lock:
            if self._view is None:
                return None
            try:
                self._owner(self._binding)
            except LockFault:
                # Daecore's own fault, not the update: the view still closes, and the caller learns why.
                self._capability.close()
                raise
            except Exception as exc:  # noqa: BLE001 - unproven ownership refuses the frozen route
                self._capability.close()
                raise FrozenReadRefused(self._capability.retry_after_sec) from exc
            self._capability.read_time('health', now=utc_now())
            return self._view

    def close_for_maintenance(self, intent, manifest, *, timeout):
        """Let recovery stop this exact retained daemon without reopening it.

        An adopted owner may have a new lease and manifest hash. It can close
        the original operation's pin, never acquire or revive its capability.
        The preceding quiescence also binds this operation before capture.
        """
        deadline = time.monotonic() + timeout
        if not self._lock.acquire(timeout=timeout):
            return False
        try:
            if (self._binding is None and self._quiesced_operation == (
                    manifest.operation_id, intent.intent_hash, intent.correlation_id)):
                # Seal a tombstone even if the original open request is late.
                self._binding = dict(operation_id=manifest.operation_id, intent_hash=intent.intent_hash,
                                     correlation_id=intent.correlation_id, manifest_hash=manifest.manifest_hash)
            if (self._binding is None or self._binding['operation_id'] != manifest.operation_id
                    or self._binding['intent_hash'] != intent.intent_hash
                    or self._binding['correlation_id'] != intent.correlation_id):
                return False
            self._close(max(0.0, deadline - time.monotonic()))
            return True
        finally:
            self._lock.release()
