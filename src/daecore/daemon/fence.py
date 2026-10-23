"""Crash-recoverable offline maintenance coordination."""

from __future__ import annotations

import json
import logging
import stat
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore.daemon.maintenance.events import emit_maintenance_event
from daecore.daemon.maintenance.identity import capture_installation_identity
from daecore.daemon.maintenance.intent import (
    MaintenanceIntent,
    begin_maintenance_intent,
    clear_maintenance_intent,
)
from daecore.daemon.maintenance.manifest import (
    abort_maintenance_entry,
    begin_maintenance_manifest,
    complete_maintenance_reopen,
    maintenance_manifest_path,
    read_maintenance_manifest,
    resume_adopted_maintenance,
    transition_maintenance_manifest,
)
from daecore.daemon.maintenance.records import (
    MaintenanceManifest,
    MaintenancePhase,
    RecoveryDisposition,
)
from daecore.daemon.maintenance.verification import (
    MaintenanceVerification,
    installation_identity_sha256,
    operation_evidence_sha256,
    verify_reopen_state,
)
from daecore.lifecycle_gate import (
    LifecycleLease,
    LifecycleMode,
    acquire_lifecycle_lease,
)
from daecore.operations.context import OperationContext, current_operation_context
from daecore.operations.contract import Posture
from daecore.operations.lease import acquire_operation_admission_lease
from daecore.operations.recovery import recovery_work_releaser
from daecore.work import WorkArea, WorkError, WorkResult

MAINTENANCE_RELEASE_KIND = 'maintenance-release'


class MaintenanceFenceError(RuntimeError):
    """Offline maintenance could not enter, advance, or reopen safely."""


class _SafeMaintenanceEntryError(MaintenanceFenceError):
    """Entry failed while a clean provisional unwind is still proven safe."""


@dataclass(frozen=True)
class DaemonStopResult:
    was_running: bool
    detail: str


@dataclass(frozen=True)
class _QuiescedDaemon:
    host: str
    port: int
    pid: int
    start_identity: str | None
    supports_reads: bool


def _daemon_lock_context():
    from daecore.daemon_lock import acquire_exclusive
    from daecore.paths import home

    return acquire_exclusive(home() / "daemon.lock")


def _daemon_service_was_running() -> bool:
    """Observe service posture after intent publication blocks new spawns."""
    from daecore.daemon import process_control as control
    from daecore.relay_support import identity

    _url, host, port, _explicit_url = control.resolve_endpoint()
    return bool(identity.tcp_alive(host, port))


def _admin_credential(
    host: str, port: int, *, timeout: float, attempts: int = 1,
) -> dict[str, str] | None:
    """One per-request ticket for the daemon's admin routes, or ``None``.

    The daemon must prove this run's secret through the challenge before any
    credential leaves. The whole proof is retried ``attempts`` times, the
    pidfile-to-health identity read included: a daemon that is still loading
    its models answers ``/health`` late, and one late answer must not read
    as a listener that never proves itself. Nothing is sent to one that
    never does.
    """
    import time

    from daecore.relay_support.identity import credential_header, daemon_secret_for

    for attempt in range(max(1, attempts)):
        if attempt:
            time.sleep(0.2)
        secret = daemon_secret_for(host, port)
        if secret is None:
            continue
        credential = credential_header(host, port, secret, timeout=timeout)
        if credential is not None:
            return credential
    return None


def _request_daemon_quiescence(
    host: str,
    port: int,
    intent: MaintenanceIntent,
    *,
    timeout_sec: float,
) -> dict:
    from urllib.error import HTTPError, URLError
    from urllib.request import Request

    from daecore.relay_support.identity import urlopen

    payload = json.dumps(
        {
            "intent_hash": intent.intent_hash,
            "correlation_id": intent.correlation_id,
            "timeout_sec": timeout_sec,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    from daecore.relay_support.protocol import http_url

    # Admin routes sit behind the authentication gate: the ticket is minted
    # from the secret the daemon published only after it proved that secret.
    # Nothing was sent when the proof fails, so there is nothing to reopen and
    # the provisional entry unwinds cleanly instead of leaving the installation
    # awaiting recovery. A listener that answers TCP but cannot be proven is
    # typically a daemon in its last shutdown moments, whose pidfile is already
    # gone, so the challenge is retried briefly before the entry aborts.
    credential = _admin_credential(host, port, timeout=5.0, attempts=3)
    if credential is None:
        raise _SafeMaintenanceEntryError(
            "Daecore did not prove its identity, so it was not asked to pause"
        )
    request = Request(
        http_url(host, port, '/admin/maintenance/quiesce'),
        data=payload,
        headers={"Content-Type": "application/json", **credential},
        method="POST",
    )
    response_grace = min(5.0, max(1.0, timeout_sec * 0.1))
    try:
        with urlopen(request, timeout=timeout_sec + response_grace) as response:  # noqa: S310
            body = json.loads(response.read(65536).decode("utf-8"))
            status = int(response.status)
    except (HTTPError, OSError, TimeoutError, URLError, ValueError) as exc:
        if _request_daemon_reopen(host, port, intent):
            raise _SafeMaintenanceEntryError(
                "Daecore did not confirm the pause and is accepting work again"
            ) from exc
        raise MaintenanceFenceError(
            "Daecore may still be pausing, and the pause could not be cancelled"
        ) from exc
    if not 200 <= status < 300 or not isinstance(body, dict) or body.get(
        "quiesced"
    ) is not True:
        if _request_daemon_reopen(host, port, intent):
            raise _SafeMaintenanceEntryError(
                "Daecore gave an invalid answer to the pause request and is accepting work again"
            )
        raise MaintenanceFenceError(
            "Daecore gave an invalid answer to the pause request, and the pause could not be cancelled"
        )
    return body


def _request_daemon_reopen(
    host: str,
    port: int,
    intent: MaintenanceIntent,
) -> bool:
    """Ask the daemon to undo only this operation's provisional quiescence."""
    from urllib.error import HTTPError, URLError
    from urllib.request import Request

    from daecore.relay_support.identity import urlopen

    payload = json.dumps(
        {
            "intent_hash": intent.intent_hash,
            "correlation_id": intent.correlation_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    from daecore.relay_support.protocol import http_url

    # Reopening is the safety valve after a failed quiescence: give the
    # challenge a few attempts before declaring the daemon unreachable.
    credential = _admin_credential(host, port, timeout=5.0, attempts=3)
    if credential is None:
        return False
    request = Request(
        http_url(host, port, '/admin/maintenance/reopen'),
        data=payload,
        headers={"Content-Type": "application/json", **credential},
        method="POST",
    )
    try:
        with urlopen(request, timeout=5.0) as response:  # noqa: S310
            body = json.loads(response.read(65536).decode("utf-8"))
            return 200 <= int(response.status) < 300 and body.get("reopened") is True
    except (HTTPError, OSError, TimeoutError, URLError, ValueError):
        return False


def _raise_quiescence_abort(
    message: str,
    *,
    host: str,
    port: int,
    intent: MaintenanceIntent,
) -> None:
    from daecore.relay_support import identity

    if not identity.tcp_alive(host, port):
        raise _SafeMaintenanceEntryError(f"{message}; Daecore is no longer serving")
    if _request_daemon_reopen(host, port, intent):
        raise _SafeMaintenanceEntryError(
            f"{message}; Daecore is accepting work again"
        )
    raise MaintenanceFenceError(f"{message}; the pause could not be cancelled")


def _quiesce_daemon(
    intent: MaintenanceIntent,
    *,
    timeout_sec: float,
) -> _QuiescedDaemon | None:
    from daecore.daemon import process_control as control
    from daecore.relay_support import identity

    _url, host, port, _explicit_url = control.resolve_endpoint()
    if not identity.tcp_alive(host, port):
        return None
    health = control.daemon_health(host, port)
    if not identity.health_identifies_daecore(health):
        raise _SafeMaintenanceEntryError(
            f"{host}:{port} answers, but not as a proven Daecore"
        )
    pid = control.owned_daemon_pid(host, port, health=health)
    if pid is None:
        raise _SafeMaintenanceEntryError(
            "Daecore answered, but its process could not be identified"
        )
    from daecore.lifecycle_gate import process_start_identity

    expected_start_identity = process_start_identity(pid)
    answer = _request_daemon_quiescence(
        host,
        port,
        intent,
        timeout_sec=timeout_sec,
    )
    from daecore.relay_support.protocol import supports_update_window

    return _QuiescedDaemon(host, port, pid, expected_start_identity,
                           supports_update_window(answer.get('capabilities')))


def _verify_quiesced_daemon(daemon, intent):
    from daecore.daemon import process_control as control
    from daecore.lifecycle_gate import process_start_identity

    host, port, pid = daemon.host, daemon.port, daemon.pid
    if (
        control.owned_daemon_pid(
            host,
            port,
            health=control.daemon_health(host, port),
        ) != pid
    ):
        _raise_quiescence_abort(
            "Daecore changed while pausing, so it was not stopped",
            host=host,
            port=port,
            intent=intent,
        )
    # PID equality alone cannot prove continuity on Windows, where pids
    # recycle aggressively: re-check the start-identity token captured
    # before quiescence so a reused pid is never signalled.
    if (
        daemon.start_identity is not None
        and process_start_identity(pid) != daemon.start_identity
    ):
        _raise_quiescence_abort(
            "Daecore restarted while pausing, so it was not stopped",
            host=host,
            port=port,
            intent=intent,
        )


def _stop_quiesced_daemon(daemon, intent):
    from daecore.daemon import process_control as control

    _verify_quiesced_daemon(daemon, intent)
    host, port, pid = daemon.host, daemon.port, daemon.pid
    if not control.terminate(pid):
        _raise_quiescence_abort(
            f"Daecore pid {pid} did not exit",
            host=host,
            port=port,
            intent=intent,
        )
    if not control.wait_for_endpoint_down(host, port):
        _raise_quiescence_abort(
            f"{host}:{port} still answered after Daecore stopped",
            host=host,
            port=port,
            intent=intent,
        )
    try:
        from daecore.daemon.pidfile import remove_pidfile

        if not remove_pidfile(
            control.pidfile_path(), expected_pid=pid,
        ):
            _raise_quiescence_abort(
                'the Daecore pidfile changed ownership during shutdown cleanup',
                host=host,
                port=port,
                intent=intent,
            )
    except OSError as exc:
        _raise_quiescence_abort(
            f'Daecore pidfile cleanup failed: {exc}',
            host=host,
            port=port,
            intent=intent,
        )
    return DaemonStopResult(True, f"Daecore paused and stopped on {host}:{port}")


def quiesce_and_stop_daemon(intent: MaintenanceIntent, *, timeout_sec: float) -> DaemonStopResult:
    daemon = _quiesce_daemon(intent, timeout_sec=timeout_sec)
    if daemon is None:
        return DaemonStopResult(False, 'Daecore was not running')
    return _stop_quiesced_daemon(daemon, intent)


def restart_daemon() -> bool:
    from daecore.daemon import process_control as control
    from daecore.daemon.spawn_guard import daemon_spawn_refusal, is_peer_startup
    from daecore.relay_support import identity

    refusal = daemon_spawn_refusal()
    if refusal is not None and not is_peer_startup(refusal):
        return False
    _url, host, port, explicit_url = control.resolve_endpoint()
    if is_peer_startup(refusal):
        return control.wait_for_peer_daemon(host, port, explicit_url=explicit_url)
    if control.daemon_trusted(
        host,
        port,
        explicit_url=explicit_url,
    ):
        return True
    if identity.tcp_alive(host, port):
        return False
    return bool(
        control.spawn_and_wait(host, port, explicit_url)
    )


@dataclass
class OfflineMaintenanceFence:
    """Held offline fence and its durable operation manifest."""

    config: Any
    lease: LifecycleLease
    intent: MaintenanceIntent
    manifest: MaintenanceManifest
    operation_context: OperationContext
    daemon_was_running: bool
    _daemon_lock: Any
    _verification: MaintenanceVerification | None = None
    _released: bool = False
    restart_on_reopen: bool = True
    _completion: tuple[Any, Any, Path] | None = None
    _read_window: tuple[str, int, dict] | None = None
    _retained_daemon: _QuiescedDaemon | None = None
    _daemon_lock_pending: bool = False

    def open_read_window(self, host: str, port: int, *, events, result, timeout_sec=30.0) -> dict | None:
        """Negotiate after quiescence and fenced capture, before candidate work.

        Normal updates retain a capable predecessor through entry. Every
        authority transition closes the view and stops that exact process
        before loading models or changing the selected installation.
        """
        from daecore.daemon.maintenance.events import measured_update_retry_seconds
        from daecore.daemon.maintenance.identity import frozen_read_sources
        from daecore.relay_support import protocol

        self._assert_held()
        if (self.manifest.operation_type != 'daecore.internal.runtime.update'
                or self.manifest.phase is not MaintenancePhase.FENCED
                or self.manifest.frozen_identity is None or self.manifest.recovery_lineage):
            raise MaintenanceFenceError('only the original fenced update may negotiate frozen reads')
        estimate = measured_update_retry_seconds(events, result)
        if estimate is None:
            self.close_read_window(timeout_sec=timeout_sec)
            return None
        try:
            sources = frozen_read_sources(self.config)
        except (OSError, RuntimeError):
            self.close_read_window(timeout_sec=timeout_sec)
            return None
        if (sources['index_generation'] != self.manifest.frozen_identity.index_generation
                or sources['config_signature'] != self.manifest.frozen_identity.config_index_signature):
            self.close_read_window(timeout_sec=timeout_sec)
            return None
        binding = {
            'version': protocol.UPDATE_WINDOW_VERSION,
            'operation_id': self.manifest.operation_id,
            'manifest_hash': self.manifest.manifest_hash,
            'intent_hash': self.intent.intent_hash,
            'correlation_id': self.intent.correlation_id,
            'retry_after_sec': estimate,
            'sources': sources,
        }
        if self._read_window is not None and self._read_window != (host, port, binding):
            raise MaintenanceFenceError('a different frozen read negotiation is already owned')
        self._read_window = host, port, binding
        try:
            answer = self._request_read_window('open', timeout_sec=timeout_sec)
            if answer is None:  # A predecessor without this route stays offline.
                self._read_window = None
                return None
            if answer.get('state') == 'closed':
                self._read_window = None
                return None
            frozen = self.manifest.frozen_identity
            if (answer.get('state') != 'open'
                    or answer.get('snapshot_sha256') != installation_identity_sha256(frozen)
                    or protocol.parse_time(answer.get('frozen_at')) != protocol.parse_time(frozen.captured_at)
                    or type(answer.get('retry_after_sec')) is not int
                    or answer['retry_after_sec'] != estimate
                    or (answer.get('forget_at') is not None and protocol.parse_time(answer['forget_at']) is None)):
                raise MaintenanceFenceError('Daecore returned an unbound frozen read acknowledgement')
            return answer
        except Exception:  # noqa: BLE001 - optional availability falls back only after proven release
            # A response may be lost after capture. Cancellation must settle
            # before offline fallback; a timeout is never evidence of release.
            self.close_read_window(timeout_sec=timeout_sec)
            return None

    def _request_read_window(self, action, *, timeout_sec):
        from urllib.error import HTTPError
        from urllib.request import Request

        from daecore.relay_support import protocol
        from daecore.relay_support.identity import urlopen

        host, port, binding = self._read_window
        credential = _admin_credential(host, port, timeout=min(5.0, timeout_sec), attempts=3)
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

    def close_read_window(self, *, timeout_sec=30.0) -> None:
        """Revoke and drain the exact pin before models, mutation or cutover."""
        if self._read_window is not None:
            answer = self._request_read_window('close', timeout_sec=timeout_sec)
            if answer is None or answer.get('state') != 'closed':
                raise MaintenanceFenceError('Daecore has not released its frozen readers')
            self._read_window = None
        if self._retained_daemon is not None:
            _stop_quiesced_daemon(self._retained_daemon, self.intent)
            self._daemon_lock_pending = True
            self._retained_daemon = None
        if self._daemon_lock_pending:
            daemon_lock = _daemon_lock_context()
            daemon_lock.__enter__()
            self._daemon_lock = daemon_lock
            self._daemon_lock_pending = False

    def prepare_completion(self, *, timeout_sec: float = 10.0) -> None:
        """Reserve the completion record before any operation mutation."""
        from daecore.assurance.access import resolve_assurance_home

        if self._completion is not None:
            return
        manifest = self.manifest
        if recovery_work_releaser(manifest.operation_type, manifest.operation_journal_kind) is None:
            return
        home = resolve_assurance_home(config_override=self.config)
        area = WorkArea.for_publication(home, maintenance_manifest_path())
        path = area.root / f'{MAINTENANCE_RELEASE_KIND}-{manifest.operation_id}'
        context = (area.open(path, timeout=timeout_sec) if file_probe.path_exists(path, follow_symlinks=False) else area.allocate(
            MAINTENANCE_RELEASE_KIND, work_id=manifest.operation_id, state='retained',
            reason='maintenance reserves its recovery-copy cleanup record',
            reference=manifest.operation_journal_id,
            timeout=timeout_sec,
        ))
        group = context.__enter__()
        self._completion = context, group, home

    def _close_completion(self) -> None:
        completion, self._completion = self._completion, None
        if completion is None:
            return
        context, group, _home = completion
        try:
            try:
                if not file_probe.path_exists(group.payload, follow_symlinks=False):
                    group.release(reason='maintenance completed no release record')
            finally:
                context.__exit__(None, None, None)
        except Exception:  # noqa: BLE001 - cleanup bookkeeping stays pending and is logged
            _warn('Maintenance cleanup bookkeeping remains pending at %s', group.path, exc_info=True)

    def _assert_held(self) -> None:
        if self._released:
            raise MaintenanceFenceError("maintenance fence is no longer held")
        if current_operation_context() is not self.operation_context:
            raise MaintenanceFenceError(
                "maintenance operation context is missing or has been replaced"
            )
        if not self.operation_context.offline_ready:
            raise MaintenanceFenceError(
                "maintenance operation no longer holds exclusive admission"
            )

    def _transition(
        self,
        phase: MaintenancePhase,
        *,
        installation_identity=None,
        verification_sha256: str | None = None,
    ) -> MaintenanceManifest:
        self._assert_held()
        self.close_read_window()
        self.manifest = transition_maintenance_manifest(
            lease=self.lease,
            expected_manifest_hash=self.manifest.manifest_hash,
            target_phase=phase,
            installation_identity=installation_identity,
            verification_sha256=verification_sha256,
        )
        self.operation_context._set_offline_phase(self.manifest.phase.value)
        return self.manifest

    def mark_cutover(self) -> MaintenanceManifest:
        manifest = self._transition(MaintenancePhase.CUTOVER)
        emit_maintenance_event(
            "maintenance.cutover_started",
            operation=manifest.operation,
            correlation_id=self.intent.correlation_id,
            journal_phase=manifest.phase.value,
        )
        return manifest

    def before_index_publication(self, _target) -> None:
        """Mark index cutover at publication while preserving transaction ownership."""
        self._assert_held()
        if self.manifest.phase is MaintenancePhase.FENCED:
            self.mark_cutover()
        elif self.manifest.phase is not MaintenancePhase.CUTOVER:
            raise MaintenanceFenceError('index publication requires a fenced or cutover maintenance owner')

    def begin_verification(
        self,
        *,
        expected_identity_sha256: str | None = None,
        select_captured: bool = False,
        operation_verification_sha256: str,
    ) -> MaintenanceManifest:
        self._assert_held()
        outcome_path = (
            "predecessor"
            if self.manifest.phase is MaintenancePhase.ROLLBACK
            else "candidate"
        )
        verification = verify_reopen_state(
            self.config,
            expected_identity_sha256=expected_identity_sha256,
            select_captured=select_captured,
            operation_verification_sha256=operation_verification_sha256,
            entry_identity=self.manifest.frozen_identity,
        )
        manifest = self._transition(
            MaintenancePhase.VERIFYING,
            installation_identity=verification.selected_identity,
        )
        self._verification = verification
        emit_maintenance_event(
            "maintenance.verifying",
            operation=manifest.operation,
            correlation_id=self.intent.correlation_id,
            outcome_path=outcome_path,
            candidate_identity_digest=verification.selected_identity_sha256,
        )
        from daecore.testing.crashpoints import crashpoint

        crashpoint('maintenance-selected-before-reopen')
        return manifest

    def begin_rollback(self, *, reason: str) -> MaintenanceManifest:
        normalized = str(reason).strip()
        if not normalized:
            raise MaintenanceFenceError("maintenance rollback reason must be non-empty")
        manifest = self._transition(MaintenancePhase.ROLLBACK)
        emit_maintenance_event(
            "maintenance.rollback_started",
            "warn",
            operation=manifest.operation,
            correlation_id=self.intent.correlation_id,
            journal_phase=manifest.phase.value,
            reason=normalized,
        )
        return manifest

    def release_home_local_daemon_lock(self) -> None:
        """Release only the lock file stored inside the home being relocated.

        The external lifecycle lease, durable intent, operation-admission lease,
        and manifest remain armed.  This narrow escape hatch is required on
        Windows because an open ``daemon.lock`` handle prevents moving the
        directory that contains it.  Callers must already be at the durable
        cutover or adjudicated rollback boundary and hold configuration-replacement
        authority.
        """
        self._assert_held()
        if self.manifest.phase not in {MaintenancePhase.CUTOVER, MaintenancePhase.ROLLBACK}:
            raise MaintenanceFenceError(
                "the home-local daemon lock can be released only at cutover or rollback"
            )
        from daecore.operations.contract import Authority, Effect

        self.operation_context.require(Authority.CONFIGURATION, Effect.REPLACE)
        daemon_lock = self._daemon_lock
        if daemon_lock is None:
            raise MaintenanceFenceError("the home-local daemon lock is not held")
        daemon_lock.__exit__(None, None, None)
        self._daemon_lock = None

    def verify_current_and_reopen(
        self,
        *,
        evidence: dict[str, Any],
        finalize: Callable[[], None] | None = None,
    ) -> None:
        """Bind a domain receipt to the selected live identity and reopen."""
        self._assert_held()
        self.begin_verification(
            select_captured=True,
            operation_verification_sha256=operation_evidence_sha256(evidence),
        )
        if finalize is not None:
            finalize()
        self.reopen()

    def verify_frozen_and_reopen(
        self,
        *,
        evidence: dict[str, Any],
        finalize: Callable[[], None] | None = None,
    ) -> None:
        """Prove rollback restored the entry identity before reopening."""
        self._assert_held()
        frozen = self.manifest.frozen_identity
        if frozen is None:
            raise MaintenanceFenceError(
                "maintenance rollback has no frozen identity to verify"
            )
        self.begin_verification(
            expected_identity_sha256=installation_identity_sha256(frozen),
            operation_verification_sha256=operation_evidence_sha256(evidence),
        )
        if finalize is not None:
            finalize()
        self.reopen()

    def resume_recovery(
        self,
        *,
        expected_identity_sha256: str | None = None,
        operation_verification_sha256: str | None = None,
    ) -> MaintenanceManifest:
        """Resume the exact phase authorized by the latest adoption record."""
        self._assert_held()
        if self.manifest.phase is not MaintenancePhase.RECOVERY_REQUIRED:
            raise MaintenanceFenceError("maintenance operation is not awaiting recovery")
        if not self.manifest.recovery_lineage:
            raise MaintenanceFenceError("maintenance recovery has no adoption record")
        target = self.manifest.recovery_lineage[-1].resume_phase
        verification: MaintenanceVerification | None = None
        if target in {MaintenancePhase.VERIFYING, MaintenancePhase.REOPENING}:
            if (
                expected_identity_sha256 is None
                or operation_verification_sha256 is None
            ):
                raise MaintenanceFenceError(
                    "recovery verification requires expected identity and operation evidence"
                )
            verification = verify_reopen_state(
                self.config,
                expected_identity_sha256=expected_identity_sha256,
                operation_verification_sha256=operation_verification_sha256,
                entry_identity=self.manifest.frozen_identity,
            )
        elif (
            expected_identity_sha256 is not None
            or operation_verification_sha256 is not None
        ):
            raise MaintenanceFenceError(
                "recovery verification evidence is not accepted for this phase"
            )
        if target is MaintenancePhase.REOPENING:
            persisted_selected = self.manifest.selected_identity
            if (
                verification is None
                or persisted_selected is None
                or installation_identity_sha256(persisted_selected)
                != verification.selected_identity_sha256
            ):
                raise MaintenanceFenceError(
                    "recovery selected identity does not match the verified state"
                )
        self.manifest = resume_adopted_maintenance(
            lease=self.lease,
            expected_manifest_hash=self.manifest.manifest_hash,
            installation_identity=(
                verification.selected_identity
                if verification is not None and target is MaintenancePhase.VERIFYING
                else None
            ),
            verification_sha256=(
                None
                if verification is None or target is not MaintenancePhase.REOPENING
                else verification.verification_sha256
            ),
        )
        self.operation_context._set_offline_phase(self.manifest.phase.value)
        self._verification = verification
        if verification is not None:
            emit_maintenance_event(
                "maintenance.verifying",
                operation=self.manifest.operation,
                correlation_id=self.intent.correlation_id,
                outcome_path=(
                    "predecessor"
                    if self.manifest.recovery_lineage[-1].disposition
                    is RecoveryDisposition.ROLL_BACK
                    else "candidate"
                ),
                candidate_identity_digest=verification.selected_identity_sha256,
            )
        return self.manifest

    def _release_controls(self) -> None:
        if self._released:
            return
        self._close_completion()
        try:
            self.operation_context.release_admission_lease()
        finally:
            try:
                if self._daemon_lock is not None:
                    self._daemon_lock.__exit__(None, None, None)
            finally:
                self.lease.release()
                self._released = True

    def defer_to_recovery(self) -> None:
        """Leave durable barriers armed and release process-owned controls."""
        if self._released:
            return
        self._assert_held()
        try:
            if self.manifest.phase is MaintenancePhase.FENCED:
                # Preserve the positive proof that cutover never began. The
                # released lifecycle lease still makes this a recovery barrier.
                self.close_read_window()
            elif self.manifest.phase is not MaintenancePhase.RECOVERY_REQUIRED:
                self._transition(MaintenancePhase.RECOVERY_REQUIRED)
        finally:
            self._release_controls()

    def reopen(self) -> None:
        """Commit verified reopening, release controls, and restore prior service."""
        self._assert_held()
        if self._verification is None:
            raise MaintenanceFenceError(
                "maintenance reopening requires completed verification"
            )
        if self.manifest.phase is MaintenancePhase.VERIFYING:
            self._transition(
                MaintenancePhase.REOPENING,
                verification_sha256=self._verification.verification_sha256,
            )
        elif (
            self.manifest.phase is not MaintenancePhase.REOPENING
            or self.manifest.reopen_verification_sha256
            != self._verification.verification_sha256
        ):
            raise MaintenanceFenceError(
                "maintenance manifest does not match completed verification"
            )
        _finish_verified_maintenance(self)
        emit_maintenance_event(
            "maintenance.reopened",
            operation=self.manifest.operation,
            correlation_id=self.intent.correlation_id,
            outcome="selected",
            served_identity_digest=self._verification.selected_identity_sha256,
        )
        should_restart = (
            self.daemon_was_running
            and not self.intent.preexisting_user_disabled
            and self.restart_on_reopen
        )
        self._release_controls()
        from daecore.testing.crashpoints import crashpoint

        crashpoint('maintenance-reopened')
        if should_restart and not restart_daemon():
            from daecore.daemon.spawn_guard import user_disabled_spawn_refusal

            if user_disabled_spawn_refusal() is None:
                raise MaintenanceFenceError(
                    "maintenance was verified and reopened, but Daecore restart failed"
                )

    def __enter__(self) -> OfflineMaintenanceFence:
        return self

    def __exit__(self, *_exc: object) -> None:
        if not self._released:
            self.defer_to_recovery()


def _warn(message: str, *args: Any, exc_info: bool = False) -> None:
    """Log a failure-path warning; a failing log handler never skips the cleanup that follows."""
    try:
        logging.getLogger(__name__).warning(message, *args, exc_info=exc_info)
    except Exception:  # noqa: BLE001 - a log handler's failure must not replace fence cleanup
        pass


def _mark_entry_recovery(
    lease: LifecycleLease,
    manifest: MaintenanceManifest | None,
) -> None:
    if manifest is None or manifest.phase in {
        MaintenancePhase.FENCED, MaintenancePhase.RECOVERY_REQUIRED,
    }:
        return
    try:
        transition_maintenance_manifest(
            lease=lease,
            expected_manifest_hash=manifest.manifest_hash,
            target_phase=MaintenancePhase.RECOVERY_REQUIRED,
        )
    except Exception:  # noqa: BLE001 - the entry failure itself is raised; this one is logged
        _warn('Maintenance entry failed and could not be marked for recovery', exc_info=True)


def _abort_provisional_entry(
    lease: LifecycleLease,
    intent: MaintenanceIntent,
) -> bool:
    """Remove only exact entering records owned by the live coordinator."""
    persisted_manifest = read_maintenance_manifest()
    if persisted_manifest is None:
        return clear_maintenance_intent(lease=lease)
    return abort_maintenance_entry(
        lease=lease,
        expected_manifest_hash=persisted_manifest.manifest_hash,
        expected_intent_hash=intent.intent_hash,
    )


def enter_offline_maintenance(
    config: Any,
    *,
    operation_context: OperationContext,
    operation_journal_kind: str,
    operation_journal_id: str,
    timeout_sec: float = 30.0,
    update_read_measurement: tuple | None = None,
) -> OfflineMaintenanceFence:
    """Enter the offline fence and return only after frozen identity is durable."""
    if current_operation_context() is not operation_context:
        raise MaintenanceFenceError(
            "offline maintenance must run inside its admitted operation scope"
        )
    if (
        operation_context.descriptor.minimum_posture is not Posture.OFFLINE
        or operation_context.effective_posture is not Posture.OFFLINE
    ):
        raise MaintenanceFenceError(
            "operation descriptor does not authorize offline maintenance"
        )
    operation = operation_context.descriptor.operation_type
    if update_read_measurement is not None and operation != 'daecore.internal.runtime.update':
        raise MaintenanceFenceError('only runtime updates may retain frozen reads')
    started_at = time.monotonic()
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=operation,
    )
    if attempt.lease is None:
        owner = attempt.decision.operation or "another lifecycle operation"
        raise MaintenanceFenceError(
            f"{operation} is blocked by {owner}; retry after it completes"
        )
    lease = attempt.lease
    intent: MaintenanceIntent | None = None
    manifest: MaintenanceManifest | None = None
    daemon_lock = None
    daemon_was_running = False
    daemon_stopped = False
    clean_abort_allowed = True
    handle = None
    retained_daemon = None
    try:
        intent = begin_maintenance_intent(lease=lease)
        daemon_was_running = _daemon_service_was_running()
        manifest = begin_maintenance_manifest(
            lease=lease,
            intent=intent,
            operation_journal_kind=operation_journal_kind,
            operation_journal_id=operation_journal_id,
            daemon_was_running=daemon_was_running,
            operation_binding=operation_context.policy_binding(),
        )
        emit_maintenance_event(
            "maintenance.entered",
            operation=manifest.operation,
            posture=manifest.posture,
            correlation_id=intent.correlation_id,
            original_owner_identity=manifest.original_owner_start_identity,
        )
        try:
            if update_read_measurement is not None:
                retained_daemon = _quiesce_daemon(intent, timeout_sec=timeout_sec)
                if retained_daemon is not None and (
                        not retained_daemon.supports_reads or retained_daemon.start_identity is None):
                    stopped = _stop_quiesced_daemon(retained_daemon, intent)
                    retained_daemon = None
                else:
                    if retained_daemon is not None:
                        _verify_quiesced_daemon(retained_daemon, intent)
                    stopped = DaemonStopResult(retained_daemon is not None, 'retained for frozen reads')
            else:
                stopped = quiesce_and_stop_daemon(intent, timeout_sec=timeout_sec)
        except _SafeMaintenanceEntryError:
            raise
        except Exception:
            clean_abort_allowed = False
            raise
        daemon_stopped = stopped.was_running and retained_daemon is None
        if stopped.was_running is not daemon_was_running:
            raise MaintenanceFenceError(
                "Daecore service state changed during maintenance entry"
            )
        if retained_daemon is None:
            daemon_lock = _daemon_lock_context()
            daemon_lock.__enter__()
        # Spend only what remains of the caller's entry budget. If daemon
        # quiescence consumed it, fail cleanly instead of silently extending
        # an explicit timeout while waiting for live CLI holders.
        admission_lease = acquire_operation_admission_lease(
            exclusive=True,
            timeout_sec=max(
                timeout_sec - (time.monotonic() - started_at),
                0.0,
            ),
        )
        if admission_lease is None:
            raise _SafeMaintenanceEntryError(
                "active installation operations did not release admission"
            )
        try:
            operation_context.bind_admission_lease(admission_lease)
        except Exception:
            admission_lease.release()
            raise
        identity = capture_installation_identity(config)
        handle = OfflineMaintenanceFence(
            config=config, lease=lease, intent=intent, manifest=manifest,
            operation_context=operation_context, daemon_was_running=manifest.daemon_was_running,
            _daemon_lock=daemon_lock,
            _retained_daemon=retained_daemon,
        )
        handle.prepare_completion(timeout_sec=max(0.0, timeout_sec - (time.monotonic() - started_at)))
        manifest = transition_maintenance_manifest(
            lease=lease,
            expected_manifest_hash=manifest.manifest_hash,
            target_phase=MaintenancePhase.FENCED,
            installation_identity=identity,
        )
        operation_context._set_offline_phase(manifest.phase.value)
        emit_maintenance_event(
            "maintenance.fenced",
            operation=manifest.operation,
            posture=manifest.posture,
            correlation_id=intent.correlation_id,
            frozen_identity_digest=installation_identity_sha256(identity),
        )
        handle.manifest = manifest
        if retained_daemon is not None:
            events, result = update_read_measurement
            opened = handle.open_read_window(retained_daemon.host, retained_daemon.port,
                                            events=events, result=result, timeout_sec=timeout_sec)
            if opened is None:
                handle.close_read_window(timeout_sec=timeout_sec)
        return handle
    except Exception as exc:
        if handle is not None:
            handle._close_completion()
        clean_abort = False
        if clean_abort_allowed and intent is not None:
            try:
                reopened = (retained_daemon is None or _request_daemon_reopen(
                    retained_daemon.host, retained_daemon.port, intent))
                if reopened:
                    clean_abort = _abort_provisional_entry(lease, intent)
            except Exception:  # noqa: BLE001 - an unproven abort falls back to marking recovery
                clean_abort = False
        if not clean_abort:
            _mark_entry_recovery(lease, manifest)
        operation_context.release_admission_lease()
        if daemon_lock is not None:
            daemon_lock.__exit__(None, None, None)
        lease.release()
        if (
            clean_abort
            and daemon_stopped
            and daemon_was_running
            and intent is not None
            and not intent.preexisting_user_disabled
            and not restart_daemon()
        ):
            from daecore.daemon.spawn_guard import user_disabled_spawn_refusal

            if user_disabled_spawn_refusal() is None:
                raise MaintenanceFenceError(
                    "maintenance entry aborted safely, but the prior Daecore service did not restart"
                ) from exc
        if clean_abort and intent is not None:
            emit_maintenance_event(
                "maintenance.entry_aborted",
                "warn",
                operation=intent.operation,
                correlation_id=intent.correlation_id,
                reason=exception_text.reason(exc),
            )
        if isinstance(exc, MaintenanceFenceError):
            raise
        raise MaintenanceFenceError(
            f"offline maintenance entry failed: {exception_text.reason(exc)}"
        ) from exc


def release_completed_work(home: Path, group) -> tuple[WorkResult, ...]:
    """Use the retired manifest as proof; absence alone releases no snapshot."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    try:
        info = group.payload.lstat()
    except FileNotFoundError:
        group.release(reason='interrupted completion created no release proof')
        return ()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > 1024 * 1024):
        raise WorkError('completed maintenance record was replaced or is unreadable')
    manifest = read_maintenance_manifest(group.payload)
    if (manifest is None or manifest.phase is not MaintenancePhase.REOPENING
            or manifest.reopen_verification_sha256 is None
            or group.path.name != f'{MAINTENANCE_RELEASE_KIND}-{manifest.operation_id}'
            or group.reference != manifest.operation_journal_id):
        raise WorkError('completed maintenance record does not match its work owner')
    release = recovery_work_releaser(manifest.operation_type, manifest.operation_journal_kind)
    if release is None:
        return (WorkResult(group.path, 'retained', 'the completed operation needs its cleanup owner'),)
    results = tuple(release(home, manifest.operation_journal_id))
    if not all(isinstance(item, WorkResult) for item in results):
        raise WorkError('operation cleanup returned an invalid result')
    if all(item.status in {'removed', 'absent'} for item in results):
        group.release(reason='completed maintenance has no remaining recovery copies')
    return results


def _finish_verified_maintenance(fence: OfflineMaintenanceFence) -> None:
    """Retire completion proof before cleanup, which cannot prevent reopening."""
    from daecore.operations.contract import Authority, Effect

    manifest = fence.manifest
    release = recovery_work_releaser(manifest.operation_type, manifest.operation_journal_kind)
    completion = dict(lease=fence.lease, expected_manifest_hash=manifest.manifest_hash,
                      expected_intent_hash=fence.intent.intent_hash)
    if release is None:
        complete_maintenance_reopen(**completion)
        return
    fence.operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    if fence._completion is None:
        raise MaintenanceFenceError('maintenance did not reserve its completion record')
    _context, group, home = fence._completion
    complete_maintenance_reopen(**completion, completed_path=group.payload)
    try:
        from daecore.testing.crashpoints import crashpoint
        crashpoint('maintenance-completed-before-work-release')
        results = release_completed_work(home, group)
        for result in results:
            if result.status not in {'removed', 'absent'}:
                logging.getLogger(__name__).warning(
                    'Maintenance completed; cleanup remains %s: %s (%s)',
                    result.status, result.path, result.reason,
                )
    except Exception:  # noqa: BLE001 - completed maintenance stays complete; cleanup is logged pending
        _warn('Maintenance completed; recovery cleanup remains pending at %s', group.path, exc_info=True)


__all__ = [
    "MAINTENANCE_RELEASE_KIND",
    "DaemonStopResult",
    "MaintenanceFenceError",
    "OfflineMaintenanceFence",
    "enter_offline_maintenance",
    "quiesce_and_stop_daemon",
    "release_completed_work",
    "restart_daemon",
]
