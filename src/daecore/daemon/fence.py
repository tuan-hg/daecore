"""Crash-recoverable offline maintenance coordination."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import exception_text, file_probe
from daecore._exclusive_lock import LockHeldError
from daecore.daemon.frozen_read_window import FrozenReadWindow
from daecore.daemon.maintenance.completion import MAINTENANCE_RELEASE_KIND, release_completed_work
from daecore.daemon.maintenance.events import emit_maintenance_event
from daecore.daemon.maintenance.identity import (
    HeldReads,
    UnreadableIndexError,
    capture_held_identity,
    empty_index_log,
)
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
    verify_reopen_state,
)
from daecore.daemon.maintenance_client import (
    DaemonStopResult,
    MaintenanceFenceError,
    QuiescedDaemon,
    SafeMaintenanceEntryError,
    daemon_lock_context,
    daemon_service_was_running,
    quiesce_and_stop_daemon,
    quiesce_daemon,
    request_daemon_reopen,
    restart_daemon,
    stop_quiesced_daemon,
    verify_quiesced_daemon,
)
from daecore.lifecycle_gate import (
    LifecycleLease,
    LifecycleMode,
    acquire_lifecycle_lease,
)
from daecore.operation_files.work_area import WorkArea
from daecore.operations.context import OperationContext, current_operation_context
from daecore.operations.contract import Posture
from daecore.operations.recovery import recovery_work_releaser
from daecore.operations.recovery_contracts import operation_evidence_sha256

if TYPE_CHECKING:
    from daecore.memory.canonical.store_schema import StoreRead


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
    read_window: FrozenReadWindow = field(default_factory=FrozenReadWindow)
    # The store read behind the frozen identity. A fence recovery resumes has none.
    store_read: StoreRead | None = None
    # Full reads of the stored data, which a later check uses again for a file that kept the same bytes.
    held_reads: HeldReads = field(default_factory=HeldReads)

    def open_read_window(self, host: str, port: int, *, events, result, timeout_sec=30.0) -> dict | None:
        """Offer frozen reads from the retained daemon, closing the window when none open."""
        self._assert_held()
        answer = self.read_window.open(
            host, port, config=self.config, manifest=self.manifest, intent=self.intent,
            events=events, result=result, timeout_sec=timeout_sec,
        )
        if answer is None:
            self.close_read_window(timeout_sec=timeout_sec)
        return answer

    def close_read_window(self, *, timeout_sec=30.0) -> None:
        """Revoke and drain the exact pin before models, mutation or cutover."""
        daemon_lock = self.read_window.close(self.intent, timeout_sec=timeout_sec)
        if daemon_lock is not None:
            self._daemon_lock = daemon_lock

    def prepare_completion(self, *, timeout_sec: float = 10.0) -> None:
        """Reserve the completion record before any operation mutation."""
        from daecore.assurance.access import resolve_assurance_home
        from daecore.operations.recovery import recovery_work_home

        if self._completion is not None:
            return
        manifest = self.manifest
        if recovery_work_releaser(manifest.operation_type, manifest.operation_journal_kind) is None:
            return
        home = resolve_assurance_home(config_override=self.config)
        home = recovery_work_home(manifest.operation_type, manifest.operation_journal_kind, home)
        area = WorkArea.for_publication(home, maintenance_manifest_path())
        path = area.root / f'{MAINTENANCE_RELEASE_KIND}-{manifest.operation_id}'
        context = (area.open(path, timeout=timeout_sec) if area.holds(path) else area.allocate(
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
        held_reads: HeldReads | None = None,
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
            held_reads=held_reads,
        )
        manifest = self._transition(
            MaintenancePhase.VERIFYING,
            installation_identity=verification.selected_identity,
        )
        self._verification = verification
        self._report_verifying(verification, outcome_path)
        from daecore.testing.crashpoints import crashpoint

        crashpoint('maintenance-selected-before-reopen')
        return manifest

    def _report_verifying(self, verification: MaintenanceVerification, outcome_path: str) -> None:
        emit_maintenance_event(
            "maintenance.verifying",
            operation=self.manifest.operation,
            correlation_id=self.intent.correlation_id,
            outcome_path=outcome_path,
            candidate_identity_digest=verification.selected_identity_sha256,
        )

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
            held_reads=self.held_reads,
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
        verification = self._verify_adopted_phase(target, expected_identity_sha256, operation_verification_sha256)
        # Verifying records which identity was selected. Reopening records the proof of one already recorded.
        proof = {}
        if target is MaintenancePhase.VERIFYING:
            proof['installation_identity'] = verification.selected_identity
        elif target is MaintenancePhase.REOPENING:
            self._require_selected(verification)
            proof['verification_sha256'] = verification.verification_sha256
        self.manifest = resume_adopted_maintenance(
            lease=self.lease, expected_manifest_hash=self.manifest.manifest_hash, **proof,
        )
        self.operation_context._set_offline_phase(self.manifest.phase.value)
        self._verification = verification
        if verification is not None:
            undone = self.manifest.recovery_lineage[-1].disposition is RecoveryDisposition.ROLL_BACK
            self._report_verifying(verification, "predecessor" if undone else "candidate")
        return self.manifest

    def _verify_adopted_phase(
        self, target: MaintenancePhase, expected_identity_sha256: str | None, operation_verification_sha256: str | None,
    ) -> MaintenanceVerification | None:
        """Verify the installation where the adopted phase needs it, and refuse evidence where it does not."""
        evidence = (expected_identity_sha256, operation_verification_sha256)
        if target not in {MaintenancePhase.VERIFYING, MaintenancePhase.REOPENING}:
            if evidence != (None, None):
                raise MaintenanceFenceError(
                    "recovery verification evidence is not accepted for this phase"
                )
            return None
        if None in evidence:
            raise MaintenanceFenceError(
                "recovery verification requires expected identity and operation evidence"
            )
        return verify_reopen_state(
            self.config,
            expected_identity_sha256=expected_identity_sha256,
            operation_verification_sha256=operation_verification_sha256,
            entry_identity=self.manifest.frozen_identity,
        )

    def _require_selected(self, verification: MaintenanceVerification) -> None:
        selected = self.manifest.selected_identity
        if selected is None or installation_identity_sha256(selected) != verification.selected_identity_sha256:
            raise MaintenanceFenceError(
                "recovery selected identity does not match the verified state"
            )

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

    def _commit_reopening(self) -> None:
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

    def reopen(self) -> None:
        """Commit verified reopening, release controls, and restore prior service."""
        self._assert_held()
        self._commit_reopening()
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
        if should_restart and _restart_failed():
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


def _restart_failed() -> bool:
    """Start the service. A user who disabled Daecore meanwhile meant it to stay stopped, so that is no failure."""
    if restart_daemon():
        return False
    from daecore.daemon.spawn_guard import user_disabled_spawn_refusal

    return user_disabled_spawn_refusal() is None


class _MaintenanceEntry:
    """One attempt to enter the fence, and the one unwind when it fails.

    Each step records what it took, so the unwind undoes exactly that. An
    unconfirmed pause clears ``clean_abort_allowed``: the records then stay
    armed for recovery, because the daemon may still be pausing.
    """

    def __init__(
        self, config: Any, operation_context: OperationContext, lease: LifecycleLease, *,
        journal_kind: str, journal_id: str, timeout_sec: float, started_at: float, read_measurement: tuple | None,
    ) -> None:
        self.config = config
        self.operation_context = operation_context
        self.lease = lease
        self.journal_kind = journal_kind
        self.journal_id = journal_id
        self.timeout_sec = timeout_sec
        self.started_at = started_at
        self.read_measurement = read_measurement
        self.intent: MaintenanceIntent | None = None
        self.manifest: MaintenanceManifest | None = None
        self.daemon_lock = None
        self.daemon_was_running = False
        self.daemon_stopped = False
        self.clean_abort_allowed = True
        self.retained_daemon: QuiescedDaemon | None = None
        self.handle: OfflineMaintenanceFence | None = None

    def enter(self) -> OfflineMaintenanceFence:
        try:
            self._publish_records()
            self._pause_daemon()
            self._take_daemon_lock()
            self._take_exclusive_admission()
            self._seal_frozen_identity()
            self._offer_frozen_reads()
            return self.handle
        except Exception as exc:
            self._unwind(exc)
            if isinstance(exc, MaintenanceFenceError):
                raise
            raise MaintenanceFenceError(
                f"offline maintenance entry failed: {exception_text.reason(exc)}"
            ) from exc

    def _remaining(self) -> float:
        """What is left of the caller's entry budget; it is never extended."""
        return max(self.timeout_sec - (time.monotonic() - self.started_at), 0.0)

    def _publish_records(self) -> None:
        self.intent = begin_maintenance_intent(lease=self.lease)
        self.daemon_was_running = daemon_service_was_running()
        self.manifest = begin_maintenance_manifest(
            lease=self.lease,
            intent=self.intent,
            operation_journal_kind=self.journal_kind,
            operation_journal_id=self.journal_id,
            daemon_was_running=self.daemon_was_running,
            operation_binding=self.operation_context.policy_binding(),
        )
        emit_maintenance_event(
            "maintenance.entered",
            operation=self.manifest.operation,
            posture=self.manifest.posture,
            correlation_id=self.intent.correlation_id,
            original_owner_identity=self.manifest.original_owner_start_identity,
        )

    def _stop_or_confirm_exit(self) -> DaemonStopResult:
        try:
            return self._stop_or_retain_daemon()
        except Exception as exc:
            # An unconfirmed pause keeps the records armed, unless the daemon is proven gone.
            if not isinstance(exc, SafeMaintenanceEntryError):
                self.clean_abort_allowed = False
            if not (self.daemon_was_running and self._exited_on_its_own()):
                raise
            self.clean_abort_allowed = True
            return DaemonStopResult(False, 'Daecore exited on its own while being paused')

    def _pause_daemon(self) -> None:
        stopped = self._stop_or_confirm_exit()
        if stopped.was_running != self.daemon_was_running:
            self._account_for_changed_daemon()
        self.daemon_stopped = stopped.was_running and self.retained_daemon is None

    def _account_for_changed_daemon(self) -> None:
        if not self.daemon_was_running:
            raise MaintenanceFenceError("Daecore started during maintenance entry")
        if not self._exited_on_its_own():
            raise SafeMaintenanceEntryError(
                "Daecore stopped answering during maintenance entry, but its process did not exit"
            )

    def _exited_on_its_own(self) -> bool:
        """Whether the daemon seen at entry ended its own run, as it does at the end of its idle grace.

        Its endpoint must be down and this entry must take ``daemon.lock``, which a daemon holds for its whole
        life; an exiting daemon has what is left of the entry budget to release it. The lock stays held.
        """
        if self.daemon_lock is not None:
            return True
        if daemon_service_was_running():
            return False
        deadline = time.monotonic() + self._remaining()
        while True:
            lock = daemon_lock_context()
            try:
                lock.__enter__()
            except LockHeldError:
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.1)
                continue
            self.daemon_lock = lock
            self.retained_daemon = None
            return True

    def _stop_or_retain_daemon(self) -> DaemonStopResult:
        """Stop the daemon, or keep a capable predecessor paused for frozen reads."""
        if self.read_measurement is None:
            return quiesce_and_stop_daemon(self.intent, timeout_sec=self.timeout_sec)
        self.retained_daemon = quiesce_daemon(self.intent, timeout_sec=self.timeout_sec)
        daemon = self.retained_daemon
        if daemon is None:
            return DaemonStopResult(False, 'retained for frozen reads')
        if daemon.supports_reads and daemon.start_identity is not None:
            verify_quiesced_daemon(daemon, self.intent)
            return DaemonStopResult(True, 'retained for frozen reads')
        stopped = stop_quiesced_daemon(daemon, self.intent)
        self.retained_daemon = None
        return stopped

    def _take_daemon_lock(self) -> None:
        if self.retained_daemon is None and self.daemon_lock is None:
            self.daemon_lock = daemon_lock_context()
            self.daemon_lock.__enter__()

    def _take_exclusive_admission(self) -> None:
        # Spend only what remains of the caller's entry budget. If daemon
        # quiescence consumed it, fail cleanly instead of silently extending
        # an explicit timeout while waiting for live CLI holders.
        if not self.operation_context.acquire_exclusive_admission(timeout_sec=self._remaining()):
            raise SafeMaintenanceEntryError(
                "active installation operations did not release admission"
            )

    def _seal_frozen_identity(self) -> None:
        held_reads = HeldReads()
        empty_index_log(self.config)
        try:
            identity, store_read = capture_held_identity(self.config, held=held_reads)
        except UnreadableIndexError as exc:
            # Leaving this entry clears its records, so the repair can run.
            raise SafeMaintenanceEntryError(f"{exc}; {exc.repair}") from exc
        self.handle = OfflineMaintenanceFence(
            config=self.config, lease=self.lease, intent=self.intent, manifest=self.manifest,
            operation_context=self.operation_context, daemon_was_running=self.manifest.daemon_was_running,
            _daemon_lock=self.daemon_lock,
            read_window=FrozenReadWindow(self.retained_daemon),
            store_read=store_read,
            held_reads=held_reads,
        )
        self.handle.prepare_completion(timeout_sec=self._remaining())
        self.manifest = transition_maintenance_manifest(
            lease=self.lease,
            expected_manifest_hash=self.manifest.manifest_hash,
            target_phase=MaintenancePhase.FENCED,
            installation_identity=identity,
        )
        self.operation_context._set_offline_phase(self.manifest.phase.value)
        emit_maintenance_event(
            "maintenance.fenced",
            operation=self.manifest.operation,
            posture=self.manifest.posture,
            correlation_id=self.intent.correlation_id,
            frozen_identity_digest=installation_identity_sha256(identity),
        )
        self.handle.manifest = self.manifest

    def _offer_frozen_reads(self) -> None:
        if self.retained_daemon is not None:
            events, result = self.read_measurement
            self.handle.open_read_window(self.retained_daemon.host, self.retained_daemon.port,
                                         events=events, result=result, timeout_sec=self.timeout_sec)

    def _unwind(self, exc: Exception) -> None:
        """Clear the entry if that is proven safe, else leave it for recovery; then release every control."""
        if self.handle is not None:
            self.handle._close_completion()
        clean_abort = self._abort_records()
        if not clean_abort:
            self._mark_for_recovery()
            if self.intent is not None:
                emit_maintenance_event(
                    "maintenance.entry_failed",
                    "error",
                    operation=self.intent.operation,
                    correlation_id=self.intent.correlation_id,
                    reason=exception_text.reason(exc),
                )
        self.operation_context.release_admission_lease()
        if self.daemon_lock is not None:
            self.daemon_lock.__exit__(None, None, None)
        self.lease.release()
        if clean_abort:
            self._restore_service(exc)

    def _abort_records(self) -> bool:
        """Remove only exact entering records owned by the live coordinator."""
        if not self.clean_abort_allowed or self.intent is None:
            return False
        try:
            daemon = self.retained_daemon
            if daemon is not None and not request_daemon_reopen(daemon.host, daemon.port, self.intent):
                return False
            persisted_manifest = read_maintenance_manifest()
            if persisted_manifest is None:
                return clear_maintenance_intent(lease=self.lease)
            return abort_maintenance_entry(
                lease=self.lease,
                expected_manifest_hash=persisted_manifest.manifest_hash,
                expected_intent_hash=self.intent.intent_hash,
            )
        except Exception:  # noqa: BLE001 - an unproven abort falls back to marking recovery
            return False

    def _mark_for_recovery(self) -> None:
        manifest = self.manifest
        if manifest is None or manifest.phase in {
            MaintenancePhase.FENCED, MaintenancePhase.RECOVERY_REQUIRED,
        }:
            return
        try:
            transition_maintenance_manifest(
                lease=self.lease,
                expected_manifest_hash=manifest.manifest_hash,
                target_phase=MaintenancePhase.RECOVERY_REQUIRED,
            )
        except Exception:  # noqa: BLE001 - the entry failure itself is raised; this one is logged
            _warn('Maintenance entry failed and could not be marked for recovery', exc_info=True)

    def _restore_service(self, exc: Exception) -> None:
        """Bring back a daemon this entry stopped, then report the safe abort."""
        stopped_here = self.daemon_stopped and self.daemon_was_running
        if stopped_here and not self.intent.preexisting_user_disabled and _restart_failed():
            raise MaintenanceFenceError(
                "maintenance entry aborted safely, but the prior Daecore service did not restart"
            ) from exc
        emit_maintenance_event(
            "maintenance.entry_aborted",
            "warn",
            operation=self.intent.operation,
            correlation_id=self.intent.correlation_id,
            reason=exception_text.reason(exc),
        )


def _require_offline_operation(operation_context: OperationContext, *, retains_reads: bool) -> None:
    if current_operation_context() is not operation_context:
        raise MaintenanceFenceError(
            "offline maintenance must run inside its admitted operation scope"
        )
    postures = {operation_context.descriptor.minimum_posture, operation_context.effective_posture}
    if postures != {Posture.OFFLINE}:
        raise MaintenanceFenceError(
            "operation descriptor does not authorize offline maintenance"
        )
    if retains_reads and operation_context.descriptor.operation_type != 'daecore.internal.runtime.update':
        raise MaintenanceFenceError('only runtime updates may retain frozen reads')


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
    _require_offline_operation(operation_context, retains_reads=update_read_measurement is not None)
    operation = operation_context.descriptor.operation_type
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
    return _MaintenanceEntry(
        config, operation_context, attempt.lease,
        journal_kind=operation_journal_kind,
        journal_id=operation_journal_id,
        timeout_sec=timeout_sec,
        started_at=started_at,
        read_measurement=update_read_measurement,
    ).enter()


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
                logger = logging.getLogger(__name__)
                report = logger.debug if result.status == 'deferred' else logger.warning
                report(
                    'Maintenance completed; cleanup remains %s: %s (%s)',
                    result.status, result.path, result.reason,
                )
    except Exception:  # noqa: BLE001 - completed maintenance stays complete; cleanup is logged pending
        _warn('Maintenance completed; recovery cleanup remains pending at %s', group.path, exc_info=True)


__all__ = [
    "DaemonStopResult",
    "MaintenanceFenceError",
    "OfflineMaintenanceFence",
    "enter_offline_maintenance",
    "quiesce_and_stop_daemon",
    "restart_daemon",
]
