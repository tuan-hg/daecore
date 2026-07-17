"""Crash-recoverable offline maintenance coordination."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from daecore.daemon.lifecycle_gate import (
    LifecycleLease,
    LifecycleMode,
    acquire_lifecycle_lease,
)
from daecore.daemon.maintenance.events import emit_maintenance_event
from daecore.daemon.maintenance.identity import capture_installation_identity
from daecore.daemon.maintenance.intent import (
    MaintenanceIntent,
    begin_maintenance_intent,
)
from daecore.daemon.maintenance.manifest import (
    MaintenanceManifest,
    MaintenancePhase,
    RecoveryDisposition,
    begin_maintenance_manifest,
    complete_maintenance_reopen,
    resume_adopted_maintenance,
    transition_maintenance_manifest,
)
from daecore.daemon.maintenance.verification import (
    MaintenanceVerification,
    installation_identity_sha256,
    verify_reopen_state,
)


class MaintenanceFenceError(RuntimeError):
    """Offline maintenance could not enter, advance, or reopen safely."""


@dataclass(frozen=True)
class DaemonStopResult:
    was_running: bool
    detail: str


def _daemon_lock_context():
    from daecore.daemon.lock import acquire_exclusive
    from daecore.paths import home

    return acquire_exclusive(home() / "daemon.lock")


def _daemon_service_was_running() -> bool:
    """Observe service posture after intent publication blocks new spawns."""
    from daecore.scripts import mcp_launcher

    _url, host, port, _explicit_url = mcp_launcher._resolve_daemon_url()
    return bool(mcp_launcher._tcp_alive(host, port))


def _request_daemon_quiescence(
    host: str,
    port: int,
    intent: MaintenanceIntent,
    *,
    timeout_sec: float,
) -> None:
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    payload = json.dumps(
        {
            "intent_hash": intent.intent_hash,
            "correlation_id": intent.correlation_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    request = Request(
        f"http://{host}:{port}/admin/maintenance/quiesce",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_sec) as response:  # noqa: S310
            body = json.loads(response.read(65536).decode("utf-8"))
            status = int(response.status)
    except (HTTPError, OSError, TimeoutError, URLError, ValueError) as exc:
        raise MaintenanceFenceError(
            "daemon did not confirm maintenance quiescence"
        ) from exc
    if not 200 <= status < 300 or not isinstance(body, dict) or body.get(
        "quiesced"
    ) is not True:
        raise MaintenanceFenceError(
            "daemon returned an invalid maintenance-quiescence acknowledgement"
        )


def _quiesce_and_stop_daemon(
    intent: MaintenanceIntent,
    *,
    timeout_sec: float,
) -> DaemonStopResult:
    from daecore.scripts import mcp_launcher

    _url, host, port, _explicit_url = mcp_launcher._resolve_daemon_url()
    if not mcp_launcher._tcp_alive(host, port):
        return DaemonStopResult(False, f"{host}:{port} was not running")
    health = mcp_launcher._read_daemon_health(host, port)
    if not mcp_launcher._health_claims_daecore(health):
        raise MaintenanceFenceError(
            f"{host}:{port} is bound but Daecore health is not proven"
        )
    if not mcp_launcher._pidfile_claims_daemon(host, port):
        raise MaintenanceFenceError(
            "daemon pidfile does not prove the process selected for maintenance"
        )
    pid = mcp_launcher._pidfile_daemon_pid(host, port)
    if pid is None:
        raise MaintenanceFenceError(
            "daemon health is proven but no trusted process id is available"
        )
    _request_daemon_quiescence(
        host,
        port,
        intent,
        timeout_sec=timeout_sec,
    )
    if (
        not mcp_launcher._pidfile_claims_daemon(host, port)
        or mcp_launcher._pidfile_daemon_pid(host, port) != pid
    ):
        raise MaintenanceFenceError(
            "daemon identity changed while quiescing; refusing termination"
        )
    if not mcp_launcher._terminate_pid(pid):
        raise MaintenanceFenceError(f"daemon pid {pid} did not terminate")
    if not mcp_launcher._wait_for_tcp_down(host, port):
        raise MaintenanceFenceError(
            f"{host}:{port} remained reachable after maintenance shutdown"
        )
    try:
        mcp_launcher._pidfile_path().unlink(missing_ok=True)
    except OSError:
        pass
    return DaemonStopResult(True, f"{host}:{port} stopped after quiescence")


def _restart_daemon() -> bool:
    from daecore.daemon.spawn_guard import daemon_spawn_refusal
    from daecore.scripts import mcp_launcher

    if daemon_spawn_refusal() is not None:
        return False
    _url, host, port, explicit_url = mcp_launcher._resolve_daemon_url()
    if mcp_launcher._daemon_alive_and_trusted(
        host,
        port,
        explicit_url=explicit_url,
    ):
        return True
    if mcp_launcher._tcp_alive(host, port):
        return False
    return bool(
        mcp_launcher._spawn_and_wait_with_backoff(host, port, explicit_url)
    )


@dataclass
class OfflineMaintenanceFence:
    """Held offline fence and its durable operation manifest."""

    config: Any
    lease: LifecycleLease
    intent: MaintenanceIntent
    manifest: MaintenanceManifest
    daemon_was_running: bool
    _daemon_lock: Any
    _verification: MaintenanceVerification | None = None
    _released: bool = False

    def _transition(
        self,
        phase: MaintenancePhase,
        *,
        installation_identity=None,
        verification_sha256: str | None = None,
    ) -> MaintenanceManifest:
        if self._released:
            raise MaintenanceFenceError("maintenance fence is no longer held")
        self.manifest = transition_maintenance_manifest(
            lease=self.lease,
            expected_manifest_hash=self.manifest.manifest_hash,
            target_phase=phase,
            installation_identity=installation_identity,
            verification_sha256=verification_sha256,
        )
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

    def begin_verification(
        self,
        *,
        expected_identity_sha256: str,
        operation_verification_sha256: str,
    ) -> MaintenanceManifest:
        outcome_path = (
            "predecessor"
            if self.manifest.phase is MaintenancePhase.ROLLBACK
            else "candidate"
        )
        verification = verify_reopen_state(
            self.config,
            expected_identity_sha256=expected_identity_sha256,
            operation_verification_sha256=operation_verification_sha256,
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

    def resume_recovery(
        self,
        *,
        expected_identity_sha256: str | None = None,
        operation_verification_sha256: str | None = None,
    ) -> MaintenanceManifest:
        """Resume the exact phase authorized by the latest adoption record."""
        if self._released:
            raise MaintenanceFenceError("maintenance fence is no longer held")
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
        try:
            self._daemon_lock.__exit__(None, None, None)
        finally:
            self.lease.release()
            self._released = True

    def defer_to_recovery(self) -> None:
        """Leave durable barriers armed and release process-owned controls."""
        if self._released:
            return
        try:
            if self.manifest.phase is not MaintenancePhase.RECOVERY_REQUIRED:
                self._transition(MaintenancePhase.RECOVERY_REQUIRED)
        finally:
            self._release_controls()

    def reopen(self) -> None:
        """Commit verified reopening, release controls, and restore prior service."""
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
        complete_maintenance_reopen(
            lease=self.lease,
            expected_manifest_hash=self.manifest.manifest_hash,
            expected_intent_hash=self.intent.intent_hash,
        )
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
        )
        self._release_controls()
        if should_restart and not _restart_daemon():
            raise MaintenanceFenceError(
                "maintenance was verified and reopened, but daemon restart failed"
            )

    def __enter__(self) -> OfflineMaintenanceFence:
        return self

    def __exit__(self, *_exc: object) -> None:
        if not self._released:
            self.defer_to_recovery()


def _mark_entry_recovery(
    lease: LifecycleLease,
    manifest: MaintenanceManifest | None,
) -> None:
    if manifest is None or manifest.phase is MaintenancePhase.RECOVERY_REQUIRED:
        return
    try:
        transition_maintenance_manifest(
            lease=lease,
            expected_manifest_hash=manifest.manifest_hash,
            target_phase=MaintenancePhase.RECOVERY_REQUIRED,
        )
    except Exception:
        pass


def enter_offline_maintenance(
    config: Any,
    *,
    operation: str,
    operation_journal_kind: str,
    operation_journal_id: str,
    timeout_sec: float = 30.0,
) -> OfflineMaintenanceFence:
    """Enter the offline fence and return only after frozen identity is durable."""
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
    manifest: MaintenanceManifest | None = None
    daemon_lock = None
    try:
        intent = begin_maintenance_intent(lease=lease)
        daemon_was_running = _daemon_service_was_running()
        manifest = begin_maintenance_manifest(
            lease=lease,
            intent=intent,
            operation_journal_kind=operation_journal_kind,
            operation_journal_id=operation_journal_id,
            daemon_was_running=daemon_was_running,
        )
        emit_maintenance_event(
            "maintenance.entered",
            operation=manifest.operation,
            posture=manifest.posture,
            correlation_id=intent.correlation_id,
            original_owner_identity=manifest.original_owner_start_identity,
        )
        stopped = _quiesce_and_stop_daemon(intent, timeout_sec=timeout_sec)
        if stopped.was_running is not daemon_was_running:
            raise MaintenanceFenceError(
                "daemon service state changed during maintenance entry"
            )
        daemon_lock = _daemon_lock_context()
        daemon_lock.__enter__()
        identity = capture_installation_identity(config)
        manifest = transition_maintenance_manifest(
            lease=lease,
            expected_manifest_hash=manifest.manifest_hash,
            target_phase=MaintenancePhase.FENCED,
            installation_identity=identity,
        )
        emit_maintenance_event(
            "maintenance.fenced",
            operation=manifest.operation,
            posture=manifest.posture,
            correlation_id=intent.correlation_id,
            frozen_identity_digest=installation_identity_sha256(identity),
        )
        return OfflineMaintenanceFence(
            config=config,
            lease=lease,
            intent=intent,
            manifest=manifest,
            daemon_was_running=manifest.daemon_was_running,
            _daemon_lock=daemon_lock,
        )
    except Exception as exc:
        _mark_entry_recovery(lease, manifest)
        if daemon_lock is not None:
            daemon_lock.__exit__(None, None, None)
        lease.release()
        if isinstance(exc, MaintenanceFenceError):
            raise
        raise MaintenanceFenceError(
            f"offline maintenance entry failed: {type(exc).__name__}: {exc}"
        ) from exc


__all__ = [
    "DaemonStopResult",
    "MaintenanceFenceError",
    "OfflineMaintenanceFence",
    "enter_offline_maintenance",
]
