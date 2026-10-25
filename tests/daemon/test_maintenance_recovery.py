from __future__ import annotations

import contextlib
import pickle
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import daemon_lock as daemon_locks
from daecore.daemon import fence as fence_module
from daecore.daemon import recovery as recovery_module
from daecore.daemon.fence import DaemonStopResult, MaintenanceFenceError
from daecore.daemon.maintenance import adjudication as adjudication_module
from daecore.daemon.maintenance.adjudication import adjudicate_maintenance_recovery
from daecore.daemon.maintenance.decisions import (
    MaintenanceRecoveryAdjudicationError,
    MaintenanceRecoveryDecision,
    RecoveryDecisionKind,
    validate_recovery_decision,
)
from daecore.daemon.maintenance.intent import (
    begin_maintenance_intent,
    read_maintenance_intent,
)
from daecore.daemon.maintenance.manifest import (
    begin_maintenance_manifest,
    read_maintenance_manifest,
    transition_maintenance_manifest,
)
from daecore.daemon.maintenance.records import (
    InstallationIdentity,
    MaintenancePhase,
    RecoveryDisposition,
)
from daecore.daemon.maintenance.verification import (
    MaintenanceVerification,
    installation_identity_sha256,
)
from daecore.daemon.recovery import (
    adopt_offline_maintenance,
    clear_intent_only_maintenance,
    recover_offline_maintenance,
)
from daecore.lifecycle_gate import (
    LifecycleMode,
    acquire_lifecycle_lease,
    read_lifecycle_decision,
)
from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
from daecore.operations.recovery_contracts import (
    OperationRecoveryError,
    OperationRecoveryPlan,
    OperationRecoveryRequest,
)
from daecore.operations.registry import policy_binding_for
from daecore.operations.runtime import recovery_operation_scope
from daecore.storage.index.schema import SCHEMA_VERSION

_RESTORE_OPERATION = "daecore.cli.store.restore"
_RESTORE_JOURNAL = "a" * 32


def _lease(operation: str = _RESTORE_OPERATION):
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=operation,
    )
    assert attempt.lease is not None
    return attempt.lease


def _identity(seed: str = "a") -> InstallationIdentity:
    return InstallationIdentity(
        runtime_fingerprint=seed * 32,
        store_semantic_sha256=seed * 64,
        store_schema_version=str(ENCRYPTED_SCHEMA_VERSION),
        store_record_count=12,
        projection_outbox_count=2,
        projection_outbox_max_seq=19,
        index_generation=7,
        index_pointer_sha256=seed * 64,
        index_semantic_sha256=seed * 64,
        index_schema_version=str(SCHEMA_VERSION),
        index_config_hash=seed * 16,
        index_chunk_count=120,
        source_indexed_at_micro="1784300000.25",
        config_sha256=seed * 64,
        config_index_signature=seed * 16,
        captured_at="2026-07-17T12:00:00Z",
    )


def _verification(seed: str = "b") -> MaintenanceVerification:
    identity = _identity(seed)
    return MaintenanceVerification(
        selected_identity=identity,
        selected_identity_sha256=installation_identity_sha256(identity),
        operation_verification_sha256="e" * 64,
        verification_sha256="f" * 64,
    )


def _crashed_fence(*, phase: MaintenancePhase = MaintenancePhase.FENCED,
                   operation: str = _RESTORE_OPERATION, journal_kind: str = 'store-restore-v1'):
    lease = _lease(operation)
    intent = begin_maintenance_intent(lease=lease)
    manifest = begin_maintenance_manifest(
        lease=lease,
        intent=intent,
        operation_journal_kind=journal_kind,
        operation_journal_id=_RESTORE_JOURNAL,
        daemon_was_running=True,
        operation_binding=policy_binding_for(operation),
    )
    manifest = transition_maintenance_manifest(
        lease=lease,
        expected_manifest_hash=manifest.manifest_hash,
        target_phase=MaintenancePhase.FENCED,
        installation_identity=_identity("a"),
    )
    if phase is MaintenancePhase.CUTOVER:
        manifest = transition_maintenance_manifest(
            lease=lease,
            expected_manifest_hash=manifest.manifest_hash,
            target_phase=MaintenancePhase.CUTOVER,
        )
    elif phase is MaintenancePhase.VERIFYING:
        manifest = transition_maintenance_manifest(
            lease=lease,
            expected_manifest_hash=manifest.manifest_hash,
            target_phase=MaintenancePhase.VERIFYING,
            installation_identity=_identity("b"),
        )
    lease.release()
    return intent, manifest


@pytest.mark.parametrize('changed', [None, 'store', 'projection', 'index', 'config'])
def test_relocation_runtime_copy_can_change_only_execution_identity(isolated_control, monkeypatch, changed):
    intent, manifest = _crashed_fence(phase=MaintenancePhase.CUTOVER,
        operation='daecore.cli.store.relocate.apply', journal_kind='home-relocation-v2')
    differences = {
        None: {}, 'store': {'store_semantic_sha256': 'b' * 64},
        'projection': {'projection_outbox_count': 3}, 'index': {'index_generation': 8},
        'config': {'config_index_signature': 'b' * 16},
    }[changed]
    current = replace(manifest.frozen_identity, runtime_fingerprint='c' * 32, **differences)
    monkeypatch.setattr(adjudication_module, 'capture_installation_identity', lambda _: current)

    def inspect(_config, request):
        return OperationRecoveryPlan(request=request, disposition='roll_back', resume_phase='rollback',
            expected_identity_sha256=installation_identity_sha256(current), artifact_sha256='9' * 64,
            reason='the relocation owner proved a byte-identical copied runtime', runtime_copy_fingerprint='c' * 32)

    monkeypatch.setattr(adjudication_module, 'inspect_operation_recovery', inspect)
    decision = adjudicate_maintenance_recovery(SimpleNamespace(), intent=intent)
    if changed is None:
        validate_recovery_decision(decision, intent=intent, manifest=manifest)
    else:
        with pytest.raises(MaintenanceRecoveryAdjudicationError, match='frozen identity'):
            validate_recovery_decision(decision, intent=intent, manifest=manifest)


def test_another_operation_cannot_claim_relocation_runtime_equivalence(isolated_control):
    _intent, manifest = _crashed_fence(phase=MaintenancePhase.CUTOVER)
    request = OperationRecoveryRequest(
        operation_type=manifest.operation_type, journal_kind=manifest.operation_journal_kind,
        journal_id=manifest.operation_journal_id, manifest_hash=manifest.manifest_hash,
        manifest_phase=manifest.phase.value,
        frozen_identity_sha256=installation_identity_sha256(manifest.frozen_identity),
    )
    with pytest.raises(OperationRecoveryError, match='another operation'):
        OperationRecoveryPlan(request=request, disposition='roll_back', resume_phase='rollback',
            expected_identity_sha256='b' * 64, artifact_sha256='9' * 64, reason='unsupported identity change',
            runtime_copy_fingerprint='c' * 32)


def _isolate_recovery_io(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    events: list[str] = []
    monkeypatch.setattr(
        fence_module,
        "quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(False, "already stopped"),
    )

    @contextlib.contextmanager
    def daemon_lock():
        events.append("lock-enter")
        try:
            yield object()
        finally:
            events.append("lock-exit")

    monkeypatch.setattr(daemon_locks, "acquire_exclusive", lambda _path: daemon_lock())
    return events


def _decision(
    monkeypatch: pytest.MonkeyPatch,
    intent,
    *,
    seed: str = "a",
):
    monkeypatch.setattr(
        adjudication_module,
        "capture_installation_identity",
        lambda _config: _identity(seed),
    )
    return adjudicate_maintenance_recovery(SimpleNamespace(), intent=intent)


def test_recovery_adopts_exact_journal_and_holds_outer_controls(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, original = _crashed_fence()
    events = _isolate_recovery_io(monkeypatch)
    decision = _decision(monkeypatch, intent)

    with recovery_operation_scope(
        _RESTORE_OPERATION,
        expected_correlation_id=intent.correlation_id,
    ) as operation:
        handle = adopt_offline_maintenance(
            SimpleNamespace(),
            operation_context=operation,
            decision=decision,
        )
        try:
            assert events == ["lock-enter"]
            assert read_lifecycle_decision().active is True
            assert handle.manifest.phase is MaintenancePhase.RECOVERY_REQUIRED
            assert handle.manifest.original_owner_pid == original.original_owner_pid
            assert handle.manifest.recovery_lineage[-1].prior_phase is MaintenancePhase.FENCED
            assert handle.daemon_was_running is True
        finally:
            handle.defer_to_recovery()

    assert events[-1] == "lock-exit"
    assert read_lifecycle_decision().active is False


def test_recovery_resumes_only_adopted_phase(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, original = _crashed_fence()
    _isolate_recovery_io(monkeypatch)
    decision = _decision(monkeypatch, intent)
    monkeypatch.setattr(
        fence_module,
        "verify_reopen_state",
        lambda *_args, **_kwargs: MaintenanceVerification(
            selected_identity=_identity("a"),
            selected_identity_sha256=decision.expected_identity_sha256,
            operation_verification_sha256=(
                decision.operation_verification_sha256
            ),
            verification_sha256="f" * 64,
        ),
    )
    with recovery_operation_scope(
        _RESTORE_OPERATION,
        expected_correlation_id=intent.correlation_id,
    ) as operation:
        handle = adopt_offline_maintenance(
            SimpleNamespace(),
            operation_context=operation,
            decision=decision,
        )
        try:
            resumed = handle.resume_recovery(
                expected_identity_sha256=decision.expected_identity_sha256,
                operation_verification_sha256=(
                    decision.operation_verification_sha256
                ),
            )
            assert resumed.phase is MaintenancePhase.VERIFYING
        finally:
            handle.defer_to_recovery()


def test_recovered_reopening_reverifies_then_restores_original_service(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, original = _crashed_fence(phase=MaintenancePhase.VERIFYING)
    _isolate_recovery_io(monkeypatch)
    decision = _decision(monkeypatch, intent, seed="b")
    monkeypatch.setattr(
        fence_module,
        "verify_reopen_state",
        lambda *_args, **_kwargs: _verification("b"),
    )
    restarted: list[bool] = []
    monkeypatch.setattr(
        fence_module,
        "restart_daemon",
        lambda: restarted.append(True) or True,
    )
    with recovery_operation_scope(
        _RESTORE_OPERATION,
        expected_correlation_id=intent.correlation_id,
    ) as operation:
        handle = adopt_offline_maintenance(
            SimpleNamespace(),
            operation_context=operation,
            decision=decision,
        )

        resumed = handle.resume_recovery(
            expected_identity_sha256=installation_identity_sha256(_identity("b")),
            operation_verification_sha256=decision.operation_verification_sha256,
        )
        assert resumed.phase is MaintenancePhase.VERIFYING
        handle.reopen()

    assert restarted == [True]
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None


@pytest.mark.parametrize(('field', 'value'), [
    ('operation_journal_kind', 'wrong-journal'),
    ('expected_intent_hash', 'f' * 64),
    ('expected_manifest_hash', 'f' * 64),
    ('evidence_sha256', 'f' * 64),
    ('reason', 'altered reason'),
])
def test_recovery_decision_fields_cannot_be_changed_after_adjudication(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: str,
) -> None:
    intent, _original = _crashed_fence()
    before = read_maintenance_manifest()
    decision = _decision(monkeypatch, intent)

    with pytest.raises(
        MaintenanceRecoveryAdjudicationError,
        match="decision integrity",
    ):
        replace(decision, **{field: value})

    assert read_lifecycle_decision().active is False
    assert read_maintenance_manifest() == before


def test_recovery_blocked_event_reports_the_actual_failure(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, original = _crashed_fence()
    decision = _decision(monkeypatch, intent)
    emitted: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        recovery_module,
        "emit_maintenance_event",
        lambda kind, *args, **fields: emitted.append((kind, fields)),
    )
    monkeypatch.setattr(
        fence_module,
        "quiesce_and_stop_daemon",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            MaintenanceFenceError("daemon quiescence timed out")
        ),
    )

    with recovery_operation_scope(
        _RESTORE_OPERATION,
        expected_correlation_id=intent.correlation_id,
    ) as operation:
        with pytest.raises(MaintenanceFenceError, match="quiescence timed out"):
            adopt_offline_maintenance(
                SimpleNamespace(),
                operation_context=operation,
                decision=decision,
            )

    blocked = [fields for kind, fields in emitted if kind == "maintenance.recovery_blocked"]
    assert len(blocked) == 1
    assert "daemon quiescence timed out" in blocked[0]["reason"]
    assert "evidence did not authorize" not in blocked[0]["reason"]


def test_intent_only_recovery_clears_exact_pre_manifest_barrier(
    isolated_control: Path,
) -> None:
    lease = _lease()
    intent = begin_maintenance_intent(lease=lease)
    lease.release()
    decision = adjudicate_maintenance_recovery(SimpleNamespace(), intent=intent)

    with recovery_operation_scope(
        _RESTORE_OPERATION,
        expected_correlation_id=intent.correlation_id,
        allow_intent_only=True,
    ) as operation:
        assert clear_intent_only_maintenance(
            operation_context=operation,
            decision=decision,
        ) is True

    assert read_maintenance_intent() is None
    assert read_lifecycle_decision().active is False


def test_operator_recovery_selects_exact_frozen_identity_and_reopens(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, _manifest = _crashed_fence()
    _isolate_recovery_io(monkeypatch)
    monkeypatch.setattr(
        adjudication_module,
        "capture_installation_identity",
        lambda _config: _identity("a"),
    )
    monkeypatch.setattr(
        fence_module,
        "verify_reopen_state",
        lambda *_args, **kwargs: MaintenanceVerification(
            selected_identity=_identity("a"),
            selected_identity_sha256=installation_identity_sha256(_identity("a")),
            operation_verification_sha256=kwargs[
                "operation_verification_sha256"
            ],
            verification_sha256="f" * 64,
        ),
    )
    monkeypatch.setattr(fence_module, "restart_daemon", lambda: True)

    decision = recover_offline_maintenance(SimpleNamespace(), apply=True)

    assert decision.expected_correlation_id == intent.correlation_id
    assert decision.disposition is RecoveryDisposition.ROLL_BACK
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None


def test_unknown_journal_cannot_reopen_from_a_matching_common_identity(isolated_control, monkeypatch):
    from daecore.operations import recovery

    intent, manifest = _crashed_fence()
    _isolate_recovery_io(monkeypatch)
    monkeypatch.setattr(adjudication_module, 'capture_installation_identity', lambda _config: _identity('a'))
    # This runtime has no owner for the persisted operation journal. The common
    # identity cannot account for effects such as an erasure-authority change.
    monkeypatch.delitem(recovery._ADAPTER_SPECS, (_RESTORE_OPERATION, 'store-restore-v1'))
    with pytest.raises(MaintenanceRecoveryAdjudicationError, match='no recovery adapter'):
        recover_offline_maintenance(SimpleNamespace(), apply=True)
    assert read_maintenance_intent() == intent
    assert read_maintenance_manifest() == manifest


def test_operator_recovery_aborts_exact_pre_frozen_entry(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lease = _lease()
    intent = begin_maintenance_intent(lease=lease)
    begin_maintenance_manifest(
        lease=lease,
        intent=intent,
        operation_journal_kind="store-restore",
        operation_journal_id="restore-provisional",
        daemon_was_running=True,
        operation_binding=policy_binding_for(_RESTORE_OPERATION),
    )
    lease.release()
    restarted: list[bool] = []
    monkeypatch.setattr(
        fence_module,
        "restart_daemon",
        lambda: restarted.append(True) or True,
    )

    decision = recover_offline_maintenance(SimpleNamespace(), apply=True)

    assert decision.kind is RecoveryDecisionKind.ABORT_PROVISIONAL_ENTRY
    assert restarted == [True]
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None


def test_recovery_refuses_identity_not_sealed_by_the_manifest(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, _manifest = _crashed_fence()
    monkeypatch.setattr(
        adjudication_module,
        "capture_installation_identity",
        lambda _config: _identity("c"),
    )

    with pytest.raises(
        MaintenanceRecoveryAdjudicationError,
        match="neither the sealed frozen state",
    ):
        adjudicate_maintenance_recovery(SimpleNamespace(), intent=intent)


def test_recovery_delegates_indeterminate_cutover_to_the_bound_journal(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, manifest = _crashed_fence(phase=MaintenancePhase.CUTOVER)
    monkeypatch.setattr(
        adjudication_module,
        "capture_installation_identity",
        lambda _config: _identity("c"),
    )
    inspected: list[tuple[str, str]] = []

    def inspect(_config, request):
        inspected.append((request.operation_type, request.journal_id))
        return OperationRecoveryPlan(
            request=request,
            disposition="roll_back",
            resume_phase="rollback",
            expected_identity_sha256=installation_identity_sha256(
                manifest.frozen_identity
            ),
            artifact_sha256="9" * 64,
            reason="the sealed predecessor snapshot is complete",
        )

    monkeypatch.setattr(
        adjudication_module,
        "inspect_operation_recovery",
        inspect,
    )

    decision = adjudicate_maintenance_recovery(SimpleNamespace(), intent=intent)

    assert decision.kind is RecoveryDecisionKind.APPLY_OPERATION_JOURNAL
    assert decision.disposition is RecoveryDisposition.ROLL_BACK
    assert decision.resume_phase is MaintenancePhase.ROLLBACK
    assert decision.expected_identity_sha256 == installation_identity_sha256(
        manifest.frozen_identity
    )
    assert inspected == [(_RESTORE_OPERATION, _RESTORE_JOURNAL)]


# NOTE: the former "pending replay journal outranks an identity match" test
# is retired with its mechanism (`pending_replay_journal_exists`): the
# installation identity now folds the store's journal/outbox state
# (projection_outbox_count / projection_outbox_max_seq) into the captured
# snapshot, so a store crashed between its journal fsync and the first file
# replace no longer hashes equal to the frozen state — the identity match
# itself carries the evidence the old pre-check existed to supply.


def test_operator_recovery_applies_domain_journal_before_reopening(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, manifest = _crashed_fence(phase=MaintenancePhase.CUTOVER)
    _isolate_recovery_io(monkeypatch)
    monkeypatch.setattr(
        adjudication_module,
        "capture_installation_identity",
        lambda _config: _identity("c"),
    )

    plan = OperationRecoveryPlan(
        request=OperationRecoveryRequest(
            operation_type=manifest.operation_type,
            journal_kind=manifest.operation_journal_kind,
            journal_id=manifest.operation_journal_id,
            manifest_hash=manifest.manifest_hash,
            manifest_phase=manifest.phase.value,
            frozen_identity_sha256=installation_identity_sha256(
                manifest.frozen_identity
            ),
        ),
        disposition="roll_back",
        resume_phase="rollback",
        expected_identity_sha256=installation_identity_sha256(
            manifest.frozen_identity
        ),
        artifact_sha256="8" * 64,
        reason="the sealed predecessor snapshot is complete",
    )
    monkeypatch.setattr(
        adjudication_module,
        "inspect_operation_recovery",
        lambda _config, _request: plan,
    )
    events: list[str] = []
    monkeypatch.setattr(
        recovery_module,
        "apply_operation_recovery",
        lambda _config, _plan, *, operation_context, recovery_fence: events.append(
            "apply"
        ),
    )
    from daecore.daemon.maintenance.verification import operation_evidence_sha256
    from daecore.operations.recovery_contracts import OperationRecoveryVerification

    expected_verification = operation_evidence_sha256(
        plan.verification_evidence()
    )

    monkeypatch.setattr(
        recovery_module,
        "verify_operation_recovery",
        lambda _config, _plan: OperationRecoveryVerification(
            plan.expected_identity_sha256,
            expected_verification,
        ),
    )
    monkeypatch.setattr(
        recovery_module,
        "finalize_operation_recovery",
        lambda _config, _plan, *, operation_context: events.append("finalize"),
    )

    def verify(_config, **kwargs):
        events.append("verify")
        return MaintenanceVerification(
            selected_identity=manifest.frozen_identity,
            selected_identity_sha256=kwargs["expected_identity_sha256"],
            operation_verification_sha256=kwargs[
                "operation_verification_sha256"
            ],
            verification_sha256="f" * 64,
        )

    monkeypatch.setattr(fence_module, "verify_reopen_state", verify)
    monkeypatch.setattr(fence_module, "restart_daemon", lambda: True)

    decision = recover_offline_maintenance(SimpleNamespace(), apply=True)

    assert decision.kind is RecoveryDecisionKind.APPLY_OPERATION_JOURNAL
    assert events == ["apply", "verify", "finalize"]
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None


def test_post_commit_recovery_reobserves_after_the_domain_apply(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, manifest = _crashed_fence(phase=MaintenancePhase.CUTOVER)
    _isolate_recovery_io(monkeypatch)
    monkeypatch.setattr(
        adjudication_module,
        "capture_installation_identity",
        lambda _config: _identity("c"),
    )
    plan = OperationRecoveryPlan(
        request=OperationRecoveryRequest(
            operation_type=manifest.operation_type,
            journal_kind=manifest.operation_journal_kind,
            journal_id=manifest.operation_journal_id,
            manifest_hash=manifest.manifest_hash,
            manifest_phase=manifest.phase.value,
            frozen_identity_sha256=installation_identity_sha256(
                manifest.frozen_identity
            ),
        ),
        disposition="roll_forward",
        resume_phase="cutover",
        expected_identity_sha256=None,
        artifact_sha256="7" * 64,
        reason="the journal names one idempotent continuation",
        verification_mode="post_commit_reobservation",
    )
    monkeypatch.setattr(
        adjudication_module,
        "inspect_operation_recovery",
        lambda _config, _request: plan,
    )
    events: list[str] = []
    monkeypatch.setattr(
        recovery_module,
        "apply_operation_recovery",
        lambda _config, _plan, *, operation_context, recovery_fence: events.append(
            "apply"
        ),
    )
    from daecore.operations.recovery_contracts import OperationRecoveryVerification

    selected = _identity("d")
    monkeypatch.setattr(
        recovery_module,
        "verify_operation_recovery",
        lambda _config, _plan: events.append("domain-verify")
        or OperationRecoveryVerification(
            installation_identity_sha256(selected),
            "e" * 64,
        ),
    )
    monkeypatch.setattr(
        recovery_module,
        "finalize_operation_recovery",
        lambda _config, _plan, *, operation_context: events.append("finalize"),
    )

    def verify(_config, **kwargs):
        events.append("fence-verify")
        return MaintenanceVerification(
            selected_identity=selected,
            selected_identity_sha256=kwargs["expected_identity_sha256"],
            operation_verification_sha256=kwargs[
                "operation_verification_sha256"
            ],
            verification_sha256="f" * 64,
        )

    monkeypatch.setattr(fence_module, "verify_reopen_state", verify)
    monkeypatch.setattr(fence_module, "restart_daemon", lambda: True)

    decision = recover_offline_maintenance(SimpleNamespace(), apply=True)

    assert decision.expected_identity_sha256 is None
    assert decision.operation_verification_sha256 is None
    assert events == ["apply", "domain-verify", "fence-verify", "finalize"]
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None


def test_recovery_decision_cannot_be_forged_by_shape(
    isolated_control: Path,
) -> None:
    with pytest.raises(
        MaintenanceRecoveryAdjudicationError,
        match="must be minted",
    ):
        MaintenanceRecoveryDecision(
            kind=RecoveryDecisionKind.SELECT_IDENTITY,
            operation_type=_RESTORE_OPERATION,
            expected_intent_hash="a" * 64,
            expected_correlation_id="b" * 32,
            expected_manifest_hash="f" * 64,
            operation_journal_kind="store-restore-v1",
            operation_journal_id=_RESTORE_JOURNAL,
            disposition=RecoveryDisposition.ROLL_FORWARD,
            resume_phase=MaintenancePhase.VERIFYING,
            evidence_sha256="c" * 64,
            expected_identity_sha256="d" * 64,
            operation_verification_sha256="e" * 64,
            reason="forged",
        )


def test_minted_decision_rejects_serialization_and_bypassed_field_freezing(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, _original = _crashed_fence()
    manifest = read_maintenance_manifest()
    decision = _decision(monkeypatch, intent)
    validate_recovery_decision(decision, intent=intent, manifest=manifest)

    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(decision)
    with pytest.raises(MaintenanceRecoveryAdjudicationError, match="not runtime-minted"):
        validate_recovery_decision(
            SimpleNamespace(**decision.as_dict()), intent=intent, manifest=manifest,
        )

    object.__setattr__(decision, 'reason', 'changed after construction')
    with pytest.raises(MaintenanceRecoveryAdjudicationError, match="decision integrity"):
        validate_recovery_decision(decision, intent=intent, manifest=manifest)
    assert read_maintenance_manifest() == manifest
