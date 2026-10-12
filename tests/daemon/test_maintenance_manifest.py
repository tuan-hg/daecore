from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from daecore.daemon.maintenance import adjudication as adjudication_module
from daecore.daemon.maintenance.adjudication import adjudicate_maintenance_recovery
from daecore.daemon.maintenance.decisions import RecoveryDecisionKind
from daecore.daemon.maintenance.intent import (
    begin_maintenance_intent,
    maintenance_intent_path,
)
from daecore.daemon.maintenance.manifest import (
    MaintenanceManifestConflictError,
    MaintenanceManifestError,
    MaintenanceManifestIntegrityError,
    abort_maintenance_entry,
    abort_provisional_maintenance_recovery,
    adopt_maintenance_manifest,
    begin_maintenance_manifest,
    clear_intent_only_recovery,
    complete_maintenance_reopen,
    maintenance_manifest_path,
    read_maintenance_manifest,
    resume_adopted_maintenance,
    transition_maintenance_manifest,
)
from daecore.daemon.maintenance.records import (
    InstallationIdentity,
    MaintenancePhase,
    RecoveryDisposition,
)
from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
from daecore.operations.registry import policy_binding_for
from daecore.storage.index.schema import SCHEMA_VERSION

# A known snapshot owner may recover its frozen identity when its journal is absent.
# Unknown owners have separate fail-closed coverage in test_maintenance_recovery.
_OPERATION_TYPE = "daecore.cli.store.restore"


def _lease(operation: str = _OPERATION_TYPE):
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=operation,
    )
    assert attempt.lease is not None
    return attempt.lease


def test_abort_entry_removes_exact_entering_manifest_then_intent(
    isolated_control: Path,
) -> None:
    lease, intent, manifest = _begin_pair()
    try:
        assert abort_maintenance_entry(
            lease=lease,
            expected_manifest_hash=manifest.manifest_hash,
            expected_intent_hash=intent.intent_hash,
        ) is True
    finally:
        lease.release()

    assert read_maintenance_manifest() is None
    assert not maintenance_intent_path().exists()


def _begin_pair():
    lease = _lease()
    intent = begin_maintenance_intent(lease=lease)
    manifest = begin_maintenance_manifest(
        lease=lease,
        intent=intent,
        operation_journal_kind="store-restore-v1",
        operation_journal_id="a" * 32,
        daemon_was_running=True,
        operation_binding=policy_binding_for(_OPERATION_TYPE),
    )
    return lease, intent, manifest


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


def _transition(
    lease,
    manifest,
    phase: MaintenancePhase,
    **kwargs,
):
    return transition_maintenance_manifest(
        lease=lease,
        expected_manifest_hash=manifest.manifest_hash,
        target_phase=phase,
        **kwargs,
    )


def _adjudicate(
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
    return adjudicate_maintenance_recovery(object(), intent=intent)


def test_manifest_uses_external_lifecycle_state(isolated_control: Path) -> None:
    assert maintenance_manifest_path() == isolated_control / "maintenance-operation.json"


def test_begin_binds_original_intent_owner_and_operation_journal(
    isolated_control: Path,
) -> None:
    lease, intent, manifest = _begin_pair()
    try:
        assert manifest.operation == intent.operation
        assert manifest.posture == "offline"
        assert manifest.phase is MaintenancePhase.ENTERING
        assert manifest.intent_hash == intent.intent_hash
        assert manifest.intent_correlation_id == intent.correlation_id
        assert manifest.original_owner_pid == intent.owner_pid
        assert manifest.original_owner_start_identity == intent.owner_start_identity
        assert manifest.operation_journal_kind == "store-restore-v1"
        assert manifest.operation_journal_id == "a" * 32
        assert manifest.recovery_lineage == ()
        assert manifest.frozen_identity is None
        assert manifest.selected_identity is None
        assert manifest.reopen_verification_sha256 is None
        assert read_maintenance_manifest() == manifest
    finally:
        lease.release()


def test_same_owner_reuses_exact_manifest(isolated_control: Path) -> None:
    lease, intent, first = _begin_pair()
    try:
        second = begin_maintenance_manifest(
            lease=lease,
            intent=intent,
            operation_journal_kind="store-restore-v1",
            operation_journal_id="a" * 32,
            daemon_was_running=True,
            operation_binding=policy_binding_for(_OPERATION_TYPE),
        )
    finally:
        lease.release()

    assert second == first


def test_conflicting_manifest_is_not_overwritten(isolated_control: Path) -> None:
    lease, intent, _manifest = _begin_pair()
    before = maintenance_manifest_path().read_bytes()
    try:
        with pytest.raises(MaintenanceManifestConflictError):
            begin_maintenance_manifest(
                lease=lease,
                intent=intent,
                operation_journal_kind="store-restore-v1",
                operation_journal_id="different-journal",
                daemon_was_running=True,
                operation_binding=policy_binding_for(_OPERATION_TYPE),
            )
    finally:
        lease.release()

    assert maintenance_manifest_path().read_bytes() == before


@pytest.mark.parametrize(
    "payload",
    [
        b"[]",
        b"{not-json",
        b'{"schema_version":999}',
    ],
)
def test_invalid_manifest_fails_closed_without_rewrite(
    isolated_control: Path,
    payload: bytes,
) -> None:
    path = maintenance_manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)

    with pytest.raises(MaintenanceManifestIntegrityError):
        read_maintenance_manifest()

    assert path.read_bytes() == payload


def test_prior_schema_manifest_refuses_with_version_diagnostic(
    isolated_control: Path,
) -> None:
    """A version-1 artifact must fail as a version mismatch, not corruption.

    Version 1 lacked the policy-binding fields, so the exact-key-set check
    would otherwise misreport an older runtime's coherent manifest as
    field-level corruption and hide the actual remedy (recover with the
    runtime that opened maintenance, or the manual runbook).
    """
    lease, _intent, _manifest = _begin_pair()
    lease.release()
    path = maintenance_manifest_path()
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = 1
    for legacy_missing in (
        "operation_type",
        "descriptor_schema_version",
        "descriptor_hash",
        "registry_generation",
        "resource_profile",
    ):
        payload.pop(legacy_missing)
    stale = json.dumps(payload, sort_keys=True).encode("utf-8")
    path.write_bytes(stale)

    with pytest.raises(
        MaintenanceManifestIntegrityError,
        match="unsupported maintenance manifest schema",
    ):
        read_maintenance_manifest()

    assert path.read_bytes() == stale


def test_adoption_preserves_intent_and_appends_original_owner_lineage(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_lease, intent, original = _begin_pair()
    original = _transition(
        first_lease,
        original,
        MaintenancePhase.FENCED,
        installation_identity=_identity(),
    )
    first_lease.release()
    intent_bytes = maintenance_intent_path().read_bytes()
    decision = _adjudicate(monkeypatch, intent)

    recovery_lease = _lease()
    try:
        adopted = adopt_maintenance_manifest(
            lease=recovery_lease,
            decision=decision,
        )
    finally:
        recovery_lease.release()

    assert maintenance_intent_path().read_bytes() == intent_bytes
    assert adopted.operation_id == original.operation_id
    assert adopted.original_owner_pid == original.original_owner_pid
    assert adopted.original_owner_start_identity == original.original_owner_start_identity
    assert adopted.phase is MaintenancePhase.RECOVERY_REQUIRED
    assert len(adopted.recovery_lineage) == 1
    entry = adopted.recovery_lineage[0]
    assert entry.sequence == 1
    assert entry.prior_phase is MaintenancePhase.FENCED
    assert entry.adopter_pid == os.getpid()
    assert entry.correlation_id == recovery_lease.correlation_id
    assert entry.disposition is RecoveryDisposition.ROLL_BACK
    assert entry.resume_phase is MaintenancePhase.VERIFYING
    assert entry.evidence_sha256 == decision.evidence_sha256


def test_renamed_restore_adopts_a_predecessor_manifest(isolated_control, monkeypatch):
    from dataclasses import replace

    from daecore.operations.registry import descriptor_for

    operation = 'daecore.cli.store.restore'
    # The predecessor's owner is part of the saved policy fingerprint.
    predecessor = replace(descriptor_for(operation), recovery_owner='store restore')
    binding = replace(policy_binding_for(operation), descriptor_hash=predecessor.descriptor_hash)
    lease = _lease(operation)
    try:
        intent = begin_maintenance_intent(lease=lease)
        original = begin_maintenance_manifest(
            lease=lease, intent=intent, operation_journal_kind='store-restore-v1',
            operation_journal_id='a' * 32, daemon_was_running=False,
            operation_binding=binding,
        )
        original = _transition(lease, original, MaintenancePhase.FENCED, installation_identity=_identity())
    finally:
        lease.release()
    decision = _adjudicate(monkeypatch, intent)
    recovery = _lease(operation)
    try:
        adopted = adopt_maintenance_manifest(lease=recovery, decision=decision)
    finally:
        recovery.release()
    assert adopted.operation_id == original.operation_id
    assert adopted.original_owner_pid == original.original_owner_pid
    assert adopted.descriptor_hash == predecessor.descriptor_hash
    assert adopted.recovery_lineage[-1].disposition is RecoveryDisposition.ROLL_BACK


def test_same_recovery_lease_reuses_exact_adoption(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_lease, intent, original = _begin_pair()
    original = _transition(
        first_lease,
        original,
        MaintenancePhase.FENCED,
        installation_identity=_identity(),
    )
    first_lease.release()
    decision = _adjudicate(monkeypatch, intent)
    recovery_lease = _lease()
    try:
        first = adopt_maintenance_manifest(
            lease=recovery_lease,
            decision=decision,
        )
        second = adopt_maintenance_manifest(
            lease=recovery_lease,
            decision=decision,
        )
    finally:
        recovery_lease.release()

    assert second == first
    assert len(second.recovery_lineage) == 1


def test_adoption_rejects_a_decision_staled_by_manifest_change(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_lease, intent, original = _begin_pair()
    original = _transition(
        first_lease,
        original,
        MaintenancePhase.FENCED,
        installation_identity=_identity(),
    )
    decision = _adjudicate(monkeypatch, intent)
    original = _transition(first_lease, original, MaintenancePhase.CUTOVER)
    first_lease.release()
    before_intent = maintenance_intent_path().read_bytes()
    before_manifest = maintenance_manifest_path().read_bytes()
    recovery_lease = _lease()
    try:
        with pytest.raises(MaintenanceManifestConflictError, match="stale"):
            adopt_maintenance_manifest(
                lease=recovery_lease,
                decision=decision,
            )
    finally:
        recovery_lease.release()

    assert maintenance_intent_path().read_bytes() == before_intent
    assert maintenance_manifest_path().read_bytes() == before_manifest


def test_adoption_requires_existing_valid_intent(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_lease, intent, original = _begin_pair()
    original = _transition(
        first_lease,
        original,
        MaintenancePhase.FENCED,
        installation_identity=_identity(),
    )
    first_lease.release()
    decision = _adjudicate(monkeypatch, intent)
    maintenance_intent_path().unlink()
    recovery_lease = _lease()
    try:
        with pytest.raises(MaintenanceManifestConflictError, match="intent"):
            adopt_maintenance_manifest(
                lease=recovery_lease,
                decision=decision,
            )
    finally:
        recovery_lease.release()


def test_second_adoption_appends_lineage_without_rewriting_original_owner(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_lease, intent, original = _begin_pair()
    original = _transition(
        first_lease,
        original,
        MaintenancePhase.FENCED,
        installation_identity=_identity(),
    )
    first_lease.release()
    first_decision = _adjudicate(monkeypatch, intent)
    first_recovery = _lease()
    try:
        first = adopt_maintenance_manifest(
            lease=first_recovery,
            decision=first_decision,
        )
    finally:
        first_recovery.release()
    second_decision = _adjudicate(monkeypatch, intent)
    second_recovery = _lease()
    try:
        second = adopt_maintenance_manifest(
            lease=second_recovery,
            decision=second_decision,
        )
    finally:
        second_recovery.release()

    assert len(first.recovery_lineage) == 1
    assert len(second.recovery_lineage) == 2
    assert second.recovery_lineage[1].sequence == 2
    assert second.recovery_lineage[1].prior_phase is MaintenancePhase.RECOVERY_REQUIRED
    assert second.original_owner_pid == original.original_owner_pid
    assert second.original_owner_start_identity == original.original_owner_start_identity


def test_manifest_publication_failure_does_not_claim_success(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.daemon.maintenance import manifest as manifest_module

    lease = _lease()
    try:
        intent = begin_maintenance_intent(lease=lease)
        monkeypatch.setattr(manifest_module, "atomic_write_bytes", lambda *_args: False)
        with pytest.raises(MaintenanceManifestError, match="publish"):
            begin_maintenance_manifest(
                lease=lease,
                intent=intent,
                operation_journal_kind="store-restore-v1",
                operation_journal_id="a" * 32,
                daemon_was_running=True,
                operation_binding=policy_binding_for(_OPERATION_TYPE),
            )
    finally:
        lease.release()

    assert read_maintenance_manifest() is None


def test_adoption_publication_failure_preserves_original_manifest(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.daemon.maintenance import manifest as manifest_module

    first_lease, intent, original = _begin_pair()
    original = _transition(
        first_lease,
        original,
        MaintenancePhase.FENCED,
        installation_identity=_identity(),
    )
    first_lease.release()
    decision = _adjudicate(monkeypatch, intent)
    before = maintenance_manifest_path().read_bytes()
    recovery_lease = _lease()
    monkeypatch.setattr(manifest_module, "atomic_write_bytes", lambda *_args: False)
    try:
        with pytest.raises(MaintenanceManifestError, match="publish"):
            adopt_maintenance_manifest(
                lease=recovery_lease,
                decision=decision,
            )
    finally:
        recovery_lease.release()

    assert maintenance_manifest_path().read_bytes() == before


def test_provisional_entry_decision_cannot_adopt_recovery_ownership(
    isolated_control: Path,
) -> None:
    first_lease, intent, original = _begin_pair()
    first_lease.release()
    decision = adjudicate_maintenance_recovery(object(), intent=intent)
    assert decision.kind is RecoveryDecisionKind.ABORT_PROVISIONAL_ENTRY
    before = maintenance_manifest_path().read_bytes()
    recovery_lease = _lease()
    try:
        with pytest.raises(MaintenanceManifestConflictError, match="authorize adoption"):
            adopt_maintenance_manifest(
                lease=recovery_lease,
                decision=decision,
            )
    finally:
        recovery_lease.release()

    assert maintenance_manifest_path().read_bytes() == before


def test_intent_only_recovery_clears_exact_dead_owner_barrier(
    isolated_control: Path,
) -> None:
    lease = _lease()
    intent = begin_maintenance_intent(lease=lease)
    lease.release()
    decision = adjudicate_maintenance_recovery(object(), intent=intent)
    recovery_lease = _lease()
    try:
        assert clear_intent_only_recovery(
            lease=recovery_lease,
            decision=decision,
        ) is True
    finally:
        recovery_lease.release()

    assert not maintenance_intent_path().exists()
    assert read_maintenance_manifest() is None


def test_intent_only_recovery_refuses_when_manifest_exists(
    isolated_control: Path,
) -> None:
    first_lease = _lease()
    intent = begin_maintenance_intent(lease=first_lease)
    decision = adjudicate_maintenance_recovery(object(), intent=intent)
    begin_maintenance_manifest(
        lease=first_lease,
        intent=intent,
        operation_journal_kind="store-restore-v1",
        operation_journal_id="a" * 32,
        daemon_was_running=True,
        operation_binding=policy_binding_for(_OPERATION_TYPE),
    )
    first_lease.release()
    before_intent = maintenance_intent_path().read_bytes()
    before_manifest = maintenance_manifest_path().read_bytes()
    recovery_lease = _lease()
    try:
        with pytest.raises(MaintenanceManifestConflictError, match="manifest"):
            clear_intent_only_recovery(
                lease=recovery_lease,
                decision=decision,
            )
    finally:
        recovery_lease.release()

    assert maintenance_intent_path().read_bytes() == before_intent
    assert maintenance_manifest_path().read_bytes() == before_manifest


def test_provisional_entry_recovery_removes_manifest_before_intent(
    isolated_control: Path,
) -> None:
    first_lease, intent, _manifest = _begin_pair()
    first_lease.release()
    decision = adjudicate_maintenance_recovery(object(), intent=intent)
    recovery_lease = _lease()
    try:
        assert abort_provisional_maintenance_recovery(
            lease=recovery_lease,
            decision=decision,
        ) is True
    finally:
        recovery_lease.release()

    assert read_maintenance_manifest() is None
    assert not maintenance_intent_path().exists()


def test_manifest_document_contains_no_absolute_home_paths(
    isolated_control: Path,
) -> None:
    lease, _intent, _manifest = _begin_pair()
    try:
        payload = json.loads(maintenance_manifest_path().read_text(encoding="utf-8"))
    finally:
        lease.release()

    serialized = json.dumps(payload, sort_keys=True)
    assert str(Path(os.environ["DAECORE_HOME"])) not in serialized
    assert str(Path(os.environ["DAECORE_MEMORY_HOME"])) not in serialized


def test_entering_to_fenced_requires_exact_hash_and_frozen_identity(
    isolated_control: Path,
) -> None:
    lease, _intent, manifest = _begin_pair()
    before = maintenance_manifest_path().read_bytes()
    try:
        with pytest.raises(MaintenanceManifestConflictError, match="hash"):
            transition_maintenance_manifest(
                lease=lease,
                expected_manifest_hash="f" * 64,
                target_phase=MaintenancePhase.FENCED,
                installation_identity=_identity(),
            )
        with pytest.raises(MaintenanceManifestConflictError, match="identity"):
            _transition(lease, manifest, MaintenancePhase.FENCED)
        assert maintenance_manifest_path().read_bytes() == before

        fenced = _transition(
            lease,
            manifest,
            MaintenancePhase.FENCED,
            installation_identity=_identity(),
        )
    finally:
        lease.release()

    assert fenced.phase is MaintenancePhase.FENCED
    assert fenced.frozen_identity == _identity()
    assert fenced.selected_identity is None


def test_phase_machine_preserves_frozen_identity_and_records_selected_state(
    isolated_control: Path,
) -> None:
    lease, _intent, manifest = _begin_pair()
    try:
        fenced = _transition(
            lease,
            manifest,
            MaintenancePhase.FENCED,
            installation_identity=_identity("a"),
        )
        cutover = _transition(lease, fenced, MaintenancePhase.CUTOVER)
        verifying = _transition(
            lease,
            cutover,
            MaintenancePhase.VERIFYING,
            installation_identity=_identity("b"),
        )
        reopening = _transition(
            lease,
            verifying,
            MaintenancePhase.REOPENING,
            verification_sha256="c" * 64,
        )
    finally:
        lease.release()

    assert reopening.frozen_identity == _identity("a")
    assert reopening.selected_identity == _identity("b")
    assert reopening.reopen_verification_sha256 == "c" * 64


def test_illegal_phase_transition_fails_without_rewrite(
    isolated_control: Path,
) -> None:
    lease, _intent, manifest = _begin_pair()
    before = maintenance_manifest_path().read_bytes()
    try:
        with pytest.raises(MaintenanceManifestConflictError, match="transition"):
            _transition(
                lease,
                manifest,
                MaintenancePhase.CUTOVER,
            )
    finally:
        lease.release()

    assert maintenance_manifest_path().read_bytes() == before


def test_new_coordinator_cannot_transition_without_adoption(
    isolated_control: Path,
) -> None:
    first_lease, _intent, manifest = _begin_pair()
    first_lease.release()
    recovery_lease = _lease()
    try:
        with pytest.raises(MaintenanceManifestConflictError, match="coordinator"):
            _transition(
                recovery_lease,
                manifest,
                MaintenancePhase.FENCED,
                installation_identity=_identity(),
            )
    finally:
        recovery_lease.release()


def test_adjudicated_recovery_resumes_only_verification(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_lease, intent, original = _begin_pair()
    original = _transition(
        first_lease,
        original,
        MaintenancePhase.FENCED,
        installation_identity=_identity(),
    )
    first_lease.release()
    decision = _adjudicate(monkeypatch, intent)
    recovery_lease = _lease()
    try:
        adopted = adopt_maintenance_manifest(
            lease=recovery_lease,
            decision=decision,
        )
        with pytest.raises(MaintenanceManifestConflictError, match="recovery"):
            _transition(
                recovery_lease,
                adopted,
                MaintenancePhase.ROLLBACK,
            )
        resumed = resume_adopted_maintenance(
            lease=recovery_lease,
            expected_manifest_hash=adopted.manifest_hash,
            installation_identity=_identity(),
        )
    finally:
        recovery_lease.release()

    assert resumed.phase is MaintenancePhase.VERIFYING
    assert resumed.selected_identity == _identity()


def test_complete_reopen_removes_manifest_before_spawn_barrier(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    lease, intent, manifest = _begin_pair()
    fenced = _transition(
        lease,
        manifest,
        MaintenancePhase.FENCED,
        installation_identity=_identity("a"),
    )
    cutover = _transition(lease, fenced, MaintenancePhase.CUTOVER)
    verifying = _transition(
        lease,
        cutover,
        MaintenancePhase.VERIFYING,
        installation_identity=_identity("b"),
    )
    reopening = _transition(
        lease,
        verifying,
        MaintenancePhase.REOPENING,
        verification_sha256="c" * 64,
    )
    removed: list[Path] = []
    real_unlink = Path.unlink

    def record_unlink(path: Path, *args, **kwargs) -> None:
        if path in {maintenance_manifest_path(), maintenance_intent_path()}:
            removed.append(path)
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", record_unlink)
    try:
        assert complete_maintenance_reopen(
            lease=lease,
            expected_manifest_hash=reopening.manifest_hash,
            expected_intent_hash=intent.intent_hash,
        ) is True
    finally:
        lease.release()

    assert removed == [maintenance_manifest_path(), maintenance_intent_path()]
    assert read_maintenance_manifest() is None
    assert not maintenance_intent_path().exists()


def test_reopen_interruption_leaves_recoverable_intent_barrier(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    lease, intent, manifest = _begin_pair()
    fenced = _transition(
        lease,
        manifest,
        MaintenancePhase.FENCED,
        installation_identity=_identity("a"),
    )
    verifying = _transition(
        lease,
        fenced,
        MaintenancePhase.VERIFYING,
        installation_identity=_identity("b"),
    )
    reopening = _transition(
        lease,
        verifying,
        MaintenancePhase.REOPENING,
        verification_sha256="c" * 64,
    )
    real_unlink = Path.unlink

    def interrupt_after_manifest(path: Path, *args, **kwargs) -> None:
        if path == maintenance_intent_path():
            raise OSError("simulated interruption")
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", interrupt_after_manifest)
    try:
        with pytest.raises(MaintenanceManifestError, match="cannot remove maintenance intent"):
            complete_maintenance_reopen(
                lease=lease,
                expected_manifest_hash=reopening.manifest_hash,
                expected_intent_hash=intent.intent_hash,
            )
    finally:
        lease.release()

    assert read_maintenance_manifest() is None
    assert maintenance_intent_path().exists()

    monkeypatch.setattr(Path, "unlink", real_unlink)
    decision = adjudicate_maintenance_recovery(object(), intent=intent)
    recovery_lease = _lease()
    try:
        assert clear_intent_only_recovery(
            lease=recovery_lease,
            decision=decision,
        ) is True
    finally:
        recovery_lease.release()
