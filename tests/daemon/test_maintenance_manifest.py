from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from daecore.daemon.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
from daecore.daemon.maintenance.intent import (
    begin_maintenance_intent,
    maintenance_intent_path,
)
from daecore.daemon.maintenance.manifest import (
    InstallationIdentity,
    MaintenanceManifestConflictError,
    MaintenanceManifestError,
    MaintenanceManifestIntegrityError,
    MaintenancePhase,
    RecoveryDisposition,
    adopt_maintenance_manifest,
    begin_maintenance_manifest,
    clear_intent_only_recovery,
    complete_maintenance_reopen,
    maintenance_manifest_path,
    read_maintenance_manifest,
    resume_adopted_maintenance,
    transition_maintenance_manifest,
)


@pytest.fixture
def isolated_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "system-home"))
    monkeypatch.setenv(
        "DAECORE_MEMORY_HOME",
        str(tmp_path / "memory-home" / "projects"),
    )
    if os.name == "nt":
        base = tmp_path / "local-app-data"
        monkeypatch.setenv("LOCALAPPDATA", str(base))
        return base / "DaecoreControl" / "control"
    base = tmp_path / "xdg-state"
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(base))
    return base / "daecore-control" / "control"


def _lease(operation: str = "classifier promotion"):
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=operation,
    )
    assert attempt.lease is not None
    return attempt.lease


def _begin_pair():
    lease = _lease()
    intent = begin_maintenance_intent(lease=lease)
    manifest = begin_maintenance_manifest(
        lease=lease,
        intent=intent,
        operation_journal_kind="classifier-promotion",
        operation_journal_id="promotion-2026-07-17",
        daemon_was_running=True,
    )
    return lease, intent, manifest


def _identity(seed: str = "a") -> InstallationIdentity:
    return InstallationIdentity(
        runtime_fingerprint=seed * 32,
        store_semantic_sha256=seed * 64,
        store_schema_version="8",
        store_record_count=12,
        projection_outbox_count=2,
        projection_outbox_max_seq=19,
        index_generation=7,
        index_pointer_sha256=seed * 64,
        index_semantic_sha256=seed * 64,
        index_schema_version="13.1",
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
        assert manifest.operation_journal_kind == "classifier-promotion"
        assert manifest.operation_journal_id == "promotion-2026-07-17"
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
            operation_journal_kind="classifier-promotion",
            operation_journal_id="promotion-2026-07-17",
            daemon_was_running=True,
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
                operation_journal_kind="classifier-promotion",
                operation_journal_id="different-journal",
                daemon_was_running=True,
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


def test_adoption_preserves_intent_and_appends_original_owner_lineage(
    isolated_control: Path,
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

    recovery_lease = _lease()
    try:
        adopted = adopt_maintenance_manifest(
            lease=recovery_lease,
            expected_intent_hash=intent.intent_hash,
            expected_correlation_id=intent.correlation_id,
            operation_journal_kind=original.operation_journal_kind,
            operation_journal_id=original.operation_journal_id,
            disposition=RecoveryDisposition.ROLL_FORWARD,
            resume_phase=MaintenancePhase.VERIFYING,
            evidence_sha256="a" * 64,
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
    assert entry.disposition is RecoveryDisposition.ROLL_FORWARD
    assert entry.resume_phase is MaintenancePhase.VERIFYING
    assert entry.evidence_sha256 == "a" * 64


def test_same_recovery_lease_reuses_exact_adoption(isolated_control: Path) -> None:
    first_lease, intent, original = _begin_pair()
    first_lease.release()
    recovery_lease = _lease()
    try:
        first = adopt_maintenance_manifest(
            lease=recovery_lease,
            expected_intent_hash=intent.intent_hash,
            expected_correlation_id=intent.correlation_id,
            operation_journal_kind=original.operation_journal_kind,
            operation_journal_id=original.operation_journal_id,
            disposition=RecoveryDisposition.ROLL_BACK,
            resume_phase=MaintenancePhase.ROLLBACK,
            evidence_sha256="b" * 64,
        )
        second = adopt_maintenance_manifest(
            lease=recovery_lease,
            expected_intent_hash=intent.intent_hash,
            expected_correlation_id=intent.correlation_id,
            operation_journal_kind=original.operation_journal_kind,
            operation_journal_id=original.operation_journal_id,
            disposition=RecoveryDisposition.ROLL_BACK,
            resume_phase=MaintenancePhase.ROLLBACK,
            evidence_sha256="b" * 64,
        )
    finally:
        recovery_lease.release()

    assert second == first
    assert len(second.recovery_lineage) == 1


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"expected_intent_hash": "f" * 64}, "intent"),
        ({"expected_correlation_id": "f" * 32}, "correlation"),
        ({"operation_journal_kind": "other"}, "journal"),
        ({"operation_journal_id": "other"}, "journal"),
        ({"evidence_sha256": "short"}, "evidence"),
    ],
)
def test_adoption_rejects_mismatched_recovery_authority(
    isolated_control: Path,
    overrides: dict[str, str],
    match: str,
) -> None:
    first_lease, intent, original = _begin_pair()
    first_lease.release()
    before_intent = maintenance_intent_path().read_bytes()
    before_manifest = maintenance_manifest_path().read_bytes()
    arguments = {
        "expected_intent_hash": intent.intent_hash,
        "expected_correlation_id": intent.correlation_id,
        "operation_journal_kind": original.operation_journal_kind,
        "operation_journal_id": original.operation_journal_id,
        "disposition": RecoveryDisposition.ROLL_FORWARD,
        "resume_phase": MaintenancePhase.VERIFYING,
        "evidence_sha256": "c" * 64,
    }
    arguments.update(overrides)
    recovery_lease = _lease()
    try:
        with pytest.raises(MaintenanceManifestConflictError, match=match):
            adopt_maintenance_manifest(lease=recovery_lease, **arguments)
    finally:
        recovery_lease.release()

    assert maintenance_intent_path().read_bytes() == before_intent
    assert maintenance_manifest_path().read_bytes() == before_manifest


def test_adoption_requires_existing_valid_intent(isolated_control: Path) -> None:
    first_lease, intent, original = _begin_pair()
    first_lease.release()
    maintenance_intent_path().unlink()
    recovery_lease = _lease()
    try:
        with pytest.raises(MaintenanceManifestConflictError, match="intent"):
            adopt_maintenance_manifest(
                lease=recovery_lease,
                expected_intent_hash=intent.intent_hash,
                expected_correlation_id=intent.correlation_id,
                operation_journal_kind=original.operation_journal_kind,
                operation_journal_id=original.operation_journal_id,
                disposition=RecoveryDisposition.ROLL_FORWARD,
                resume_phase=MaintenancePhase.VERIFYING,
                evidence_sha256="d" * 64,
            )
    finally:
        recovery_lease.release()


def test_second_adoption_appends_lineage_without_rewriting_original_owner(
    isolated_control: Path,
) -> None:
    first_lease, intent, original = _begin_pair()
    original = _transition(
        first_lease,
        original,
        MaintenancePhase.FENCED,
        installation_identity=_identity(),
    )
    first_lease.release()
    first_recovery = _lease()
    try:
        first = adopt_maintenance_manifest(
            lease=first_recovery,
            expected_intent_hash=intent.intent_hash,
            expected_correlation_id=intent.correlation_id,
            operation_journal_kind=original.operation_journal_kind,
            operation_journal_id=original.operation_journal_id,
            disposition=RecoveryDisposition.ROLL_FORWARD,
            resume_phase=MaintenancePhase.VERIFYING,
            evidence_sha256="e" * 64,
        )
    finally:
        first_recovery.release()
    second_recovery = _lease()
    try:
        second = adopt_maintenance_manifest(
            lease=second_recovery,
            expected_intent_hash=intent.intent_hash,
            expected_correlation_id=intent.correlation_id,
            operation_journal_kind=original.operation_journal_kind,
            operation_journal_id=original.operation_journal_id,
            disposition=RecoveryDisposition.ROLL_BACK,
            resume_phase=MaintenancePhase.ROLLBACK,
            evidence_sha256="f" * 64,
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
                operation_journal_kind="classifier-promotion",
                operation_journal_id="promotion-2026-07-17",
                daemon_was_running=True,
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
    before = maintenance_manifest_path().read_bytes()
    recovery_lease = _lease()
    monkeypatch.setattr(manifest_module, "atomic_write_bytes", lambda *_args: False)
    try:
        with pytest.raises(MaintenanceManifestError, match="publish"):
            adopt_maintenance_manifest(
                lease=recovery_lease,
                expected_intent_hash=intent.intent_hash,
                expected_correlation_id=intent.correlation_id,
                operation_journal_kind=original.operation_journal_kind,
                operation_journal_id=original.operation_journal_id,
                disposition=RecoveryDisposition.ROLL_FORWARD,
                resume_phase=MaintenancePhase.VERIFYING,
                evidence_sha256="a" * 64,
            )
    finally:
        recovery_lease.release()

    assert maintenance_manifest_path().read_bytes() == before


def test_entering_recovery_cannot_roll_forward_without_frozen_identity(
    isolated_control: Path,
) -> None:
    first_lease, intent, original = _begin_pair()
    first_lease.release()
    before = maintenance_manifest_path().read_bytes()
    recovery_lease = _lease()
    try:
        with pytest.raises(MaintenanceManifestConflictError, match="frozen identity"):
            adopt_maintenance_manifest(
                lease=recovery_lease,
                expected_intent_hash=intent.intent_hash,
                expected_correlation_id=intent.correlation_id,
                operation_journal_kind=original.operation_journal_kind,
                operation_journal_id=original.operation_journal_id,
                disposition=RecoveryDisposition.ROLL_FORWARD,
                resume_phase=MaintenancePhase.VERIFYING,
                evidence_sha256="a" * 64,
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
    recovery_lease = _lease()
    try:
        assert clear_intent_only_recovery(
            lease=recovery_lease,
            expected_intent_hash=intent.intent_hash,
            expected_correlation_id=intent.correlation_id,
        ) is True
    finally:
        recovery_lease.release()

    assert not maintenance_intent_path().exists()
    assert read_maintenance_manifest() is None


def test_intent_only_recovery_refuses_when_manifest_exists(
    isolated_control: Path,
) -> None:
    first_lease, intent, _manifest = _begin_pair()
    first_lease.release()
    before_intent = maintenance_intent_path().read_bytes()
    before_manifest = maintenance_manifest_path().read_bytes()
    recovery_lease = _lease()
    try:
        with pytest.raises(MaintenanceManifestConflictError, match="manifest"):
            clear_intent_only_recovery(
                lease=recovery_lease,
                expected_intent_hash=intent.intent_hash,
                expected_correlation_id=intent.correlation_id,
            )
    finally:
        recovery_lease.release()

    assert maintenance_intent_path().read_bytes() == before_intent
    assert maintenance_manifest_path().read_bytes() == before_manifest


@pytest.mark.parametrize(
    "overrides",
    [
        {"expected_intent_hash": "f" * 64},
        {"expected_correlation_id": "f" * 32},
    ],
)
def test_intent_only_recovery_requires_exact_original_identity(
    isolated_control: Path,
    overrides: dict[str, str],
) -> None:
    lease = _lease()
    intent = begin_maintenance_intent(lease=lease)
    lease.release()
    before = maintenance_intent_path().read_bytes()
    arguments = {
        "expected_intent_hash": intent.intent_hash,
        "expected_correlation_id": intent.correlation_id,
    }
    arguments.update(overrides)
    recovery_lease = _lease()
    try:
        with pytest.raises(MaintenanceManifestConflictError, match="intent"):
            clear_intent_only_recovery(lease=recovery_lease, **arguments)
    finally:
        recovery_lease.release()

    assert maintenance_intent_path().read_bytes() == before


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


@pytest.mark.parametrize(
    ("disposition", "resume_phase"),
    [
        (RecoveryDisposition.ROLL_FORWARD, MaintenancePhase.ROLLBACK),
        (RecoveryDisposition.ROLL_BACK, MaintenancePhase.CUTOVER),
        (RecoveryDisposition.CLEAR_INTENT_ONLY, MaintenancePhase.REOPENING),
    ],
)
def test_adoption_rejects_ambiguous_disposition_resume_pairs(
    isolated_control: Path,
    disposition: RecoveryDisposition,
    resume_phase: MaintenancePhase,
) -> None:
    first_lease, intent, original = _begin_pair()
    first_lease.release()
    recovery_lease = _lease()
    try:
        with pytest.raises(MaintenanceManifestConflictError, match="resume"):
            adopt_maintenance_manifest(
                lease=recovery_lease,
                expected_intent_hash=intent.intent_hash,
                expected_correlation_id=intent.correlation_id,
                operation_journal_kind=original.operation_journal_kind,
                operation_journal_id=original.operation_journal_id,
                disposition=disposition,
                resume_phase=resume_phase,
                evidence_sha256="a" * 64,
            )
    finally:
        recovery_lease.release()


def test_adopted_recovery_resumes_only_the_recorded_phase(
    isolated_control: Path,
) -> None:
    first_lease, intent, original = _begin_pair()
    first_lease.release()
    recovery_lease = _lease()
    try:
        adopted = adopt_maintenance_manifest(
            lease=recovery_lease,
            expected_intent_hash=intent.intent_hash,
            expected_correlation_id=intent.correlation_id,
            operation_journal_kind=original.operation_journal_kind,
            operation_journal_id=original.operation_journal_id,
            disposition=RecoveryDisposition.ROLL_BACK,
            resume_phase=MaintenancePhase.REOPENING,
            evidence_sha256="a" * 64,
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
            verification_sha256="b" * 64,
        )
    finally:
        recovery_lease.release()

    assert resumed.phase is MaintenancePhase.REOPENING
    assert resumed.reopen_verification_sha256 == "b" * 64


def test_complete_reopen_removes_manifest_before_spawn_barrier(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.daemon.maintenance import manifest as manifest_module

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
    real_unlink = manifest_module._unlink_path

    def record_unlink(path: Path) -> None:
        removed.append(path)
        real_unlink(path)

    monkeypatch.setattr(manifest_module, "_unlink_path", record_unlink)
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
    from daecore.daemon.maintenance import manifest as manifest_module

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
    real_unlink = manifest_module._unlink_path

    def interrupt_after_manifest(path: Path) -> None:
        if path == maintenance_intent_path():
            raise OSError("simulated interruption")
        real_unlink(path)

    monkeypatch.setattr(manifest_module, "_unlink_path", interrupt_after_manifest)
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

    monkeypatch.setattr(manifest_module, "_unlink_path", real_unlink)
    recovery_lease = _lease()
    try:
        assert clear_intent_only_recovery(
            lease=recovery_lease,
            expected_intent_hash=intent.intent_hash,
            expected_correlation_id=intent.correlation_id,
        ) is True
    finally:
        recovery_lease.release()
