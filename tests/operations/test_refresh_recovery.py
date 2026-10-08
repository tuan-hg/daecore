"""The recovery adapter for an interrupted resource-escalated refresh."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.operations import refresh_recovery as rr
from daecore.operations.registry import REFRESH_OFFLINE_OPERATION_TYPE


def test_adapter_for_resolves_resource_escalated_refresh():
    # Oracle: the recovery framework can select this operation's adapter.
    # Killing mutation: forgetting the _ADAPTER_SPECS registration.
    from daecore.operations.recovery import _adapter_for
    from daecore.operations.recovery_contracts import OperationRecoveryRequest

    request = OperationRecoveryRequest(
        operation_type=REFRESH_OFFLINE_OPERATION_TYPE,
        journal_kind=rr.RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND,
        journal_id="refresh-1",
        manifest_hash="a" * 64,
        manifest_phase="cutover",
        frozen_identity_sha256="b" * 64,
    )
    assert _adapter_for(request) is rr.RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER


def test_adapter_finishes_and_reobserves_a_published_generation(
    tmp_path,
    monkeypatch,
):
    from daecore.operations.recovery import (
        inspect_operation_recovery,
        verify_operation_recovery,
    )
    from daecore.operations.recovery_contracts import OperationRecoveryRequest

    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    (memory_dir / "records.jsonl").write_text("", encoding="utf-8")
    (memory_dir / "events.jsonl").write_text("", encoding="utf-8")
    (memory_dir / "edges.jsonl").write_text("", encoding="utf-8")
    config = SimpleNamespace(memory_root=memory_dir, index_path=tmp_path / "index.db")
    identity = SimpleNamespace()
    monkeypatch.setattr(
        "daecore.daemon.maintenance.identity.capture_installation_identity",
        lambda _config: identity,
    )
    monkeypatch.setattr(
        "daecore.daemon.maintenance.verification.installation_identity_sha256",
        lambda value: "c" * 64 if value is identity else "d" * 64,
    )
    monkeypatch.setattr(rr, "_verified_served_generation", lambda _config: 7)

    request = OperationRecoveryRequest(
        operation_type=REFRESH_OFFLINE_OPERATION_TYPE,
        journal_kind=rr.RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND,
        journal_id="refresh-1",
        manifest_hash="a" * 64,
        manifest_phase="cutover",
        frozen_identity_sha256="b" * 64,
    )
    plan = inspect_operation_recovery(config, request)
    assert plan.disposition == "roll_forward"
    assert plan.resume_phase == "cutover"
    assert plan.expected_identity_sha256 is None
    assert plan.verification_mode == "post_commit_reobservation"
    assert inspect_operation_recovery(config, request).evidence_sha256 == plan.evidence_sha256

    context = SimpleNamespace(
        descriptor=SimpleNamespace(operation_type=REFRESH_OFFLINE_OPERATION_TYPE)
    )
    monkeypatch.setattr(
        "daecore.retrieval.build.publication.complete_interrupted_publication",
        lambda _config, _registry: SimpleNamespace(complete=True),
    )
    monkeypatch.setattr("daecore.workspace.registry.load_registry", lambda: object())
    rr.RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER.apply(
        config,
        plan,
        operation_context=context,
        recovery_fence=object(),
    )
    verification = verify_operation_recovery(config, plan)
    assert verification.expected_identity_sha256 == "c" * 64
    rr.RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER.finalize(config, plan, operation_context=context)


def test_adapter_rolls_back_when_the_served_identity_never_changed(
    tmp_path,
) -> None:
    from daecore.daemon.maintenance.identity import capture_installation_identity
    from daecore.daemon.maintenance.verification import installation_identity_sha256
    from daecore.operations.recovery_contracts import OperationRecoveryRequest

    config = SimpleNamespace(memory_root=tmp_path / "memory")
    config.memory_root.mkdir()
    frozen = installation_identity_sha256(capture_installation_identity(config))
    request = OperationRecoveryRequest(
        operation_type=REFRESH_OFFLINE_OPERATION_TYPE,
        journal_kind=rr.RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND,
        journal_id="refresh-rollback",
        manifest_hash="a" * 64,
        manifest_phase="cutover",
        frozen_identity_sha256=frozen,
    )

    plan = rr.RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER.inspect(config, request)

    assert plan.disposition == "roll_back"
    assert plan.expected_identity_sha256 == frozen
    assert plan.verification_mode == "preselected"


def test_offline_recovery_cannot_attest_a_publication_that_requires_rebuild(monkeypatch):
    from daecore.operations.recovery_contracts import OperationRecoveryError
    from daecore.retrieval.build.reconcile import PublicationOutcome

    monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: object())
    monkeypatch.setattr('daecore.retrieval.build.publication.complete_interrupted_publication',
                        lambda *_: PublicationOutcome(complete=False, requires_rebuild=True, reason='root unavailable'))
    descriptor = SimpleNamespace(operation_type=REFRESH_OFFLINE_OPERATION_TYPE)
    plan = SimpleNamespace(request=descriptor, disposition='roll_forward')
    with pytest.raises(OperationRecoveryError, match='unsettled source changes'):
        rr.RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER.apply(
            SimpleNamespace(), plan, operation_context=SimpleNamespace(descriptor=descriptor),
            recovery_fence=object(),
        )


def test_adapter_apply_refuses_a_foreign_operation_context(tmp_path, monkeypatch):
    # Killing mutation: an apply that trusts any context, letting another
    # operation's authority drive this recovery.
    from daecore.operations.recovery_contracts import (
        OperationRecoveryError,
        OperationRecoveryRequest,
    )

    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    for name in ("records.jsonl", "events.jsonl", "edges.jsonl"):
        (memory_dir / name).write_text("", encoding="utf-8")
    config = SimpleNamespace(memory_root=memory_dir, index_path=tmp_path / "index.db")
    monkeypatch.setattr(
        "daecore.daemon.maintenance.identity.capture_installation_identity",
        lambda _config: SimpleNamespace(),
    )
    monkeypatch.setattr(
        "daecore.daemon.maintenance.verification.installation_identity_sha256",
        lambda _value: "c" * 64,
    )
    monkeypatch.setattr(rr, "_verified_served_generation", lambda _config: 7)
    request = OperationRecoveryRequest(
        operation_type=REFRESH_OFFLINE_OPERATION_TYPE,
        journal_kind=rr.RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND,
        journal_id="refresh-1",
        manifest_hash="a" * 64,
        manifest_phase="cutover",
        frozen_identity_sha256="b" * 64,
    )
    plan = rr.RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER.inspect(config, request)
    foreign = SimpleNamespace(
        descriptor=SimpleNamespace(operation_type="daecore.cli.store.rekey.apply")
    )
    with pytest.raises(OperationRecoveryError, match="another operation"):
        rr.RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER.apply(
            config,
            plan,
            operation_context=foreign,
            recovery_fence=object(),
        )
