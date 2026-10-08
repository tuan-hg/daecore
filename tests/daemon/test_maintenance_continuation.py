"""Continuation recovery attests current transactional state."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.daemon import continuation
from daecore.operations.recovery_contracts import (
    OperationRecoveryError,
    OperationRecoveryRequest,
)


def _request(kind: str = "classifier-restamp-v1") -> OperationRecoveryRequest:
    return OperationRecoveryRequest(
        operation_type="daecore.memory.reclassify",
        journal_kind=kind,
        journal_id="journal-1",
        manifest_hash="a" * 64,
        manifest_phase="cutover",
        frozen_identity_sha256="b" * 64,
    )


def test_classifier_continuation_requires_post_commit_reobservation() -> None:
    plan = continuation.ATTESTED_CONTINUATION_RECOVERY_ADAPTER.inspect(
        SimpleNamespace(),
        _request(),
    )

    assert plan.disposition == "roll_forward"
    assert plan.expected_identity_sha256 is None
    assert plan.verification_mode == "post_commit_reobservation"
    assert len(plan.artifact_sha256) == 64
    assert "classifier transition" in plan.reason


def test_attested_continuation_rejects_unknown_lineage() -> None:
    with pytest.raises(OperationRecoveryError, match="lineage"):
        continuation.ATTESTED_CONTINUATION_RECOVERY_ADAPTER.inspect(
            SimpleNamespace(),
            _request("retired-jsonl-replay"),
        )


def test_apply_requires_matching_operation_context() -> None:
    plan = SimpleNamespace(
        request=_request(),
    )
    context = SimpleNamespace(
        descriptor=SimpleNamespace(operation_type="another.operation"),
    )
    with pytest.raises(OperationRecoveryError, match="another operation"):
        continuation.ATTESTED_CONTINUATION_RECOVERY_ADAPTER.apply(
            SimpleNamespace(),
            plan,
            operation_context=context,
            recovery_fence=object(),
        )


def test_apply_finishes_the_exact_classifier_journal(monkeypatch) -> None:
    calls = []
    plan = continuation.ATTESTED_CONTINUATION_RECOVERY_ADAPTER.inspect(
        SimpleNamespace(),
        _request(),
    )
    context = SimpleNamespace(
        descriptor=SimpleNamespace(operation_type=plan.request.operation_type),
    )
    fence = object()
    monkeypatch.setattr(
        "daecore.daemon.classifier_transition.recover_classifier_transition",
        lambda config, journal_id, *, fence: calls.append(
            (config, journal_id, fence)
        ),
    )
    config = SimpleNamespace()

    continuation.ATTESTED_CONTINUATION_RECOVERY_ADAPTER.apply(
        config,
        plan,
        operation_context=context,
        recovery_fence=fence,
    )

    assert calls == [(config, "journal-1", fence)]


def test_verify_rechecks_that_classifier_transition_remains_terminal(
    monkeypatch,
) -> None:
    plan = continuation.ATTESTED_CONTINUATION_RECOVERY_ADAPTER.inspect(
        SimpleNamespace(),
        _request(),
    )
    monkeypatch.setattr(
        "daecore.memory.reclassification.owed_classifier_transition",
        lambda _config: SimpleNamespace(journal_id="new-obligation"),
    )

    with pytest.raises(OperationRecoveryError, match="remains owed"):
        continuation.ATTESTED_CONTINUATION_RECOVERY_ADAPTER.verify(
            SimpleNamespace(),
            plan,
        )
