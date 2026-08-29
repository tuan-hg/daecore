"""Continuation recovery attests current transactional state."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.daemon.maintenance import continuation
from daecore.operations.recovery import (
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


def test_attested_continuation_binds_current_identity(monkeypatch) -> None:
    identity = SimpleNamespace(as_dict=lambda: {"identity": "current"})
    monkeypatch.setattr(continuation, "capture_installation_identity", lambda _cfg: identity)
    monkeypatch.setattr(
        continuation,
        "installation_identity_sha256",
        lambda value: "c" * 64 if value is identity else "d" * 64,
    )

    plan = continuation.ATTESTED_CONTINUATION_RECOVERY_ADAPTER.inspect(
        SimpleNamespace(),
        _request(),
    )

    assert plan.disposition == "roll_forward"
    assert plan.expected_identity_sha256 == "c" * 64
    assert len(plan.artifact_sha256) == 64
    assert all(word in plan.reason for word in ("memory", "corpus", "anchor", "rerun"))
    assert "`daecore memory reclassify`" in plan.reason
    assert "--all" not in plan.reason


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
        )
