from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def _open(tmp_path):
    from daecore.storage.meta_store import open_meta_store

    return open_meta_store(tmp_path, b"p" * 32)


def _append_state(ledger, event_type, payload, timestamp):
    ledger.append(
        event_type,
        payload,
        correlation_id=f"corr-{event_type.value}",
        timestamp=timestamp.isoformat().replace("+00:00", "Z"),
    )


def test_recovery_provider_exact_freshness_boundaries(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.backup.checkpoint.provider import RecoveryCheckpointProvider

    created = datetime(2026, 1, 1, tzinfo=UTC)
    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        _append_state(
            ledger,
            AssuranceEventType.RECOVERY_APPLICABILITY_LATCHED,
            {"state": "applicable", "evidence_digest": "a" * 64},
            created,
        )
        _append_state(
            ledger,
            AssuranceEventType.CHECKPOINT_CREATED,
            {
                "checkpoint_id": "checkpoint-1",
                "state": "created",
                "manifest_digest": "b" * 64,
            },
            created,
        )
        _append_state(
            ledger,
            AssuranceEventType.CHECKPOINT_VERIFIED,
            {
                "checkpoint_id": "checkpoint-1",
                "state": "verified",
                "manifest_digest": "b" * 64,
                "evidence_digest": "c" * 64,
            },
            created,
        )

        at_30 = RecoveryCheckpointProvider(
            ledger, clock=lambda: created + timedelta(days=30)
        ).observe(None)
        after_30 = RecoveryCheckpointProvider(
            ledger, clock=lambda: created + timedelta(days=30, seconds=1)
        ).observe(None)
        at_37 = RecoveryCheckpointProvider(
            ledger, clock=lambda: created + timedelta(days=37)
        ).observe(None)
        after_37 = RecoveryCheckpointProvider(
            ledger, clock=lambda: created + timedelta(days=37, seconds=1)
        ).observe(None)

        assert at_30.verdict.value == "pass"
        assert after_30.verdict.value == "warn"
        assert at_37.verdict.value == "warn"
        assert after_37.verdict.value == "fail"
    finally:
        store.close()


def test_never_used_empty_state_is_not_applicable(tmp_path) -> None:
    from daecore.backup.checkpoint.provider import RecoveryCheckpointProvider

    store = _open(tmp_path)
    try:
        result = RecoveryCheckpointProvider(store.assurance_ledger()).observe(None)
        assert result.verdict.value == "not_applicable"
        assert result.reason_code == "recovery_not_yet_applicable"
    finally:
        store.close()


def test_deep_recovery_provider_plans_space_and_defers_verified_receipt(tmp_path) -> None:
    from types import SimpleNamespace

    from daecore.backup.checkpoint.contracts import CheckpointInventoryEntry
    from daecore.backup.checkpoint.provider import RecoverySemanticProvider

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "state.enc").write_bytes(b"checkpoint-state")
    now = datetime(2026, 8, 14, tzinfo=UTC)
    entry = CheckpointInventoryEntry(
        checkpoint_id="checkpoint-1",
        path=checkpoint,
        created_at=now,
        manifest_digest="a" * 64,
        source_digest="b" * 64,
        expires_at=None,
    )

    class Ledger:
        def verify_integrity(self):
            return None

        def recovery_policy(self):
            return {"state": "applicable"}

    provider = RecoverySemanticProvider(
        Ledger(),
        SimpleNamespace(managed_inventory=lambda: (entry,)),
        master_key=b"k" * 32,
        verifier=lambda *_args, **_kwargs: SimpleNamespace(
            evidence_digest="c" * 64
        ),
        clock=lambda: now,
    )
    from daecore.assurance.builtin import build_builtin_catalog

    health = next(
        item
        for item in build_builtin_catalog().health_contracts.values()
        if item.provider_id == provider.provider_id
    )
    plan = provider.plan(health)
    progress = []

    result = provider.observe_deep(
        health,
        plan,
        lambda done, _action=None: progress.append(done),
    )

    assert plan.scratch_bytes >= 1024 * 1024
    assert progress == [plan.work_units]
    assert result.verdict.value == "pass"
    assert result.deferred_events[0].payload["evidence_digest"] == "c" * 64
