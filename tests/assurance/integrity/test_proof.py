from __future__ import annotations

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def _event_semantics(verdict="pass", reason="event_schema_verified"):
    from daecore.assurance.providers import ObservationVerdict, ProviderResult

    return ProviderResult(
        ObservationVerdict(verdict),
        "e" * 64,
        reason_code=reason,
        counts={"records_checked": 3},
    )


def _seed(tmp_path):
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.integrity.proof import AssuranceIntegrityOwner
    from daecore.storage.meta_store import open_meta_store

    master_key = b"p" * 32
    store = open_meta_store(tmp_path, master_key)
    ledger = store.assurance_ledger()
    ledger.append(
        AssuranceEventType.DECISION_COMMITTED,
        {"decision_kind": "integrity-test", "outcome": "accepted"},
        correlation_id="integrity-test",
    )
    owner = AssuranceIntegrityOwner(
        home=tmp_path,
        ledger=ledger,
        meta_store=store,
        master_key=master_key,
    )
    return store, ledger, owner, master_key


def test_bounded_and_full_proof_share_one_typed_owner(tmp_path) -> None:
    from daecore.assurance.integrity.proof import IntegrityProofLevel
    from daecore.assurance.integrity.transparency import (
        derive_signing_seed,
        write_signed_checkpoint,
    )

    store, ledger, owner, master_key = _seed(tmp_path)
    try:
        bounded = owner.prove_bounded()
        missing_boundary = owner.prove_full(event_semantics=_event_semantics())
        assert bounded.ok and bounded.level is IntegrityProofLevel.BOUNDED
        assert not missing_boundary.ok
        assert missing_boundary.reason_code == "checkpoint_boundary_invalid"

        write_signed_checkpoint(
            meta_store=store,
            ledger=ledger,
            signing_seed=derive_signing_seed(master_key),
            checkpoint_id="ckpt-integrity-test",
        )
        full = owner.prove_full(event_semantics=_event_semantics())

        assert full.ok and full.level is IntegrityProofLevel.FULL
        assert full.ledger_sequence == 1
        assert full.covered_sequence == 1
        assert full.checkpoint_count == 1
        assert full.counts["event_records_verified"] == 3
    finally:
        store.close()


def test_bounded_proof_digest_is_stable_across_healthy_ledger_growth(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType

    store, ledger, owner, _master_key = _seed(tmp_path)
    try:
        before = owner.prove_bounded()
        ledger.append(
            AssuranceEventType.DECISION_COMMITTED,
            {"decision_kind": "digest-test", "outcome": "accepted"},
            correlation_id="digest-test",
        )
        after = owner.prove_bounded()

        assert before.ok and after.ok
        assert after.ledger_sequence > before.ledger_sequence
        assert after.ledger_hash != before.ledger_hash
        assert after.evidence_digest == before.evidence_digest
    finally:
        store.close()


def test_consistency_proof_uses_one_verified_boundary(tmp_path, monkeypatch) -> None:
    store, ledger, owner, _master_key = _seed(tmp_path)
    try:
        monkeypatch.setattr(
            ledger,
            "head",
            lambda: pytest.fail("the proof must not re-read a separate head"),
        )

        proof = owner.prove_consistency()

        assert proof.ok
        assert proof.ledger_sequence == 1
    finally:
        store.close()


def test_full_proof_walks_the_healthy_chain_once(tmp_path, monkeypatch) -> None:
    from daecore.assurance.integrity.transparency import (
        derive_signing_seed,
        write_signed_checkpoint,
    )

    store, ledger, owner, master_key = _seed(tmp_path)
    try:
        write_signed_checkpoint(
            meta_store=store,
            ledger=ledger,
            signing_seed=derive_signing_seed(master_key),
            checkpoint_id="ckpt-single-walk",
        )
        original = ledger._verify_integrity_conn
        calls = 0

        def counted(connection):
            nonlocal calls
            calls += 1
            return original(connection)

        monkeypatch.setattr(ledger, "_verify_integrity_conn", counted)

        proof = owner.prove_full(event_semantics=_event_semantics())

        assert proof.ok
        assert calls == 1
    finally:
        store.close()


def test_initialized_empty_ledger_is_not_a_complete_signed_proof(tmp_path) -> None:
    from daecore.assurance.integrity.proof import AssuranceIntegrityOwner
    from daecore.storage.meta_store import open_meta_store

    master_key = b"z" * 32
    store = open_meta_store(tmp_path, master_key)
    try:
        ledger = store.assurance_ledger()
        proof = AssuranceIntegrityOwner(
            home=tmp_path,
            ledger=ledger,
            meta_store=store,
            master_key=master_key,
        ).prove_full(event_semantics=_event_semantics())

        assert not proof.ok
        assert proof.reason_code == "checkpoint_boundary_invalid"
    finally:
        store.close()


def test_full_proof_refuses_a_tampered_signed_checkpoint(tmp_path) -> None:
    from daecore.assurance.integrity.transparency import (
        derive_signing_seed,
        write_signed_checkpoint,
    )

    store, ledger, owner, master_key = _seed(tmp_path)
    try:
        write_signed_checkpoint(
            meta_store=store,
            ledger=ledger,
            signing_seed=derive_signing_seed(master_key),
            checkpoint_id="ckpt-tamper-test",
        )
        row = store._connection().execute(
            "SELECT payload FROM checkpoints WHERE checkpoint_id=?",
            ("ckpt-tamper-test",),
        ).fetchone()
        payload = str(row[0]).replace("ed25519:", "ed25519:00")
        store._connection().execute(
            "UPDATE checkpoints SET payload=? WHERE checkpoint_id=?",
            (payload, "ckpt-tamper-test"),
        )
        store._connection().commit()

        proof = owner.prove_full(event_semantics=_event_semantics())

        assert not proof.ok
        assert proof.reason_code == "checkpoint_signature_invalid"
    finally:
        store.close()


def test_only_integrity_owner_publishes_breach_state(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict, ProviderResult

    store, ledger, owner, _master_key = _seed(tmp_path)
    try:
        result = ProviderResult(
            ObservationVerdict.FAIL,
            "f" * 64,
            reason_code="storage_breach_detected",
        )
        owner.reconcile_observation(
            health_id="storage.integrity-signals.health",
            result=result,
        )
        owner.reconcile_observation(
            health_id="storage.integrity-signals.health",
            result=result,
        )

        assert owner.watcher.current_state().active is True
        assert ledger.active_breach() is not None
        assert len(ledger.breach_states()) == 1
    finally:
        store.close()


def test_event_log_failure_does_not_open_the_global_recall_gate(tmp_path) -> None:
    from daecore.assurance.providers import ObservationVerdict, ProviderResult

    store, ledger, owner, _master_key = _seed(tmp_path)
    try:
        owner.reconcile_observation(
            health_id="observability.event-schema.health",
            result=ProviderResult(
                ObservationVerdict.FAIL,
                "f" * 64,
                reason_code="event_schema_integrity_failed",
            ),
        )

        assert owner.watcher.current_state().active is False
        assert ledger.active_breach() is None
    finally:
        store.close()


def test_consistency_proof_runs_through_the_strict_read_only_authority(
    tmp_path,
) -> None:
    from daecore.assurance_runtime.authority import open_assurance_authority

    store, _ledger, _owner, master_key = _seed(tmp_path)
    store.close()

    with open_assurance_authority(
        home_dir=tmp_path,
        key_resolver=lambda **_kwargs: SimpleNamespace(key=master_key),
    ) as authority:
        proof = authority.integrity.prove_consistency()

    assert proof.ok
    assert proof.reason_code == "ledger_and_projections_verified"


def test_consistency_proof_distinguishes_chain_from_projection_failure(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType

    store, ledger, owner, _master_key = _seed(tmp_path)
    try:
        ledger.append(
            AssuranceEventType.OBSERVATION_RECORDED,
            {
                "health_id": "classification-test.health",
                "provider_id": "classification-test.provider",
                "verdict": "pass",
                "evidence_digest": "a" * 64,
            },
            correlation_id="classification-test",
        )
        store._connection().execute(
            "UPDATE assurance_monitor_state SET evidence_digest=?",
            ("b" * 64,),
        )
        store._connection().commit()

        projection_failure = owner.prove_consistency()
        assert projection_failure.reason_code == "assurance_projection_failed"

        store._connection().execute(
            "UPDATE assurance_ledger SET event_hash=? WHERE sequence=1",
            ("c" * 64,),
        )
        store._connection().commit()

        chain_failure = owner.prove_consistency()
        assert chain_failure.reason_code == "assurance_integrity_failed"
    finally:
        store.close()


@pytest.mark.parametrize(
    "reason_code",
    (
        "event_schema_integrity_failed",
        "event_semantics_unverified",
        "assurance_integrity_failed",
        "assurance_record_unavailable",
        "assurance_projection_failed",
        "checkpoint_boundary_invalid",
        "checkpoint_chain_invalid",
        "checkpoint_inclusion_failed",
        "checkpoint_root_invalid",
        "checkpoint_signature_invalid",
        "breach_active",
    ),
)
def test_every_full_proof_failure_has_operator_guidance(reason_code) -> None:
    from daecore.doctor.guidance import action_for_reason

    action = action_for_reason(reason_code)
    assert action is not None
    assert "daecore" in action.lower() or "restore" in action.lower()


def test_standard_projection_link_rejects_a_tampered_monitor_row(tmp_path) -> None:
    from datetime import UTC, datetime

    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.ledger import LedgerIntegrityError
    from daecore.assurance.monitoring import HealthSnapshot
    from daecore.assurance.providers import ObservationVerdict

    store, ledger, _owner, _master_key = _seed(tmp_path)
    try:
        event = ledger.append(
            AssuranceEventType.OBSERVATION_RECORDED,
            {
                "health_id": "integrity-test.health",
                "provider_id": "integrity-test.provider",
                "verdict": "fail",
                "evidence_digest": "a" * 64,
                "reason_code": "integrity_failed",
            },
            correlation_id="standard-link-test",
        )
        store._connection().execute(
            "UPDATE assurance_monitor_state SET verdict='pass' "
            "WHERE health_id='integrity-test.health'"
        )
        store._connection().commit()
        snapshot = HealthSnapshot(
            health_id="integrity-test.health",
            provider_id="integrity-test.provider",
            scope_ref="global",
            verdict=ObservationVerdict.PASS,
            evidence_digest="a" * 64,
            reason_code="integrity_failed",
            observed_at=datetime.fromisoformat(event.timestamp.replace("Z", "+00:00")).astimezone(UTC),
            evaluated_at=datetime.fromisoformat(event.timestamp.replace("Z", "+00:00")).astimezone(UTC),
            event_sequence=event.sequence,
        )

        with pytest.raises(LedgerIntegrityError, match="not linked"):
            ledger.verify_standard_projection_links(
                snapshots=(snapshot,),
                findings=(),
            )
    finally:
        store.close()


def test_trusted_recovery_keeps_gate_when_projection_replay_fails(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.integrity.transparency import (
        derive_signing_seed,
        write_signed_checkpoint,
    )

    store, ledger, owner, master_key = _seed(tmp_path)
    try:
        ledger.append(
            AssuranceEventType.OBSERVATION_RECORDED,
            {
                "health_id": "integrity-test.health",
                "provider_id": "integrity-test.provider",
                "verdict": "pass",
                "evidence_digest": "a" * 64,
                "reason_code": "verified",
            },
            correlation_id="integrity-projection-test",
        )
        write_signed_checkpoint(
            meta_store=store,
            ledger=ledger,
            signing_seed=derive_signing_seed(master_key),
            checkpoint_id="ckpt-projection-test",
        )
        owner.watcher.record_integrity_failure("assurance_projection_failed")
        store._connection().execute(
            "UPDATE assurance_monitor_state SET evidence_digest=?",
            ("b" * 64,),
        )
        store._connection().commit()

        proof = owner.clear_after_trusted_restore()

        assert not proof.ok
        assert proof.reason_code == "assurance_projection_failed"
        assert owner.watcher.current_state().active
    finally:
        store.close()


def test_trusted_recovery_keeps_gate_when_checkpoint_is_invalid(tmp_path) -> None:
    from daecore.assurance.integrity.transparency import (
        derive_signing_seed,
        write_signed_checkpoint,
    )

    store, ledger, owner, master_key = _seed(tmp_path)
    try:
        write_signed_checkpoint(
            meta_store=store,
            ledger=ledger,
            signing_seed=derive_signing_seed(master_key),
            checkpoint_id="ckpt-recovery-test",
        )
        owner.watcher.record_integrity_failure("checkpoint_signature_invalid")
        row = store._connection().execute(
            "SELECT payload FROM checkpoints "
            "WHERE checkpoint_id='ckpt-recovery-test'"
        ).fetchone()
        payload = str(row[0]).replace("ed25519:", "ed25519:00")
        store._connection().execute(
            "UPDATE checkpoints SET payload=? "
            "WHERE checkpoint_id='ckpt-recovery-test'",
            (payload,),
        )
        store._connection().commit()

        proof = owner.clear_after_trusted_restore()

        assert not proof.ok
        assert proof.reason_code == "checkpoint_signature_invalid"
        assert owner.watcher.current_state().active
    finally:
        store.close()
