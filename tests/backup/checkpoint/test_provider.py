from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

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


def _recorded_inventory(created, digest):
    from daecore.backup.checkpoint.contracts import CheckpointInventoryEntry

    entry = CheckpointInventoryEntry('checkpoint-1', None, created, digest, 'a' * 64, None, True)
    return SimpleNamespace(managed_inventory=lambda: (entry,))


def test_routine_checkpoint_status_reads_only_latest_evidence(tmp_path):
    from daecore.assurance.events import AssuranceEventType as Event
    from daecore.assurance.ledger import AssuranceLedger, LedgerIntegrityError
    from daecore.backup.checkpoint.provider import RecoveryCheckpointProvider
    from daecore.security.key_material import derive_meta_key
    from daecore.storage.database import open_encrypted_db

    store = _open(tmp_path)
    writer = store.assurance_ledger()
    now = datetime(2026, 1, 1, tzinfo=UTC)
    try:
        _append_state(writer, Event.RECOVERY_APPLICABILITY_LATCHED,
                      {'state': 'applicable', 'evidence_digest': 'a' * 64}, now)
        for i in range(40):
            _append_state(writer, Event.OBSERVATION_RECORDED, {
                'health_id': 'runtime.configuration.health', 'provider_id': 'runtime.configuration.provider',
                'provider_version': '1', 'verdict': 'pass', 'evidence_digest': 'b' * 64, 'counts': {'checks': i},
            }, now)
        base = {'checkpoint_id': 'checkpoint-1', 'manifest_digest': 'c' * 64}
        _append_state(writer, Event.CHECKPOINT_VERIFIED,
                      {**base, 'state': 'verified', 'evidence_digest': 'd' * 64}, now)
        _append_state(writer, Event.CHECKPOINT_FAILED,
                      {**base, 'state': 'failed', 'reason_code': 'verification_failed'}, now)
        reader = open_encrypted_db(tmp_path / 'meta.enc', derive_meta_key(b'p' * 32), mode='recovery-ro')
        try:
            fetched = []
            original_factory = reader.row_factory

            def counted(cursor, row):
                fetched.append(1)
                return original_factory(cursor, row)

            reader.row_factory = counted
            provider = RecoveryCheckpointProvider(AssuranceLedger(lambda: reader), _recorded_inventory(now, 'c' * 64), clock=lambda: now)
            failed = provider.observe(None)
            assert failed.reason_code == 'recovery_checkpoint_attempt_failed'
            assert failed.counts == {'verified_checkpoints': 0, 'failed_attempts': 1}
            assert len(fetched) < 20
            _append_state(writer, Event.CHECKPOINT_VERIFIED,
                          {**base, 'state': 'verified', 'evidence_digest': 'e' * 64}, now)
            verified = provider.observe(None)
            assert verified.reason_code == 'recovery_checkpoint_fresh'
            assert verified.counts == {'verified_checkpoints': 1, 'failed_attempts': 1}
            # Move the tip beyond the selected checkpoint, then damage that
            # checkpoint. Checking only the newest ledger row must not pass.
            _append_state(writer, Event.OBSERVATION_RECORDED, {
                'health_id': 'runtime.configuration.health', 'provider_id': 'runtime.configuration.provider',
                'provider_version': '1', 'verdict': 'pass', 'evidence_digest': 'b' * 64, 'counts': {'checks': 41},
            }, now)
            tamper = open_encrypted_db(tmp_path / 'meta.enc', derive_meta_key(b'p' * 32))
            try:
                tamper.execute('PRAGMA ignore_check_constraints=ON')
                tamper.execute('INSERT INTO assurance_recovery_policy '
                               'SELECT 2,state,latched_at,last_event_sequence,payload '
                               'FROM assurance_recovery_policy')
                tamper.commit()
                with pytest.raises(LedgerIntegrityError, match='not singular'):
                    provider.observe(None)
                tamper.execute('DELETE FROM assurance_recovery_policy WHERE singleton=2')
                tamper.commit()
                tamper.execute('PRAGMA ignore_check_constraints=OFF')
                tamper.execute("UPDATE assurance_ledger SET payload='{}' WHERE sequence="
                               "(SELECT MAX(sequence) FROM assurance_ledger WHERE event_type='checkpoint.verified')")
                tamper.commit()
            finally:
                tamper.close()
            with pytest.raises(LedgerIntegrityError):
                provider.observe(None)
        finally:
            reader.close()
    finally:
        store.close()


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
            ledger, _recorded_inventory(created, 'b' * 64), clock=lambda: created + timedelta(days=30)
        ).observe(None)
        after_30 = RecoveryCheckpointProvider(
            ledger, _recorded_inventory(created, 'b' * 64), clock=lambda: created + timedelta(days=30, seconds=1)
        ).observe(None)
        at_37 = RecoveryCheckpointProvider(
            ledger, _recorded_inventory(created, 'b' * 64), clock=lambda: created + timedelta(days=37)
        ).observe(None)
        after_37 = RecoveryCheckpointProvider(
            ledger, _recorded_inventory(created, 'b' * 64), clock=lambda: created + timedelta(days=37, seconds=1)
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
        result = RecoveryCheckpointProvider(store.assurance_ledger(), SimpleNamespace(managed_inventory=lambda: ())).observe(None)
        assert result.verdict.value == "not_applicable"
        assert result.reason_code == "recovery_not_yet_applicable"
    finally:
        store.close()


def test_semantic_recovery_provider_plans_space_and_defers_verified_receipt(tmp_path) -> None:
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
        declared_compatible=True,
    )

    class Ledger:
        def reverify_integrity(self):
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
    from daecore.assurance_runtime.builtin import build_builtin_catalog

    health = next(
        item
        for item in build_builtin_catalog().health_contracts.values()
        if item.provider_id == provider.provider_id
    )
    plan = provider.plan(health)
    progress = []

    result = provider.observe_campaign(
        health,
        plan,
        lambda done, _action=None: progress.append(done),
    )

    assert plan.scratch_bytes >= 1024 * 1024
    assert progress == [plan.work_units]
    assert result.verdict.value == "pass"
    assert result.deferred_events[0].payload["evidence_digest"] == "c" * 64
    assert result.deferred_events[0].payload['manifest_digest'] == entry.manifest_digest


@pytest.mark.parametrize("failure", ["scratch", "checkpoint"])
def test_semantic_recovery_provider_separates_missing_scratch_from_a_failed_checkpoint(tmp_path, failure) -> None:
    from types import SimpleNamespace

    from daecore.assurance.providers import ObservationUnavailable
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.backup.checkpoint.contracts import (
        CheckpointError,
        CheckpointInventoryEntry,
        CheckpointScratchUnavailable,
    )
    from daecore.backup.checkpoint.provider import RecoverySemanticProvider

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    now = datetime(2026, 8, 14, tzinfo=UTC)
    entry = CheckpointInventoryEntry(
        checkpoint_id="checkpoint-1", path=checkpoint, created_at=now,
        manifest_digest="a" * 64, source_digest="b" * 64, expires_at=None, declared_compatible=True,
    )

    def verifier(*_args, **_kwargs):
        if failure == "scratch":
            raise CheckpointScratchUnavailable("another checkpoint scratch verification is active")
        raise CheckpointError("checkpoint payload failed its integrity check")

    ledger = SimpleNamespace(reverify_integrity=lambda: None, recovery_policy=lambda: {"state": "applicable"})
    provider = RecoverySemanticProvider(
        ledger, SimpleNamespace(managed_inventory=lambda: (entry,)),
        master_key=b"k" * 32, verifier=verifier, clock=lambda: now,
    )
    health = next(item for item in build_builtin_catalog().health_contracts.values()
                  if item.provider_id == provider.provider_id)
    plan = provider.plan(health)
    if failure == "scratch":
        with pytest.raises(ObservationUnavailable) as caught:
            provider.observe_campaign(health, plan, lambda *_args: None)
        assert caught.value.reason_code == "checkpoint_scratch_unavailable"
    else:
        result = provider.observe_campaign(health, plan, lambda *_args: None)
        assert result.verdict.value == "fail"
        assert result.reason_code == "recovery_checkpoint_restore_failed"
