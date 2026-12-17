from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def test_receipt_store_seals_typed_events_anchors_and_counts(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import (
        DeferredAssuranceEvent,
        ObservationVerdict,
        ProviderRegistry,
        ProviderResult,
    )
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.doctor.contracts import (
        ProviderRecord,
        ScanCompleteness,
        ScanResult,
        ScanTerminal,
    )
    from daecore.doctor.store import ReceiptStore
    from daecore.storage.meta_store import open_meta_store

    meta = open_meta_store(tmp_path, b"m" * 32)
    ledger = meta.assurance_ledger()
    catalog = build_builtin_catalog()
    monitor = AssuranceMonitor(catalog, ProviderRegistry(), ledger)
    written = []

    def checkpoint_writer(**kwargs):
        written.append(kwargs)
        return {"checkpoint_id": "proof-1"}

    receipts = ReceiptStore(
        meta,
        ledger,
        monitor,
        master_key=b"m" * 32,
        integrity_owner=object(),
        checkpoint_writer=checkpoint_writer,
    )
    try:
        watermark = receipts.begin("DS-test", catalog.digest)
        assert receipts.ledger_unchanged(watermark) is True

        health = next(iter(catalog.health_contracts.values()))
        result = ProviderResult(
            ObservationVerdict.PASS,
            "e" * 64,
            reason_code="verified",
            observed_at=datetime(2026, 8, 14, tzinfo=UTC),
        )
        receipts.seal_observation(health, result, "2")
        receipts.seal_deferred((
            DeferredAssuranceEvent(
                AssuranceEventType.CHECKPOINT_VERIFIED,
                {
                    "checkpoint_id": "managed-1",
                    "state": "verified",
                    "evidence_digest": "f" * 64,
                },
                correlation_id="DS-test",
            ),
        ))
        receipts.anchor()

        record = ProviderRecord(
            health_id=health.health_id,
            provider_id=health.provider_id,
            provider_version="2",
            terminal=ScanTerminal.OBSERVED,
            verdict=ObservationVerdict.PASS,
            work_units=1,
            completed_units=1,
            work_unit="checks",
            identity_digest="a" * 64,
            evidence_digest="e" * 64,
            reason_code="verified",
        )
        scan = ScanResult(
            scan_id="DS-test",
            completeness=ScanCompleteness.COMPLETE,
            baseline_digest="b" * 64,
            seal_digest="c" * 64,
            providers=(record,),
            started_at=datetime(2026, 8, 14, tzinfo=UTC),
            ended_at=datetime(2026, 8, 14, tzinfo=UTC) + timedelta(seconds=1),
        )
        receipts.seal_terminal(scan)

        kinds = tuple(event.event_type for event in ledger.events())
        assert kinds == (
            AssuranceEventType.SCAN_STARTED,
            AssuranceEventType.OBSERVATION_RECORDED,
            AssuranceEventType.CHECKPOINT_VERIFIED,
            AssuranceEventType.SCAN_COMPLETED,
        )
        terminal = ledger.events()[-1]
        assert terminal.payload["provider_count"] == 1
        assert terminal.payload["passed_count"] == 1
        assert terminal.payload["failed_count"] == 0
        assert written[0]["meta_store"] is meta
        assert len(written[0]["signing_seed"]) == 32
    finally:
        meta.close()


@pytest.mark.parametrize('boundary', ['observation-before', 'observation-after', 'checkpoint-after'])
def test_campaign_reopens_after_partial_real_publication(tmp_path, monkeypatch, boundary):
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.integrity.proof import AssuranceIntegrityOwner
    from daecore.assurance.integrity.transparency import write_signed_checkpoint
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import ProviderRegistry
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.doctor.store import ReceiptStore
    from daecore.storage.meta_store import open_meta_store
    from tests.doctor.test_campaign import _runner

    key = b'r' * 32
    catalog = build_builtin_catalog()

    def open_receipts():
        meta = open_meta_store(tmp_path, key)
        ledger = meta.assurance_ledger()
        owner = AssuranceIntegrityOwner(home=tmp_path, ledger=ledger, meta_store=meta, master_key=key)
        monitor = AssuranceMonitor(catalog, ProviderRegistry(), ledger, integrity_owner=owner)
        return meta, ledger, owner, ReceiptStore(meta, ledger, monitor, master_key=key, integrity_owner=owner)

    meta, ledger, owner, receipts = open_receipts()
    append = ledger.append
    failed = False

    def broken_append(kind, *args, **kwargs):
        nonlocal failed
        targeted = kind is AssuranceEventType.OBSERVATION_RECORDED and not failed and boundary != 'checkpoint-after'
        if targeted:
            failed = True
            if boundary == 'observation-before':
                raise OSError('injected unavailable publication')
        event = append(kind, *args, **kwargs)
        if targeted:
            raise OSError('injected lost acknowledgement after commit')
        return event

    def broken_checkpoint(**kwargs):
        nonlocal failed
        checkpoint = write_signed_checkpoint(**kwargs)
        if not failed:
            failed = True
            raise OSError('injected lost acknowledgement after checkpoint')
        return checkpoint

    monkeypatch.setattr(ledger, 'append', broken_append)
    if boundary == 'checkpoint-after':
        receipts._checkpoint_writer = broken_checkpoint
    try:
        runner, *_ = _runner(store=receipts)
        failed_result = runner.run()
        assert failed
        assert failed_result.scan.completeness.value == 'interrupted'
        assert failed_result.verdict.value == 'failed' and not failed_result.evidence_persisted
        assert all(check.available for area in failed_result.areas for check in area.checks)
        assert ledger.events()[-1].event_type is AssuranceEventType.SCAN_INTERRUPTED
        assert owner.prove_consistency().ok
        first_head = ledger.head()
    finally:
        meta.close()

    meta, ledger, owner, receipts = open_receipts()
    try:
        assert ledger.head() == first_head
        runner, *_ = _runner(store=receipts)
        runner.scan_id_factory = lambda: 'DS-retry'
        result = runner.run()
        assert result.completed and result.evidence_persisted, result.as_dict()
        assert result.verdict.value == 'pass'
        assert ledger.events()[-1].event_type is AssuranceEventType.SCAN_COMPLETED
        assert owner.prove_consistency().ok
    finally:
        meta.close()


def test_doctor_and_the_complete_proof_accept_history_from_before_and_after_the_smaller_seals(tmp_path, monkeypatch):
    """An upgraded installation holds both kinds of seal, a gap in watching and an open journal at once."""
    from daecore.assurance import ledger as ledger_module
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.integrity.proof import AssuranceIntegrityOwner
    from daecore.assurance.integrity.transparency import (
        derive_signing_seed,
        write_signed_checkpoint,
    )
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import ObservationVerdict, ProviderRegistry, ProviderResult
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.doctor.store import ReceiptStore
    from daecore.storage.meta_store import open_meta_store
    from daecore.time_utils import format_time
    from tests._helpers.raw_assurance import append_old_seal
    from tests.doctor.test_campaign import _runner

    start = datetime(2026, 8, 14, tzinfo=UTC)

    def at(minutes):
        return format_time(start + timedelta(minutes=minutes))

    def facts(check, minutes=None, *, issues=0):
        payload = {
            'health_id': f'test.health.{check}', 'provider_id': 'test.provider', 'provider_version': '1',
            'verdict': 'warn' if issues else 'pass', 'evidence_digest': f'{issues:064x}', 'counts': {'issues': issues},
        }
        return payload if minutes is None else {**payload, 'observed_at': at(minutes)}

    def record(check, minutes, **kwargs):
        ledger.append(AssuranceEventType.OBSERVATION_RECORDED, facts(check, minutes, **kwargs),
                      correlation_id=f'{check}-{minutes}', timestamp=at(minutes))

    def repeat(check, minutes, **kwargs):
        return ledger.record_heartbeat(facts(check, minutes, **kwargs), timestamp=at(minutes))

    key = b'r' * 32
    meta = open_meta_store(tmp_path, key)
    try:
        ledger = meta.assurance_ledger()
        record('one', 0)
        record('two', 0)
        append_old_seal(meta, [facts('one'), facts('two')], started_at=at(1), ended_at=at(2))
        repeat('one', 3)
        repeat('two', 3)
        record('one', 4, issues=1)
        monkeypatch.setattr(ledger_module, 'MAX_HEARTBEAT_JOURNAL_ROWS', 3)
        assert repeat('two', 5).anchor_event is not None
        ledger.append(
            AssuranceEventType.MONITOR_RESUMED,
            {'window_started_at': at(5), 'window_ended_at': at(90), 'health_ids': ['test.health.two']},
            correlation_id='resumed', timestamp=at(90))
        repeat('two', 90)
        assert [event.event_type.value for event in ledger.events()] == [
            'observation.recorded', 'observation.recorded', 'observation.heartbeat', 'observation.recorded',
            'observation.sealed', 'monitor.resumed']
        assert ledger.heartbeat_journal_size() == 1

        owner = AssuranceIntegrityOwner(home=tmp_path, ledger=ledger, meta_store=meta, master_key=key)
        monitor = AssuranceMonitor(build_builtin_catalog(), ProviderRegistry(), ledger, integrity_owner=owner)
        receipts = ReceiptStore(meta, ledger, monitor, master_key=key, integrity_owner=owner)
        runner, *_ = _runner(store=receipts)
        result = runner.run()
        assert result.completed and result.evidence_persisted, result.as_dict()
        assert result.verdict.value == 'pass'

        write_signed_checkpoint(meta_store=meta, ledger=ledger, signing_seed=derive_signing_seed(key),
                                checkpoint_id='ckpt-mixed')
        proof = owner.prove_full(event_semantics=ProviderResult(
            ObservationVerdict.PASS, 'e' * 64, reason_code='event_schema_verified', measures={'records_checked': 1}))
        assert proof.ok, proof.reason_code
        assert ledger.rebuild_projections() == ledger.verify_projection_consistency()
    finally:
        meta.close()
