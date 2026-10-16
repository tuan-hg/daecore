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
