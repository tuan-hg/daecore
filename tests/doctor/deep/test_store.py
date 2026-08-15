from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def test_receipt_store_seals_typed_events_anchors_and_counts(tmp_path) -> None:
    from daecore.assurance.builtin import build_builtin_catalog
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import (
        DeferredAssuranceEvent,
        ObservationVerdict,
        ProviderRegistry,
        ProviderResult,
    )
    from daecore.doctor.deep.contracts import (
        DeepProviderRecord,
        DeepScanResult,
        ScanCompleteness,
        ScanTerminal,
    )
    from daecore.doctor.deep.store import DeepReceiptStore
    from daecore.storage.meta_store import open_meta_store

    meta = open_meta_store(tmp_path, b"m" * 32)
    ledger = meta.assurance_ledger()
    catalog = build_builtin_catalog()
    monitor = AssuranceMonitor(catalog, ProviderRegistry(), ledger)
    written = []

    def checkpoint_writer(**kwargs):
        written.append(kwargs)
        return {"checkpoint_id": "proof-1"}

    receipts = DeepReceiptStore(
        meta,
        ledger,
        monitor,
        master_key=b"m" * 32,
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

        record = DeepProviderRecord(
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
        scan = DeepScanResult(
            scan_id="DS-test",
            completeness=ScanCompleteness.COMPLETE,
            baseline_digest="b" * 64,
            seal_digest="c" * 64,
            providers=(record,),
            started_at=datetime(2026, 8, 14, tzinfo=UTC),
            ended_at=datetime(2026, 8, 14, tzinfo=UTC) + timedelta(seconds=1),
            repair_admission_enabled=False,
        )
        receipts.seal_terminal(scan)

        kinds = tuple(event.event_type for event in ledger.events())
        assert kinds == (
            AssuranceEventType.DEEP_STARTED,
            AssuranceEventType.OBSERVATION_RECORDED,
            AssuranceEventType.CHECKPOINT_VERIFIED,
            AssuranceEventType.DEEP_COMPLETED,
        )
        terminal = ledger.events()[-1]
        assert terminal.payload["provider_count"] == 1
        assert terminal.payload["passed_count"] == 1
        assert terminal.payload["failed_count"] == 0
        assert written[0]["meta_store"] is meta
        assert len(written[0]["signing_seed"]) == 32
    finally:
        meta.close()
