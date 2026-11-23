"""Durable observation and campaign receipts for Doctor."""
from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable
from typing import Any

from daecore.assurance.events import AssuranceEventType
from daecore.assurance.integrity.transparency import (
    derive_signing_seed,
    write_signed_checkpoint,
)
from daecore.assurance.ledger import LedgerHead
from daecore.assurance.providers import (
    DeferredAssuranceEvent,
    ObservationVerdict,
    ProviderResult,
)
from daecore.assurance_runtime.builtin import NOTHING_ABSENT, AbsentFeatures
from daecore.doctor.contracts import ScanCompleteness, ScanResult, ScanTerminal

_TERMINAL_EVENT = {
    ScanCompleteness.COMPLETE: AssuranceEventType.SCAN_COMPLETED,
    ScanCompleteness.PARTIAL: AssuranceEventType.SCAN_PARTIAL,
    ScanCompleteness.INVALIDATED: AssuranceEventType.SCAN_INVALIDATED,
    ScanCompleteness.INTERRUPTED: AssuranceEventType.SCAN_INTERRUPTED,
}


def _correlation_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4()}"


class ReceiptStore:
    """Seal accepted proof without re-running providers or admitting repair."""

    def __init__(
        self,
        meta_store: Any,
        ledger: Any,
        monitor: Any,
        *,
        master_key: bytes,
        integrity_owner: Any,
        checkpoint_writer: Callable[..., dict[str, Any]] = write_signed_checkpoint,
    ) -> None:
        self._meta_store = meta_store
        self._ledger = ledger
        self._monitor = monitor
        self._integrity = integrity_owner
        self._signing_seed = derive_signing_seed(bytes(master_key))
        self._checkpoint_writer = checkpoint_writer
        self._scan_id: str | None = None
        self._catalog_digest: str | None = None

    def begin(self, scan_id: str, catalog_digest: str) -> LedgerHead:
        if self._scan_id is not None:
            raise RuntimeError("Doctor receipt store already has an active campaign")
        self._ledger.verify_integrity()
        self._ledger.append(
            AssuranceEventType.SCAN_STARTED,
            {
                "scan_id": scan_id,
                "completeness": "started",
                "catalog_digest": catalog_digest,
            },
            correlation_id=scan_id,
        )
        self._scan_id = scan_id
        self._catalog_digest = catalog_digest
        return self._ledger.head()

    def ledger_unchanged(self, watermark: LedgerHead) -> bool:
        return self._ledger.verify_integrity() == watermark

    def seal_observation(
        self,
        health: Any,
        result: ProviderResult,
        provider_version: str,
    ) -> Any:
        return self._monitor.seal_observation(
            health.health_id,
            result,
            provider_version=provider_version,
        )

    def seal_deferred(self, events: Iterable[DeferredAssuranceEvent]) -> None:
        for event in events:
            if not isinstance(event, DeferredAssuranceEvent):
                raise TypeError("Doctor deferred evidence uses an unsupported event")
            self._ledger.append(
                event.event_type,
                dict(event.payload),
                correlation_id=event.correlation_id,
                scope_ref=event.scope_ref,
            )

    def anchor(self) -> dict[str, Any]:
        return self._checkpoint_writer(
            meta_store=self._meta_store,
            ledger=self._ledger,
            signing_seed=self._signing_seed,
        )

    def verify_integrity(self, event_semantics: ProviderResult):
        """Run the one complete proof after the signed boundary is durable."""
        proof = self._integrity.prove_full(event_semantics=event_semantics)
        if not proof.ok:
            result = ProviderResult(
                ObservationVerdict.FAIL,
                proof.evidence_digest,
                reason_code=proof.reason_code,
                counts=proof.counts,
            )
            self._integrity.reconcile_observation(
                health_id="monitoring.repair.health",
                result=result,
            )
        return proof

    def seal_terminal(
        self,
        scan: ScanResult,
        *,
        reason_code: str | None = None,
    ) -> None:
        if self._scan_id != scan.scan_id:
            raise ValueError("Doctor terminal receipt does not match the active campaign")
        passed = sum(
            record.verdict is ObservationVerdict.PASS
            for record in scan.providers
        )
        warning = sum(
            record.verdict is ObservationVerdict.WARN
            for record in scan.providers
        )
        skipped = sum(
            record.terminal is ScanTerminal.NOT_APPLICABLE
            for record in scan.providers
        )
        failed = sum(
            record.verdict is ObservationVerdict.FAIL
            or record.terminal
            not in {ScanTerminal.OBSERVED, ScanTerminal.NOT_APPLICABLE}
            for record in scan.providers
        )
        payload: dict[str, object] = {
            "scan_id": scan.scan_id,
            "completeness": scan.completeness.value,
            "catalog_digest": self._catalog_digest,
            "baseline_digest": scan.baseline_digest,
            "provider_count": len(scan.providers),
            "passed_count": passed,
            "failed_count": failed,
            "warning_count": warning,
            "skipped_count": skipped,
            "finding_count": len(self._ledger.active_findings()),
        }
        if scan.seal_digest is not None:
            payload["seal_digest"] = scan.seal_digest
        if reason_code is not None:
            payload["reason_code"] = reason_code
        self._ledger.append(
            _TERMINAL_EVENT[scan.completeness],
            payload,
            correlation_id=scan.scan_id,
        )
        self._scan_id = None

    def diagnostics(self, proof, catalog, *, absent: AbsentFeatures = NOTHING_ABSENT) -> dict[str, object]:
        """Bounded verified context, without a second integrity scan or log browser.

        Findings of an absent optional feature, on its own checks or by its reasons on a
        check that stays, are dropped before the limit applies; the ledger keeps them.
        """
        from daecore.assurance.diagnostics import build_diagnostics

        report = build_diagnostics(self._ledger, proof, catalog=catalog)
        report = {**report, 'findings': [row for row in report['findings']
                                         if row['health_id'] not in absent.checks
                                         and row['reason_code'] not in absent.reasons]}
        sections = ('findings', 'repairs', 'breaches')
        return {
            'integrity': report['integrity'],
            **{name: report[name][:20] for name in sections},
            'truncated': any(len(report[name]) > 20 for name in sections),
        }

__all__ = ["ReceiptStore"]
