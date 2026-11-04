"""One typed integrity proof and the sole breach-state publisher."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from daecore.assurance.events import AssuranceEventType
from daecore.assurance.integrity.breach import BreachKind, BreachState, BreachWatcher
from daecore.assurance.integrity.transparency import (
    LEDGER_SEGMENT_ID,
    build_inclusion_proof,
    canonical_checkpoint_digest,
    derive_signing_seed,
    merkle_root,
    verify_checkpoint_signature,
    verify_inclusion_proof,
)
from daecore.assurance.ledger import LedgerIntegrityError
from daecore.assurance.providers import ObservationVerdict, ProviderResult


class IntegrityProofLevel(str, Enum):
    BOUNDED = "bounded"
    CONSISTENCY = "consistency"
    FULL = "full"


class IntegrityProofVerdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class IntegrityProof:
    """Content-free proof over one exact assurance-ledger boundary."""

    level: IntegrityProofLevel
    verdict: IntegrityProofVerdict
    reason_code: str
    ledger_sequence: int = 0
    ledger_hash: str | None = None
    projection_digest: str | None = None
    checkpoint_count: int = 0
    covered_sequence: int = 0
    covered_root: str | None = None
    counts: Mapping[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.verdict is IntegrityProofVerdict.PASS

    @property
    def evidence_digest(self) -> str:
        material = {
            "level": self.level.value,
            "verdict": self.verdict.value,
            "reason_code": self.reason_code,
            # Bounded monitoring proves the current tip but reports a stable
            # health fact. Its own observation appends to the verified ledger;
            # binding that moving tip into the digest would turn every healthy
            # poll into a new observation instead of a heartbeat.
            "ledger_sequence": (
                0
                if self.level is IntegrityProofLevel.BOUNDED
                else self.ledger_sequence
            ),
            "ledger_hash": (
                None
                if self.level is IntegrityProofLevel.BOUNDED
                else self.ledger_hash
            ),
            "projection_digest": self.projection_digest,
            "checkpoint_count": self.checkpoint_count,
            "covered_sequence": self.covered_sequence,
            "covered_root": self.covered_root,
            "counts": dict(sorted(self.counts.items())),
        }
        return hashlib.sha256(
            json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


_LEDGER_BREACH_REASONS = frozenset({
    "assurance_integrity_failed",
    "assurance_projection_failed",
    "checkpoint_boundary_invalid",
    "checkpoint_chain_invalid",
    "checkpoint_inclusion_failed",
    "checkpoint_root_invalid",
    "checkpoint_signature_invalid",
})
_PAGE_CHECK_HEALTH = "storage.integrity-signals.health"
#: The page check found nothing. The monitor reports an open breach in place of a pass.
_PAGE_CHECK_CLEAN_REASONS = frozenset({"breach_active", "storage_integrity_verified"})


class AssuranceIntegrityOwner:
    """Build integrity evidence and converge breach state after evidence seals."""

    def __init__(
        self,
        *,
        home: Any,
        ledger: Any,
        meta_store: Any,
        master_key: bytes,
        watcher: BreachWatcher | None = None,
        pages_intact: Callable[[], bool] | None = None,
    ) -> None:
        self._ledger = ledger
        self._meta_store = meta_store
        self._signing_seed = derive_signing_seed(bytes(master_key))
        self._watcher = watcher or BreachWatcher(home)
        self._pages_intact = pages_intact

    @property
    def watcher(self) -> BreachWatcher:
        return self._watcher

    def prove_bounded(self) -> IntegrityProof:
        """Verify the durable ledger tip without walking retained history."""
        try:
            head = self._ledger.verify_hot_integrity()
        except LedgerIntegrityError:
            return IntegrityProof(
                IntegrityProofLevel.BOUNDED,
                IntegrityProofVerdict.FAIL,
                "assurance_integrity_failed",
            )
        except Exception:  # noqa: BLE001 - any other read failure makes the proof unavailable, never passed
            return IntegrityProof(
                IntegrityProofLevel.BOUNDED,
                IntegrityProofVerdict.UNAVAILABLE,
                "assurance_record_unavailable",
            )
        if self._watcher.current_state().active:
            return IntegrityProof(
                IntegrityProofLevel.BOUNDED,
                IntegrityProofVerdict.FAIL,
                "breach_active",
                ledger_sequence=head.sequence,
                ledger_hash=head.event_hash,
            )
        return IntegrityProof(
            IntegrityProofLevel.BOUNDED,
            IntegrityProofVerdict.PASS,
            "routine_integrity_verified",
            ledger_sequence=head.sequence,
            ledger_hash=head.event_hash,
            counts={"verified_integrity_heads": 1},
        )

    def prove_consistency(self) -> IntegrityProof:
        """Verify the complete ledger and its projections without Doctor seals."""
        try:
            head, projection, _events = (
                self._ledger.verify_projection_consistency_boundary()
            )
        except LedgerIntegrityError:
            # Projection verification starts by proving the ledger chain. A
            # second chain walk is needed only on failure to classify whether
            # the chain or its derived rows are at fault; healthy reports keep
            # the single-scan latency they had before this classification.
            failure_head = None
            try:
                failure_head = self._ledger.verify_integrity()
            except LedgerIntegrityError:
                reason = "assurance_integrity_failed"
            except Exception:  # noqa: BLE001 - any other read failure makes the proof unavailable, never passed
                return IntegrityProof(
                    IntegrityProofLevel.CONSISTENCY,
                    IntegrityProofVerdict.UNAVAILABLE,
                    "assurance_record_unavailable",
                )
            else:
                reason = "assurance_projection_failed"
            return IntegrityProof(
                IntegrityProofLevel.CONSISTENCY,
                IntegrityProofVerdict.FAIL,
                reason,
                ledger_sequence=(0 if failure_head is None else failure_head.sequence),
                ledger_hash=(None if failure_head is None else failure_head.event_hash),
            )
        except Exception:  # noqa: BLE001 - any other read failure makes the proof unavailable, never passed
            return IntegrityProof(
                IntegrityProofLevel.CONSISTENCY,
                IntegrityProofVerdict.UNAVAILABLE,
                "assurance_record_unavailable",
            )
        if self._watcher.current_state().active:
            return IntegrityProof(
                IntegrityProofLevel.CONSISTENCY,
                IntegrityProofVerdict.FAIL,
                "breach_active",
                ledger_sequence=head.sequence,
                ledger_hash=head.event_hash,
                projection_digest=projection,
            )
        return IntegrityProof(
            IntegrityProofLevel.CONSISTENCY,
            IntegrityProofVerdict.PASS,
            "ledger_and_projections_verified",
            ledger_sequence=head.sequence,
            ledger_hash=head.event_hash,
            projection_digest=projection,
            counts={"verified_projection_sets": 1},
        )

    def prove_full(self, *, event_semantics: ProviderResult) -> IntegrityProof:
        """Verify event semantics, ledger, projections, and signed inclusion."""
        return self._prove_full(
            event_semantics=event_semantics,
            enforce_active_sentinel=True,
        )

    def _prove_full(
        self,
        *,
        event_semantics: ProviderResult | None,
        enforce_active_sentinel: bool,
    ) -> IntegrityProof:
        if event_semantics is not None and event_semantics.verdict not in {
            ObservationVerdict.PASS,
            ObservationVerdict.NOT_APPLICABLE,
        }:
            reason = (
                "event_schema_integrity_failed"
                if event_semantics.reason_code == "event_schema_integrity_failed"
                else "event_semantics_unverified"
            )
            return IntegrityProof(
                IntegrityProofLevel.FULL,
                IntegrityProofVerdict.FAIL,
                reason,
                counts=dict(event_semantics.counts),
            )
        try:
            head, projection, events = (
                self._ledger.verify_projection_consistency_boundary()
            )
        except LedgerIntegrityError:
            try:
                failure_head = self._ledger.verify_integrity()
            except LedgerIntegrityError:
                reason = "assurance_integrity_failed"
                failure_head = None
            except Exception:  # noqa: BLE001 - any other read failure makes the proof unavailable, never passed
                return IntegrityProof(
                    IntegrityProofLevel.FULL,
                    IntegrityProofVerdict.UNAVAILABLE,
                    "assurance_record_unavailable",
                )
            else:
                reason = "assurance_projection_failed"
            return IntegrityProof(
                IntegrityProofLevel.FULL,
                IntegrityProofVerdict.FAIL,
                reason,
                ledger_sequence=(
                    0 if failure_head is None else failure_head.sequence
                ),
                ledger_hash=(
                    None if failure_head is None else failure_head.event_hash
                ),
            )
        except Exception:  # noqa: BLE001 - any other read failure makes the proof unavailable, never passed
            return IntegrityProof(
                IntegrityProofLevel.FULL,
                IntegrityProofVerdict.UNAVAILABLE,
                "assurance_record_unavailable",
            )
        try:
            checkpoints = self._meta_store.read_checkpoints()
            root_row = self._meta_store.read_merkle_root(LEDGER_SEGMENT_ID)
        except Exception:  # noqa: BLE001 - any other read failure makes the proof unavailable, never passed
            return IntegrityProof(
                IntegrityProofLevel.FULL,
                IntegrityProofVerdict.UNAVAILABLE,
                "assurance_record_unavailable",
                ledger_sequence=head.sequence,
                ledger_hash=head.event_hash,
                projection_digest=projection,
            )
        if not events:
            return self._failed_full(
                "checkpoint_boundary_invalid", head, projection, checkpoints
            )
        if not checkpoints or root_row is None:
            return self._failed_full(
                "checkpoint_boundary_invalid", head, projection, checkpoints
            )
        previous: str | None = None
        for checkpoint in checkpoints:
            if checkpoint.get("previous_checkpoint_hash") != previous:
                return self._failed_full(
                    "checkpoint_chain_invalid", head, projection, checkpoints
                )
            if not verify_checkpoint_signature(
                signing_seed=self._signing_seed,
                checkpoint=checkpoint,
            ):
                return self._failed_full(
                    "checkpoint_signature_invalid", head, projection, checkpoints
                )
            previous = canonical_checkpoint_digest(checkpoint)
        latest = checkpoints[-1]
        try:
            boundary = int(root_row["row_count"])
            stored_root = str(root_row["merkle_root"])
            source_table = str(root_row["source_table"])
            leaf_strategy = str(root_row["leaf_strategy"])
            signed_root = latest["segment_hashes"][LEDGER_SEGMENT_ID]
        except (KeyError, TypeError, ValueError):
            return self._failed_full(
                "checkpoint_boundary_invalid", head, projection, checkpoints
            )
        if (
            boundary <= 0
            or boundary > len(events)
            or source_table != "assurance_ledger"
            or leaf_strategy != "sha256_row_hash"
        ):
            return self._failed_full(
                "checkpoint_boundary_invalid", head, projection, checkpoints
            )
        event_hashes = [event.event_hash for event in events[:boundary]]
        calculated_root = merkle_root(event_hashes)
        if calculated_root != stored_root or signed_root != stored_root:
            return self._failed_full(
                "checkpoint_root_invalid", head, projection, checkpoints
            )
        for index in dict.fromkeys((0, boundary - 1)):
            proof = build_inclusion_proof(event_hashes, index)
            if proof.expected_root != stored_root or not verify_inclusion_proof(proof):
                return self._failed_full(
                    "checkpoint_inclusion_failed", head, projection, checkpoints
                )
        if enforce_active_sentinel and self._watcher.current_state().active:
            return IntegrityProof(
                IntegrityProofLevel.FULL,
                IntegrityProofVerdict.FAIL,
                "breach_active",
                ledger_sequence=head.sequence,
                ledger_hash=head.event_hash,
                projection_digest=projection,
                checkpoint_count=len(checkpoints),
                covered_sequence=boundary,
                covered_root=stored_root,
            )
        counts = {
            "checkpoints_verified": len(checkpoints),
            "events_included": boundary,
        }
        if event_semantics is not None:
            counts["event_records_verified"] = int(
                event_semantics.measures.get("records_checked", 0)
            )
        return IntegrityProof(
            IntegrityProofLevel.FULL,
            IntegrityProofVerdict.PASS,
            "full_integrity_verified",
            ledger_sequence=head.sequence,
            ledger_hash=head.event_hash,
            projection_digest=projection,
            checkpoint_count=len(checkpoints),
            covered_sequence=boundary,
            covered_root=stored_root,
            counts=counts,
        )

    def clear_after_trusted_restore(self) -> IntegrityProof:
        """Clear the gate only after the restored assurance authority proves whole.

        Generic operational logs are not part of a canonical checkpoint and
        cannot create global breach state. They therefore do not participate
        in this recovery proof; Doctor verifies them through ``prove_full``.
        """
        previous = self._watcher.current_state()
        proof = self._prove_full(
            event_semantics=None,
            enforce_active_sentinel=False,
        )
        if not previous.active or not proof.ok:
            return proof
        if self._ledger.active_breach() is not None:
            return IntegrityProof(
                IntegrityProofLevel.FULL,
                IntegrityProofVerdict.FAIL,
                "breach_active",
                ledger_sequence=proof.ledger_sequence,
                ledger_hash=proof.ledger_hash,
                projection_digest=proof.projection_digest,
                checkpoint_count=proof.checkpoint_count,
                covered_sequence=proof.covered_sequence,
                covered_root=proof.covered_root,
            )
        self._watcher.clear_verified_recovery()
        return proof

    def reconcile_observation(
        self,
        *,
        health_id: str,
        result: ProviderResult,
    ) -> None:
        """Publish a sealed integrity failure; providers never write breach state."""
        reason = result.reason_code
        if health_id == _PAGE_CHECK_HEALTH and reason == "storage_breach_detected":
            self._watcher.record_page_integrity_failure(reason)
        elif reason in _LEDGER_BREACH_REASONS:
            self._watcher.record_integrity_failure(reason)
        elif health_id == _PAGE_CHECK_HEALTH and reason in _PAGE_CHECK_CLEAN_REASONS:
            self._close_disproved_breach()
        state = self._watcher.current_state()
        if state.active:
            self._record_breach_projection(state)

    def _close_disproved_breach(self) -> None:
        """Close a breach that a complete check no longer supports.

        A page check can be repeated, so its breach lasts only while it keeps
        failing: SQLite must read every store and the ledger must prove whole.
        The opening and this closing both stay on the record. A record open
        with no gate behind it came back with a restored checkpoint and ends
        the same way. A ledger breach has no such retest and still needs a
        trusted restore. Only the daemon's monitor supplies the page proof, so
        Doctor closes nothing.
        """
        state = self._watcher.current_state()
        if self._pages_intact is None or (state.active and state.kind != BreachKind.PAGE_CHECKSUM_MISMATCH):
            return
        try:
            opened = self._ledger.active_breach()
            if opened is None and not state.active:
                return
            proof = self._prove_full(event_semantics=None, enforce_active_sentinel=False)
            if not proof.ok or not self._pages_intact():
                return
            if opened is not None:
                # Named for the opening it ends, because the gate can change identity while one stays open.
                evidence = json.loads(opened["payload"])["evidence_digest"]
                self._ledger.append(
                    AssuranceEventType.BREACH_CLOSED,
                    {
                        "issue_key": "integrity.breach",
                        "state": "closed",
                        "reason_code": "breach_disproved",
                        "evidence_digest": evidence,
                    },
                    correlation_id=f"BR-{evidence[:40]}",
                    event_id=f"BC-{evidence[:40]}",
                )
            self._watcher.clear_verified_recovery()
        except Exception:  # noqa: BLE001 - the denial stands and the next pass tries again
            return

    def _record_breach_projection(self, state: BreachState) -> None:
        try:
            if self._ledger.active_breach() is not None:
                return
            evidence = _breach_evidence(state)
            identity = evidence[:40]
            self._ledger.append(
                AssuranceEventType.BREACH_OPENED,
                {
                    "issue_key": "integrity.breach",
                    "state": "open",
                    "reason_code": "breach_active",
                    "evidence_digest": evidence,
                },
                correlation_id=f"BR-{identity}",
                event_id=f"BE-{identity}",
            )
        except Exception:  # noqa: BLE001 - the external sentinel stays the fail-closed authority
            # The external sentinel is the durable fail-closed authority until
            # a trusted restore makes the ledger writable and verifiable again.
            return

    @staticmethod
    def _failed_full(reason, head, projection, checkpoints) -> IntegrityProof:
        return IntegrityProof(
            IntegrityProofLevel.FULL,
            IntegrityProofVerdict.FAIL,
            reason,
            ledger_sequence=head.sequence,
            ledger_hash=head.event_hash,
            projection_digest=projection,
            checkpoint_count=len(checkpoints),
        )


def _breach_evidence(state: BreachState) -> str:
    facts = {
        "kind": state.kind,
        "stream": state.stream,
        "row_index": state.row_index,
        "detected_at": state.detected_at,
    }
    return hashlib.sha256(json.dumps(facts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


__all__ = [
    "AssuranceIntegrityOwner",
    "IntegrityProof",
    "IntegrityProofLevel",
    "IntegrityProofVerdict",
]
