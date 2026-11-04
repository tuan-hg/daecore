"""Authenticate current checkpoint projections against their exact ledger events."""

from __future__ import annotations

from collections.abc import Mapping

from daecore.assurance.events import (
    AssuranceEventFamily,
    AssuranceEventType,
    event_family,
    validate_opaque_ref,
)
from daecore.digests import is_sha256

from ._records import CheckpointStatus, LedgerIntegrityError, event_from_row

_KINDS = tuple(
    kind.value
    for kind in (
        AssuranceEventType.CHECKPOINT_CREATED,
        AssuranceEventType.CHECKPOINT_VERIFIED,
        AssuranceEventType.CHECKPOINT_FAILED,
    )
)


def _projected_event(row):
    event = event_from_row(row)
    if event_family(event.event_type) is not AssuranceEventFamily.CHECKPOINT:
        raise LedgerIntegrityError("checkpoint projection differs from its ledger event")
    expected_time = (
        event.timestamp if event.event_type is AssuranceEventType.CHECKPOINT_VERIFIED else None
    )
    expected = (
        event.payload["checkpoint_id"],
        event.payload["state"],
        event.scope_ref,
        event.payload.get("manifest_digest"),
        expected_time,
    )
    observed = tuple(
        row[name]
        for name in (
            "projected_id",
            "projected_state",
            "projected_scope",
            "projected_digest",
            "projected_time",
        )
    )
    if observed != expected:
        raise LedgerIntegrityError("checkpoint projection differs from its ledger event")
    return event


class Selection:
    """One authenticated inventory; retired history cannot substitute for it."""

    def __init__(self, candidates: Mapping[str, str]):
        for checkpoint_id, digest in candidates.items():
            validate_opaque_ref(checkpoint_id, field="checkpoint_id")
            if not is_sha256(digest):
                raise ValueError("checkpoint candidate manifest digest is invalid")
        self.candidates = candidates

    def _matches(self, event):
        return (
            event.event_type is AssuranceEventType.CHECKPOINT_VERIFIED
            and event.payload["state"] == "verified"
            and event.payload.get("manifest_digest")
            == self.candidates[event.payload["checkpoint_id"]]
        )

    def _verified_batch(self, conn, batch):
        placeholders = ",".join("?" for _ in batch)
        rows = conn.execute(
            "SELECT l.*, r.checkpoint_id AS projected_id, r.state AS projected_state, "
            "r.scope_ref AS projected_scope, r.manifest_digest AS projected_digest, "
            "r.verified_at AS projected_time FROM assurance_recovery_state r "
            "LEFT JOIN assurance_ledger l ON l.sequence=r.last_event_sequence "
            f"WHERE r.checkpoint_id IN ({placeholders})",
            batch,
        ).fetchall()
        projected = [_projected_event(row) for row in rows]
        if not projected:
            return []
        # Authenticate each projection before its sequence bounds the history
        # that can supersede it. No retired history before this window is decoded.
        minimum = min(event.sequence for event in projected)
        later = conn.execute(
            "SELECT json_extract(payload,'$.checkpoint_id') AS checkpoint_id, MAX(sequence) AS sequence "
            "FROM assurance_ledger WHERE event_type IN (?,?,?) AND sequence>? "
            f"AND json_extract(payload,'$.checkpoint_id') IN ({placeholders}) "
            "GROUP BY json_extract(payload,'$.checkpoint_id')",
            (*_KINDS, minimum, *batch),
        ).fetchall()
        latest = {row["checkpoint_id"]: row["sequence"] for row in later}
        verified = []
        for event in projected:
            if latest.get(event.payload["checkpoint_id"], event.sequence) != event.sequence:
                raise LedgerIntegrityError(
                    "checkpoint projection differs from its latest ledger event"
                )
            if self._matches(event):
                verified.append(event)
        return verified

    def read(self, conn) -> CheckpointStatus:
        verified = []
        ids = tuple(self.candidates)
        # Keep below SQLite parameter limits, including a ring enlarged by pins.
        for offset in range(0, len(ids), 250):
            verified.extend(self._verified_batch(conn, ids[offset : offset + 250]))
        kind = AssuranceEventType.CHECKPOINT_FAILED.value
        failures = int(
            conn.execute(
                "SELECT COUNT(*) FROM assurance_ledger WHERE event_type=?",
                (kind,),
            ).fetchone()[0]
        )
        row = conn.execute(
            "SELECT * FROM assurance_ledger WHERE event_type=? ORDER BY sequence DESC LIMIT 1",
            (kind,),
        ).fetchone()
        latest_failed = None if row is None else event_from_row(row)
        return CheckpointStatus(
            True,
            tuple(sorted(verified, key=lambda event: event.sequence, reverse=True)),
            failures,
            latest_failed,
        )
