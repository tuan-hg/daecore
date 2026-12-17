"""Bounded heartbeat verification, recording and permanent seals."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from daecore.assurance import events as event_schema
from daecore.assurance.events import (
    AssuranceEventType,
    AssuranceLedgerEvent,
    observation_facts,
    sealed_observations_digest,
    validate_opaque_ref,
    validate_scope_ref,
)
from daecore.digests import is_sha256
from daecore.time_utils import format_time, parse_time

from . import _chain, _projections
from ._records import (
    _HEARTBEAT_HEAD_HASH_KEY,
    _HEARTBEAT_HEAD_SEQUENCE_KEY,
    GENESIS_HASH,
    HeadFields,
    HeartbeatReceipt,
    LedgerHead,
    LedgerIntegrityError,
    canonical_json,
    hash_heartbeat,
)

_HEAD = HeadFields(_HEARTBEAT_HEAD_SEQUENCE_KEY, _HEARTBEAT_HEAD_HASH_KEY, "assurance heartbeat")


def head(conn) -> LedgerHead:
    return _HEAD.read(conn)


def rows(conn) -> tuple[Any, ...]:
    """The open journal, oldest first."""
    return tuple(conn.execute("SELECT * FROM assurance_heartbeat_journal ORDER BY sequence").fetchall())


@dataclass(frozen=True, slots=True)
class _Entry:
    """One journal row, with its authenticated observation and predecessor."""

    sequence: int
    health_id: str
    scope_ref: str
    provider_id: str
    evaluated_at: str
    base_ledger_sequence: int
    payload: dict[str, Any]
    prev_hash: str
    heartbeat_hash: str

    def verified_hash(self, expected_sequence, previous, main_head):
        if self.sequence != expected_sequence:
            raise LedgerIntegrityError(
                "assurance heartbeat sequence is truncated or non-contiguous"
            )
        identity = (self.health_id, self.provider_id, self.prev_hash)
        expected = (self.payload["health_id"], self.payload["provider_id"], previous)
        if identity != expected or not 0 <= self.base_ledger_sequence <= main_head.sequence:
            raise LedgerIntegrityError("assurance heartbeat lineage is invalid")
        digest = hash_heartbeat(
            sequence=self.sequence,
            health_id=self.health_id,
            scope_ref=self.scope_ref,
            provider_id=self.provider_id,
            evaluated_at=self.evaluated_at,
            base_ledger_sequence=self.base_ledger_sequence,
            payload=self.payload,
            prev_hash=previous,
        )
        if self.heartbeat_hash != digest:
            raise LedgerIntegrityError("assurance heartbeat hash is invalid")
        return digest

    def store(self, conn):
        conn.execute(
            "INSERT INTO assurance_heartbeat_journal "
            "(sequence,health_id,scope_ref,provider_id,evaluated_at,"
            "base_ledger_sequence,payload,prev_hash,heartbeat_hash) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (
                self.sequence,
                self.health_id,
                self.scope_ref,
                self.provider_id,
                self.evaluated_at,
                self.base_ledger_sequence,
                canonical_json(self.payload),
                self.prev_hash,
                self.heartbeat_hash,
            ),
        )
        _projections.observation(
            conn,
            payload=self.payload,
            scope_ref=self.scope_ref,
            evaluated_at=self.evaluated_at,
            source_event_type=AssuranceEventType.OBSERVATION_HEARTBEAT.value,
            last_event_sequence=self.base_ledger_sequence,
        )
        _HEAD.store(conn, LedgerHead(self.sequence, self.heartbeat_hash))


def _read_entry(row):
    try:
        sequence = int(row["sequence"])
        payload = json.loads(row["payload"])
        clean_payload = event_schema.validate_event_payload(
            AssuranceEventType.OBSERVATION_RECORDED,
            payload,
        )
        scope_ref = validate_scope_ref(str(row["scope_ref"]))
        evaluated_at = str(row["evaluated_at"])
        evaluated = parse_time(evaluated_at)
        provider_id = validate_opaque_ref(
            str(row["provider_id"]),
            field="provider_id",
        )
        health_id = validate_opaque_ref(
            str(row["health_id"]),
            field="health_id",
        )
        base_sequence = int(row["base_ledger_sequence"])
        prev_hash = row["prev_hash"]
        heartbeat_hash = row["heartbeat_hash"]
        if (
            evaluated is None
            or format_time(evaluated) != evaluated_at
            or not is_sha256(prev_hash)
            or not is_sha256(heartbeat_hash)
        ):
            raise ValueError("invalid heartbeat envelope")
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise LedgerIntegrityError("assurance heartbeat row is malformed") from exc
    return _Entry(
        sequence,
        health_id,
        scope_ref,
        provider_id,
        evaluated_at,
        base_sequence,
        clean_payload,
        prev_hash,
        heartbeat_hash,
    )


def verify(conn, *, ledger_head: LedgerHead | None = None, row_limit: int) -> LedgerHead:
    durable = head(conn)
    journal = rows(conn)
    if len(journal) > row_limit:
        raise LedgerIntegrityError("assurance heartbeat journal exceeds its bound")
    main_head = ledger_head or _chain.head(conn)
    previous, behind = GENESIS_HASH, 0
    for expected_sequence, row in enumerate(journal, start=1):
        entry = _read_entry(row)
        previous = entry.verified_hash(expected_sequence, previous, main_head)
        # Replay places a row by the event it followed, so the rows must follow the ledger's order.
        if entry.base_ledger_sequence < behind:
            raise LedgerIntegrityError("assurance heartbeat lineage is invalid")
        behind = entry.base_ledger_sequence
    actual = LedgerHead(len(journal), previous)
    if actual != durable:
        raise LedgerIntegrityError("assurance heartbeat head is truncated or stale")
    return actual


def _still_current(conn, row) -> bool:
    """Whether a check's last journal row is still the last word on it, with no permanent record since."""
    state = conn.execute(
        "SELECT source_event_type FROM assurance_monitor_state WHERE health_id=? AND scope_ref=?",
        (str(row["health_id"]), str(row["scope_ref"])),
    ).fetchone()
    return state is not None and state[0] == AssuranceEventType.OBSERVATION_HEARTBEAT.value


def seal(conn) -> AssuranceLedgerEvent | None:
    """Replace the journal with one permanent event that vouches for its results."""
    journal = rows(conn)
    if not journal:
        return None
    latest: dict[tuple[str, str], Any] = {}
    for row in journal:
        latest[(str(row["health_id"]), str(row["scope_ref"]))] = row
    repeated = [
        (health_id, scope_ref, str(row["evaluated_at"]), json.loads(row["payload"]))
        for (health_id, scope_ref), row in sorted(latest.items()) if _still_current(conn, row)
    ]
    root = str(journal[-1]["heartbeat_hash"])
    event_time = str(journal[-1]["evaluated_at"])
    payload = event_schema.validate_event_payload(
        AssuranceEventType.OBSERVATION_SEALED,
        {
            "heartbeat_root": root,
            "evaluation_count": len(journal),
            "window_started_at": str(journal[0]["evaluated_at"]),
            "window_ended_at": event_time,
            "observations_digest": sealed_observations_digest(item[1:] for item in repeated),
            "evaluations": [
                [health_id, scope_ref, evaluated_at, payload.get("observed_at")]
                for health_id, scope_ref, evaluated_at, payload in repeated
            ],
        },
    )
    identity = f"AH-{root[:40]}"
    _chain.require_current_reader(conn)
    event = _chain.append_event(
        conn,
        _chain.EventDraft(
            kind=AssuranceEventType.OBSERVATION_SEALED,
            clean_payload=payload,
            scope="global",
            correlation=identity,
            identity=identity,
            event_time=event_time,
            timestamp_was_supplied=True,
        ),
    )
    conn.execute("DELETE FROM assurance_heartbeat_journal")
    _HEAD.store(conn, LedgerHead(0, GENESIS_HASH))
    return event


@dataclass(frozen=True, slots=True)
class _Evaluation:
    """An already validated repeated observation, before its journal sequence."""

    payload: dict[str, Any]
    scope: str
    evaluated_at: str

    def require_unchanged(self, conn):
        current_row = conn.execute(
            "SELECT payload FROM assurance_monitor_state WHERE health_id=? AND scope_ref=?",
            (self.payload["health_id"], self.scope),
        ).fetchone()
        if current_row is None:
            raise ValueError("assurance heartbeat requires a current observation")
        try:
            current = event_schema.validate_event_payload(
                AssuranceEventType.OBSERVATION_RECORDED,
                json.loads(current_row["payload"]),
            )
        except (TypeError, ValueError) as exc:
            raise LedgerIntegrityError("assurance heartbeat projection is malformed") from exc
        if observation_facts(current) != observation_facts(self.payload):
            raise ValueError("assurance heartbeat may only repeat an unchanged observation")

    def precedes(self, conn, previous) -> bool:
        """Whether the clock was set back after the journal's last row."""
        if not previous.sequence:
            return False
        row = conn.execute(
            "SELECT evaluated_at FROM assurance_heartbeat_journal WHERE sequence=?",
            (previous.sequence,),
        ).fetchone()
        previous_time = parse_time(str(row[0]))
        current_time = parse_time(self.evaluated_at)
        if previous_time is None or current_time is None:
            raise LedgerIntegrityError("assurance heartbeat window is malformed")
        return current_time < previous_time

    def after(self, ledger_head, heartbeat_head):
        facts = dict(
            sequence=heartbeat_head.sequence + 1,
            health_id=str(self.payload["health_id"]),
            scope_ref=self.scope,
            provider_id=str(self.payload["provider_id"]),
            evaluated_at=self.evaluated_at,
            base_ledger_sequence=ledger_head.sequence,
            payload=self.payload,
            prev_hash=heartbeat_head.event_hash,
        )
        return _Entry(**facts, heartbeat_hash=hash_heartbeat(**facts))

    def seal_if_due(self, conn, sequence, *, row_limit, anchor_interval):
        row = conn.execute(
            "SELECT evaluated_at FROM assurance_heartbeat_journal ORDER BY sequence LIMIT 1"
        ).fetchone()
        started_at = parse_time(str(row[0]))
        ended_at = parse_time(self.evaluated_at)
        if started_at is None or ended_at is None:
            raise LedgerIntegrityError("assurance heartbeat window is malformed")
        if sequence >= row_limit or ended_at - started_at >= anchor_interval:
            return seal(conn)
        return None


def record(
    conn, clean_payload, scope, evaluated_at, *, row_limit, anchor_interval
) -> HeartbeatReceipt:
    ledger_head = _chain.require_current_tip(conn)
    heartbeat_head = verify(conn, ledger_head=ledger_head, row_limit=row_limit)
    evaluation = _Evaluation(clean_payload, scope, evaluated_at)
    evaluation.require_unchanged(conn)
    sealed = None
    if evaluation.precedes(conn, heartbeat_head):
        # A seal's window only runs forwards, so this result opens a new journal.
        sealed = seal(conn)
        ledger_head, heartbeat_head = _chain.head(conn), head(conn)
    entry = evaluation.after(ledger_head, heartbeat_head)
    entry.store(conn)
    due = evaluation.seal_if_due(
        conn, entry.sequence, row_limit=row_limit, anchor_interval=anchor_interval
    )
    return HeartbeatReceipt(entry.heartbeat_hash, due or sealed)
