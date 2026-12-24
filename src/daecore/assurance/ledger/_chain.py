"""Permanent assurance events and their authenticated chain."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from daecore.assurance.events import (
    EVENT_SCHEMA_VERSION,
    AssuranceEventType,
    AssuranceLedgerEvent,
    RepeatedObservations,
)
from daecore.digests import is_sha256
from daecore.schema_versions import ENCRYPTED_META_SCHEMA_VERSION
from daecore.sqlite_identity import update_with_rowset

from . import _projections
from ._records import (
    _HEAD_HASH_KEY,
    _HEAD_SEQUENCE_KEY,
    GENESIS_HASH,
    DuplicateEventConflictError,
    HeadFields,
    LedgerHead,
    LedgerIntegrityError,
    canonical_json,
    event_from_row,
    hash_event,
)

_HEAD = HeadFields(_HEAD_SEQUENCE_KEY, _HEAD_HASH_KEY, "assurance ledger")
_GENESIS = LedgerHead(0, GENESIS_HASH)


def head(conn) -> LedgerHead:
    return _HEAD.read(conn)


def _tip(conn) -> LedgerHead:
    row = conn.execute(
        "SELECT sequence, event_hash FROM assurance_ledger ORDER BY sequence DESC LIMIT 1"
    ).fetchone()
    if row is None:
        return _GENESIS
    try:
        sequence = int(row["sequence"])
        event_hash = row["event_hash"]
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise LedgerIntegrityError("assurance ledger tip is malformed") from exc
    if sequence <= 0 or not is_sha256(event_hash):
        raise LedgerIntegrityError("assurance ledger tip is malformed")
    return LedgerHead(sequence, event_hash)


def require_current_tip(conn) -> LedgerHead:
    durable = head(conn)
    actual = _tip(conn)
    if durable != actual:
        raise LedgerIntegrityError("assurance ledger head does not match the final encrypted row")
    if actual.sequence:
        row = conn.execute(
            "SELECT * FROM assurance_ledger WHERE sequence = ?",
            (actual.sequence,),
        ).fetchone()
        event_from_row(row)
    return actual


def require_current_reader(conn) -> None:
    """Make older runtimes refuse this store, in the transaction that writes what they cannot replay.

    Not done on opening: an update opens the store before it saves the copy that a failed update
    puts back, and the previous runtime has to read that copy.
    """
    version = str(ENCRYPTED_META_SCHEMA_VERSION)
    conn.execute(
        "UPDATE daecore_meta SET value=? WHERE key='encrypted_meta_schema_version' AND value<>?",
        (version, version),
    )


@dataclass(frozen=True, slots=True)
class EventDraft:
    """Validated event facts before a sequence and predecessor are assigned."""

    kind: AssuranceEventType
    clean_payload: dict[str, Any]
    scope: str
    correlation: str
    identity: str
    event_time: str
    timestamp_was_supplied: bool

    def matches(self, event: AssuranceLedgerEvent) -> bool:
        return (
            event.event_type is self.kind
            and event.correlation_id == self.correlation
            and event.scope_ref == self.scope
            and event.payload == self.clean_payload
            and (not self.timestamp_was_supplied or event.timestamp == self.event_time)
        )

    def after(self, head: LedgerHead) -> AssuranceLedgerEvent:
        facts = dict(
            sequence=head.sequence + 1,
            event_id=self.identity,
            schema_version=EVENT_SCHEMA_VERSION,
            event_type=self.kind,
            timestamp=self.event_time,
            correlation_id=self.correlation,
            scope_ref=self.scope,
            payload=self.clean_payload,
            prev_hash=head.event_hash,
        )
        return AssuranceLedgerEvent(**facts, event_hash=hash_event(**facts))


def append_event(conn, draft: EventDraft) -> AssuranceLedgerEvent:
    head = require_current_tip(conn)
    existing_row = conn.execute(
        "SELECT * FROM assurance_ledger WHERE event_id = ?",
        (draft.identity,),
    ).fetchone()
    if existing_row is not None:
        existing = event_from_row(existing_row)
        if draft.matches(existing):
            return existing
        raise DuplicateEventConflictError(
            f"assurance event id {draft.identity!r} already names different facts"
        )
    event = draft.after(head)
    conn.execute(
        "INSERT INTO assurance_ledger "
        "(sequence,event_id,schema_version,event_type,timestamp,"
        "correlation_id,scope_ref,payload,prev_hash,event_hash) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            event.sequence,
            event.event_id,
            event.schema_version,
            event.event_type.value,
            event.timestamp,
            event.correlation_id,
            event.scope_ref,
            canonical_json(event.payload),
            event.prev_hash,
            event.event_hash,
        ),
    )
    _projections.apply(conn, event)
    _HEAD.store(conn, LedgerHead(event.sequence, event.event_hash))
    return event


@dataclass(frozen=True, slots=True)
class ProvedRows:
    """The rows a complete read proved: their last event and one digest of every stored value."""

    head: LedgerHead
    digest: str

    def lead(self, event_hashes: list[str]) -> bool:
        """Whether a verified chain still passes through the last of them.

        An event's hash covers every earlier event, so no rewritten history can.
        """
        last = self.head.sequence
        return last == 0 or event_hashes[last - 1 : last] == [self.head.event_hash]


def _rows(conn) -> list[Any]:
    return conn.execute("SELECT * FROM assurance_ledger ORDER BY sequence").fetchall()


def _rows_digest(rows) -> str:
    digest = sha256()
    update_with_rowset(digest, rows)
    return digest.hexdigest()


def _follow(
    after: LedgerHead,
    rows,
    durable: LedgerHead,
    collect: list[AssuranceLedgerEvent] | None = None,
) -> LedgerHead:
    """Decode ``rows`` and check that they continue the chain from ``after`` to the durable head."""
    previous = after.event_hash
    repeats = RepeatedObservations()
    for expected_sequence, row in enumerate(rows, start=after.sequence + 1):
        event = event_from_row(row, repeats=repeats)
        if event.sequence != expected_sequence:
            raise LedgerIntegrityError("assurance ledger sequence is truncated or non-contiguous")
        if event.schema_version != EVENT_SCHEMA_VERSION:
            raise LedgerIntegrityError("assurance ledger event schema is unsupported")
        if event.prev_hash != previous:
            raise LedgerIntegrityError("assurance ledger previous hash is invalid")
        previous = event.event_hash
        if collect is not None:
            collect.append(event)
    actual = LedgerHead(after.sequence + len(rows), previous)
    if actual != durable:
        raise LedgerIntegrityError("assurance ledger head is truncated or stale")
    return actual


def verify(
    conn,
    *,
    collect: list[AssuranceLedgerEvent] | None = None,
) -> LedgerHead:
    """Verify the chain; a proof that replays the events takes them from ``collect``.

    Decoding them is most of a complete read's cost, so it is done once.
    """
    durable = head(conn)
    return _follow(_GENESIS, _rows(conn), durable, collect)


def prove(conn) -> ProvedRows:
    """Verify the chain and keep what lets :func:`reverify` recognise its rows."""
    durable = head(conn)
    rows = _rows(conn)
    return ProvedRows(_follow(_GENESIS, rows, durable), _rows_digest(rows))


def reverify(conn, proved: ProvedRows | None) -> tuple[LedgerHead, list[str]]:
    """Verify the chain again, decoding only rows added since ``proved``; also list every event hash.

    Every stored row is still read, and one changed value in a proved row makes this a complete read.
    """
    durable = head(conn)
    rows = _rows(conn)
    start = _GENESIS
    if proved is not None and _rows_digest(rows[: proved.head.sequence]) == proved.digest:
        start = proved.head
    actual = _follow(start, rows[start.sequence :], durable)
    return actual, [row["event_hash"] for row in rows]
