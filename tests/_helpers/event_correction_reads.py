"""Historical event-backed answers for the storage conversion comparison."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from daecore.memory.policy import canonical_selection_sql
from daecore.memory.records.cancellation import Cancellation
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
from daecore.memory.records.correction_history.operations import Transition
from tests._helpers.earlier_correction_contracts import correction_mode
from tests._helpers.event_correction_occurrence import verify_winner_effects
from tests._helpers.event_correction_operation import CorrectionHistory, transition
from tests._helpers.historical_memory_event import HistoricalEvent as MemoryEvent


def retirement_activity(metadata: Any) -> tuple[str | None, str]:
    """What a retired-target entry shows as activity: the replacement it names, and whether it merged or corrected."""
    metadata = metadata if isinstance(metadata, Mapping) else {}
    winner = metadata.get('winner_id')
    return (winner if isinstance(winner, str) else None,
            'merged' if correction_mode(metadata) == 'merge' else 'corrected')


class EventCancellation(Cancellation):
    """Use the sealed descriptor to read the old winner events after forgetting their header."""

    def winner_effects(self, correction, history, *, winner=None):
        winner_id, incarnation = self._binding.winner_instance(winner)
        if winner_id is None:
            if history:
                raise CorrectionHistoryError('an erased winner cannot own another instance history')
            return []
        return verify_winner_effects(history, correction_id=self.correction_id, winner_id=winner_id,
                                     winner_incarnation_id=incarnation, disposition=self.winner_disposition,
                                     header_id=self.header_id, owned_event_ids=self.owned_event_ids)


@dataclass(frozen=True)
class CorrectionRows:
    rows: tuple[dict[str, Any], ...]
    total: int
    corrections: int
    # A component read's digest of every relationship it holds: a page
    # position stays valid while this is unchanged.
    membership: str | None = None


# The corrections and stored links a read loads. A read of one memory's own
# history starts from the indexes that name it, so ordinary evidence cards never
# touch unrelated correction history.
_OWN_SCOPE = """scoped_corrections(correction_id) AS (
        SELECT json_extract(e.payload,'$.metadata.correction_id') FROM events e WHERE e.record_id=:root
        UNION SELECT json_extract(e.payload,'$.metadata.correction_id')
            FROM durable_reference_index d JOIN events e ON e.event_id=d.owner_id
            WHERE d.target_id=:root AND d.owner_kind='event'
              AND json_extract(e.payload,'$.metadata.winner_id')=:root
        UNION SELECT p.closed_by FROM record_queries p WHERE p.superseded_by=:root
    ),
    scoped_memories(id) AS (
        SELECT :root UNION SELECT p.id FROM record_queries p WHERE p.superseded_by=:root
    ),"""

# A component read widens that scope one link at a time, so its cost follows the
# chain and not the store. ``reached`` only decides what to load, and may hold
# more than the component: it ignores undone corrections, saved copies and
# visibility, which ``relations`` and ``connected`` alone judge. It must never
# hold less, so every way those two join memories has an arm here, each over an
# index that covers every event or record: a missing arm would hide history.
_COMPONENT_SCOPE = """reached(memory, correction) AS MATERIALIZED (
        SELECT :root, NULL
        UNION SELECT NULL, json_extract(e.payload,'$.metadata.correction_id')
            FROM reached r CROSS JOIN events e INDEXED BY idx_events_record_id
                ON e.record_id=r.memory AND e.event_type='superseded'
        UNION SELECT NULL, json_extract(e.payload,'$.metadata.correction_id')
            FROM reached r CROSS JOIN events e INDEXED BY idx_events_winner
                ON e.event_type='superseded' AND json_extract(e.payload,'$.metadata.winner_id')=r.memory
        UNION SELECT e.record_id, NULL
            FROM reached r CROSS JOIN events e INDEXED BY idx_events_correction
                ON json_extract(e.payload,'$.metadata.correction_id')=r.correction AND e.event_type='superseded'
        UNION SELECT json_extract(e.payload,'$.metadata.winner_id'), NULL
            FROM reached r CROSS JOIN events e INDEXED BY idx_events_correction
                ON json_extract(e.payload,'$.metadata.correction_id')=r.correction AND e.event_type='superseded'
        UNION SELECT p.id, NULL FROM reached r CROSS JOIN record_queries p ON p.superseded_by=r.memory
        UNION SELECT p.superseded_by, NULL FROM reached r CROSS JOIN record_queries p ON p.id=r.memory
    ),
    scoped_corrections(correction_id) AS (SELECT correction FROM reached WHERE correction IS NOT NULL),
    scoped_memories(id) AS (SELECT memory FROM reached WHERE memory IS NOT NULL),"""


# The decision a retained correction event records. Events written before the
# mode was stored say it by their merge flag and by whether a winner was named.
_OPERATION_SQL = """COALESCE(json_extract(e.payload,'$.metadata.mode'),
                    CASE WHEN json_extract(e.payload,'$.metadata.merge') THEN 'merge'
                         WHEN json_type(e.payload,'$.metadata.winner_id')='null'
                              AND COALESCE(json_extract(e.payload,'$.metadata.winner_erased'),0)<>1 THEN 'retire'
                         ELSE 'replace' END)"""
# The oldest events record neither a mode, a merge nor a winner field: they
# state no decision. Lineage still reads one as a replacement whose winner is
# not named; a retirement must not, because nothing says there was a winner.
_UNDECIDED_SQL = """(json_extract(e.payload,'$.metadata.mode') IS NULL
                     AND COALESCE(json_extract(e.payload,'$.metadata.merge'),0)=0
                     AND json_type(e.payload,'$.metadata.winner_id') IS NULL)"""

# How a retired record ended, by the decision that closed it.
_RETIREMENTS = {'replace': 'replaced', 'merge': 'merged', 'retire': 'retired_outright'}
RETIREMENT_KINDS = (*_RETIREMENTS.values(), 'unknown')


def retirement_sql(*, database: str = 'main') -> str:
    """How the retired record of projection row ``r`` ended, as one SQL value.

    The retained closing decision names it, never a surviving successor: the
    correction that closed the memory and was not undone. A retirement no
    retained decision explains is ``unknown``. Only owned memory is retired:
    an import its source withdrew is deleted.
    """
    if database not in ('main', 'canonical_memory'):
        raise ValueError('unknown canonical memory database')
    named = ' '.join(f"WHEN '{operation}' THEN '{kind}'" for operation, kind in _RETIREMENTS.items())
    correction = "json_extract(e.payload,'$.metadata.correction_id')"
    return f"""COALESCE((SELECT CASE WHEN {_UNDECIDED_SQL} THEN NULL ELSE CASE {_OPERATION_SQL} {named} END END
            FROM {database}.events e INDEXED BY idx_events_record_id
            WHERE e.record_id=r.id AND e.event_type='superseded'
              AND ({correction}=r.closed_by
                   OR r.closed_by IS NULL AND json_extract(e.payload,'$.created_at')=r.invalid_at)
              AND (json_extract(e.payload,'$.metadata.snapshot.incarnation_id') IS NULL
                   OR r.incarnation_id=json_extract(e.payload,'$.metadata.snapshot.incarnation_id'))
              AND NOT EXISTS (SELECT 1 FROM {database}.events undo
                  WHERE json_extract(undo.payload,'$.metadata.correction_id')={correction}
                    AND undo.event_type='correction_reverted')
            ORDER BY e.rowid DESC LIMIT 1), 'unknown')"""


def _relations_sql(*, component: bool) -> str:
    """The retained relationships around ``:root``, ending in ``selected``.

    Ordinary cues query only corrections touching the named record. Explicit
    lineage follows the connected component, including merge branches and
    successive decisions that reuse a content ID. UNION terminates revisits;
    neither timestamps nor a linear predecessor list establish that graph.
    """
    visible, _ = canonical_selection_sql({})
    common = f"""WITH RECURSIVE
        {_COMPONENT_SCOPE if component else _OWN_SCOPE}
        visible AS NOT MATERIALIZED (
            SELECT r.rowid,r.id,r.incarnation_id,r.superseded_by,r.successor_incarnation_id,r.closed_by,r.invalid_at
            FROM record_queries r WHERE {visible}
        ),
        -- Held once: every stored link checks these, so rereading them would cost the square.
        event_relations AS MATERIALIZED (
            SELECT e.rowid AS position,e.record_id AS predecessor,
                json_extract(e.payload,'$.metadata.correction_id') AS correction_id,
                {_OPERATION_SQL} AS operation,
                json_extract(e.payload,'$.created_at') AS at,e.reason AS reason,
                w.id AS replacement,
                route.id AS current_replacement,
                CASE WHEN json_extract(e.payload,'$.metadata.winner_id') IS NOT NULL AND w.id IS NULL
                          OR json_extract(e.payload,'$.metadata.winner_erased')=1 THEN 1 ELSE 0 END AS unavailable
            FROM scoped_corrections selected_correction CROSS JOIN events e INDEXED BY idx_events_correction
            JOIN visible p ON p.id=e.record_id
            LEFT JOIN visible w ON w.id=json_extract(e.payload,'$.metadata.winner_id')
                AND w.incarnation_id=COALESCE(json_extract(e.payload,'$.metadata.winner_incarnation_id'),
                    CASE WHEN (p.closed_by=json_extract(e.payload,'$.metadata.correction_id')
                               OR p.closed_by IS NULL AND p.invalid_at=json_extract(e.payload,'$.created_at'))
                              AND p.superseded_by=w.id THEN p.successor_incarnation_id END,
                    w.incarnation_id)
            LEFT JOIN visible route ON p.superseded_by=route.id AND p.successor_incarnation_id=route.incarnation_id
                AND p.closed_by=json_extract(e.payload,'$.metadata.correction_id')
                AND p.invalid_at=json_extract(e.payload,'$.created_at')
            WHERE e.event_type='superseded'
                AND json_extract(e.payload,'$.metadata.correction_id')=selected_correction.correction_id
                AND (json_extract(e.payload,'$.metadata.snapshot.incarnation_id') IS NULL
                     OR p.incarnation_id=json_extract(e.payload,'$.metadata.snapshot.incarnation_id'))
                AND NOT EXISTS (SELECT 1 FROM events undo
                    WHERE json_extract(undo.payload,'$.metadata.correction_id')=
                          json_extract(e.payload,'$.metadata.correction_id')
                    AND undo.event_type='correction_reverted')
        ), raw_relations AS MATERIALIZED (
            SELECT * FROM event_relations
            UNION ALL
            SELECT -p.rowid,p.id,NULL,NULL,NULL,NULL,NULL,w.id,1
            FROM scoped_memories scoped CROSS JOIN visible p ON p.id=scoped.id
            JOIN visible w ON p.superseded_by=w.id AND p.successor_incarnation_id=w.incarnation_id
            WHERE NOT EXISTS (SELECT 1 FROM event_relations e WHERE e.predecessor=p.id AND e.current_replacement=w.id)
        ), relations AS MATERIALIZED (
            SELECT *,COALESCE(replacement,current_replacement) AS link_winner FROM raw_relations
        )
    """
    if component:
        common += """, connected(id) AS (
            SELECT :root UNION SELECT r.replacement FROM relations r JOIN connected c ON r.predecessor=c.id
                WHERE r.replacement IS NOT NULL
            UNION SELECT r.predecessor FROM relations r JOIN connected c ON r.replacement=c.id
            UNION SELECT r.current_replacement FROM relations r JOIN connected c ON r.predecessor=c.id
                WHERE r.current_replacement IS NOT NULL
            UNION SELECT r.predecessor FROM relations r JOIN connected c ON r.current_replacement=c.id
            UNION SELECT peer.predecessor FROM relations r JOIN connected c ON r.predecessor=c.id
                JOIN relations peer ON peer.correction_id=r.correction_id
        ), selected AS (SELECT * FROM relations WHERE predecessor IN connected OR replacement IN connected
                        OR current_replacement IN connected)
        """
    else:
        # Candidate discovery can find an old reference to this content ID.
        # Only the instance-checked endpoints above establish membership.
        common += """, selected AS (SELECT * FROM relations WHERE correction_id IN (
            SELECT correction_id FROM relations WHERE predecessor=:root OR replacement=:root OR current_replacement=:root)
            OR (correction_id IS NULL AND (predecessor=:root OR current_replacement=:root)))"""
    return common


def correction_rows(conn, reference: str, *, after: int = 0, limit: int = 32,
                    component: bool = False, newest: bool = False) -> CorrectionRows:
    """Page retained relationships, with counts from this same read transaction."""
    if type(after) is not int or after.bit_length() > 63 or type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError('invalid correction relationship page')
    common = _relations_sql(component=component)
    parameters = {'root': reference, 'after': after, 'limit': limit}
    membership = (",group_concat(json_array(position,predecessor,correction_id,operation,at,reason,"
                  "replacement,current_replacement,unavailable),char(10) ORDER BY position)" if component else '')
    counts = conn.execute(common + f' SELECT COUNT(*),COUNT(DISTINCT correction_id){membership} FROM selected',
                          parameters).fetchone()
    order, comparison = ('DESC', '<') if newest else ('ASC', '>')
    resume = f' WHERE position{comparison}:after' if after else ''
    rows = conn.execute(common + f' SELECT * FROM selected{resume} ORDER BY position {order} LIMIT :limit',
                        parameters).fetchall()
    digest = hashlib.sha256((counts[2] or '').encode('utf-8')).hexdigest() if component else None
    return CorrectionRows(tuple(dict(row) for row in rows), int(counts[0]), int(counts[1]), digest)


def replaced_memories(conn, reference: str) -> tuple[str, ...]:
    """The memories retained history shows this one replacing, by id."""
    rows = conn.execute(_relations_sql(component=False) + ' SELECT DISTINCT predecessor FROM selected '
                        'WHERE replacement=:root OR current_replacement=:root ORDER BY predecessor',
                        {'root': reference}).fetchall()
    return tuple(str(row[0]) for row in rows)


def replacement_relationship(conn, reference: str):
    """The root's closing relationship, independent of a summary page limit."""
    row = conn.execute(_relations_sql(component=False) + """
        SELECT selected.* FROM selected JOIN record_queries root ON root.id=:root
        WHERE predecessor=:root AND link_winner IS NOT NULL
              AND (correction_id=root.closed_by OR correction_id IS NULL
              OR root.closed_by IS NULL AND at=root.invalid_at)
        ORDER BY position DESC LIMIT 1
    """, {'root': reference}).fetchone()
    return dict(row) if row is not None else None


def replacement_component(conn, reference: str) -> tuple[str, ...]:
    """Only members joined by visible replacement links, not hidden merge peers."""
    rows = conn.execute(_relations_sql(component=True) + """,
        visible_component(id) AS (
            SELECT :root
            UNION SELECT r.link_winner FROM relations r JOIN visible_component c ON r.predecessor=c.id
                WHERE r.link_winner IS NOT NULL
            UNION SELECT r.predecessor FROM relations r JOIN visible_component c ON r.link_winner=c.id
        ) SELECT id FROM visible_component ORDER BY id
    """, {'root': reference}).fetchall()
    return tuple(str(row[0]) for row in rows)


def correction_chain(conn, reference: str) -> tuple[str, ...]:
    """Every other retained memory lineage connects to ``reference``, by id."""
    rows = conn.execute(_relations_sql(component=True) + ' SELECT id FROM connected WHERE id<>:root ORDER BY id',
                        {'root': reference}).fetchall()
    return tuple(str(row[0]) for row in rows)


def matching_correction_ids(conn, prefix: str, *, limit: int) -> list[str]:
    """Correction ids matching a prefix among visible owned history.

    Match in the event index, excluding held or erased subjects before
    deduplication and the limit. A merge's events name one correction,
    and an undone one can keep its undo alone, on its replacement.
    No event bodies need decoding to resolve a reference.
    """
    eligible, parameters = canonical_selection_sql({})
    upper = prefix[:-1] + chr(ord(prefix[-1]) + 1)
    # Keep this a correction-id range lookup. An event-type index would
    # scan unrelated corrections before applying the prefix and limit.
    return [str(row[0]) for row in conn.execute(
        "SELECT DISTINCT json_extract(payload, '$.metadata.correction_id') AS correction_id "
        "FROM events INDEXED BY idx_events_correction "
        "WHERE json_extract(payload, '$.metadata.correction_id') >= ? "
        "AND json_extract(payload, '$.metadata.correction_id') < ? AND event_type IN (?, ?, ?) "
        f'AND EXISTS (SELECT 1 FROM record_queries r WHERE r.id = events.record_id AND {eligible}) '
        'ORDER BY correction_id LIMIT ?',
        (prefix, upper, MemoryEventType.SUPERSEDED.value, MemoryEventType.CANCELED_CORRECTION.value,
         MemoryEventType.CORRECTION_REVERTED.value, *parameters, limit),
    )]


def correction_events(conn, correction_id: str) -> list[MemoryEvent]:
    """The operation's applied, canceled and undo facts, in append order.

    Keep every participant here, including a held merge target: the undo
    must refuse the whole operation if any target cannot be restored.
    """
    rows = conn.execute(
        "SELECT payload FROM events WHERE json_extract(payload, '$.metadata.correction_id') = ? "
        'AND event_type IN (?, ?, ?) ORDER BY rowid',
        (correction_id, MemoryEventType.SUPERSEDED.value, MemoryEventType.CANCELED_CORRECTION.value,
         MemoryEventType.CORRECTION_REVERTED.value),
    )
    return [MemoryEvent.from_dict(json.loads(row[0])) for row in rows]


def correction_history(conn, correction_id: str) -> CorrectionHistory:
    """One correction's retained history, for typed questions about it."""
    return CorrectionHistory(correction_id, correction_events(conn, correction_id))


def correction_dependents(conn, correction_id: str, winner_id: str) -> list[str]:
    """Active later corrections that retire or reuse this correction's winner, by id.

    Follow indexed references, including winner-side references on another
    target's event. Append order distinguishes corrections even at equal
    timestamps. Unrelated history and already reverted operations stay out.
    """
    rows = conn.execute(
        'SELECT DISTINCT e.payload FROM durable_reference_index r JOIN events e ON e.event_id=r.owner_id '
        "WHERE r.target_id=? AND r.owner_kind='event' AND e.event_type=? "
        "AND (e.record_id=? OR json_extract(e.payload, '$.metadata.winner_id')=?) "
        'AND e.rowid > (SELECT MAX(rowid) FROM events '
        "WHERE json_extract(payload, '$.metadata.correction_id')=?) "
        'AND NOT EXISTS (SELECT 1 FROM events undo '
        "WHERE json_extract(undo.payload, '$.metadata.correction_id')="
        "json_extract(e.payload, '$.metadata.correction_id') AND undo.event_type=?) "
        'ORDER BY e.rowid',
        (winner_id, MemoryEventType.SUPERSEDED.value, winner_id, winner_id, correction_id,
         MemoryEventType.CORRECTION_REVERTED.value),
    )
    return [MemoryEvent.from_dict(json.loads(row[0])).metadata['correction_id'] for row in rows]


def subject_events_after_correction(conn, record_id: str, correction_id: str, *,
                                    applied_only: bool = False) -> list[MemoryEvent]:
    """A memory's later history after a correction's last entry, in append order, including equal-clock writes.

    With ``applied_only`` the boundary is the correction's last retired-target entry instead.
    """
    phase = " AND event_type='superseded'" if applied_only else ''
    rows = conn.execute(
        'SELECT payload FROM events WHERE record_id=? AND rowid > '
        "(SELECT MAX(rowid) FROM events WHERE json_extract(payload,'$.metadata.correction_id')=?"
        + phase + ') ORDER BY rowid',
        (record_id, correction_id),
    )
    return [MemoryEvent.from_dict(json.loads(row[0])) for row in rows]


def canceled_correction_ids(conn) -> list[str]:
    """Every correction that was undone, the only ones whose effects an undo proof passes over."""
    return [str(row[0]) for row in conn.execute(
        "SELECT DISTINCT json_extract(payload, '$.metadata.correction_id') FROM events "
        'WHERE event_type IN (?, ?) ORDER BY 1',
        (MemoryEventType.CORRECTION_REVERTED.value, MemoryEventType.CANCELED_CORRECTION.value),
    ) if row[0] is not None]


def closing_transition(conn, record_id: str, correction_id: str) -> Transition | None:
    """The unique indexed step that retired this memory; missing or ambiguous history proves none."""
    rows = conn.execute(
        "SELECT payload FROM events WHERE record_id=? AND event_type='superseded' "
        "AND json_extract(payload, '$.metadata.correction_id')=? LIMIT 2",
        (record_id, correction_id),
    ).fetchall()
    return transition(MemoryEvent.from_dict(json.loads(rows[0][0]))) if len(rows) == 1 else None


def closing_event_id(conn, record_id: str, correction_id: str, at: str) -> str | None:
    """The newest retained entry that retired this memory in this correction at ``at``."""
    row = conn.execute(
        "SELECT event_id FROM events WHERE record_id=? AND event_type='superseded' "
        "AND json_extract(payload, '$.metadata.correction_id')=? AND created_at=? ORDER BY rowid DESC LIMIT 1",
        (record_id, correction_id, at),
    ).fetchone()
    return str(row['event_id']) if row is not None else None


def latest_transition(conn, record_id: str, *, after: int = 0) -> Transition | None:
    """Last correction, inverse or adoption touching a record, by append order, with its position.

    The subject index covers a record's own transitions. The reference index
    covers a reused winner or a readoption terminal without duplicating the
    event's subject inside its metadata. Both candidates use one snapshot.
    """
    event_types = (MemoryEventType.SUPERSEDED.value, MemoryEventType.CORRECTION_REVERTED.value,
                   MemoryEventType.READOPTED.value)
    steps = ("e.event_type IN (?, ?, ?) AND (e.event_type='readopted' "
             "OR json_extract(e.payload, '$.metadata.correction_id') IS NOT NULL)")
    row = conn.execute(
        'WITH subject AS (SELECT e.rowid AS position, e.payload FROM events e '
        f'WHERE e.record_id=? AND {steps} AND e.rowid>? ORDER BY e.rowid DESC LIMIT 1), '
        'related AS (SELECT e.rowid AS position, e.payload FROM durable_reference_index r '
        'JOIN events e ON e.event_id=r.owner_id '
        f"WHERE r.target_id=? AND r.owner_kind='event' AND {steps} "
        "AND (json_extract(e.payload, '$.metadata.winner_id')=? "
        "OR (e.event_type='readopted' AND json_extract(e.payload, '$.metadata.path[#-1].id')=?)) "
        'AND e.rowid>? ORDER BY e.rowid DESC LIMIT 1) '
        'SELECT position,payload FROM (SELECT * FROM subject UNION ALL SELECT * FROM related) '
        'ORDER BY position DESC LIMIT 1',
        (record_id, *event_types, after, record_id, *event_types, record_id, record_id, after),
    ).fetchone()
    return transition(MemoryEvent.from_dict(json.loads(row[1])), int(row[0])) if row is not None else None


def named_as_winner_sql(*, database: str, record: str) -> str:
    """SQL that holds when some retained correction entry names ``record``'s memory as its replacement."""
    prefix = f'{database}.' if database else ''
    return (f'EXISTS (SELECT 1 FROM {prefix}events e '
            f"WHERE e.event_type='superseded' AND json_extract(e.payload, '$.metadata.winner_id')={record}.id)")


def closing_entry_rowid_sql(record: str) -> str:
    """SQL for the position of the newest entry in which the correction now closing ``record`` retired it."""
    return ('(SELECT retained.rowid FROM events retained '
            f"WHERE json_extract(retained.payload, '$.metadata.correction_id')={record}.closed_by "
            f"AND retained.event_type='superseded' AND retained.record_id={record}.id "
            'ORDER BY retained.rowid DESC LIMIT 1)')
