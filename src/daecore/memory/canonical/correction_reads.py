"""Body-free correction relationships read from one canonical snapshot.

Each row is one retained predecessor's participation in a correction. The
caller may group rows, but never borrow a reason or time from another event.
Canceled operations and unavailable instances do not enter the relation.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from daecore.memory.policy import canonical_selection_sql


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
                json_extract(e.payload,'$.metadata.reason_citations') AS reason_citations,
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
            SELECT -p.rowid,p.id,NULL,NULL,NULL,NULL,NULL,NULL,w.id,1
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
    membership = (",group_concat(json_array(position,predecessor,correction_id,operation,at,reason,reason_citations,"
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
