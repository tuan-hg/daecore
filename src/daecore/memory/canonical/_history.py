"""Historical body validity reconstructed from retained events."""
from __future__ import annotations

from datetime import datetime

from daecore.memory.canonical.errors import (
    MemoryStoreIntegrityError,
)
from daecore.memory.records.schema import (
    parse_time,
)

_HISTORY_BOUNDARY_SQL = """
WITH RECURSIVE lineage(id) AS (
    SELECT ?
    UNION
    SELECT e.record_id FROM lineage l CROSS JOIN events e
      ON json_extract(e.payload, '$.metadata.winner_id') = l.id
     WHERE e.event_type = 'superseded'
    UNION
    SELECT json_extract(e.payload, '$.metadata.winner_id') FROM lineage l CROSS JOIN events e
      ON e.record_id = l.id
     WHERE e.event_type = 'superseded'
       AND json_extract(e.payload, '$.metadata.winner_id') IS NOT NULL
), boundaries(seq) AS (
    SELECT e.rowid FROM lineage l CROSS JOIN events e ON e.record_id = l.id
     WHERE e.event_type IN ('created', 'arrived', 'superseded', 'correction_reverted')
    UNION
    SELECT e.rowid FROM lineage l CROSS JOIN events e
      ON json_extract(e.payload, '$.metadata.winner_id') = l.id
     WHERE e.event_type IN ('superseded', 'correction_reverted')
)
SELECT e.rowid AS sequence, e.record_id AS record_id, e.event_type AS event_type,
       e.created_at AS created_at,
       json_extract(e.payload, '$.metadata.winner_id') AS winner_id,
       json_extract(e.payload, '$.metadata.correction_id') AS correction_id,
       json_extract(e.payload, '$.metadata.replacement_created') AS replacement_created,
       json_extract(e.payload, '$.metadata.winner_activated') AS winner_activated,
       json_type(e.payload, '$.metadata.created_pending_correction') AS pending_creation_type,
       json_extract(e.payload, '$.metadata.continuity_native_records') AS converted_native_count,
       json_extract(e.payload, '$.metadata.current') AS received_current
  FROM boundaries b CROSS JOIN events e ON e.rowid = b.seq
"""
"""The correction graph around one head, then every boundary event on it.

CROSS JOIN keeps each discovered identity outside its indexed event lookup;
the planner must not scan all installation events to find one selected chain.

``winner_id`` is walked in BOTH directions. A reverted merge winner is
pure-retired and no longer points at anything, so a backwards-only walk loses
exactly the version that was current while the merge stood.

Deliberately unordered: a stored instant omits the fraction on a whole second,
so SQL string order puts `...T00:00:00Z` AFTER `...T00:00:00.000001Z`. Order is
decided once the instants are parsed, and having it look decided here would
invite someone to rely on it.
"""


def _versions_known_at(rows, at: datetime) -> set[str]:
    """Record ids whose reconstructed validity covers ``at``.

    Validity is the half-open interval ``[opened, closed)``, so a
    correction's own instant belongs to its winner and never to the record it
    replaced. A correction that AUTHORED its winner owns both ends of that
    winner's interval — it opens at the supersession and closes again if the
    correction is reverted — which is also why a winner minted before a crash
    and committed only on the retry opens when it became visible rather than
    when it was written. A record the new content merely collapsed onto was
    authored by nobody here, so its own interval is left alone.
    """
    authored: dict[str, str] = {}
    for row in rows:
        if (
            row['event_type'] == 'superseded'
            and row['winner_id']
            and (row['replacement_created'] or row['winner_activated'])
        ):
            authored[str(row['correction_id'])] = str(row['winner_id'])
    minted = set(authored.values())
    converted = {str(row['record_id']) for row in rows
                 if row['event_type'] == 'created' and row['converted_native_count'] is not None}
    arrivals = {}
    converted_arrivals = set()
    for row in rows:
        record_id = str(row['record_id'])
        if row['event_type'] == 'arrived':
            converted_arrivals.add(record_id)
            if parse_time(row['created_at']) > at:
                continue
            prior = arrivals.get(record_id)
            if prior is None or row['sequence'] > prior['sequence']:
                arrivals[record_id] = row
    if converted - converted_arrivals:
        raise MemoryStoreIntegrityError('converted memory has no recorded arrival to establish its historical body')
    marks: dict[str, list[tuple[datetime, bool]]] = {}
    for receipt in arrivals.values():
        if type(receipt['received_current']) is not int or receipt['received_current'] not in (0, 1):
            raise MemoryStoreIntegrityError('arrival does not establish the received revision state')

    def mark(record_id: str, row, *, opening: bool) -> None:
        receipt = arrivals.get(record_id)
        if receipt is not None and row['sequence'] <= receipt['sequence']:
            return
        if record_id in converted and receipt is None:
            return
        moment = parse_time(row['created_at'])
        if moment <= at:
            marks.setdefault(record_id, []).append((moment, opening))

    for row in rows:
        record_id, kind = str(row['record_id']), row['event_type']
        winner_id = str(row['winner_id']) if row['winner_id'] else None
        correction_id = str(row['correction_id']) if row['correction_id'] else None
        if kind == 'created':
            pending_creation_type = row['pending_creation_type']
            if pending_creation_type not in (None, 'true', 'false'):
                raise MemoryStoreIntegrityError('creation does not establish the initial visibility state')
            if record_id not in minted and pending_creation_type != 'true':
                mark(record_id, row, opening=True)
        elif kind == 'superseded':
            mark(record_id, row, opening=False)
            if winner_id and authored.get(correction_id) == winner_id:
                mark(winner_id, row, opening=True)
        elif kind == 'correction_reverted':
            mark(record_id, row, opening=True)
            if winner_id and authored.get(correction_id) == winner_id:
                mark(winner_id, row, opening=False)

    for record_id, receipt in arrivals.items():
        moment = parse_time(receipt['created_at'])
        # Receipt is the starting snapshot, not a competing state change.
        # A later appended action at the same instant supersedes that snapshot.
        # Conflicting local actions still require an unambiguous time interval.
        if not any(at >= moment for at, _opening in marks.get(record_id, ())):
            marks.setdefault(record_id, []).append((moment, bool(receipt['received_current'])))

    known = set()
    for record_id, boundaries in marks.items():
        latest = max(moment for moment, _opening in boundaries)
        states = {opening for moment, opening in boundaries if moment == latest}
        if len(states) != 1:
            # Receipt establishes the local period. Opposing local changes
            # at an equal timestamp do not establish a unique time interval.
            raise MemoryStoreIntegrityError('historical boundary order is ambiguous at the recorded timestamp')
        if True in states:
            known.add(record_id)
    return known


def matching_versions(conn, head_id, at):
    'Reconstruct body validity from correction and receipt boundaries, preserving stored order.'
    return _versions_known_at(conn.execute(_HISTORY_BOUNDARY_SQL, (head_id,)).fetchall(), at)

