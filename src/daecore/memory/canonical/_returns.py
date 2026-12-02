"""Completed-response history, distinct recall returns, deduplication and final-link removal."""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

from daecore.memory.canonical.query_projection import padded_time_sql
from daecore.time_utils import format_time

# Everything an occurrence may store. Its payload is saved whole, so a field
# outside this set, query text above all, is refused rather than kept.
OCCURRENCE_FIELDS = frozenset({
    'schema_version', 'occurrence_id', 'created_at', 'focus', 'requester', 'retrieval_identity',
})
# A result counts as a distinct return only at these ranks, and only this long
# after the memory's previous distinct return.
DISTINCT_RANK_MAX = 10
DISTINCT_RETURN_GAP = timedelta(hours=24)
# The database produces these outcomes; the transport recorder reports them.
OUTCOME_COMMITTED = 'committed'
OUTCOME_DUPLICATE = 'duplicate'


def remove_links(conn, *, memory_ids=None):
    'Delete exact result links and only the occurrences their removal orphans.'
    ordered = tuple(dict.fromkeys(str(value) for value in memory_ids or ()))
    if not ordered:
        return

    affected_occurrences: set[str] = set()
    # Stay below conservative SQLite bind limits while keeping every probe
    # index-local.  A bulk removal may contain many records, but it never
    # turns into a scan of unrelated query history.
    for offset in range(0, len(ordered), 400):
        batch = ordered[offset:offset + 400]
        placeholders = ','.join('?' for _ in batch)
        affected_occurrences.update(
            str(row['occurrence_id'])
            for row in conn.execute(
                'SELECT DISTINCT occurrence_id FROM query_result_links '
                f'WHERE memory_id IN ({placeholders})',
                batch,
            ).fetchall()
        )
        conn.execute(
            'DELETE FROM query_result_links '
            f'WHERE memory_id IN ({placeholders})',
            batch,
        )

    ordered_occurrences = sorted(affected_occurrences)
    for offset in range(0, len(ordered_occurrences), 400):
        batch = ordered_occurrences[offset:offset + 400]
        placeholders = ','.join('?' for _ in batch)
        conn.execute(
            'DELETE FROM query_occurrences '
            f'WHERE occurrence_id IN ({placeholders}) '
            'AND NOT EXISTS ('
            'SELECT 1 FROM query_result_links '
            'WHERE query_result_links.occurrence_id = '
            'query_occurrences.occurrence_id'
            ')',
            batch,
        )


def record(conn, *, response_id, committed_at, occurrence, links):
    """Record one completed reply once, marking each result that is a distinct return.

    Returns the outcome and the ids of the memories counted. Called inside the
    writer's transaction, so the latest distinct return it reads cannot change
    before its own links are written.
    """
    unexpected = sorted(set(occurrence) - OCCURRENCE_FIELDS)
    if unexpected:
        raise ValueError(
            'a query occurrence stores no query text or other unlisted field: '
            + ', '.join(unexpected)
        )
    if not isinstance(response_id, str) or not response_id.strip():
        raise ValueError('a recorded recall reply needs its response id')
    if any(link.get('kind') == 'owned_memory' and type(link.get('selection_confident')) is not bool
           for link in links):
        raise ValueError('a delivered memory result needs selection_confident set to True or False')
    delivered_at = _delivery_time(occurrence.get('created_at'))
    already = conn.execute(
        'SELECT 1 FROM response_writes WHERE response_id = ?',
        (response_id,),
    ).fetchone()
    if already is not None:
        return OUTCOME_DUPLICATE, []
    conn.execute(
        'INSERT INTO response_writes(response_id, committed_at) '
        'VALUES (?, ?)',
        (response_id, committed_at),
    )
    # A response can finish after every selected row was withdrawn.
    # Its response id still commits so a replay
    # is a duplicate, but no link means there is no retained query
    # occurrence to create. This preserves the final-link invariant at
    # the same transaction boundary as ordinary response recording.
    if not links:
        return OUTCOME_COMMITTED, []
    # The column, the saved payload and the gap all use the one spelling.
    occurrence = {**occurrence, 'created_at': format_time(delivered_at)}
    counted = _distinct_returns(conn, links, delivered_at=delivered_at)
    conn.execute(
        'INSERT INTO query_occurrences ('
        'occurrence_id, focus, created_at, requester, '
        'retrieval_identity, response_id, schema_version, payload'
        ') VALUES (?,?,?,?,?,?,?,?)',
        (
            str(occurrence['occurrence_id']),
            occurrence.get('focus'),
            str(occurrence['created_at']),
            occurrence.get('requester'),
            occurrence.get('retrieval_identity'),
            response_id,
            int(occurrence['schema_version']),
            json.dumps(occurrence, sort_keys=True),
        ),
    )
    conn.executemany(
        'INSERT INTO query_result_links ('
        'occurrence_id, memory_id, revision_identity, kind, '
        'final_rank, score_kind, counted'
        ') VALUES (?,?,?,?,?,?,?)',
        [
            (
                str(occurrence['occurrence_id']),
                str(link['memory_id']),
                link.get('revision_identity'),
                str(link['kind']),
                int(link['final_rank']),
                link.get('score_kind'),
                int(counted.get(str(link['memory_id'])) == int(link['final_rank'])),
            )
            for link in links
        ],
    )
    return OUTCOME_COMMITTED, list(counted)


def _delivery_time(value: object) -> datetime:
    """The reply's time, refused unless it is a readable time with its zone.

    It is stored as one UTC spelling, because the padded time order the gap
    reads compares only that spelling correctly.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError('a recorded recall reply needs its delivery time')
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError as exc:
        raise ValueError(f'a recorded recall reply has an unreadable delivery time: {value!r}') from exc
    if parsed.tzinfo is None:
        raise ValueError(f'a recorded recall reply needs a delivery time with its zone: {value!r}')
    return parsed


def _distinct_returns(conn, links, *, delivered_at: datetime) -> dict[str, int]:
    """The memories this reply counts as distinct returns, each with the rank that counts.

    A result counts when the selector marked it confident, at rank 1 to
    ``DISTINCT_RANK_MAX``, and it names the current wording of a saved memory
    that is still current, at least ``DISTINCT_RETURN_GAP`` after that memory's
    latest distinct return. A memory counts once per reply, at the first rank
    that meets all of these; the links arrive in rank order.
    """
    candidates = [
        link for link in links
        if link.get('kind') == 'owned_memory' and link['selection_confident']
        and 1 <= link['final_rank'] <= DISTINCT_RANK_MAX and link.get('revision_identity')
    ]
    if not candidates:
        return {}
    ids = list(dict.fromkeys(str(link['memory_id']) for link in candidates))
    placeholders = ','.join('?' for _ in ids)
    current = {
        row['id']: (row['incarnation_id'], row['correction_revision_identity'])
        for row in conn.execute(
            'SELECT id, incarnation_id, correction_revision_identity FROM records '
            f"WHERE id IN ({placeholders}) AND origin = 'authored' AND invalid_at IS NULL "
            'AND superseded_by IS NULL AND pending_winner_for IS NULL',
            ids,
        )
    }
    # The partial index on counted links keeps this read to the memory's
    # distinct returns, however many uncounted returns it has.
    latest = {
        row['memory_id']: row['latest']
        for row in conn.execute(
            f'SELECT l.memory_id AS memory_id, MAX({padded_time_sql("o.created_at")}) AS latest '
            'FROM query_result_links l JOIN query_occurrences o ON o.occurrence_id = l.occurrence_id '
            f'WHERE l.counted = 1 AND l.memory_id IN ({placeholders}) GROUP BY l.memory_id',
            ids,
        )
    }
    counted: dict[str, int] = {}
    decided: set[str] = set()
    for link in candidates:
        memory_id = str(link['memory_id'])
        if memory_id in decided or current.get(memory_id) != (link.get('incarnation_id'), link['revision_identity']):
            continue
        decided.add(memory_id)
        previous = latest.get(memory_id)
        if previous is None or delivered_at - datetime.fromisoformat(previous.replace('Z', '+00:00')) >= DISTINCT_RETURN_GAP:
            counted[memory_id] = int(link['final_rank'])
    return counted


def delivery_page(conn, record_id, *, limit, after):
    """Page every retained link by delivery time and its unique ID, newest first."""
    if limit < 1:
        raise ValueError('a delivery page needs a positive limit')
    time_key = padded_time_sql('o.created_at')
    boundary = f'AND ({time_key}, l.link_id) < (?, ?) ' if after is not None else ''
    rows = conn.execute(
        f'SELECT {time_key} AS time_key, l.link_id, o.payload AS payload, l.final_rank AS final_rank, '
        'l.score_kind AS score_kind, l.counted AS counted '
        'FROM query_result_links l '
        'JOIN query_occurrences o ON o.occurrence_id = l.occurrence_id '
        f'WHERE l.memory_id = ? {boundary}ORDER BY time_key DESC, l.link_id DESC LIMIT ?',
        (record_id, *(after or ()), limit + 1),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows[:limit]:
        occurrence = json.loads(row['payload'])
        out.append({
            'occurrence_id': occurrence.get('occurrence_id'),
            'focus': occurrence.get('focus'),
            'created_at': occurrence.get('created_at'),
            'requester': occurrence.get('requester'),
            'retrieval_identity': occurrence.get('retrieval_identity'),
            'final_rank': int(row['final_rank']),
            'score_kind': row['score_kind'],
            'counted': bool(row['counted']),
        })
    following = (rows[limit - 1]['time_key'], rows[limit - 1]['link_id']) if len(rows) > limit else None
    return out, following


def query_occurrence_count_for_record(conn, record_id):
    'Exact retained delivered-query count naming ``record_id``.'
    row = conn.execute(
        'SELECT COUNT(*) FROM query_result_links WHERE memory_id = ?',
        (record_id,),
    ).fetchone()
    return int(row[0]) if row is not None else 0


def query_occurrence(conn, occurrence_id):
    'One occurrence with its retained result links, or None.'
    row = conn.execute(
        'SELECT payload FROM query_occurrences WHERE occurrence_id = ?',
        (occurrence_id,),
    ).fetchone()
    if row is None:
        return None
    occurrence = json.loads(row['payload'])
    occurrence['links'] = [
        {
            'memory_id': str(link['memory_id']),
            'kind': str(link['kind']),
            'final_rank': int(link['final_rank']),
            'score_kind': link['score_kind'],
            'counted': bool(link['counted']),
        }
        for link in conn.execute(
            'SELECT memory_id, kind, final_rank, score_kind, '
            'counted FROM query_result_links '
            'WHERE occurrence_id = ? ORDER BY final_rank ASC',
            (occurrence_id,),
        ).fetchall()
    ]
    return occurrence
