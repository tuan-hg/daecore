"""Completed-response history, deduplication and final-link removal."""
from __future__ import annotations

import json
from typing import Any

from daecore.memory.canonical import _rows
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.lifecycle import OUTCOME_COMMITTED, OUTCOME_DUPLICATE

# Everything an occurrence may store. Its payload is saved whole, so a field
# outside this set, query text above all, is refused rather than kept.
OCCURRENCE_FIELDS = frozenset({
    'schema_version', 'occurrence_id', 'created_at', 'focus', 'requester', 'retrieval_identity',
})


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


def record(conn, *, response_id, committed_at, occurrence, links, records, events):
    'Record one completed response once, together with its qualifying memory effects.'
    unexpected = sorted(set(occurrence) - OCCURRENCE_FIELDS)
    if unexpected:
        raise ValueError(
            'a query occurrence stores no query text or other unlisted field: '
            + ', '.join(unexpected)
        )
    already = conn.execute(
        'SELECT 1 FROM response_writes WHERE response_id = ?',
        (response_id,),
    ).fetchone()
    if already is not None:
        return OUTCOME_DUPLICATE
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
    if links:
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
            'final_rank, score_kind, lifecycle_credit'
            ') VALUES (?,?,?,?,?,?,?)',
            [
                (
                    str(occurrence['occurrence_id']),
                    str(link['memory_id']),
                    link.get('revision_identity'),
                    str(link['kind']),
                    int(link['final_rank']),
                    link.get('score_kind'),
                    int(bool(link.get('lifecycle_credit'))),
                )
                for link in links
            ],
        )
    for record in records:
        _rows.upsert_record(conn, record, lifecycle_only=True)
    if any(event.event_type is not MemoryEventType.RETURNED for event in events):
        raise ValueError('return credit can only record delivery events')
    _rows.insert_events(conn, events)
    return OUTCOME_COMMITTED


def query_occurrences_for_record(conn, record_id, *, limit=50):
    'Retained delivered-query occurrences naming ``record_id``, newest first.'
    rows = conn.execute(
        'SELECT o.payload AS payload, l.final_rank AS final_rank, '
        'l.score_kind AS score_kind, l.lifecycle_credit AS lifecycle_credit '
        'FROM query_result_links l '
        'JOIN query_occurrences o ON o.occurrence_id = l.occurrence_id '
        'WHERE l.memory_id = ? '
        'ORDER BY o.created_at DESC, l.link_id DESC LIMIT ?',
        (record_id, max(0, int(limit))),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        occurrence = json.loads(row['payload'])
        out.append({
            'occurrence_id': occurrence.get('occurrence_id'),
            'focus': occurrence.get('focus'),
            'created_at': occurrence.get('created_at'),
            'requester': occurrence.get('requester'),
            'retrieval_identity': occurrence.get('retrieval_identity'),
            'final_rank': int(row['final_rank']),
            'score_kind': row['score_kind'],
            'lifecycle_credit': bool(row['lifecycle_credit']),
        })
    return out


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
            'lifecycle_credit': bool(link['lifecycle_credit']),
        }
        for link in conn.execute(
            'SELECT memory_id, kind, final_rank, score_kind, '
            'lifecycle_credit FROM query_result_links '
            'WHERE occurrence_id = ? ORDER BY final_rank ASC',
            (occurrence_id,),
        ).fetchall()
    ]
    return occurrence

