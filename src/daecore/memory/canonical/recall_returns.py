"""Recall returns for saved memories, derived from completed delivery records."""
from __future__ import annotations

from collections.abc import Iterable
from typing import TypedDict

from daecore.memory.canonical.query_projection import padded_time_sql
from daecore.time_utils import format_time, parse_time


class RecallReturnFacts(TypedDict, total=False):
    """Shown together for a saved memory, including one with no returns."""

    last_returned_by_recall: str | None
    times_returned_by_recall: int
    distinct_returns: int


def replies_sql(*, database: str = 'main', memory_ids_sql: str) -> str:
    """One row per saved memory and first-page reply, restricted to the caller's selected IDs.

    memory_ids_sql is a trusted SQL selection or parameter list. Its caller owns visibility.
    """
    if database not in ('main', 'canonical_memory'):
        raise ValueError('unknown canonical database')
    return (
        f'SELECT l.memory_id, o.occurrence_id, {padded_time_sql("o.created_at")} AS returned_at, '
        f'o.requester, SUM(l.counted) AS distinct_returns FROM {database}.query_result_links l '
        f'JOIN {database}.query_occurrences o USING(occurrence_id) '
        f"WHERE l.kind='owned_memory' AND l.final_rank BETWEEN 1 AND 20 AND l.memory_id IN ({memory_ids_sql}) "
        'GROUP BY l.memory_id, o.occurrence_id'
    )


def facts_sql(*, database: str = 'main', memory_ids_sql: str) -> str:
    """One row per selected memory with returns. A missing row means no returns."""
    replies = replies_sql(database=database, memory_ids_sql=memory_ids_sql)
    return (
        'SELECT memory_id, MAX(returned_at) AS last_returned_by_recall, COUNT(*) AS times_returned_by_recall, '
        f'SUM(distinct_returns) AS distinct_returns FROM ({replies}) GROUP BY memory_id'
    )


def read(conn, memory_ids: Iterable[str]) -> dict[str, RecallReturnFacts]:
    """Read a batch of admitted IDs. Imported memory has no recall facts."""
    ids = list(dict.fromkeys(identity for identity in memory_ids if identity.startswith('mem_')))
    facts: dict[str, RecallReturnFacts] = {
        identity: {'last_returned_by_recall': None, 'times_returned_by_recall': 0, 'distinct_returns': 0}
        for identity in ids
    }
    for start in range(0, len(ids), 400):
        batch = ids[start:start + 400]
        query = facts_sql(memory_ids_sql=','.join('?' for _ in batch))
        for identity, latest, times, distinct in conn.execute(query, batch):
            facts[identity] = {'last_returned_by_recall': format_time(parse_time(latest)),
                               'times_returned_by_recall': times, 'distinct_returns': distinct}
    return facts


def delivery_revision(conn, memory_id: str | None = None) -> tuple[int, int]:
    """What a read of delivery records depends on: an insert (a backdated reply too) moves the first number and a
    removal the second. With ``memory_id``, only that memory's links count, so its history pages are not disturbed
    by replies about other memories."""
    if memory_id is not None:
        row = conn.execute('SELECT coalesce(max(link_id), 0), count(*) FROM query_result_links WHERE memory_id = ?',
                           (memory_id,)).fetchone()
    else:
        row = conn.execute(
            "SELECT coalesce((SELECT seq FROM sqlite_sequence WHERE name='query_result_links'),0), "
            '(SELECT count(*) FROM query_result_links)'
        ).fetchone()
    return row[0], row[1]
