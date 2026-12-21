"""Recall returns for saved memories, derived from completed delivery records."""
from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import NotRequired, TypedDict

from daecore.memory.canonical.query_projection import padded_time_sql
from daecore.time_utils import format_time, parse_time, sortable_time

# A CLI correction records 'operator' on new wording. CLI search records 'cli' on the reply.
_COMMAND_LINE = ('operator', 'cli')


class RecallReturnCounts(TypedDict, total=False):
    times_returned_by_recall: int
    distinct_returns: int


class RecallReturnFacts(RecallReturnCounts, total=False):
    """Shown together for a saved memory, including one with no recall returns."""

    last_returned_by_recall: str | None


class SharedMemoryCounts(TypedDict):
    # Over the same 30 days: memories with a known saving app returned to an agent app, and how many of
    # them went to an app other than the one that saved them.
    returned_to_another_app: int
    saved_and_returned_to_agent_apps: int


class RecallReturnSummary(TypedDict):
    returned_in_last_30_days: int
    shared: NotRequired[SharedMemoryCounts]


def _links_sql(database: str, memory_ids_sql: str) -> str:
    """Deliveries at ranks 1–20 for a trusted selection of visible saved IDs."""
    if database not in ('main', 'canonical_memory'):
        raise ValueError('unknown canonical database')
    # MCP writes "unknown" when its host declares no client. The stored delivery still keeps that spelling.
    return (
        f'SELECT l.memory_id, o.occurrence_id, {padded_time_sql("o.created_at")} AS returned_at, '
        "NULLIF(o.requester, 'unknown') AS requester, l.counted "
        f'FROM {database}.query_result_links l '
        f'JOIN {database}.query_occurrences o USING(occurrence_id) '
        f"WHERE l.kind='owned_memory' AND l.final_rank BETWEEN 1 AND 20 AND l.memory_id IN ({memory_ids_sql}) "
    )


def replies_sql(*, database: str = 'main', memory_ids_sql: str) -> str:
    """One row per saved memory and qualifying delivery. The caller owns visibility."""
    links = _links_sql(database, memory_ids_sql)
    return ('SELECT memory_id, occurrence_id, returned_at, requester, SUM(counted) AS distinct_returns '
            f'FROM ({links}) GROUP BY memory_id, occurrence_id')


def facts_sql(*, database: str = 'main', memory_ids_sql: str, matching_reply: str | None = None,
              clients: bool = False) -> str:
    """One row per selected memory with recall returns. A missing row means zero.

    A caller's predicate on a reply tests whether any reply matches, while all replies
    still contribute to the three facts.
    """
    replies = replies_sql(database=database, memory_ids_sql=memory_ids_sql)
    matched = f', MAX(CASE WHEN {matching_reply} THEN 1 ELSE 0 END) AS matching_reply' if matching_reply else ''
    recipients = ', json_group_array(DISTINCT requester) AS return_clients' if clients else ''
    return (
        'SELECT memory_id, MAX(returned_at) AS last_returned_by_recall, COUNT(*) AS times_returned_by_recall, '
        f'SUM(distinct_returns) AS distinct_returns{matched}{recipients} FROM ({replies}) GROUP BY memory_id'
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


def summary(conn, now: datetime, *, sharing: bool) -> RecallReturnSummary:
    """Current saved memories, once per memory. A missing store has an empty population."""
    from daecore.memory.policy import canonical_selection_sql
    from daecore.request_deadline import check_read_budget

    result: RecallReturnSummary = {'returned_in_last_30_days': 0}
    shared: SharedMemoryCounts = {'returned_to_another_app': 0, 'saved_and_returned_to_agent_apps': 0}
    if sharing:
        result['shared'] = shared
    if conn is None:
        return result
    visible, params = canonical_selection_sql({}, current=True)
    links = _links_sql('main', 'SELECT id FROM saved')
    population = f'WITH saved AS (SELECT r.id FROM record_queries r WHERE {visible}), deliveries AS ({links})'
    now = now.astimezone(UTC)
    start = sortable_time((now - timedelta(days=30)).isoformat())
    end = sortable_time(now.isoformat())
    if not sharing:
        result['returned_in_last_30_days'] = conn.execute(
            population + ' SELECT COUNT(DISTINCT memory_id) FROM deliveries WHERE returned_at BETWEEN ? AND ?',
            (*params, start, end)).fetchone()[0]
        return result
    from daecore.memory.filter_sql import same_client

    # One row per memory returned in the 30 days, with the agent apps those returns went to. Aggregate
    # deliveries before joining creation history; the first created event owns the attribution, as in the
    # creator_client group. No body or individual delivery leaves SQL.
    rows = conn.execute(population + """
        , per_memory AS (
            SELECT memory_id, json_group_array(DISTINCT requester) FILTER (WHERE requester IS NOT NULL
                       AND requester NOT IN (?, ?, '')) AS clients
            FROM deliveries WHERE returned_at BETWEEN ? AND ? GROUP BY memory_id)
        SELECT (SELECT json_extract(e.payload, '$.metadata.client') FROM events e
                WHERE e.record_id = d.memory_id AND e.event_type = 'created' ORDER BY e.rowid LIMIT 1),
               d.clients FROM per_memory d""",
                        (*params, *_COMMAND_LINE, start, end))
    for creator, clients in rows:
        check_read_budget()
        result['returned_in_last_30_days'] += 1
        # An unknown or command-line saving app, or no return to an agent app, stays outside the fraction.
        if (isinstance(creator, str) and creator not in ('', 'unknown', *_COMMAND_LINE) and clients
                and (recipients := json.loads(clients))):
            shared['saved_and_returned_to_agent_apps'] += 1
            shared['returned_to_another_app'] += any(not same_client(creator, app) for app in recipients)
    return result


def revision(conn, memory_id: str | None = None, *, database: str = 'main') -> tuple[str, int, int]:
    """What a read of delivery records depends on: an insert (a backdated reply too) moves the first number and a
    removal the second. With ``memory_id``, only that memory's links count, so its history pages are not disturbed
    by replies about other memories."""
    from daecore.memory.canonical._revisions import publication_epoch

    epoch = publication_epoch(conn, database=database)
    if memory_id is not None:
        row = conn.execute(f'SELECT coalesce(max(link_id), 0), count(*) FROM {database}.query_result_links WHERE memory_id = ?',
                           (memory_id,)).fetchone()
    else:
        row = conn.execute(
            f"SELECT coalesce((SELECT seq FROM {database}.sqlite_sequence WHERE name='query_result_links'),0), "
            f'(SELECT count(*) FROM {database}.query_result_links)'
        ).fetchone()
    return epoch, row[0], row[1]
