"""Current source changes and canonical memory activity, without inference."""
from __future__ import annotations

import hashlib
import json
import sys
from contextlib import ExitStack

from daecore.memory.backend_errors import MemoryQueryChanged, MemoryStoreIntegrityError
from daecore.memory.policy import canonical_selection_sql, memory_context_filter_reason
from daecore.retrieval import candidate_cache
from daecore.retrieval.searcher import RetrievalStateChanged
from daecore.retrieval.selection import ChunkSelection
from daecore.storage.query_projection import padded_time_sql

ACTIVITY_LIMIT = 10
EXCERPT_CHARS = 800
# Only corpus pages are cached. Canonical memory and its access policy are
# checked on every call. The searcher owns and retires all cached excerpts.


class ActivityChanged(RuntimeError):
    """Activity or its access policy changed before the response was ready."""


def _corpus_activity(conn, workspace_ids):
    rows = []
    # Each workspace uses its chronological index. A source contributes its
    # first eligible passage, found through its source/ordinal index.
    # Fetching ten per workspace is sufficient for the global first ten.
    for workspace in workspace_ids:
        allowed = ChunkSelection.corpus() & ChunkSelection.workspaces((workspace,))
        rows.extend(conn.execute(
            'WITH page AS MATERIALIZED ('
            'SELECT c.id, c.observed_at AS activity_at FROM search_occurrences c '
            f'WHERE ({allowed.sql}) AND c.observed_at IS NOT NULL '
            'AND NOT EXISTS (SELECT 1 FROM chunk_search_atoms prior '
            'WHERE prior.source_uid_bytes=c.source_uid_bytes '
            'AND (prior.passage_ordinal,prior.chunk_id)<(c.passage_ordinal,c.id) '
            "AND prior.memory_id IS NULL AND prior.corpus_state='live' "
            'AND prior.invalid_at IS NULL AND prior.served_to IS NULL) '
            'ORDER BY c.observed_at DESC, c.id DESC LIMIT ?) '
            'SELECT c.id, c.source_uid, c.source_path, c.workspace_id, c.content_ref, page.activity_at '
            'FROM page JOIN chunks c ON c.id=page.id',
            (*allowed.parameters, ACTIVITY_LIMIT),
        ).fetchall())
    rows.sort(key=lambda row: (row['activity_at'], row['id']), reverse=True)
    from daecore.storage.index_payloads import hydrate_text_rows

    rows = hydrate_text_rows(conn, rows[:ACTIVITY_LIMIT])
    return [{'reference': row['id'], 'source_uid': row['source_uid'],
             'source_path': row['source_path'], 'workspace_id': row['workspace_id'],
             'activity_at': row['activity_at'], 'activity_kind': 'source_changed',
             'time_precision': 'instant', 'kind': 'source_projection',
             'excerpt': row['content'][:EXCERPT_CHARS],
             'truncated': len(row['content']) > EXCERPT_CHARS,
             } for row in rows[:ACTIVITY_LIMIT]]


def _memory_activity(reader, consent):
    conn = reader._connection()
    eligibility, parameters = canonical_selection_sql(consent, current=True)
    # A revoked import population must not scan its event history just to
    # discover that nothing can be shown. This probe uses compact metadata.
    if conn.execute(f'SELECT 1 FROM record_queries r WHERE {eligibility} LIMIT 1', parameters).fetchone() is None:
        return [], False
    cursor = None
    items, unreadable = [], False
    imported_files = set()
    try:
        # Read the chronological index once. Newer valid events for the same
        # head are checked through its separate index, without payload reads
        # or a population-wide window sort. Reverted corrections do not count.
        def valid_event(alias):
            return (
                f"({alias}.activity_kind NOT IN ('corrected','merged') OR EXISTS ("
                "SELECT 1 FROM record_queries prior "
                f"WHERE prior.id={alias}.source_record_id "
                f"AND prior.superseded_by={alias}.activity_record_id "
                f"AND {padded_time_sql('prior.invalid_at')}={alias}.activity_at))"
            )

        cursor = conn.execute(
            "SELECT r.id, r.source_path, r.source_consent_key, r.origin, e.activity_at, "
            "CASE WHEN e.activity_kind='created' "
            "AND r.origin='imported' THEN 'imported' ELSE e.activity_kind END AS activity_kind "
            "FROM event_activity e INDEXED BY idx_events_activity "
            "CROSS JOIN record_queries r ON r.id=e.activity_record_id "
            f"WHERE ({eligibility}) AND {valid_event('e')} "
            "AND NOT EXISTS (SELECT 1 FROM event_activity newer "
            "WHERE newer.activity_record_id=e.activity_record_id "
            "AND (newer.activity_at,newer.rowid)>(e.activity_at,e.rowid) "
            f"AND {valid_event('newer')}) "
            "ORDER BY e.activity_at DESC, e.activity_record_id DESC, e.rowid DESC",
            parameters,
        )
        while len(items) < ACTIVITY_LIMIT:
            rows = cursor.fetchmany(64)
            if not rows:
                break
            for row in rows:
                source_key = ((row['source_consent_key'], row['source_path'])
                              if row['origin'] == 'imported' and row['source_path'] else None)
                if source_key is not None and source_key in imported_files:
                    continue
                try:
                    record = reader.get_record(row['id'])
                except MemoryStoreIntegrityError:
                    unreadable = True
                    continue
                if record is None or memory_context_filter_reason(record, consent=consent):
                    continue
                source_path = None
                if not record.is_owned:
                    metadata = record.metadata or {}
                    source_path = metadata.get('_daecore_source_path')
                    if source_path:
                        imported_files.add((metadata.get('_daecore_source_consent_key'), source_path))
                items.append({'reference': record.id,
                              'kind': 'owned_memory' if record.is_owned else 'source_projection',
                              'origin': record.origin.value, 'origin_subtype': record.origin_subtype,
                              'workspace_id': record.workspace_id,
                              'source_path': source_path,
                              'activity_at': row['activity_at'], 'activity_kind': row['activity_kind'],
                              'time_precision': 'instant', 'excerpt': record.content[:EXCERPT_CHARS],
                              'truncated': len(record.content) > EXCERPT_CHARS})
                if len(items) == ACTIVITY_LIMIT:
                    break
        return items, unreadable
    finally:
        if cursor is not None:
            cursor.close()


def recent_context_snapshot(*, searcher, memory_backend, selection, policy_snapshot):
    """Return a bounded current view and refuse a mixed read after mutation.

    Source observation stamps survive unchanged rebuilds. Memory ordering uses
    canonical content events; delivery, classification and tier maintenance do
    not create activity. No response cache or lifecycle write occurs here.
    """
    from daecore import storage

    policy = policy_snapshot()
    present = memory_backend is not None and memory_backend.store_path.exists()
    degradations = []
    if not selection.workspace_ids:
        degradations.append('corpus_workspace_unresolved')
    elif searcher is None:
        degradations.append('corpus_index_unavailable')
    try:
        with ExitStack() as stack:
            index_state, memory_state, reader = None, None, None
            corpus, memory = [], []
            if searcher is not None and selection.workspace_ids:
                index_revision = stack.enter_context(searcher.read_snapshot(
                    workspace_ids=selection.workspace_ids, include_memory=False, include_vectors=False,
                ))
                index_state = [searcher.resolved_db_path,
                               storage.get_meta(searcher.conn, 'rebuild_nonce'), index_revision]
            if present:
                reader = stack.enter_context(memory_backend.query_snapshot(include_activity=True))
                memory_state = reader.activity_revision()
            # The corpus page is the costly read (a per-workspace scan of the
            # newest occurrences) and its watermark is read inside the snapshot,
            # so a cached page is exactly the page that snapshot would produce.
            # Memory bodies are a bounded read of the newest records and are
            # never cached: a record that became unreadable must surface.
            if index_state is not None:
                owner = searcher._query_connections.dense_owner
                key = (owner, tuple(sorted(selection.workspace_ids)), index_revision, 0)

                def load():
                    return json.dumps(_corpus_activity(searcher.conn, selection.workspace_ids),
                                      separators=(',', ':')).encode('ascii')

                corpus = json.loads(candidate_cache.ACTIVITY_BODIES.get(key, load, lambda value: sys.getsizeof(value) + 256))
            if reader is not None:
                memory, unreadable = _memory_activity(reader, policy['consent'])
                if unreadable:
                    degradations.append('memory_record_unreadable')
            if policy_snapshot() != policy or (memory_backend is not None and memory_backend.store_path.exists()) != present:
                raise ActivityChanged('activity access changed; retry the request')
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise ActivityChanged('activity changed; retry the request') from exc
    items = sorted([dict(item) for item in corpus] + memory,
                   key=lambda item: (item['activity_at'], item['reference']), reverse=True)[:ACTIVITY_LIMIT]
    identity = json.dumps([index_state, memory_state, policy, items, degradations], sort_keys=True, separators=(',', ':'))
    return {'items': items, 'activity_snapshot_id': hashlib.sha256(identity.encode()).hexdigest(),
            'degradations': degradations}
