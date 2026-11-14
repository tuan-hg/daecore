"""Current source changes and canonical memory activity, without inference."""
from __future__ import annotations

import json
import sys
from contextlib import ExitStack

from daecore import file_probe
from daecore.documents.excerpts import bounded_prefix, unframed_text
from daecore.memory.canonical.errors import MemoryQueryChanged, MemoryStoreIntegrityError
from daecore.memory.canonical.query_projection import padded_time_sql, succession_join_sql
from daecore.memory.policy import canonical_selection_sql, memory_context_filter_reason
from daecore.memory.records.annotations import (
    annotation_previews,
    note_preview_block,
)
from daecore.memory.records.origin_rights import memory_date, mirrored_header_length
from daecore.retrieval import candidate_cache
from daecore.retrieval.searcher import RetrievalStateChanged
from daecore.retrieval.selection import ChunkSelection
from daecore.server.reads.pagination import (
    PageError,
    access_binding,
    decode_cursor,
    digest,
    encode_cursor,
    longest_fitting_prefix,
)
from daecore.time_utils import sortable_time

# A page holds at most this many entries; the reply's byte bound can end it sooner.
ACTIVITY_LIMIT = 20
# The memory each memory kind lists.
_ORIGINS = {'mem_': 'authored', 'imp_': 'imported'}
# A changed document is named by its id, path and title, never by an excerpt
# of one of its passages: git shows the exact change.
TITLE_CHARS = 80
# Only corpus pages are cached. Canonical memory and its access policy are
# checked on every call. The searcher owns and retires all cached pages.


class ActivityChanged(RuntimeError):
    """Activity or its access policy changed before the response was ready."""


def _title(conn, document: str) -> dict:
    """A changed document's title: its first heading when that heading is the top level."""
    heading = conn.execute(
        'SELECT level, title FROM document_outline WHERE document_id=? AND level>0 AND title IS NOT NULL '
        'ORDER BY ordinal LIMIT 1', (document,),
    ).fetchone()
    if heading is None or heading['level'] != 1:
        return {}
    return {'title': bounded_prefix(' '.join(heading['title'].split()), TITLE_CHARS)}


def _corpus_activity(conn, workspace_ids, after):
    from daecore.documents.identity import document_id

    rows = []
    # Each workspace uses its chronological index. A source contributes its
    # first eligible passage, found through its source/ordinal index, so one
    # document holds one position across every page. Fetching one more than a
    # page per workspace is sufficient for the global page and its
    # continuation.
    resume, resume_params = '', []
    if after is not None:
        resume = 'AND (c.updated_at,c.id)<(?,?) '
        resume_params = list(after)
    for workspace in workspace_ids:
        allowed = ChunkSelection.corpus() & ChunkSelection.workspaces((workspace,))
        # A source's activity is when its current revision was first seen.
        rows.extend(conn.execute(
            'WITH page AS MATERIALIZED ('
            'SELECT c.id, c.updated_at AS activity_at FROM search_occurrences c '
            f'WHERE ({allowed.sql}) '
            f'{resume}'
            'AND NOT EXISTS (SELECT 1 FROM chunk_search_atoms prior '
            'WHERE prior.source_uid_bytes=c.source_uid_bytes '
            'AND (prior.passage_ordinal,prior.chunk_id)<(c.passage_ordinal,c.id) '
            "AND prior.memory_id IS NULL AND prior.corpus_state='live' "
            'AND prior.invalid_at IS NULL) '
            'ORDER BY c.updated_at DESC, c.id DESC LIMIT ?) '
            'SELECT c.id, c.source_path, c.workspace_id, d.recorded_at, d.time_basis, page.activity_at '
            'FROM page JOIN chunks c ON c.id=page.id '
            "JOIN documents d ON d.workspace_id=c.workspace_id AND d.source_path=c.source_path AND d.origin='corpus'",
            (*allowed.parameters, *resume_params, ACTIVITY_LIMIT + 1),
        ).fetchall())
    rows.sort(key=lambda row: (row['activity_at'], row['id']), reverse=True)
    entries = []
    for row in rows[:ACTIVITY_LIMIT + 1]:
        document = document_id(row['workspace_id'], row['source_path'])
        # A document is shown by its id; its place in the feed stays its first passage's, as the query resumes.
        entries.append({'reference': document, 'position': [row['activity_at'], row['id']],
                        'source_path': row['source_path'], 'workspace_id': row['workspace_id'],
                        'recorded_at': row['recorded_at'], 'time_basis': row['time_basis'],
                        'activity_at': row['activity_at'], 'activity_kind': 'source_changed',
                        **_title(conn, document)})
    return entries


def _memory_activity(reader, consent, after, *, memory_read, origins):
    """Memory activity of the ``origins`` asked for (``authored``, ``imported`` or both)."""
    conn = reader._connection()
    # Retirements read past the current rule; every other activity keeps it.
    admitted, parameters = canonical_selection_sql(consent)
    eligibility, _ = canonical_selection_sql(consent, current=True)
    sibling, sibling_parameters = canonical_selection_sql(consent, current=True, alias='r2')
    kind = f"r.origin IN ({','.join('?' for _ in origins)})"
    # A revoked import population must not scan its event history just to
    # discover that nothing can be shown. This probe uses compact metadata.
    if conn.execute(f'SELECT 1 FROM record_queries r WHERE {admitted} AND {kind} LIMIT 1',
                    (*parameters, *origins)).fetchone() is None:
        return [], False, False
    cursor = None
    items, unreadable, stale = [], False, False
    try:
        # Read the chronological index once. Newer valid events for the same
        # head are checked through its separate index, without payload reads
        # or a population-wide window sort. Reverted corrections do not count.
        def valid_event(alias):
            # The correction's own instant is what proves the event still
            # stands. `invalid_at` carries it verbatim from the formatter,
            # while `activity_at` is projected through `sortable_time`, so the
            # comparison pads before it compares — the two forms differ exactly
            # when the instant lands on a whole second.
            return (
                f"({alias}.activity_kind NOT IN ('corrected','merged') OR EXISTS ("
                "SELECT 1 FROM record_queries prior JOIN record_queries successor "
                f"ON {succession_join_sql('prior', 'successor')} "
                f"WHERE prior.id={alias}.source_record_id "
                f"AND prior.superseded_by={alias}.activity_record_id "
                f"AND {padded_time_sql('prior.invalid_at')}={alias}.activity_at))"
            )

        # One imported file holds one position: the record whose activity is
        # newest represents it, and any sibling with a newer one takes the
        # place instead. Deciding that here rather than while collecting a
        # page is what lets the file stay single across a continuation.
        def newer_sibling(at, identity):
            return (
                "(r.origin<>'imported' OR r.source_path IS NULL OR NOT EXISTS ("
                "SELECT 1 FROM record_queries r2 "
                "WHERE r2.source_consent_key IS r.source_consent_key "
                f"AND r2.source_path=r.source_path AND r2.id<>r.id AND ({sibling}) "
                f"AND ((r2.noted_at,r2.id)>({at},{identity}) OR EXISTS ("
                "SELECT 1 FROM event_activity peer WHERE peer.activity_record_id=r2.id "
                f"AND (peer.activity_at,peer.activity_record_id)>({at},{identity}) "
                f"AND {valid_event('peer')}))))"
            )

        resume, resume_parameters = '', ()
        if after is not None:
            resume = 'AND (e.activity_at,e.activity_record_id)<(?,?) '
            resume_parameters = tuple(after)
        # A record's newest event represents it unless a note was written
        # after it; an event and a note at the same instant show the event.
        cursor = conn.execute(
            "SELECT r.id, r.source_path, r.source_consent_key, r.origin, e.activity_at, e.rowid AS event_rowid, "
            "CASE WHEN e.activity_kind='created' "
            "AND r.origin='imported' THEN 'imported' ELSE e.activity_kind END AS activity_kind "
            "FROM event_activity e INDEXED BY idx_events_activity "
            "CROSS JOIN record_queries r ON r.id=e.activity_record_id "
            f"WHERE ({eligibility}) AND {kind} AND {valid_event('e')} "
            f"{resume}"
            "AND NOT EXISTS (SELECT 1 FROM event_activity newer "
            "WHERE newer.activity_record_id=e.activity_record_id "
            "AND (newer.activity_at,newer.rowid)>(e.activity_at,e.rowid) "
            f"AND {valid_event('newer')}) "
            "AND (r.noted_at IS NULL OR r.noted_at<=e.activity_at) "
            f"AND {newer_sibling('e.activity_at', 'e.activity_record_id')} "
            "ORDER BY e.activity_at DESC, e.activity_record_id DESC, e.rowid DESC LIMIT ?",
            (*parameters, *origins, *resume_parameters, *sibling_parameters, ACTIVITY_LIMIT + 1),
        )
        rows = list(cursor)
        cursor.close()
        cursor = None
        # A note records no event: its record's newest note time is the
        # activity, shown as that note, and a withdrawn note leaves none.
        resume = 'AND (r.noted_at,r.id)<(?,?) ' if after is not None else ''
        rows.extend(conn.execute(
            "SELECT r.id, r.source_path, r.source_consent_key, r.origin, r.noted_at AS activity_at, "
            "NULL AS event_rowid, 'annotated' AS activity_kind FROM record_queries r INDEXED BY idx_records_noted "
            f"WHERE r.noted_at IS NOT NULL AND ({eligibility}) AND {kind} {resume}"
            "AND NOT EXISTS (SELECT 1 FROM event_activity newer WHERE newer.activity_record_id=r.id "
            f"AND newer.activity_at>=r.noted_at AND {valid_event('newer')}) "
            f"AND {newer_sibling('r.noted_at', 'r.id')} "
            "ORDER BY r.noted_at DESC, r.id DESC LIMIT ?",
            (*parameters, *origins, *resume_parameters, *sibling_parameters, ACTIVITY_LIMIT + 1),
        ).fetchall())
        # Pure retirements have no activity winner. Read those existing rows
        # separately, binding each to the correction still retiring its root.
        # Merge before hydration so the page still reads at most one page and one more body.
        # Only owned memory is retired.
        resume = 'AND (e.activity_at,e.source_record_id)<(?,?) ' if after is not None else ''
        rows.extend(() if 'authored' not in origins else conn.execute(
            "SELECT r.id, r.source_path, r.source_consent_key, r.origin, e.activity_at, e.rowid AS event_rowid, "
            "'retired' AS activity_kind FROM event_activity e INDEXED BY idx_events_activity_record "
            "CROSS JOIN record_queries r ON r.id=e.source_record_id "
            f"WHERE ({admitted}) AND r.origin='authored' AND r.superseded_by IS NULL "
            "AND e.activity_kind='corrected' AND e.activity_record_id IS NULL "
            f"AND {padded_time_sql('r.invalid_at')}=e.activity_at "
            "AND e.rowid=(SELECT retained.rowid FROM events retained "
            "WHERE json_extract(retained.payload, '$.metadata.correction_id')=r.closed_by "
            "AND retained.event_type='superseded' AND retained.record_id=r.id "
            "ORDER BY retained.rowid DESC LIMIT 1) "
            f"{resume}ORDER BY e.activity_at DESC, e.source_record_id DESC, e.rowid DESC LIMIT ?",
            (*parameters, *resume_parameters, ACTIVITY_LIMIT + 1),
        ).fetchall())
        rows.sort(key=lambda row: (row['activity_at'], row['id']), reverse=True)
        for row in rows[:ACTIVITY_LIMIT + 1]:
            # The imported-file representative is chosen before hydration.
            # An unreadable position must advance the page without scanning
            # more bodies to fill it or exposing the omitted record's detail.
            position = [row['activity_at'], row['id']]
            omitted = {'reference': row['id'], 'position': position, '_omitted': True}
            try:
                observation = reader.observe_record(row['id'])
                record = observation.record if observation is not None else None
            except MemoryStoreIntegrityError:
                unreadable = True
                items.append(omitted)
                continue
            retired = row['activity_kind'] == 'retired'
            eligible = record is not None and (
                record.is_owned and record.invalid_at is not None
                and record.superseded_by is None and record.pending_winner_for is None
                if retired else memory_context_filter_reason(record, consent=consent) is None
            )
            if not eligible:
                stale = True
                items.append(omitted)
                continue
            reason, note = None, None
            text = unframed_text(record.content, mirrored_header_length(record))
            if retired:
                event = conn.execute('SELECT reason FROM events WHERE rowid=?', (row['event_rowid'],)).fetchone()
                if event is None or not isinstance(event[0], str):
                    unreadable = True
                    items.append(omitted)
                    continue
                reason, text = event[0], None
            elif row['activity_kind'] == 'annotated':
                # A note entry shows that note beside the opening of its memory.
                notes = annotation_previews(record)
                if not notes:
                    stale = True
                    items.append(omitted)
                    continue
                note = max(notes, key=lambda preview: (sortable_time(preview['at']), preview['note_id']))
            source_path = None
            if not record.is_owned:
                source_path = (record.metadata or {}).get('_daecore_source_path')
            facts = memory_read.facts(observation)
            if note is not None:
                # The entry shows its newest note, which counts as shown.
                facts['annotations'] = note_preview_block(notes, shown=1)
            items.append({'reference': record.id, 'position': position,
                          **memory_date(record.origin, record.created_at, record.metadata),
                          **facts,
                          'memory_revision': observation.memory_revision,
                          'origin': record.origin.value, 'origin_subtype': record.origin_subtype,
                          'workspace_id': record.workspace_id,
                          'source_path': source_path,
                          'activity_at': row['activity_at'], 'activity_kind': {
                              'corrected': 'replaced', 'retired': 'retired_outright',
                          }.get(row['activity_kind'], row['activity_kind']),
                          **({'reason': reason} if retired else {}),
                          **({} if note is None else {'note': note}),
                          **({} if text is None else {'text': text})})
        return items, unreadable, stale
    finally:
        if cursor is not None:
            cursor.close()


def recent_context_snapshot(*, searcher, memory_database, selection, policy_snapshot, cursor=None,
                            open_names_index=None, kinds=('mem_', 'imp_', 'doc_'), fits=None):
    """Return a bounded current view and refuse a mixed read after mutation.

    ``kinds`` names what is listed: owned (``mem_``) and imported (``imp_``)
    memory, and documents (``doc_``). ``fits(page)`` says whether a page fits
    the reply; a page holds the longest prefix of up to ACTIVITY_LIMIT
    entries that does, and its cursor continues after the last one.

    Source observation stamps survive unchanged rebuilds. Memory ordering uses
    canonical content events and note write times; delivery, classification
    and tier maintenance do not create activity. No response cache or
    lifecycle write occurs here.

    ``cursor`` continues the same feed from where a page ended. It binds the
    read it came from, so any change to the sources, the memory activity or
    the access policy asks for a fresh start rather than stitching two
    different states into one history.
    """
    from daecore.storage.index import metadata

    request = digest([list(selection.workspace_ids), list(kinds)])
    origins = tuple(origin for prefix, origin in _ORIGINS.items() if prefix in kinds)
    page = decode_cursor(cursor, kind="recent_context")
    if page and page['request'] != request:
        raise PageError('invalid_cursor', 'the cursor belongs to other arguments; send it with the same id_prefix and workspaces, or restart without it')
    after = tuple(page['after']) if page else None
    policy = policy_snapshot()
    present = memory_database is not None and file_probe.path_exists(memory_database.store_path)
    degradations = []
    # What keeps documents out of the feed is worth saying only when documents were asked for.
    if 'doc_' in kinds and selection.state == 'unresolved':
        degradations.append('corpus_workspace_unresolved')
    elif 'doc_' in kinds and selection.workspace_ids and searcher is None:
        degradations.append('corpus_index_unavailable')
    try:
        with ExitStack() as stack:
            index_state, memory_state, reader = None, None, None
            corpus, memory = [], []
            if searcher is not None and selection.workspace_ids and 'doc_' in kinds:
                index_revision = stack.enter_context(searcher.read_snapshot(
                    workspace_ids=selection.workspace_ids, include_memory=False, include_vectors=False,
                ))
                index_state = [searcher.resolved_db_path,
                               metadata.get_meta(searcher.conn, 'rebuild_nonce'), index_revision]
            if present and origins:
                reader = stack.enter_context(memory_database.query_snapshot(include_activity=True))
                memory_state = reader.activity_revision()
            # The corpus page is the costly read (a per-workspace scan of the
            # newest occurrences) and its watermark is read inside the snapshot,
            # so a cached page is exactly the page that snapshot would produce.
            # Memory bodies are a bounded read of the newest records and are
            # never cached: a record that became unreadable must surface.
            if index_state is not None:
                owner = searcher._query_connections.dense_owner
                # The position belongs to the cached page's identity; the
                # generation stays the version this entry retires with.
                key = (owner, tuple(sorted(selection.workspace_ids)), after, index_revision, 0)

                def load():
                    return json.dumps(_corpus_activity(searcher.conn, selection.workspace_ids, after),
                                      separators=(',', ':')).encode('ascii')

                corpus = json.loads(candidate_cache.ACTIVITY_BODIES.get(key, load, lambda value: sys.getsizeof(value) + 256))
            if reader is not None:
                from daecore.memory.policy import record_is_consented
                from daecore.memory.read_facts import MemoryRead
                from daecore.retrieval.name_history import current_name_support
                from daecore.server.reads.links import support_view

                names_index = searcher.conn if index_state is not None else (
                    stack.enter_context(open_names_index()) if open_names_index is not None else None)
                memory_read = MemoryRead(reader, citations=support_view(
                    searcher.conn if index_state is not None else None, selection.workspace_ids, policy),
                    names=current_name_support(reader, names_index),
                    admit=lambda record: record_is_consented(record, policy['consent']))
                memory, unreadable, stale = _memory_activity(reader, policy['consent'], after, memory_read=memory_read,
                                                             origins=origins)
                if unreadable:
                    degradations.append('memory_record_unreadable')
                if stale:
                    degradations.append('memory_activity_stale')
            state = digest([index_state, memory_state, access_binding(policy)])
            if page and page['state'] != state:
                raise PageError('cursor_stale', 'recent activity changed; restart without the continuation')
            if (access_binding(policy_snapshot()) != access_binding(policy)
                    or (memory_database is not None and file_probe.path_exists(memory_database.store_path)) != present):
                raise ActivityChanged('activity access changed; retry the request')
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise ActivityChanged('activity changed; retry the request') from exc
    ordered = sorted([dict(item) for item in corpus] + memory, key=lambda item: tuple(item['position']), reverse=True)

    def page(count):
        positions = ordered[:count]
        continuation = (encode_cursor(request, state, tuple(positions[-1]['position']), kind="recent_context")
                        if len(ordered) > count else None)
        return {'items': [item for item in positions if not item.get('_omitted')], 'cursor': continuation,
                'degradations': degradations}

    shown, _count = longest_fitting_prefix(page, min(len(ordered), ACTIVITY_LIMIT), fits or (lambda _page: True))
    return shown
