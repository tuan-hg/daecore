"""Current source changes and canonical memory activity, without inference."""
from __future__ import annotations

import json
import sys
from contextlib import ExitStack

from daecore import file_probe
from daecore.documents.excerpts import bounded_prefix, unframed_text
from daecore.memory.canonical.correction.reads import closing_entry_rowid_sql, entry_decision_reason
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
from daecore.storage.database import sql_read_budget
from daecore.time_utils import sortable_time

# A page holds at most this many entries; the reply's byte bound can end it sooner.
ACTIVITY_LIMIT = 20
# The memory each memory kind lists.
_ORIGINS = {'mem_': 'authored', 'imp_': 'imported'}
# Changes newer than a cursor's fixed point are counted up to this many.
NEWER_LIMIT = 100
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


def _range(at: str, key: str, *, after, since, above, upto) -> tuple[str, tuple]:
    """The one range every read takes, as SQL to append and its parameters: below a cursor's
    position, from ``since`` on, at or before ``upto`` (where the listing was fixed), and above
    ``above`` when counting what is newer."""
    clauses, parameters = [], []
    if after is not None:
        clauses.append(f'({at},{key})<(?,?)')
        parameters.extend(after)
    if since is not None:
        clauses.append(f'{at}>=?')
        parameters.append(since)
    if upto is not None:
        clauses.append(f'{at}<=?')
        parameters.append(upto)
    if above is not None:
        clauses.append(f'{at}>?')
        parameters.append(above)
    return ''.join(f'AND {clause} ' for clause in clauses), tuple(parameters)


def _corpus_rows(conn, workspace_ids, *, after=None, since=None, above=None, upto=None, limit=ACTIVITY_LIMIT + 1):
    """The newest changed documents in range, one row per document, newest first."""
    rows = []
    # Each workspace uses its chronological index. A source contributes its
    # first eligible passage, found through its source/ordinal index, so one
    # document holds one position across every page. Fetching ``limit`` per
    # workspace is sufficient for the merged page and its continuation.
    resume, resume_params = _range('c.updated_at', 'c.id', after=after, since=since, above=above, upto=upto)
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
            'AND (prior.position,prior.chunk_id)<(c.position,c.id) '
            "AND prior.memory_id IS NULL AND prior.corpus_state='live' "
            'AND prior.invalid_at IS NULL) '
            'ORDER BY c.updated_at DESC, c.id DESC LIMIT ?) '
            'SELECT c.id, c.source_path, c.workspace_id, d.recorded_at, d.time_basis, page.activity_at '
            'FROM page JOIN chunks c ON c.id=page.id '
            "JOIN documents d ON d.workspace_id=c.workspace_id AND d.source_path=c.source_path AND d.origin='corpus'",
            (*allowed.parameters, *resume_params, limit),
        ).fetchall())
    rows.sort(key=lambda row: (row['activity_at'], row['id']), reverse=True)
    return rows[:limit]


def _corpus_activity(conn, workspace_ids, after, since, upto):
    from daecore.documents.identity import document_id

    entries = []
    for row in _corpus_rows(conn, workspace_ids, after=after, since=since, upto=upto):
        document = document_id(row['workspace_id'], row['source_path'])
        # A document is shown by its id; its place in the feed stays its first passage's, as the query resumes.
        entries.append({'reference': document, 'position': [row['activity_at'], row['id']],
                        'source_path': row['source_path'], 'workspace_id': row['workspace_id'],
                        'recorded_at': row['recorded_at'], 'time_basis': row['time_basis'],
                        'activity_at': row['activity_at'], 'activity_kind': 'source_changed',
                        **_title(conn, document)})
    return entries


def _origin_sql(origins) -> str:
    """The condition admitting memory of ``origins`` on ``r``, taking one parameter each."""
    return f"r.origin IN ({','.join('?' for _ in origins)})"


def _memory_rows(conn, consent, origins, *, after=None, since=None, above=None, upto=None,
                 limit=ACTIVITY_LIMIT + 1):
    """The newest memory activity in range of the ``origins`` asked for (``authored``, ``imported``
    or both), one row per record and per imported file, before any body is read."""
    # Retirements read past the current rule; every other activity keeps it.
    admitted, parameters = canonical_selection_sql(consent)
    eligibility, _ = canonical_selection_sql(consent, current=True)
    sibling, sibling_parameters = canonical_selection_sql(consent, current=True, alias='r2')
    kind = _origin_sql(origins)
    # A revoked import population must not scan its event history just to
    # discover that nothing can be shown. This probe uses compact metadata.
    if conn.execute(f'SELECT 1 FROM record_queries r WHERE {admitted} AND {kind} LIMIT 1',
                    (*parameters, *origins)).fetchone() is None:
        return []
    cursor = None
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

        resume, bounds = _range('e.activity_at', 'e.activity_record_id', after=after, since=since, above=above,
                                upto=upto)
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
            (*parameters, *origins, *bounds, *sibling_parameters, limit),
        )
        rows = list(cursor)
        cursor.close()
        cursor = None
        # A note records no event: its record's newest note time is the
        # activity, shown as that note, and a withdrawn note leaves none.
        resume, bounds = _range('r.noted_at', 'r.id', after=after, since=since, above=above, upto=upto)
        rows.extend(conn.execute(
            "SELECT r.id, r.source_path, r.source_consent_key, r.origin, r.noted_at AS activity_at, "
            "NULL AS event_rowid, 'annotated' AS activity_kind FROM record_queries r INDEXED BY idx_records_noted "
            f"WHERE r.noted_at IS NOT NULL AND ({eligibility}) AND {kind} {resume}"
            "AND NOT EXISTS (SELECT 1 FROM event_activity newer WHERE newer.activity_record_id=r.id "
            f"AND newer.activity_at>=r.noted_at AND {valid_event('newer')}) "
            f"AND {newer_sibling('r.noted_at', 'r.id')} "
            "ORDER BY r.noted_at DESC, r.id DESC LIMIT ?",
            (*parameters, *origins, *bounds, *sibling_parameters, limit),
        ).fetchall())
        # Pure retirements have no activity winner. Read those existing rows
        # separately, binding each to the correction still retiring its root.
        # Merge before hydration so the page still reads at most one page and one more body.
        # Only owned memory is retired.
        resume, bounds = _range('e.activity_at', 'e.source_record_id', after=after, since=since, above=above,
                                upto=upto)
        rows.extend(() if 'authored' not in origins else conn.execute(
            "SELECT r.id, r.source_path, r.source_consent_key, r.origin, e.activity_at, e.rowid AS event_rowid, "
            "'retired' AS activity_kind FROM event_activity e INDEXED BY idx_events_activity_record "
            "CROSS JOIN record_queries r ON r.id=e.source_record_id "
            f"WHERE ({admitted}) AND r.origin='authored' AND r.superseded_by IS NULL "
            "AND e.activity_kind='corrected' AND e.activity_record_id IS NULL "
            f"AND {padded_time_sql('r.invalid_at')}=e.activity_at "
            f"AND e.rowid={closing_entry_rowid_sql('r')} "
            f"{resume}ORDER BY e.activity_at DESC, e.source_record_id DESC, e.rowid DESC LIMIT ?",
            (*parameters, *bounds, limit),
        ).fetchall())
    finally:
        if cursor is not None:
            cursor.close()
    rows.sort(key=lambda row: (row['activity_at'], row['id']), reverse=True)
    return rows[:limit]


def _memory_activity(reader, consent, after, *, memory_read, origins, since=None, upto=None):
    """The memory activity entries of one page, their bodies read, and whether any could not be shown."""
    conn = reader._connection()
    items, unreadable, stale = [], False, False
    for row in _memory_rows(conn, consent, origins, after=after, since=since, upto=upto):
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
            reason = entry_decision_reason(conn, row['event_rowid'])
            if reason is None:
                unreadable = True
                items.append(omitted)
                continue
            text = None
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


def _history_start(documents, reader, *, consent, origins, workspace_ids) -> dict:
    """When each lane's kept history begins: the oldest retained change of the kinds asked for that
    this reader may see, whatever is listed now."""
    starts = {}
    if reader is not None:
        conn = reader._connection()
        admitted, parameters = canonical_selection_sql(consent)
        kind = _origin_sql(origins)
        # Every memory's first change is an event; walking the time index stops at the oldest admitted one.
        oldest = conn.execute('SELECT e.activity_at FROM event_activity e INDEXED BY idx_events_activity '
                              'CROSS JOIN record_queries r ON r.id=e.activity_record_id '
                              f'WHERE ({admitted}) AND {kind} ORDER BY e.activity_at LIMIT 1',
                              (*parameters, *origins)).fetchone()
        if oldest is not None:
            starts['memory'] = oldest[0]
    if documents is not None and workspace_ids:
        allowed = ChunkSelection.corpus() & ChunkSelection.workspaces(tuple(workspace_ids))
        oldest = documents.execute(f'SELECT min(c.updated_at) FROM search_occurrences c WHERE ({allowed.sql})',
                                   tuple(allowed.parameters)).fetchone()[0]
        if oldest is not None:
            starts['documents'] = oldest
    return starts


def recent_context_snapshot(*, searcher, memory_database, selection, policy_snapshot, cursor=None,
                            kinds=('mem_', 'imp_', 'doc_'), since=None, fits=None, on_projects=None):
    """Return a bounded current view and refuse a mixed read after mutation.

    ``kinds`` names what is listed: owned (``mem_``) and imported (``imp_``)
    memory, and documents (``doc_``). ``since`` (a sortable UTC time) is the
    oldest change listed. ``fits(page)`` says whether a page fits the reply; a
    page holds the longest prefix of up to ACTIVITY_LIMIT entries that does,
    and its cursor continues after the last one.

    Source observation stamps survive unchanged rebuilds. Memory ordering uses
    canonical content events and note write times; a delivery is no activity.
    No response cache or delivery record is written here.

    The first page fixes each lane (memory, documents) at its newest change
    then. Later pages continue below their last position and list only what
    is at or before its lane's point; anything newer, including a document
    stamped earlier but published after the first page, is counted in
    ``newer_changes`` instead. Writers stamp a lane in the order they
    publish it, so every change is listed or counted, apart from a memory
    whose note was withdrawn between pages, which can be listed again.
    Only a change in workspace access or consent ends a cursor.
    """
    request = digest([list(selection.workspace_ids), list(kinds), since])
    origins = tuple(origin for prefix, origin in _ORIGINS.items() if prefix in kinds)
    resumed = decode_cursor(cursor, kind="recent_context", fixed_points=True)
    if resumed and resumed['request'] != request:
        raise PageError('invalid_cursor', 'the cursor belongs to other arguments; send it with the same id_prefix, '
                                          'workspaces and since, or restart without it')
    after = tuple(resumed['after']) if resumed else None
    # Each lane's newest change when the listing began; a lane missing here held none, so all of it is newer.
    fixed = resumed['fixed_points'] if resumed else None
    policy = policy_snapshot()
    present = memory_database is not None and file_probe.path_exists(memory_database.store_path)
    degradations = []
    # What keeps documents out of the feed is worth saying only when documents were asked for.
    if 'doc_' in kinds and selection.state == 'unresolved':
        degradations.append('corpus_workspace_unresolved')
    elif 'doc_' in kinds and selection.workspace_ids and searcher is None:
        degradations.append('corpus_index_unavailable')
    newer, history = None, {}
    try:
        with ExitStack() as stack:
            index, documents, reader = None, None, None
            corpus, memory = [], []
            # Documents are listed only when asked for, but listed memory judges its citations to them against
            # this same checked snapshot, so a withdrawal during the read refuses either listing alike.
            if searcher is not None and selection.workspace_ids and ('doc_' in kinds or (present and origins)):
                index_revision = stack.enter_context(searcher.read_snapshot(
                    workspace_ids=selection.workspace_ids, include_memory=False, include_vectors=False,
                ))
                index = searcher.conn
                stack.enter_context(sql_read_budget((index,)))
                if 'doc_' in kinds:
                    from daecore.storage.index import file_ledger

                    documents = index
                    if file_ledger.initial_indexing(index, selection.workspace_ids):
                        degradations.append('source_index_building')
            roots = None
            if present and origins:
                from daecore.server.reads.links import project_roots

                reader = stack.enter_context(memory_database.query_snapshot(include_activity=True))
                roots = project_roots(reader, policy)
                if on_projects is not None:
                    on_projects(roots.projects)
            # The corpus page is the costly read (a per-workspace scan of the
            # newest occurrences) and its watermark is read inside the snapshot,
            # so a cached page is exactly the page that snapshot would produce.
            # Memory bodies are a bounded read of the newest records and are
            # never cached: a record that became unreadable must surface.
            if documents is not None and (fixed is None or 'documents' in fixed):
                owner = searcher._query_connections.dense_owner
                upto = None if fixed is None else fixed['documents']
                # The position belongs to the cached page's identity; the
                # generation stays the version this entry retires with.
                key = (owner, tuple(sorted(selection.workspace_ids)), after, since, upto, index_revision, 0)

                def load():
                    return json.dumps(_corpus_activity(documents, selection.workspace_ids, after, since, upto),
                                      separators=(',', ':')).encode('ascii')

                corpus = json.loads(candidate_cache.ACTIVITY_BODIES.get(key, load, lambda value: sys.getsizeof(value) + 256))
            if reader is not None and (fixed is None or 'memory' in fixed):
                from daecore.memory.code_references.support import current_name_support
                from daecore.memory.policy import record_is_consented
                from daecore.memory.read_facts import MemoryRead
                from daecore.server.reads.links import support_view

                memory_read = MemoryRead(reader, citations=support_view(index, selection.workspace_ids, policy, roots=roots),
                                         names=current_name_support(reader),
                                         admit=lambda record: record_is_consented(record, policy['consent']))
                memory, unreadable, stale = _memory_activity(
                    reader, policy['consent'], after, memory_read=memory_read, origins=origins, since=since,
                    upto=None if fixed is None else fixed['memory'])
                if unreadable:
                    degradations.append('memory_record_unreadable')
                if stale:
                    degradations.append('memory_activity_stale')
            if fixed is not None:
                # What changed after the first page, counted by the same reads that list.
                newer = 0
                if documents is not None:
                    newer += len(_corpus_rows(documents, selection.workspace_ids, since=since,
                                              above=fixed.get('documents'), limit=NEWER_LIMIT + 1))
                if reader is not None:
                    newer += len(_memory_rows(reader._connection(), policy['consent'], origins, since=since,
                                              above=fixed.get('memory'), limit=NEWER_LIMIT + 1))
                newer = min(newer, NEWER_LIMIT)
            elif since is not None:
                lanes = _history_start(documents, reader, consent=policy['consent'], origins=origins,
                                       workspace_ids=selection.workspace_ids)
                history = {lane: start for lane, start in lanes.items() if start > since}
            state = digest([access_binding(policy), roots.projects.version if roots is not None and roots.projects.descriptors else None])
            if resumed and resumed['state'] != state:
                raise PageError('cursor_stale', 'workspace access or consent changed; restart without the cursor')
            if (access_binding(policy_snapshot()) != access_binding(policy)
                    or (memory_database is not None and file_probe.path_exists(memory_database.store_path)) != present):
                raise ActivityChanged('activity access changed; retry the request')
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise ActivityChanged('activity changed; retry the request') from exc
    ordered = sorted([dict(item) for item in corpus] + memory, key=lambda item: tuple(item['position']), reverse=True)
    if fixed is None:
        # The first page fixes each lane it read at its newest change, shown or not.
        fixed = {lane: entries[0]['position'][0] for lane, entries in (('documents', corpus), ('memory', memory))
                 if entries}

    def page(count):
        positions = ordered[:count]
        more = len(ordered) > count
        continuation = (encode_cursor(request, state, tuple(positions[-1]['position']), kind="recent_context",
                                      fixed_points=fixed) if more else None)
        shown = {'items': [item for item in positions if not item.get('_omitted')], 'cursor': continuation,
                 'degradations': degradations}
        if positions:
            # From the oldest change reached, or from `since` once the listing has reached it.
            oldest = since if since is not None and not more else positions[-1]['position'][0]
            shown['span'] = {'from': oldest, 'to': max(fixed.values())}
        if newer is not None:
            shown['newer_changes'] = newer
        if history:
            shown['history_starts'] = history
        return shown

    shown, _count = longest_fitting_prefix(page, min(len(ordered), ACTIVITY_LIMIT), fits or (lambda _page: True))
    return shown
