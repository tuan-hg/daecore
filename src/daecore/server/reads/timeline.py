"""Word chronology over dated source and canonical memory snapshots.

Three match modes read the same two lanes. ``all`` and ``any`` are membership
questions both lanes answer directly. ``phrase`` is a question about word
order: the memory text index records positions and answers it exactly, while
the source posting store records only which words a passage carries, so its
candidates are confirmed against the passage text through the index's own
tokenizer. A bounded candidate budget keeps one page's work bounded; a page
that spends it stops at what it examined and continues from there.
"""
from __future__ import annotations

from contextlib import ExitStack

from daecore.memory.canonical.query_projection import (
    RECORDS_QUERY_WORDS,
    records_phrase_query,
    records_word_query,
)
from daecore.memory.records.origin_rights import mirrored_header_length
from daecore.retrieval.selection import ChunkSelection
from daecore.server.reads.dating import (
    RECORDED,
    STORED_BASIS_SQL,
    dated_sql,
    passage_basis,
    sort_key_sql,
)
from daecore.server.reads.pagination import (
    PageError,
    access_binding,
    date_bound,
    decode_cursor,
    digest,
    encode_cursor,
)
from daecore.time_utils import format_time

PAGE_SIZE = 20
MATCH_MODES = ('all', 'any', 'phrase')
# Source passages a phrase confirmation may read for one page. Beyond
# this the page stops where it looked, and its continuation resumes there.
PHRASE_CANDIDATES_MAX = PAGE_SIZE * 10
def _words(text: str, conn) -> list[str]:
    from daecore.retrieval.lexical import MAX_TERMS, word_reader

    # Preserve single-character chronology words and their order, which a
    # phrase needs; refuse an oversized request instead of silently omitting
    # part of the matching population.
    words = word_reader(conn)(text)
    if not words:
        raise PageError('invalid_request', 'query must contain a word')
    if len(set(words)) > MAX_TERMS:
        raise PageError('invalid_request', f'query must contain at most {MAX_TERMS} distinct keywords')
    return words


def _memory_query(query: str, words: list[str], mode: str) -> str:
    if mode == 'phrase':
        return records_phrase_query(query)
    return records_word_query(words, every=mode == 'all')


def _window_sql(order_key, date_key, identity, lower, upper, after, direction, *, dated=None):
    # Date bounds compare dates; the continuation compares sort positions. A
    # date bound admits only dated entries.
    clauses, params = ['1'], []
    if dated is not None and (lower is not None or upper is not None):
        clauses.append(dated)
    for bound, comparison in ((lower, '>='), (upper, '<=')):
        if bound is not None:
            clauses.append(f'{date_key} {comparison} ?')
            params.append(bound)
    if after:
        comparison = '>' if direction == 'oldest_first' else '<'
        clauses.append(f'({order_key}, {identity}) {comparison} (?, ?)')
        params.extend(after)
    return ' AND '.join(clauses), params


def _corpus_candidates(searcher, selection, matched, lower, upper, after, direction, limit):
    """One batch of dated passages carrying the query's words, newest page first."""
    from daecore.storage.index.payloads import hydrate_text_rows

    conn = searcher.conn
    order = 'ASC' if direction == 'oldest_first' else 'DESC'
    sort_key = sort_key_sql('c', descending=direction == 'newest_first')
    window, params = _window_sql(sort_key, 'c.timeline_at', 'c.id', lower, upper, after, direction,
                                 dated=dated_sql('c'))
    allowed = ChunkSelection.corpus() & ChunkSelection.workspaces(selection.workspace_ids)
    # Complete word/date eligibility is evaluated on compact metadata.
    # Only the selected candidates read passage bodies and file provenance.
    rows = conn.execute(
        f'WITH page AS MATERIALIZED (SELECT c.id, {sort_key} AS sort_at, c.timeline_at, '
        'c.timeline_basis, c.timeline_precision '
        'FROM daecore_matches(?) m CROSS JOIN search_occurrences c ON c.atom_id=m.atom_id '
        f'WHERE ({allowed.sql}) AND ({window}) '
        f'ORDER BY sort_at {order}, c.id {order} LIMIT ?) '
        'SELECT c.id, c.content_ref, c.header_length, c.source_path, c.section_path, c.workspace_id, page.sort_at, '
        'page.timeline_at, page.timeline_basis, page.timeline_precision, '
        f"{STORED_BASIS_SQL.format(alias='c')} AS stored_basis "
        'FROM page JOIN chunks c ON c.id=page.id '
        f'ORDER BY page.sort_at {order}, page.id {order}',
        (matched, *allowed.parameters, *params, limit),
    ).fetchall()
    from daecore.retrieval.context_composer import passage_body

    return [{'reference': row['id'], 'text': passage_body({'text': row['content'], 'header_length': row['header_length']}),
             'kind': 'source_projection', 'source_path': row['source_path'], 'section_path': row['section_path'],
             'workspace_id': row['workspace_id'], 'timeline_at': row['timeline_at'], 'sort_at': row['sort_at'],
             'time_basis': passage_basis(row['timeline_basis'], row['stored_basis']),
             'time_precision': row['timeline_precision']}
            for row in hydrate_text_rows(conn, rows)]


def _corpus_page(searcher, selection, query, words, mode, lower, upper, after, direction):
    """One page of source passages, plus the position a spent budget stopped at.

    Every mode but ``phrase`` is answered by the posting store alone. A
    phrase asks about word order the store does not record, so its
    candidates are confirmed against the passage text; when the budget runs
    out before a full page, the floor it returns keeps the unexamined
    passages for the next page instead of skipping them.
    """
    from daecore.retrieval.lexical import match_parameter, matching, matching_every

    local = searcher._query_connections
    # Phrase candidates and confirmation must tokenize the same original
    # text. Regex splitting/lowercasing can separate combining accents.
    candidate_query = query if mode == 'phrase' else ' '.join(words)
    blocks = (matching(lambda: local.connection, [' '.join(sorted(set(words)))], owner=local.dense_owner)
              if mode == 'any'
              else matching_every(lambda: local.connection, candidate_query, owner=local.dense_owner))
    if not blocks:
        return [], None
    matched = match_parameter(blocks)
    if mode != 'phrase':
        return _corpus_candidates(searcher, selection, matched, lower, upper,
                                  after, direction, PAGE_SIZE + 1), None
    from daecore.retrieval.lexical import word_reader, word_sequence_at

    read_words = word_reader(searcher.conn)
    sequence = read_words(query)
    if not sequence:
        return [], None
    items, examined, position = [], 0, after
    while len(items) <= PAGE_SIZE and examined < PHRASE_CANDIDATES_MAX:
        batch_limit = min(PAGE_SIZE * 2, PHRASE_CANDIDATES_MAX - examined)
        batch = _corpus_candidates(searcher, selection, matched, lower, upper,
                                   position, direction, batch_limit)
        if not batch:
            return items, None
        examined += len(batch)
        position = (batch[-1]['sort_at'], batch[-1]['reference'])
        items.extend(item for item in batch if word_sequence_at(read_words(item['text']), sequence))
        if len(batch) < batch_limit:
            return items, None
    return items, (position if len(items) <= PAGE_SIZE else None)


def _memory_page(reader, consent, query, words, mode, lower, upper, after, direction):
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.consent import imported_record_is_eligible
    from daecore.memory.policy import canonical_selection_sql

    conn = reader._connection()
    order = 'ASC' if direction == 'oldest_first' else 'DESC'
    timestamp = 'r.timeline_at'
    window, params = _window_sql(timestamp, timestamp, 'r.id', lower, upper, after, direction)
    eligibility, eligible_params = canonical_selection_sql(consent)
    if conn.execute(
        f'SELECT 1 FROM record_queries r WHERE ({eligibility}) AND ({window}) LIMIT 1',
        (*eligible_params, *params),
    ).fetchone() is None:
        return [], False
    # A page reads at most 21 payloads, including damaged records. Omitted
    # records still occupy a private cursor position, so a corrupt run cannot
    # trigger unbounded decoding or repeated population scans in one request.
    rows = conn.execute(
        f'SELECT r.id, {timestamp} AS timeline_at FROM records_fts '
        'CROSS JOIN record_queries r ON r.rowid=records_fts.rowid '
        f'WHERE records_fts MATCH ? AND ({window}) AND ({eligibility}) '
        f'ORDER BY timeline_at {order}, r.id {order} LIMIT ?',
        (_memory_query(query, words, mode), *params, *eligible_params, PAGE_SIZE + 1),
    ).fetchall()
    items, unreadable = [], False
    for row in rows:
        try:
            record = reader.get_record(row['id'])
        except MemoryStoreIntegrityError:
            unreadable = True
            record = None
        if record is None or not imported_record_is_eligible(record, consent):
            items.append({'reference': row['id'], 'timeline_at': row['timeline_at'], 'sort_at': row['timeline_at'],
                          '_omitted': True})
            continue
        items.append({'reference': record.id,
                      'text': record.content[mirrored_header_length(record):],
                      'kind': 'owned_memory' if record.is_owned else 'source_projection',
                      'timeline_at': row['timeline_at'], 'sort_at': row['timeline_at'], 'time_precision': 'instant',
                      # A memory record has one clock: when the store recorded
                      # it. The interval it opens runs to `invalid_at`, which a
                      # correction or a retire closes.
                      'time_basis': RECORDED,
                      'invalid_at': format_time(record.invalid_at) if record.invalid_at else None,
                      'superseded_by': record.superseded_by})
    return items, unreadable


def timeline_page(query, *, searcher, memory_backend, selection, policy_snapshot,
                  from_date=None, to_date=None, direction='oldest_first', match='all', cursor=None):
    """Read both database lanes without model calls and merge their dated pages.

    Recheck registry/consent plus both revisions before returning. Each database
    owns an independent read transaction; no request shares mutable handles.
    """
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database import ReadPoolUnavailable
    from daecore.storage.index import metadata

    if direction not in ('oldest_first', 'newest_first'):
        raise PageError('invalid_request', 'direction must be oldest_first or newest_first')
    if match not in MATCH_MODES:
        raise PageError('invalid_request', 'match must be ' + ', '.join(MATCH_MODES))
    if not isinstance(query, str) or not query.strip() or len(query) > 2000:
        raise PageError('invalid_request', 'query must contain 1 to 2000 characters')
    if not RECORDS_QUERY_WORDS.search(query):
        raise PageError('invalid_request', 'query must contain a word')
    lower, upper = date_bound(from_date), date_bound(to_date, upper=True)
    if lower and upper and lower > upper:
        raise PageError('invalid_request', 'from_date must not be after to_date')
    request = digest([query, lower, upper, direction, match, selection.workspace_ids])
    page = decode_cursor(cursor, kind="timeline", undated=True)
    if page and page['request'] != request:
        raise PageError('invalid_cursor', 'the cursor belongs to a different query, date range, direction or workspace')
    try:
        policy = policy_snapshot()
        degradations = [] if searcher is not None else ['corpus_index_unavailable']
        present = memory_backend is not None and memory_backend.store_path.exists()
        with ExitStack() as stack:
            index_state = None
            if searcher is not None:
                index_revision = stack.enter_context(searcher.read_snapshot(
                    workspace_ids=selection.workspace_ids, include_memory=False, include_vectors=False,
                ))
                index_state = [searcher.resolved_db_path, metadata.get_meta(searcher.conn, 'rebuild_nonce'),
                               index_revision]
            reader = stack.enter_context(memory_backend.query_snapshot()) if present else None
            conn = searcher.conn if searcher is not None else reader._connection() if reader else None
            words = _words(query, conn) if conn is not None else []
            state = digest([index_state, reader.query_revision() if reader else None, access_binding(policy)])
            if page and page['state'] != state:
                raise PageError('cursor_stale', 'timeline data or access changed; restart without a cursor')
            after = page['after'] if page else None
            corpus, floor = ((_corpus_page(searcher, selection, query, words, match, lower, upper,
                                           after, direction))
                             if searcher is not None else ([], None))
            memory, unreadable = (_memory_page(reader, policy['consent'], query, words, match,
                                               lower, upper, after, direction)
                                  if reader else ([], False))
            if unreadable:
                degradations.append('memory_record_unreadable')
            ordered = sorted(corpus + memory, key=lambda item: (item['sort_at'], item['reference']),
                             reverse=direction == 'newest_first')
            if floor is not None:
                # The source lane stopped where its budget ran out, so nothing
                # past that point has been looked at yet and cannot be shown.
                def within(item, bound=floor):
                    key = (item['sort_at'], item['reference'])
                    return key <= bound if direction == 'oldest_first' else key >= bound

                ordered = [item for item in ordered if within(item)]
            if (access_binding(policy_snapshot()) != access_binding(policy)
                    or (memory_backend is not None and memory_backend.store_path.exists()) != present):
                raise PageError('cursor_stale', 'timeline data or access changed; restart without a cursor')
        positions = ordered[:PAGE_SIZE]
        # A full page continues from its last position. A page the source
        # lane cut short continues from where that lane stopped looking, so
        # the passages it never examined are read rather than skipped.
        if len(ordered) > PAGE_SIZE:
            resume = (positions[-1]['sort_at'], positions[-1]['reference'])
        elif floor is not None:
            resume = floor
        else:
            resume = None
        items = [item for item in positions if not item.get('_omitted')]
        continuation = encode_cursor(request, state, resume, kind="timeline") if resume is not None else None
        return {'items': items, 'cursor': continuation, 'direction': direction,
                'matching': match, 'from_date': from_date, 'to_date': to_date,
                'degradations': degradations}
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise PageError('cursor_stale', 'timeline data changed during the read; restart without a cursor') from exc
    except ReadPoolUnavailable as exc:
        raise PageError('retrieval_busy', str(exc)) from exc
