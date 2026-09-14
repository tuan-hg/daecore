"""Keyword chronology over dated source and canonical memory snapshots."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
from contextlib import ExitStack
from datetime import UTC, date, datetime, time

from daecore.retrieval.selection import ChunkSelection
from daecore.time_utils import sortable_time as _stamp

PAGE_SIZE = 20
_CURSOR_KEY = secrets.token_bytes(32)
_CURSOR_EPOCH = secrets.token_hex(16)


class TimelineError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _date_bound(value: str | None, *, upper=False) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or re.fullmatch(r'\d{4}-\d{2}-\d{2}', value) is None:
        raise TimelineError('invalid_request', 'date bounds must use YYYY-MM-DD')
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise TimelineError('invalid_request', 'date bounds must be valid calendar dates') from exc
    return _stamp(datetime.combine(parsed, time.max if upper else time.min, UTC).isoformat())


def _terms(text: str) -> frozenset[str]:
    from daecore.retrieval.lexical import MAX_TERMS

    # Preserve single-character chronology keywords; refuse an oversized
    # request instead of silently omitting part of the matching population.
    terms = frozenset(re.findall(r'[^\W_]+', text.lower()))
    if len(terms) > MAX_TERMS:
        raise TimelineError('invalid_request', f'query must contain at most {MAX_TERMS} distinct keywords')
    return terms


def _keyword_query(terms) -> str:
    return ' OR '.join('"' + term + '"' for term in sorted(terms)) or '""'


def _decode_cursor(cursor: str | None) -> dict | None:
    if cursor is None:
        return None
    try:
        if not isinstance(cursor, str) or len(cursor) > 2048:
            raise ValueError('invalid cursor size')
        raw = base64.b64decode(cursor + '=' * (-len(cursor) % 4), altchars=b'-_', validate=True)
        signature, body = raw[:32], raw[32:]
        if not hmac.compare_digest(signature, hmac.digest(_CURSOR_KEY, body, 'sha256')):
            raise ValueError('invalid cursor signature')
        payload = json.loads(body)
        if not isinstance(payload, dict) or set(payload) != {'epoch', 'request', 'state', 'after'}:
            raise ValueError('invalid cursor fields')
        if payload['epoch'] != _CURSOR_EPOCH:
            raise TimelineError('cursor_stale', 'the serving process changed; restart without a cursor')
        after = payload['after']
        if (not isinstance(after, list) or len(after) != 2
                or not all(isinstance(value, str) for value in after)
                or _stamp(after[0]) != after[0]):
            raise ValueError('invalid cursor position')
        return payload
    except TimelineError:
        raise
    except (ValueError, TypeError, KeyError) as exc:
        raise TimelineError('invalid_cursor', 'invalid continuation; restart without a cursor') from exc


def _encode_cursor(request, state, after) -> str:
    body = json.dumps({'epoch': _CURSOR_EPOCH, 'request': request, 'state': state,
                       'after': after}, sort_keys=True, separators=(',', ':')).encode()
    return base64.urlsafe_b64encode(hmac.digest(_CURSOR_KEY, body, 'sha256') + body).decode().rstrip('=')


def _window_sql(timestamp, identity, lower, upper, after, direction):
    clauses, params = [f'{timestamp} IS NOT NULL'], []
    for bound, comparison in ((lower, '>='), (upper, '<=')):
        if bound is not None:
            clauses.append(f'{timestamp} {comparison} ?')
            params.append(bound)
    if after:
        comparison = '>' if direction == 'oldest_first' else '<'
        clauses.append(f'({timestamp}, {identity}) {comparison} (?, ?)')
        params.extend(after)
    return ' AND '.join(clauses), params


def _corpus_page(searcher, selection, terms, lower, upper, after, direction):
    from daecore.retrieval.lexical import match_parameter, matching

    conn = searcher.conn
    local = searcher._query_connections
    matched = match_parameter(matching(lambda: local.connection, [' '.join(sorted(terms))], owner=local.dense_owner))
    order = 'ASC' if direction == 'oldest_first' else 'DESC'
    timestamp = 'c.timeline_at'
    window, params = _window_sql(timestamp, 'c.id', lower, upper, after, direction)
    allowed = ChunkSelection.corpus() & ChunkSelection.workspaces(selection.workspace_ids)
    # Complete keyword/date eligibility is evaluated on compact metadata.
    # Only the selected page reads passage bodies and file provenance.
    rows = conn.execute(
        f'WITH page AS MATERIALIZED (SELECT c.id, {timestamp} AS timeline_at '
        'FROM daecore_matches(?) m CROSS JOIN search_occurrences c ON c.atom_id=m.atom_id '
        f'WHERE ({allowed.sql}) AND ({window}) '
        f'ORDER BY timeline_at {order}, c.id {order} LIMIT ?) '
        'SELECT c.id, c.content_ref, c.source_path, c.section_path, c.workspace_id, page.timeline_at '
        'FROM page JOIN chunks c ON c.id=page.id '
        f'ORDER BY page.timeline_at {order}, page.id {order}',
        (matched, *allowed.parameters, *params, PAGE_SIZE + 1),
    ).fetchall()
    from daecore.storage.index_payloads import hydrate_text_rows

    rows = hydrate_text_rows(conn, rows)
    return [{'reference': row['id'], 'text': row['content'], 'kind': 'source_projection',
             'source_path': row['source_path'], 'section_path': row['section_path'],
             'workspace_id': row['workspace_id'], 'timeline_at': row['timeline_at'],
             'time_basis': 'corpus_date', 'time_precision': 'day'} for row in rows]


def _memory_page(reader, consent, terms, lower, upper, after, direction):
    from daecore.memory.backend_errors import MemoryStoreIntegrityError
    from daecore.memory.policy import canonical_selection_sql
    from daecore.sync.consent import imported_record_is_eligible

    conn = reader._connection()
    order = 'ASC' if direction == 'oldest_first' else 'DESC'
    timestamp = 'r.timeline_at'
    window, params = _window_sql(timestamp, 'r.id', lower, upper, after, direction)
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
        (_keyword_query(terms), *params, *eligible_params, PAGE_SIZE + 1),
    ).fetchall()
    items, unreadable = [], False
    for row in rows:
        try:
            record = reader.get_record(row['id'])
        except MemoryStoreIntegrityError:
            unreadable = True
            record = None
        if record is None or not imported_record_is_eligible(record, consent):
            items.append({'reference': row['id'], 'timeline_at': row['timeline_at'], '_omitted': True})
            continue
        items.append({'reference': record.id,
                      'text': record.content, 'kind': 'owned_memory' if record.is_owned else 'source_projection',
                      'timeline_at': row['timeline_at'], 'time_precision': 'instant',
                      'time_basis': ('valid_at' if record.valid_at else
                                     'observed_at' if record.observed_at else 'created_at'),
                      'valid_at': record.valid_at.isoformat() if record.valid_at else None,
                      'invalid_at': record.invalid_at.isoformat() if record.invalid_at else None,
                      'superseded_by': record.superseded_by})
    return items, unreadable


def timeline_page(query, *, searcher, memory_backend, selection, policy_snapshot,
                  from_date=None, to_date=None, direction='oldest_first', cursor=None):
    """Read both database lanes without model calls and merge their dated pages.

    Recheck registry/consent plus both revisions before returning. Each database
    owns an independent read transaction; no request shares mutable handles.
    """
    from daecore import storage
    from daecore.memory.backend_errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.read_pool import ReadPoolUnavailable

    if direction not in ('oldest_first', 'newest_first'):
        raise TimelineError('invalid_request', 'direction must be oldest_first or newest_first')
    if not isinstance(query, str) or not query.strip() or len(query) > 2000:
        raise TimelineError('invalid_request', 'query must contain 1 to 2000 characters')
    terms = _terms(query)
    if not terms:
        raise TimelineError('invalid_request', 'query must contain a keyword')
    lower, upper = _date_bound(from_date), _date_bound(to_date, upper=True)
    if lower and upper and lower > upper:
        raise TimelineError('invalid_request', 'from_date must not be after to_date')
    request = _digest([query, lower, upper, direction, selection.workspace_ids])
    page = _decode_cursor(cursor)
    if page and page['request'] != request:
        raise TimelineError('invalid_cursor', 'the cursor belongs to a different query, date range, direction or workspace')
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
                index_state = [searcher.resolved_db_path, storage.get_meta(searcher.conn, 'rebuild_nonce'),
                               index_revision]
            reader = stack.enter_context(memory_backend.query_snapshot()) if present else None
            state = _digest([index_state, reader.query_revision() if reader else None, policy])
            if page and page['state'] != state:
                raise TimelineError('cursor_stale', 'timeline data or access changed; restart without a cursor')
            after = page['after'] if page else None
            corpus = (_corpus_page(searcher, selection, terms, lower, upper, after, direction)
                      if searcher is not None else [])
            memory, unreadable = (_memory_page(reader, policy['consent'], terms, lower, upper, after, direction)
                                  if reader else ([], False))
            if unreadable:
                degradations.append('memory_record_unreadable')
            ordered = sorted(corpus + memory, key=lambda item: (item['timeline_at'], item['reference']),
                             reverse=direction == 'newest_first')
            if policy_snapshot() != policy or (memory_backend is not None and memory_backend.store_path.exists()) != present:
                raise TimelineError('cursor_stale', 'timeline data or access changed; restart without a cursor')
        positions = ordered[:PAGE_SIZE]
        items = [item for item in positions if not item.get('_omitted')]
        continuation = (_encode_cursor(request, state, (positions[-1]['timeline_at'], positions[-1]['reference']))
                        if len(ordered) > PAGE_SIZE else None)
        return {'items': items, 'cursor': continuation, 'direction': direction,
                'matching': 'any_keyword', 'from_date': from_date, 'to_date': to_date,
                'degradations': degradations}
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise TimelineError('cursor_stale', 'timeline data changed during the read; restart without a cursor') from exc
    except ReadPoolUnavailable as exc:
        raise TimelineError('retrieval_busy', str(exc)) from exc
