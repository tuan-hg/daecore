"""Whole indexed documents as a lane of the exact reads, beside memory and passages.

A document is one file the reader may see, whatever passages search cut it
into. It is read only when the request names it, so a count never holds a
file beside its own passages. Listing and counting share one selection and
confirm words with one routine over the file's whole text.
"""
from __future__ import annotations

from itertools import product
from typing import Any

from daecore.memory.filtering import Filters
from daecore.read_vocabulary import DOCUMENT, INAPPLICABLE
from daecore.request_deadline import check_read_budget
from daecore.server.reads.dating import (
    DATE_DIMENSIONS,
    DateBuckets,
    dated_sql,
    day_placement,
    sort_key_sql,
)
from daecore.storage.index.document_reads import read_whole_text
from daecore.storage.index.link_view import IndexLinkView
from daecore.storage.index.search_atoms import document_timeline_sql
from daecore.time_utils import UTC_CALENDAR, Calendar

from ._exact_population import recorded_clauses
from ._exact_types import ExactMatch, Position, RecordFacts

# What a document says of itself for each grouping; every other fact is one it cannot carry.
_GROUP_VALUES = {'id_prefix': lambda row: DOCUMENT, 'state': lambda row: 'current',
                 'origin_workspace': lambda row: row['workspace_id'], 'format': lambda row: row['format']}


def document_rows(snapshot, selection, filters: Filters, *, order: str = 'oldest_first',
                  after: tuple[str, str] | None = None, limit: int | None = None,
                  calendar: Calendar = UTC_CALENDAR):
    """Ordered rows of the documents the reader may see, without their text.

    The same path in two selected workspaces is two documents. A mirrored
    file an import already represents is not one: it belongs to its source.
    """
    conn = snapshot.searcher.conn
    admitted, values = IndexLinkView(conn, selection.workspace_ids, roots=snapshot.link_roots()).document_selection()
    params: list[Any] = [*values]
    clauses: list[str] = []
    if filters.dated is not None:
        clauses.append(dated_sql('d') if filters.dated else f"NOT ({dated_sql('d')})")
    if filters.recorded is not None:
        dated, dated_params = recorded_clauses('d', filters.recorded, by_words=False)
        clauses.extend(dated)
        params.extend(dated_params)
    if filters.origin_workspace is not None:
        clauses.append('d.workspace_id = ?')
        params.append(filters.origin_workspace)
    if filters.source_path is not None:
        clauses.append('d.source_path = ?')
        params.append(filters.source_path)
    if filters.format is not None:
        clauses.append(f"d.format IN ({','.join('?' for _ in filters.format)})")
        params.extend(filters.format)
    if filters.heading is not None:
        # The outline's first row is the file itself and has no title.
        clauses.append('EXISTS (SELECT 1 FROM document_outline o WHERE o.document_id = d.id AND o.title = ?)')
        params.append(filters.heading)
    descending = order == 'newest_first'
    direction = 'DESC' if descending else 'ASC'
    key = sort_key_sql('d', descending=descending, calendar=calendar)
    if after is not None:
        clauses.append(f'({key}, d.id) {"<" if descending else ">"} (?, ?)')
        params.extend(after)
    sql = (f'WITH d AS (SELECT documents.id, documents.workspace_id, documents.source_path, documents.format, '
           f'{document_timeline_sql("documents")} FROM documents WHERE documents.id IN ({admitted})) '
           f'SELECT d.*, {key} AS recorded_key FROM d'
           + (' WHERE ' + ' AND '.join(clauses) if clauses else '')
           + f' ORDER BY recorded_key {direction}, d.id {direction}')
    if limit is not None:
        sql += ' LIMIT ?'
        params.append(limit)
    with day_placement(conn, calendar):
        return conn.execute(sql, params).fetchall()


def document_match(conn, row, *, matcher, query) -> ExactMatch | None:
    """The document as a listed match, or None when its text does not hold the words asked for."""
    body = read_whole_text(conn, str(row['id']))
    if body is None:
        raise ValueError('a selected document has no readable text')
    span = matcher.first_span(query, body) if query else None
    if query is not None and span is None:
        return None
    position = Position(str(row['recorded_key']), str(row['id']))
    facts = RecordFacts(
        kind='source_projection', recorded_at=row['timeline_at'], time_basis=row['time_basis'],
        time_precision=row['timeline_precision'], current=True, roles=None, content_types=None,
        workspace_id=row['workspace_id'], source_path=row['source_path'],
    )
    return ExactMatch(position.id, position, body, span, facts)


def _group_keys(row, dimension: str, dates: DateBuckets | None) -> list:
    """The buckets of ``dimension`` one document is counted in."""
    if dimension in DATE_DIMENSIONS:
        dated = row['timeline_basis'] != 'updated_at'
        return dates.keys(dimension, dates.day(row['timeline_at'], row['timeline_precision']) if dated else None)
    return [_GROUP_VALUES[dimension](row) if dimension in _GROUP_VALUES else INAPPLICABLE]


def count_documents(snapshot, selection, filters: Filters, dimensions: tuple[str, ...], *, matcher,
                    dates: DateBuckets | None = None) -> dict[str, Any]:
    """The selection's documents, their groups and their files, confirmed as a listing confirms them.

    ``dates`` places each document's date when a grouping reads it.
    """
    conn = snapshot.searcher.conn
    counted: dict[tuple, int] = {}
    files: list[tuple[str, str]] = []
    for row in document_rows(snapshot, selection, filters):
        check_read_budget()
        if filters.query is not None and document_match(conn, row, matcher=matcher, query=filters.query) is None:
            continue
        files.append((str(row['workspace_id']), str(row['source_path'])))
        for key in product(*(_group_keys(row, dimension, dates) for dimension in dimensions)):
            counted[key] = counted.get(key, 0) + 1
    groups = [{'key': dict(zip(dimensions, key, strict=True)), 'records': records}
              for key, records in counted.items()] if dimensions else []
    return {'total': len(files), 'groups': groups, 'files': files}
