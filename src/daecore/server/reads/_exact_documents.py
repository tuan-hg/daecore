"""Whole indexed documents as a lane of the exact reads, beside memory and passages.

A document is one file the reader may see, whatever passages search cut it
into. It is read only when the request names it, so a count never holds a
file beside its own passages. Listing and counting share one selection and
confirm words with one routine over the file's whole text.
"""
from __future__ import annotations

from typing import Any

from daecore.memory.filter_sql import range_sql
from daecore.memory.filtering import Filters, within
from daecore.read_vocabulary import DOCUMENT, INAPPLICABLE, LINK_GROUPS, bucket
from daecore.request_deadline import check_read_budget
from daecore.server.reads.dating import (
    DATE_DIMENSIONS,
    DateBuckets,
    dated_sql,
    day_placement,
    sort_key_sql,
)
from daecore.server.reads.link_rows import LinkedDocument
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
                  calendar: Calendar = UTC_CALENDAR, count_passages: bool = False):
    """Ordered rows of the documents the reader may see, without their text.

    The same path in two selected workspaces is two documents. A mirrored
    file an import already represents is not one: it belongs to its source.
    ``count_passages`` adds how many passages each was cut into, which a
    condition on that number adds by itself.
    """
    conn = snapshot.searcher.conn
    # Visibility only tests rows, so a whole listing reads the table once, in order, and a named file is sought.
    admitted, values = IndexLinkView(
        conn, selection.workspace_ids, roots=snapshot.link_roots()).document_predicate(alias='documents')
    params: list[Any] = [*values]
    clauses: list[str] = []
    if filters.source_path is not None:
        admitted += (f" AND documents.workspace_id IN ({','.join('?' for _ in selection.workspace_ids)}) "
                     'AND documents.source_path = ?')
        params.extend((*selection.workspace_ids, filters.source_path))
    if filters.dated is not None:
        clauses.append(dated_sql('d') if filters.dated else f"NOT ({dated_sql('d')})")
    if filters.recorded is not None:
        dated, dated_params = recorded_clauses('d', filters.recorded, by_words=False)
        clauses.extend(dated)
        params.extend(dated_params)
    if filters.origin_workspace is not None:
        clauses.append('+d.workspace_id = ?')
        params.append(filters.origin_workspace)
    if filters.format is not None:
        clauses.append(f"d.format IN ({','.join('?' for _ in filters.format)})")
        params.extend(filters.format)
    if filters.heading is not None:
        # Titles are read once and tested as the table is read: a common one would cost a lookup for each of its files.
        # The outline's first row is the file itself and has no title.
        clauses.append('+d.id IN (SELECT o.document_id FROM document_outline o WHERE o.title = ?)')
        params.append(filters.heading)
    if filters.passages is not None:
        clause, clause_params = range_sql('d.passages', filters.passages)
        clauses.append(clause)
        params.extend(clause_params)
    descending = order == 'newest_first'
    direction = 'DESC' if descending else 'ASC'
    key = sort_key_sql('d', descending=descending, calendar=calendar)
    if after is not None:
        clauses.append(f'({key}, d.id) {"<" if descending else ">"} (?, ?)')
        params.extend(after)
    # The passages search cut the file into, counted as a passage selection counts them.
    passages = ("(SELECT COUNT(*) FROM chunks p WHERE p.workspace_id = documents.workspace_id "
                "AND p.source_path = documents.source_path AND p.memory_id IS NULL AND p.invalid_at IS NULL "
                "AND p.corpus_state = 'live') AS passages, "
                if filters.passages is not None or count_passages else '')
    sql = (f'WITH d AS (SELECT documents.id, documents.workspace_id, documents.source_path, documents.format, {passages}'
           f'{document_timeline_sql("documents")} FROM documents WHERE {admitted}) '
           f'SELECT d.*, {key} AS recorded_key FROM d'
           + (' WHERE ' + ' AND '.join(clauses) if clauses else '')
           + f' ORDER BY recorded_key {direction}, d.id {direction}')
    if limit is not None:
        sql += ' LIMIT ?'
        params.append(limit)
    with day_placement(conn, calendar):
        return conn.execute(sql, params).fetchall()


def linked_document(row) -> LinkedDocument:
    """The document of a selected row as the holder its link conditions read."""
    return LinkedDocument(str(row['id']), str(row['workspace_id']), str(row['source_path']))


def document_match(conn, row, *, matcher, query, size=None, link_read=None) -> ExactMatch | None:
    """The document as a listed match, or None when its text does not hold the words asked for,
    is not of the ``size`` asked for or its links do not meet the link conditions."""
    body = read_whole_text(conn, str(row['id']))
    if body is None:
        raise ValueError('a selected document has no readable text')
    if size is not None and not within(len(body), size):
        return None
    span = matcher.first_span(query, body) if query else None
    if query is not None and span is None:
        return None
    if link_read is not None and not link_read.matches(linked_document(row)):
        return None
    position = Position(str(row['recorded_key']), str(row['id']))
    facts = RecordFacts(
        kind='source_projection', recorded_at=row['timeline_at'], time_basis=row['time_basis'],
        time_precision=row['timeline_precision'], current=True,
        workspace_id=row['workspace_id'], source_path=row['source_path'],
        link_counts=link_read.link_counts(str(row['id'])) if link_read is not None else None,
    )
    return ExactMatch(position.id, position, body, span, facts)


def document_number(conn, row, number: str) -> int:
    """One of the two numbers a whole document carries: the length of its text, or its passages."""
    if number == 'passages':
        return int(row['passages'])
    body = read_whole_text(conn, str(row['id']))
    if body is None:
        raise ValueError('a selected document has no readable text')
    return len(body)


def _group_keys(row, dimension: str, dates: DateBuckets | None, body: str | None) -> list:
    """The buckets of ``dimension`` one document is counted in; ``body`` is its text when a grouping reads it."""
    if dimension == 'size':
        return [bucket('size', len(body))]
    if dimension in DATE_DIMENSIONS:
        dated = row['timeline_basis'] != 'updated_at'
        return dates.keys(dimension, dates.day(row['timeline_at'], row['timeline_precision']) if dated else None)
    return [_GROUP_VALUES[dimension](row) if dimension in _GROUP_VALUES else INAPPLICABLE]


def count_documents(snapshot, selection, filters: Filters, dimensions: tuple[str, ...], *, matcher,
                    dates: DateBuckets | None = None, measured: str | None = None, link_read=None,
                    link_condition=None) -> dict[str, Any]:
    """The selection's documents, their groups and their files, confirmed as a listing confirms them.

    ``dates`` places each document's date when a grouping reads it,
    ``measured`` names the number whose tally the count and each group carry,
    and ``link_read`` confirms the link conditions and gives the link splits' values.
    With ``link_condition``, the one condition of a count of links, the total
    and the groups count each document's links of that condition.
    """
    from ._exact_reports import Tally, bucket_keys

    conn = snapshot.searcher.conn
    counted: dict[tuple, int] = {}
    tallies: dict[tuple, Tally] = {}
    whole = Tally()
    files: list[tuple[str, str]] = []
    links = 0
    link_dims = tuple(dimension for dimension in dimensions if dimension in LINK_GROUPS)
    plain_dims = [dimension for dimension in dimensions if dimension not in link_dims]
    # A file's text is read only when words, a size condition, a size grouping or a measure of size needs it.
    reads_text = (filters.query is not None or filters.size is not None or 'size' in dimensions
                  or measured == 'size')
    for row in document_rows(snapshot, selection, filters, count_passages=measured == 'passages'):
        check_read_budget()
        match = document_match(conn, row, matcher=matcher, query=filters.query, size=filters.size) if reads_text else None
        if reads_text and match is None:
            continue
        if link_read is not None and not link_read.matches(linked_document(row)):
            continue
        files.append((str(row['workspace_id']), str(row['source_path'])))
        body = match.body if match is not None else None
        plain = {dimension: _group_keys(row, dimension, dates, body) for dimension in plain_dims}
        if link_condition is not None:
            # One count per link; a link without a value of a grouped split is in none of its buckets.
            values = link_read.row_values(linked_document(row), link_condition, link_dims)
            links += len(values)
            for value in values:
                if None not in value:
                    for key in bucket_keys(dimensions, plain, [(link_dims, [value])]):
                        counted[key] = counted.get(key, 0) + 1
            continue
        value = None if measured is None else len(body) if measured == 'size' else int(row['passages'])
        if value is not None:
            whole.add(value)
        joint = [(link_dims, link_read.split_keys(linked_document(row)))] if link_dims else []
        for key in bucket_keys(dimensions, plain, joint):
            counted[key] = counted.get(key, 0) + 1
            if value is not None:
                tallies.setdefault(key, Tally()).add(value)
    groups = [{'key': dict(zip(dimensions, key, strict=True)), 'records': records,
               **({'tally': tallies[key]} if measured is not None else {})}
              for key, records in counted.items()] if dimensions else []
    total = links if link_condition is not None else len(files)
    return {'total': total, 'groups': groups, 'files': files, **({'tally': whole} if measured is not None else {})}
