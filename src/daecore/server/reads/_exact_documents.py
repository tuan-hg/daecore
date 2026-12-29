"""Whole indexed documents as a lane of the exact reads, beside memory and passages.

A document is one file the reader may see, whatever passages search cut it
into. It is read only when the request names it, so a count never holds a
file beside its own passages. Listing and counting share one selection and
confirm words with one routine over the file's whole text.
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Any

from daecore.memory.filter_sql import range_sql
from daecore.memory.filtering import Filters
from daecore.read_vocabulary import DOCUMENT, INAPPLICABLE, LINK_GROUPS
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

from . import _exact_reports as reports
from ._exact_population import recorded_clauses
from ._exact_types import ExactMatch, Position, RecordFacts

# What a document says of itself for each grouping, over the relation ``d``; every other fact is one it cannot carry.
_GROUP_SQL = {'id_prefix': f"'{DOCUMENT}'", 'state': "'current'", 'origin_workspace': 'd.workspace_id',
              'format': 'd.format', 'size': 'd.size'}


def _documents_sql(snapshot, selection, filters: Filters, *, count_passages: bool,
                   holding: tuple[str, tuple, bool] | None) -> tuple[str, list[str], list[Any]]:
    """The documents the reader may see as the relation ``d``, the conditions they meet and their parameters.

    The same path in two selected workspaces is two documents. A mirrored
    file an import already represents is not one: it belongs to its source.
    ``count_passages`` adds how many passages each was cut into, which a
    condition on that number adds by itself, and ``holding`` is the condition
    of :func:`documents_holding`.
    """
    conn = snapshot.searcher.conn
    count_passages = count_passages or filters.passages is not None
    # Visibility only tests rows, so a whole listing reads the table once, in order, and a named file is sought.
    admitted, values = IndexLinkView(
        conn, selection.workspace_ids, roots=snapshot.link_roots()).document_predicate(alias='documents')
    params: list[Any] = [*values]
    clauses: list[str] = []
    if filters.source_path is not None:
        admitted += (f" AND documents.workspace_id IN ({','.join('?' for _ in selection.workspace_ids)}) "
                     'AND documents.source_path = ?')
        params.extend((*selection.workspace_ids, filters.source_path))
    few = filters.source_path is not None
    if holding is not None:
        condition, condition_params, named = holding
        admitted += f' AND {condition}'
        params.extend(condition_params)
        few = few or named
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
    if filters.size is not None:
        clause, clause_params = range_sql('d.size', filters.size)
        clauses.append(clause)
        params.extend(clause_params)
    # The passages search cut the file into, counted as a passage selection counts them: once for all files in the
    # order their index keeps them, or for each of a few.
    passages, counted = '', ''
    if count_passages:
        live = "p.memory_id IS NULL AND p.invalid_at IS NULL AND p.corpus_state = 'live'"
        if few:
            passages = (f'(SELECT COUNT(*) FROM chunks p WHERE p.workspace_id = documents.workspace_id '
                        f'AND p.source_path = documents.source_path AND {live}) AS passages, ')
        else:
            passages = 'coalesce(n.passages, 0) AS passages, '
            counted = ('LEFT JOIN (SELECT p.workspace_id, p.source_path, COUNT(*) AS passages '
                       f'FROM chunks p INDEXED BY idx_chunks_workspace_source WHERE {live} '
                       'GROUP BY p.workspace_id, p.source_path) n '
                       'ON n.workspace_id = documents.workspace_id AND n.source_path = documents.source_path ')
    relation = ('d AS (SELECT documents.id, documents.workspace_id, documents.source_path, documents.format, '
                f'documents.whole_length AS size, {passages}{document_timeline_sql("documents")} '
                f'FROM documents {counted}WHERE {admitted})')
    return relation, clauses or ['1'], params


def document_rows(snapshot, selection, filters: Filters, *, order: str = 'oldest_first',
                  after: tuple[str, str] | None = None, limit: int | None = None,
                  calendar: Calendar = UTC_CALENDAR, count_passages: bool = False, number: str | None = None,
                  holding: tuple[str, tuple, bool] | None = None):
    """Ordered rows of the selected documents (see :func:`_documents_sql`), without their text.

    ``number`` orders them by their size or their passages, equal numbers by id, in place of their date.
    """
    conn = snapshot.searcher.conn
    relation, clauses, params = _documents_sql(snapshot, selection, filters,
                                               count_passages=count_passages or number == 'passages', holding=holding)
    descending = order == 'newest_first'
    direction = 'DESC' if descending else 'ASC'
    key = sort_key_sql('d', descending=descending, calendar=calendar) if number is None else f"printf('%020d', d.{number})"
    if after is not None:
        clauses.append(f'({key}, d.id) {"<" if descending else ">"} (?, ?)')
        params.extend(after)
    sql = (f"WITH {relation} SELECT d.*, {key} AS recorded_key FROM d WHERE {' AND '.join(clauses)} "
           f'ORDER BY recorded_key {direction}, d.id {direction}')
    if limit is not None:
        sql += ' LIMIT ?'
        params.append(limit)
    with day_placement(conn, calendar):
        return conn.execute(sql, params).fetchall()


def documents_holding(snapshot, filters: Filters) -> tuple[str, tuple, bool] | None:
    """The condition on a document whose text can hold the words asked for, or None to look at each. Its text decides."""
    return snapshot.searcher.documents_holding(filters.query) if filters.query is not None else None


def linked_document(row) -> LinkedDocument:
    """The document of a selected row as the holder its link conditions read."""
    return LinkedDocument(str(row['id']), str(row['workspace_id']), str(row['source_path']))


def document_match(conn, row, *, matcher, query, link_read=None) -> ExactMatch | None:
    """The document as a listed match, or None when its text does not hold the words asked for
    or its links do not meet the link conditions."""
    body = read_whole_text(conn, str(row['id']))
    if body is None:
        raise ValueError('a selected document has no readable text')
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


def _stored_groups(snapshot, selection, filters: Filters, dimensions: tuple[str, ...], *, dates, measured) -> dict[str, Any]:
    """The count of a selection that stored facts decide, taken in SQL without reading a document."""
    relation, clauses, params = _documents_sql(snapshot, selection, filters, count_passages=measured == 'passages',
                                               holding=None)
    values = {**_GROUP_SQL, **(dict.fromkeys(DATE_DIMENSIONS, dates.sql('d')) if dates is not None else {})}
    selected = [values.get(dimension, f"'{INAPPLICABLE}'") for dimension in dimensions]
    selected.append(f'd.{measured}' if measured else 'NULL')
    conn = snapshot.searcher.conn
    with dates.reading(conn) if dates is not None else nullcontext():
        rows = conn.execute(
            f"WITH {relation} SELECT {', '.join(selected)}, COUNT(*) FROM d WHERE {' AND '.join(clauses)} "
            f"GROUP BY {', '.join(str(index + 1) for index in range(len(selected)))}", params).fetchall()
    return reports.folded_counts(rows, dimensions, reports.stored_folds(dates), measured=measured is not None)


def _plain_value(row, dimension: str, dates: DateBuckets | None) -> Any:
    """One row's value of a dimension its own facts decide, as ``_stored_groups`` selects it."""
    if dimension in DATE_DIMENSIONS:
        dated = row['timeline_basis'] != 'updated_at'
        return dates.day(row['timeline_at'], row['timeline_precision']).isoformat() if dated else None
    return {'id_prefix': DOCUMENT, 'state': 'current', 'origin_workspace': row['workspace_id'], 'format': row['format'],
            'size': row['size']}.get(dimension, INAPPLICABLE)


def count_documents(snapshot, selection, filters: Filters, dimensions: tuple[str, ...], *, matcher,
                    dates: DateBuckets | None = None, measured: str | None = None, link_read=None,
                    link_condition=None, name_files: bool = False) -> dict[str, Any]:
    """The selection's documents and their groups, confirmed as a listing confirms them, and with ``name_files`` each
    one's workspace and path.

    ``dates`` places each document's date when a grouping reads it,
    ``measured`` names the number whose tally the count and each group carry,
    and ``link_read`` confirms the link conditions and gives the link splits' values.
    With ``link_condition``, the one condition of a count of links, the total
    and the groups count each document's links of that condition.
    """
    if filters.query is None and link_read is None and not name_files:
        return {**_stored_groups(snapshot, selection, filters, dimensions, dates=dates, measured=measured), 'files': []}
    conn = snapshot.searcher.conn
    counted: dict[tuple, int] = {}
    tallies: dict[tuple, reports.Tally] = {}
    whole = reports.Tally()
    files: list[tuple[str, str]] = []
    links = 0
    link_dims = tuple(dimension for dimension in dimensions if dimension in LINK_GROUPS)
    plain_dims = [dimension for dimension in dimensions if dimension not in link_dims]
    folds = reports.stored_folds(dates)
    for row in document_rows(snapshot, selection, filters, count_passages=measured == 'passages',
                             holding=documents_holding(snapshot, filters)):
        check_read_budget()
        # A file's text is read only when words need it.
        if filters.query is not None and document_match(conn, row, matcher=matcher, query=filters.query) is None:
            continue
        if link_read is not None and not link_read.matches(linked_document(row)):
            continue
        files.append((str(row['workspace_id']), str(row['source_path'])))
        plain = {dimension: reports.placed(folds, dimension, _plain_value(row, dimension, dates)) for dimension in plain_dims}
        if link_condition is not None:
            # One count per link; a link without a value of a grouped split is in none of its buckets.
            values = link_read.row_values(linked_document(row), link_condition, link_dims)
            links += len(values)
            for value in values:
                if None not in value:
                    for key in reports.bucket_keys(dimensions, plain, [(link_dims, [value])]):
                        counted[key] = counted.get(key, 0) + 1
            continue
        value = None if measured is None else int(row[measured])
        if value is not None:
            whole.add(value)
        joint = [(link_dims, link_read.split_keys(linked_document(row)))] if link_dims else []
        for key in reports.bucket_keys(dimensions, plain, joint):
            counted[key] = counted.get(key, 0) + 1
            if value is not None:
                tallies.setdefault(key, reports.Tally()).add(value)
    groups = [{'key': dict(zip(dimensions, key, strict=True)), 'records': records,
               **({'tally': tallies[key]} if measured is not None else {})}
              for key, records in counted.items()] if dimensions else []
    total = links if link_condition is not None else len(files)
    return {'total': total, 'groups': groups, 'files': files, **({'tally': whole} if measured is not None else {})}
