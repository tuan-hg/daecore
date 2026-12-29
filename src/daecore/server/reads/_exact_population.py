"""Eligibility and text confirmation shared by pages and statistics."""
from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter
from typing import Any

from daecore import read_vocabulary as vocabulary
from daecore.documents.excerpts import unframed_text
from daecore.memory.canonical import recall_returns
from daecore.memory.canonical.query_projection import records_phrase_query, records_word_query
from daecore.memory.filter_sql import (
    memory_size_sql,
    range_sql,
    read_memory_size,
    retired_how_sql,
    stored_frame,
)
from daecore.memory.filtering import Filters
from daecore.memory.records.contracts import ANNOTATIONS_KEY
from daecore.memory.records.origin_rights import HEADER_LENGTH_KEY
from daecore.server.reads.dating import (
    STORED_BASIS_SQL,
    dated_sql,
    day_placement,
    sort_key_sql,
)
from daecore.storage.index.search_atoms import day_position, placed_dates_sql
from daecore.storage.index.text_match import (
    CompiledQuery,
)
from daecore.time_utils import UTC_CALENDAR, Calendar

from ._exact_snapshot import Snapshot

_RECORDED_KEY = 'r.timeline_at'
# The path of the file a passage ``c`` of the search view comes from; the view itself carries no path.
PASSAGE_PATH_SQL = '(SELECT passage.source_path FROM chunks passage WHERE passage.id = c.id)'
# The length in characters of a passage's text after the frame its parser prepended.
PASSAGE_SIZE_SQL = ('(SELECT passage.content_length - passage.header_length FROM chunks passage '
                    'WHERE passage.id = c.id)')
# Every passage by its workspace and file, read from the one index that holds its size and date too.
PASSAGE_FACTS_SQL = 'chunks c INDEXED BY idx_chunks_workspace_source'
FACT_SIZE_SQL = 'c.content_length - c.header_length'
# Looking up one passage by its date costs about as much as reading the facts of this many.
_FACTS_PER_LOOKUP = 40
_DATE_SAMPLE = 400

# A record's stored words, their revision binding and its mirrored frame, read
# without decoding the whole payload. A payload naming another record or other
# words is unreadable, as the page reader finds it; the frame's JSON type keeps
# a non-integer value malformed.
_STORED_BODY = (
    "rec.content AS stored_content, "
    "coalesce(json_extract(rec.payload, '$.id') = rec.id "
    "AND json_extract(rec.payload, '$.content') = rec.content, 0) AS stored_readable, "
    "json_extract(rec.payload, '$.correction_revision_identity') AS stored_revision, "
    f"json_type(rec.payload, '$.metadata.{HEADER_LENGTH_KEY}') AS frame_type, "
    f"json_extract(rec.payload, '$.metadata.{HEADER_LENGTH_KEY}') AS frame_value, "
    f"json_extract(rec.payload, '$.metadata.{ANNOTATIONS_KEY}') AS stored_notes, "
)

_MEMORY_COLUMNS = (
    "rec.id, rec.origin, rec.origin_subtype, rec.created_at, page.recorded_key, "
    "rec.invalid_at, rec.superseded_by, rec.pending_winner_for, "
    "json_extract(rec.payload, '$.workspace_id') AS workspace_id, "
    "json_extract(rec.payload, '$.metadata.corroboration_origins') AS corroboration_origins, "
    "json_extract(rec.payload, '$.metadata._daecore_source_kind') AS source_provider"
)


def _fts_query(query: CompiledQuery) -> str:
    if query.mode == 'phrase' and not query.has_identifiers:
        return records_phrase_query(' '.join(word for part in query.parts for word in part.words))
    return ' OR '.join('(' + records_word_query(group, every=True) + ')' for group in query.candidate_groups)


def passage_body(row) -> str:
    """A passage's own words: its parser frame is never searched."""
    from daecore.retrieval.context_composer import passage_body

    return passage_body({'text': row['content'], 'header_length': row['header_length']})


@dataclass(frozen=True)
class MemoryColumns:
    """What a read of memory rows carries beside what every row has."""

    # The whole stored record, for a reader of its links.
    payload: bool = False
    # The stored words and what binds them to the record, to confirm words without decoding the record.
    body: bool = False
    # How many citations the memory makes.
    citations: bool = True
    # How a retired memory ended.
    retirement: bool = False
    # The length of the memory's own text.
    size: bool = False
    # Columns of the per-memory delivery aggregate needed by the count.
    return_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class MemoryPopulation:
    """The memory one read selects: its conditions, and the readers that conditions on links and named
    files need."""

    snapshot: Snapshot
    filters: Filters
    link_read: Any = None
    name_read: Any = None

    def rows(self, columns: MemoryColumns, *, order: str, after: tuple[str, str] | None = None,
             limit: int | None = None, return_order: str | None = None):
        """The population's memory rows in ``order``, past ``after``, at most ``limit`` of them."""
        filters, link_read = self.filters, self.link_read
        if filters.links is not None and link_read is None:
            raise ValueError('a links filter requires the paired index and canonical snapshot')
        conn = link_read.conn if link_read is not None else self.snapshot.reader._connection()
        database = 'canonical_memory' if link_read is not None else 'main'
        if columns.size or filters.size is not None:
            read_memory_size(conn)
        direction = 'DESC' if order == 'newest_first' else 'ASC'
        relation, predicate, params = self._candidates(database)
        ctes, key = '', _RECORDED_KEY
        if filters.filters_returns or return_order is not None or columns.return_fields:
            ctes = f'candidates AS MATERIALIZED (SELECT r.id, r.timeline_at FROM {relation} WHERE {predicate}), '
            relation, predicate, values, key = self._returns(database, return_order, clients='return_clients' in columns.return_fields)
            params.extend(values)
        if after is not None:
            comparison = '<' if direction == 'DESC' else '>'
            predicate += f' AND ({key}, r.id) {comparison} (?, ?)'
            params.extend(after)
        selected = self._selected(columns, database)
        page_facts = ''.join(f', f.{name}' for name in columns.return_fields)
        selected += ''.join(f', page.{name}' for name in columns.return_fields)
        # The limit bounds both the choice of the page and the read of its rows.
        bound = '' if limit is None else ' LIMIT ?'
        bounds = [] if limit is None else [limit]
        params = [*params, *bounds, *bounds]
        # Text hits arrive unordered, so the page is chosen by its keys alone and
        # only its rows read their JSON columns. Bounding both orderings keeps each
        # sort to the page's rows.
        retirement_join = f'CROSS JOIN {database}.record_queries r ON r.id = page.id ' if columns.retirement else ''
        sql = (
            f'WITH {ctes}page AS MATERIALIZED (SELECT r.id, {key} AS recorded_key{page_facts} FROM {relation} '
            f'WHERE {predicate} ORDER BY recorded_key {direction}, r.id {direction}{bound}) '
            f'SELECT {selected} '
            f'FROM page {retirement_join}'
            f'CROSS JOIN {database}.records rec ON rec.id = page.id '
            f'ORDER BY page.recorded_key {direction}, page.id {direction}{bound}'
        )
        return conn.execute(sql, tuple(params))

    def _predicate(self, database: str) -> tuple[str, list[Any]]:
        """What the reader may see and the selection's conditions on stored fields and links."""
        from daecore.memory.filter_sql import memory_filter_sql
        from daecore.memory.policy import canonical_selection_sql

        consent = self.snapshot.policy['consent']
        eligibility, eligible_params = canonical_selection_sql(consent, database=database)
        selected, params = memory_filter_sql(self.filters, database=database)
        clauses = [f'({eligibility})', selected]
        params = [*eligible_params, *params]
        if self.filters.links is not None:
            from daecore.server.reads.browse_links import link_candidates_sql

            linked, linked_params = link_candidates_sql(self.filters.links, consent=consent,
                                                        landed=self.link_read.landed_memories,
                                                        held=self.link_read.held)
            clauses.append(linked)
            params.extend(linked_params)
        return ' AND '.join(clauses), params

    def _returns(self, database: str, order: str | None, *, clients: bool) -> tuple[str, str, list[Any], str]:
        """Join the candidates to one aggregate, including saved memories with no replies."""
        filters = self.filters
        match = None
        params = []
        clauses = []
        if filters.returned_by_recall is not None:
            match, params = filters.return_days.sql('returned_at') if filters.return_days is not None else ('1', [])
            if 'client' in filters.returned_by_recall:
                match = f'({match}) AND requester IS ?'
                params.append(filters.returned_by_recall['client'])
            clauses.append('f.matching_reply = 1')
        facts = recall_returns.facts_sql(database=database, memory_ids_sql='SELECT id FROM candidates',
                                         matching_reply=match, clients=clients)
        if filters.last_returned_by_recall is not None:
            predicate, bounds = filters.last_returned_by_recall.sql('f.last_returned_by_recall')
            clauses.extend(('f.last_returned_by_recall IS NOT NULL', predicate))
            params.extend(bounds)
        key = "coalesce(f.last_returned_by_recall, '')" if order == vocabulary.LATEST_RETURN else _RECORDED_KEY
        for name in vocabulary.RETURN_COUNTS:
            number = f'coalesce(f.{name}, 0)'
            if order == name:
                key = f"printf('%020d', {number})"
            if (bounds := getattr(filters, name)) is not None:
                predicate, values = range_sql(number, bounds)
                clauses.append(predicate)
                params.extend(values)
        return f'candidates r LEFT JOIN ({facts}) f ON f.memory_id = r.id', ' AND '.join(clauses) or '1', params, key

    def _candidates(self, database: str) -> tuple[str, str, list[Any]]:
        """The relation the page's rows are chosen from, the condition they meet and its parameters."""
        filters = self.filters
        predicate, params = self._predicate(database)
        if filters.named_file is not None:
            if self.name_read is None:
                raise ValueError('a named-file filter requires its canonical presence read')
            predicate += ' AND r.id IN (SELECT value FROM json_each(?))'
            params.append(json.dumps(self.name_read.matching_ids()))
        if filters.code_references == 'flagged':
            predicate += ' AND r.id IN (SELECT value FROM json_each(?))'
            params.append(json.dumps(self.snapshot.flagged_names().ids))
        # Chronology pages seek the time index. A phrase supplies its own small
        # candidate set, so make rowid lookups drive that query instead of scanning
        # the chronology and probing the text index once per unrelated record.
        if filters.query is not None and all(filters.query.candidate_groups):
            # Match the same normalized word sequence that the body and the notes
            # were indexed with. CROSS JOIN keeps selective text hits as the outer
            # loop even before SQLite has collected statistics for a newly built store.
            relation = (f'(SELECT rowid AS hit FROM {database}.records_fts WHERE records_fts MATCH ? '
                        f'UNION SELECT rowid FROM {database}.notes_fts WHERE notes_fts MATCH ?) hits '
                        f'CROSS JOIN {database}.record_queries r ON r.rowid = hits.hit '
                        f'CROSS JOIN {database}.records rec ON rec.id = r.id')
            params[:0] = [_fts_query(filters.query)] * 2
        else:
            relation = (f'{database}.record_queries r INDEXED BY idx_records_timeline '
                        f'CROSS JOIN {database}.records rec ON r.id = rec.id')
        return relation, predicate, params

    def _selected(self, columns: MemoryColumns, database: str) -> str:
        """The columns each row carries."""
        citations = ''
        if columns.citations:
            from daecore.memory.citation_lookup import assertion_count_sql

            citations = ', ' + assertion_count_sql('rec.payload') + ' AS citation_count'
        extra = f', {retired_how_sql(database=database)} AS retired_how' if columns.retirement else ''
        extra += f', {memory_size_sql()} AS size' if columns.size else ''
        return (f'{"rec.document AS payload, " if columns.payload else ""}{_STORED_BODY if columns.body else ""}'
                f'{_MEMORY_COLUMNS}{citations}{extra}')


def stored_body(row) -> str | None:
    """A memory's own words from its stored content, or None when they cannot be trusted.

    Counting reads only what decides membership: the stored words, bound to the
    record as record validation binds them, and the mirrored frame. An owned
    identity derives from its words; an imported one names its source, so its
    stored revision binds the words instead. A whole decoded record is the page
    reader's concern, since a page also shows the record's facts; another
    malformed field omits the record from a page without changing the count.
    """
    from daecore.memory.records.contracts import correction_revision_identity, memory_id
    from daecore.memory.records.origin_rights import frame_length

    if not row['stored_readable']:
        return None
    record_id, content, origin = str(row['id']), row['stored_content'], str(row['origin'])
    stored = stored_frame(row['frame_type'], row['frame_value'])
    try:
        if origin == 'authored':
            if memory_id(content) != record_id:
                return None
        # An absent revision is derived when the record is read, so only a
        # stored one can disagree.
        elif row['stored_revision'] not in (None, correction_revision_identity(record_id, content)):
            return None
        return unframed_text(content, frame_length(origin, content, stored))
    except ValueError:
        return None


def stored_notes(row) -> list[dict[str, Any]] | None:
    """A memory's notes from its stored record, checked as reading the record checks them, or None when
    reading the record would refuse them."""
    from daecore.memory.records.metadata import validate_annotation_collections

    raw = row['stored_notes']
    if raw is None:
        return []
    try:
        notes = json.loads(raw) if isinstance(raw, str) else raw
        validate_annotation_collections({ANNOTATIONS_KEY: notes})
    except (ValueError, TypeError):
        return None
    return notes


def matched_note(matcher, query, notes) -> str | None:
    """The id of the first note whose own words hold ``query``, when the memory's text does not.

    Each note is matched alone, so words split between two notes, or between a
    note and the text, match nothing.
    """
    return next((note.get('note_id') for note in notes if matcher.matches(query, note['content'])), None)


def recorded_clauses(alias: str, recorded, *, by_words: bool) -> tuple[list[str], list[Any]]:
    """Whether a passage or document under ``alias`` is dated within ``recorded``.

    One known only by when it was first indexed has no date to bound. A date
    known only to the day matches by that day, at its stored position; any
    other time by the selection's spans. One range covering both keeps a
    single seek on the timeline index, which an OR of the two would split in
    two. With a word filter the matched words drive the lookup instead: a
    unary plus keeps the bounds off that index, which, without planner
    statistics, SQLite would otherwise rescan once per matched word.
    """
    column = f'+{alias}.timeline_at' if by_words else f'{alias}.timeline_at'
    span, params = _covering_span(column, recorded)
    day_arm, day_params = _between(column, *_day_bounds(recorded))
    instants, instant_params = recorded.sql(column)
    return ([dated_sql(alias), span, f"(({alias}.timeline_precision = 'day' AND {day_arm}) OR "
             f"({alias}.timeline_precision <> 'day' AND {instants}))"], [*params, *day_params, *instant_params])


def _day_bounds(recorded) -> tuple[str | None, str | None]:
    first, last = (None if day is None else day_position(day.isoformat()) for day in recorded.days)
    return first, last


def _between(column: str, low: str | None, high: str | None) -> tuple[str, list[str]]:
    parts = [(f'{column} {operator} ?', bound) for operator, bound in (('>=', low), ('<=', high)) if bound is not None]
    # A range open at both ends restricts nothing.
    return ' AND '.join(part for part, _ in parts) or '1', [bound for _, bound in parts]


def _covering_span(column: str, recorded) -> tuple[str, list[str]]:
    """The one range that holds every position ``recorded`` can match."""
    covered = [_day_bounds(recorded), *([recorded.hull] if recorded.hull else [])]
    lows, highs = [low for low, _ in covered], [high for _, high in covered]
    return _between(column, None if None in lows else min(lows), None if None in highs else max(highs))


def _served_workspaces(filters: Filters, selection) -> list[str]:
    return [workspace for workspace in selection.workspace_ids if filters.origin_workspace in (None, workspace)]


def number_position(value: int) -> str:
    """A number as a sort position: its digits padded, so text order is number order."""
    return f'{value:020d}'


def _live_facts(filters: Filters, selection) -> tuple[list[str], list[Any]]:
    """The conditions but those on dates of a selection without words or a path, over ``PASSAGE_FACTS_SQL``."""
    from daecore.retrieval.selection import ChunkSelection

    allowed = ChunkSelection.corpus() & ChunkSelection.workspaces(_served_workspaces(filters, selection))
    clauses, params = [f'({allowed.sql})'], list(allowed.parameters)
    if filters.size is not None:
        clause, clause_params = range_sql(FACT_SIZE_SQL, filters.size)
        clauses.append(clause)
        params.extend(clause_params)
    return clauses, params


def fact_groups(filters: Filters, selection, columns: Mapping[str, str], *, by_date: bool = False) -> tuple[str, str, list[Any]]:
    """The selection's passages counted from their facts as the relation ``held``, one row of ``records`` for each value
    of ``columns``, and the condition on its rows.

    A condition on dates, or ``by_date``, also splits them by written date. Each date is placed on the timeline once,
    not for each passage that carries it.
    """
    clauses, params = _live_facts(filters, selection)
    dates, date_params = _date_clauses(filters, 'held')
    if dated := by_date or bool(dates):
        columns = {**columns, 'corpus_date': 'c.corpus_date'}
    selected = ', '.join([*(f'{value} AS {name}' for name, value in columns.items()), 'COUNT(*) AS records'])
    groups = (f"SELECT {selected} FROM {PASSAGE_FACTS_SQL} WHERE {' AND '.join(clauses)}"
              + (f" GROUP BY {', '.join(columns.values())}" if columns else ''))
    return (f"WITH {placed_dates_sql(groups) if dated else f'held AS ({groups})'}", ' AND '.join(dates) or '1',
            [*params, *date_params])


def dates_hold_few(conn, filters: Filters, selection) -> bool:
    """Whether the range of dates holds few enough passages to look each one up on the timeline, where reading the facts
    of every passage would cost more. A sample tells: either way finds the same passages."""
    workspaces = _served_workspaces(filters, selection)
    rows = int(conn.execute('SELECT MAX(rowid) FROM chunks').fetchone()[0] or 0)
    if rows < _DATE_SAMPLE:
        return True
    # Steps of the golden ratio spread over the rows without falling into step with dates that repeat.
    sample = {1 + number * 0x9E3779B1 % rows for number in range(_DATE_SAMPLE)}
    dates, params = _date_clauses(filters, 'held')
    met, chosen = conn.execute(
        'WITH ' + placed_dates_sql(
            'SELECT corpus_date FROM chunks WHERE rowid IN (SELECT value FROM json_each(?)) AND memory_id IS NULL '
            f"AND +workspace_id IN ({','.join('?' for _ in workspaces)})")
        + f" SELECT COUNT(*), coalesce(SUM({' AND '.join(dates)}), 0) FROM held",
        (json.dumps(list(sample)), *workspaces, *params)).fetchone()
    # Of the rows the sample met: other workspaces and the numbers of removed passages add nothing to either cost.
    return chosen * _FACTS_PER_LOOKUP <= met


def _date_clauses(filters: Filters, alias: str, *, by_words: bool = False) -> tuple[list[str], list[Any]]:
    clauses, params = [], []
    if filters.dated is not None:
        clauses.append(dated_sql(alias) if filters.dated else f'NOT ({dated_sql(alias)})')
    if filters.recorded is not None:
        dated, dated_params = recorded_clauses(alias, filters.recorded, by_words=by_words)
        clauses.extend(dated)
        params.extend(dated_params)
    return clauses, params


def corpus_predicate(filters: Filters, selection) -> tuple[list[str], list[Any]]:
    """The WHERE clauses a corpus page and its statistics share, over alias ``c``."""
    from daecore.retrieval.selection import ChunkSelection

    workspaces = _served_workspaces(filters, selection)
    allowed = ChunkSelection.corpus() & (
        ChunkSelection.workspaces(workspaces) if filters.source_path is None
        else ChunkSelection.file(workspaces, filters.source_path, seek=filters.query is None))
    dates, date_params = _date_clauses(filters, 'c', by_words=filters.query is not None)
    clauses = [f'({allowed.sql})', *dates]
    params: list[Any] = [*allowed.parameters, *date_params]
    if filters.source_path is not None:
        # The file's identity ignores how separators are written; the stored path decides.
        clauses.append(f'{PASSAGE_PATH_SQL} = ?')
        params.append(filters.source_path)
    if filters.size is not None:
        clause, clause_params = range_sql(PASSAGE_SIZE_SQL, filters.size)
        clauses.append(clause)
        params.extend(clause_params)
    return clauses, params


def _page_passages(conn, selection, filters: Filters, *, by_size: bool, descending: bool,
                   after: tuple[str, str] | None, limit: int, calendar: Calendar) -> list[str]:
    """The next ``limit`` passages by date or size, in no order, opening few that the page does not reach.

    The facts give how many passages hold each date or size, which places the page before any passage is opened.
    """
    clauses, fact_params = _live_facts(filters, selection)
    if by_size:
        if filters.dated is not None or filters.recorded is not None:
            groups, dates, params = fact_groups(filters, selection, {})
            clauses.append(f"coalesce(c.corpus_date, '') IN ({groups} SELECT coalesce(corpus_date, '') FROM held WHERE {dates})")
            fact_params += params
        groups = (f'WITH held AS (SELECT {FACT_SIZE_SQL} AS stored, COUNT(*) AS records FROM {PASSAGE_FACTS_SQL} '
                  f"WHERE {' AND '.join(clauses)} GROUP BY 1)")
        dates, params, stored, value, key = '1', fact_params, 'stored', FACT_SIZE_SQL, "printf('%020d', stored)"
    else:
        groups, dates, params = fact_groups(filters, selection, {}, by_date=True)
        stored, value = 'corpus_date', 'c.corpus_date'
        key = sort_key_sql('held', descending=descending, calendar=calendar)
    if after is not None:
        dates, params = f"{dates} AND {key} {'<=' if descending else '>='} ?", [*params, after[0]]
    where = ' AND '.join(clauses)
    ids, whole, wanted = [], set(), limit
    with day_placement(conn, calendar), closing(conn.execute(
            f'{groups} SELECT {key} AS place, {stored}, records FROM held WHERE {dates} '
            f"ORDER BY place {'DESC' if descending else 'ASC'}", params)) as places:
        for place, rows in groupby(places, key=itemgetter(0)):
            values, counts = zip(*((row[1], row[2]) for row in rows), strict=True)
            passages, bound = sum(counts), after[1] if after is not None and place == after[0] else None
            if bound is None and passages <= wanted:
                whole.update(values)
                wanted -= passages
            else:
                found = _first_ids(conn, f'{where} AND {_one_of(value)}', (*fact_params, *_stored_values(values)),
                                   passages=passages, bound=bound, descending=descending, limit=wanted)
                ids += found
                wanted -= len(found)
            if not wanted:
                break
    if whole:
        ids += [str(row[0]) for row in conn.execute(
            f'SELECT c.id FROM {PASSAGE_FACTS_SQL} WHERE {where} AND {_one_of(value)}', (*fact_params, *_stored_values(whole)))]
    return ids


def _one_of(value: str) -> str:
    return f'({value} IN (SELECT value FROM json_each(?)) OR (? AND {value} IS NULL))'


def _stored_values(values) -> tuple[str, bool]:
    return json.dumps([value for value in values if value is not None]), None in values


def _first_ids(conn, where: str, params, *, passages: int, bound: str | None, descending: bool, limit: int) -> list[str]:
    """The first ``limit`` ids past ``bound`` among the ``passages`` that ``where`` selects, which share one position.

    Many are met by walking every id in order; few are read and sorted, whichever opens fewer rows.
    """
    direction, before = ('DESC', '<') if descending else ('ASC', '>')
    # '`' follows '_', so the bounds hold every corpus id.
    bound = bound if bound is not None else ('corp`' if descending else 'corp_')
    rows = int(conn.execute('SELECT MAX(rowid) FROM chunks').fetchone()[0] or 0)
    walk = passages * passages > limit * rows
    relation = 'chunks c INDEXED BY sqlite_autoindex_chunks_1' if walk else PASSAGE_FACTS_SQL
    return [str(row[0]) for row in conn.execute(
        f'SELECT c.id FROM {relation} WHERE {where} AND c.id {before} ? ORDER BY c.id {direction} LIMIT ?',
        (*params, bound, limit))]


def corpus_rows(searcher, selection, filters: Filters, *, order: str, after: tuple[str, str] | None, limit: int,
                 membership: bytes | None = None, by_size: bool = False, calendar: Calendar = UTC_CALENDAR):
    """Ordered passage rows whose text the caller reads with ``hydrate_text_rows``.

    ``by_size`` orders them by their size, equal sizes by id, in place of their date.
    """
    conn = searcher.conn
    descending = order == 'newest_first'
    direction = 'DESC' if descending else 'ASC'
    ids = None
    if (filters.query is None and filters.source_path is None
            and (filters.recorded is None or by_size or filters.size is not None
                 or not dates_hold_few(conn, filters, selection))):
        ids = _page_passages(conn, selection, filters, by_size=by_size, descending=descending, after=after, limit=limit,
                             calendar=calendar)
    # A passage orders by its document's date; one known only by when its
    # revision was first indexed comes after every date.
    key = (f"printf('%020d', {PASSAGE_SIZE_SQL})" if by_size
           else sort_key_sql('c', descending=descending, calendar=calendar))
    clauses, predicate_params = corpus_predicate(filters, selection)
    params: list[Any] = [*predicate_params]
    if after is not None:
        comparison = '<' if direction == 'DESC' else '>'
        clauses.append(f'({key}, c.id) {comparison} (?, ?)')
        params.extend(after)
    relation = 'search_occurrences c'
    if membership is not None:
        relation = f'daecore_matches(?) m CROSS JOIN {relation} ON c.atom_id=m.atom_id'
        params = [membership, *params]
    elif ids is not None:
        relation = f'json_each(?) listed CROSS JOIN {relation} ON c.id=listed.value'
        params = [json.dumps(ids), *params]
    page_sql = (
        f'SELECT c.id, {key} AS recorded_key, c.timeline_at, c.timeline_basis, c.timeline_precision '
        f'FROM {relation} '
        f'WHERE {" AND ".join(clauses)} ORDER BY recorded_key {direction}, c.id {direction} LIMIT ?'
    )
    params.append(limit)
    with day_placement(conn, calendar):
        return conn.execute(
            f'WITH page AS MATERIALIZED ({page_sql}) '
            'SELECT c.id, c.content_ref, c.content_length, c.header_length, c.source, c.source_path, '
            'c.section_path, c.workspace_id, c.corpus_state, '
            'page.timeline_at, page.timeline_basis, page.timeline_precision, page.recorded_key, '
            f"{STORED_BASIS_SQL.format(alias='c')} AS stored_basis FROM page JOIN chunks c ON c.id = page.id "
            f'ORDER BY page.recorded_key {direction}, page.id {direction}',
            tuple(params),
        ).fetchall()
