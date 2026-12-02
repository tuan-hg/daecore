"""Eligibility and text confirmation shared by pages and statistics."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from daecore import read_vocabulary as vocabulary
from daecore.documents.excerpts import unframed_text
from daecore.memory.canonical import recall_returns
from daecore.memory.canonical.query_projection import records_phrase_query, records_word_query
from daecore.memory.filter_sql import (
    label_filter_sql,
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
from daecore.storage.index.search_atoms import day_position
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


def _label_columns(contract: str | None, *, alias: str = 'label') -> str:
    fields = {'input_digest': 'label_input_digest', 'content_types': 'content_types',
              'posteriors': 'facet_posteriors', 'classifier_version': 'classifier_version',
              'tau_version': 'tau_version'}
    return ', '.join(f"{alias + '.' + column if contract is not None else 'NULL'} AS {name}"
                     for column, name in fields.items())


def _label_join(input_expr: str, contract: str | None, *, database: str) -> tuple[str, list[Any]]:
    if contract is None:
        return '', []
    return (f' LEFT JOIN {database}.facet_labels label '
            f'ON label.input_digest = {input_expr} AND label.contract = ?', [contract])


def corpus_relation(contract: str | None, *, membership: bytes | None = None) -> tuple[str, list[Any]]:
    relation = ('search_occurrences c' if membership is None else
                'daecore_matches(?) m CROSS JOIN search_occurrences c ON c.atom_id=m.atom_id')
    params = [] if membership is None else [membership]
    if contract is not None:
        relation += ' JOIN chunks ch ON ch.id = c.id'
        join, values = _label_join('ch.classifier_input_digest', contract, database='canonical_memory')
        relation += join
        params.extend(values)
    return relation, params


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
        label_join, label_params = _label_join('rec.classifier_input_digest', self.snapshot.label_contract,
                                               database=database)
        # The limit bounds the choice of the page and the read of its rows, either side of the label join.
        bound = '' if limit is None else ' LIMIT ?'
        bounds = [] if limit is None else [limit]
        params = [*params, *bounds, *label_params, *bounds]
        # Text hits arrive unordered, so the page is chosen by its keys alone and
        # only its rows read their JSON columns. Bounding both orderings keeps each
        # sort to the page's rows.
        retirement_join = f'CROSS JOIN {database}.record_queries r ON r.id = page.id ' if columns.retirement else ''
        sql = (
            f'WITH {ctes}page AS MATERIALIZED (SELECT r.id, {key} AS recorded_key{page_facts} FROM {relation} '
            f'WHERE {predicate} ORDER BY recorded_key {direction}, r.id {direction}{bound}) '
            f'SELECT {selected} '
            f'FROM page {retirement_join}'
            f'CROSS JOIN {database}.records rec ON rec.id = page.id {label_join} '
            f'ORDER BY page.recorded_key {direction}, page.id {direction}{bound}'
        )
        return conn.execute(sql, tuple(params))

    def _predicate(self, database: str) -> tuple[str, list[Any]]:
        """What the reader may see and the selection's conditions on stored fields and links."""
        from daecore.memory.filter_sql import memory_filter_sql
        from daecore.memory.policy import canonical_selection_sql

        consent = self.snapshot.policy['consent']
        eligibility, eligible_params = canonical_selection_sql(consent, database=database)
        selected, params = memory_filter_sql(self.filters, database=database,
                                             contract=self.snapshot.label_contract)
        clauses = [f'({eligibility})', selected]
        params = [*eligible_params, *params]
        if self.filters.links is not None:
            from daecore.server.reads.browse_links import link_candidates_sql

            linked, linked_params = link_candidates_sql(self.filters.links, consent=consent,
                                                        landed=self.link_read.landed_memories)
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
                f'{_MEMORY_COLUMNS}, {_label_columns(self.snapshot.label_contract)}{citations}{extra}')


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
    clauses, params = [dated_sql(alias)], []
    first_day, last_day = (None if day is None else day_position(day.isoformat()) for day in recorded.days)
    covered = [(first_day, last_day), *([recorded.hull] if recorded.hull else [])]

    def within(low, high, *parts):
        for operator, bound in (('>=', low), ('<=', high)):
            if bound is not None:
                parts += (f'{column} {operator} ?',)
                params.append(bound)
        # A range open at both ends restricts nothing.
        return ' AND '.join(parts) or '1'

    lows, highs = [low for low, _ in covered], [high for _, high in covered]
    clauses.append(within(None if None in lows else min(lows), None if None in highs else max(highs)))
    day_arm = within(first_day, last_day, f"{alias}.timeline_precision = 'day'")
    instants, instant_params = recorded.sql(column)
    params.extend(instant_params)
    clauses.append(f"(({day_arm}) OR ({alias}.timeline_precision <> 'day' AND {instants}))")
    return clauses, params


def corpus_predicate(filters: Filters, selection, *, contract: str | None = None) -> tuple[list[str], list[Any]]:
    """The WHERE clauses a corpus page and its statistics share, over alias ``c``."""
    from daecore.retrieval.selection import ChunkSelection

    allowed = ChunkSelection.corpus() & ChunkSelection.workspaces(selection.workspace_ids)
    clauses = [f'({allowed.sql})']
    params: list[Any] = list(allowed.parameters)
    if filters.dated is not None:
        clauses.append(dated_sql('c') if filters.dated else f"NOT ({dated_sql('c')})")
    if filters.recorded is not None:
        dated, dated_params = recorded_clauses('c', filters.recorded, by_words=filters.query is not None)
        clauses.extend(dated)
        params.extend(dated_params)
    label_clauses, label_params = label_filter_sql(
        filters, input_expr='(SELECT classifier_input_digest FROM chunks WHERE id = c.id)',
        contract=contract, database='canonical_memory',
    )
    clauses.extend(label_clauses)
    params.extend(label_params)
    if filters.origin_workspace is not None:
        clauses.append('c.workspace_id = ?')
        params.append(filters.origin_workspace)
    if filters.source_path is not None:
        clauses.append(f'{PASSAGE_PATH_SQL} = ?')
        params.append(filters.source_path)
    if filters.size is not None:
        clause, clause_params = range_sql(PASSAGE_SIZE_SQL, filters.size)
        clauses.append(clause)
        params.extend(clause_params)
    return clauses, params


def corpus_rows(searcher, selection, filters: Filters, *, order: str, after: tuple[str, str] | None, limit: int | None, membership: bytes | None = None,
                 calendar: Calendar = UTC_CALENDAR, contract: str | None = None):
    """Ordered passage rows whose text the caller reads with ``hydrate_text_rows``."""
    conn = searcher.conn
    direction = 'DESC' if order == 'newest_first' else 'ASC'
    # A passage orders by its document's date; one known only by when its
    # revision was first indexed comes after every date.
    key = sort_key_sql('c', descending=direction == 'DESC', calendar=calendar)
    clauses, predicate_params = corpus_predicate(filters, selection, contract=contract)
    params: list[Any] = [*predicate_params]
    if after is not None:
        comparison = '<' if direction == 'DESC' else '>'
        clauses.append(f'({key}, c.id) {comparison} (?, ?)')
        params.extend(after)
    relation, relation_params = corpus_relation(contract, membership=membership)
    params = [*relation_params, *params]
    page_sql = (
        f'SELECT c.id, {key} AS recorded_key, c.timeline_at, c.timeline_basis, c.timeline_precision, '
        f'{_label_columns(contract)} FROM {relation} '
        f'WHERE {" AND ".join(clauses)} ORDER BY recorded_key {direction}, c.id {direction}'
    )
    if limit is not None:
        page_sql += ' LIMIT ?'
        params.append(limit)
    with day_placement(conn, calendar):
        return conn.execute(
            f'WITH page AS MATERIALIZED ({page_sql}) '
            'SELECT c.id, c.content_ref, c.content_length, c.header_length, c.source, c.source_path, '
            'c.section_path, c.workspace_id, '
            'page.label_input_digest, page.content_types, page.facet_posteriors, '
            'page.classifier_version, page.tau_version, c.corpus_state, '
            'page.timeline_at, page.timeline_basis, page.timeline_precision, page.recorded_key, '
            f"{STORED_BASIS_SQL.format(alias='c')} AS stored_basis FROM page JOIN chunks c ON c.id = page.id "
            f'ORDER BY page.recorded_key {direction}, page.id {direction}',
            tuple(params),
        ).fetchall()
