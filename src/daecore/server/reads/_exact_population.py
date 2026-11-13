"""Eligibility and text confirmation shared by pages and statistics."""
from __future__ import annotations

import json
from typing import Any

from daecore.classifier.labels import classification_state, evidence_roles
from daecore.documents.excerpts import unframed_text
from daecore.evidence_dates import passage_basis
from daecore.memory.canonical.query_projection import (
    padded_time_sql,
    records_phrase_query,
    records_word_query,
)
from daecore.memory.filter_sql import (
    label_filter_sql,
    memory_size_sql,
    range_sql,
    read_memory_size,
    retired_how_sql,
    stored_frame,
)
from daecore.memory.filtering import Filters, within
from daecore.memory.records.origin_rights import HEADER_LENGTH_KEY, recorded_time
from daecore.read_vocabulary import INAPPLICABLE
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

from ._exact_types import (
    Creator,
    ExactMatch,
    Omission,
    Position,
    RecordFacts,
)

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
)

_MEMORY_COLUMNS = (
    f"rec.id, rec.origin, rec.origin_subtype, rec.created_at, {_RECORDED_KEY} AS recorded_key, "
    "rec.invalid_at, rec.superseded_by, rec.pending_winner_for, "
    f"{padded_time_sql('rec.dormant_at')} AS dormant_at, rec.tier_mode, "
    f"{padded_time_sql('rec.auto_long_until')} AS auto_long_until, "
    "json_extract(rec.payload, '$.workspace_id') AS workspace_id, "
    "json_extract(rec.payload, '$.metadata.corroboration_origins') AS corroboration_origins, "
    "json_extract(rec.payload, '$.metadata._daecore_source_kind') AS source_provider"
)


def _fts_query(query: CompiledQuery) -> str:
    if query.mode == 'phrase' and not query.has_identifiers:
        return records_phrase_query(' '.join(word for part in query.parts for word in part.words))
    return ' OR '.join('(' + records_word_query(group, every=True) + ')' for group in query.candidate_groups)


def memory_match(row, *, reader, creators, contract, labels_readable, now_text, matcher, query, memory_read,
                 link_read=None, name_read=None, lineage=None):
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.records.origin_rights import mirrored_header_length
    from daecore.memory.records.schema import revision_is_current
    from daecore.time_utils import format_time

    position = Position(str(row['recorded_key']), str(row['id']))
    try:
        observation = reader.observe_record(position.id)
    except MemoryStoreIntegrityError:
        observation = None
    if observation is None:
        return Omission(position, 'memory_record_unreadable')
    record = observation.record
    body = unframed_text(record.content, mirrored_header_length(record))
    span = matcher.first_span(query, body) if query else None
    if query is not None and span is None:
        return None
    if link_read is not None and not link_read.matches(record):
        return None
    if name_read is not None and not name_read.matches(record.id):
        return None
    if lineage is not None and not within(memory_read.lineage_members(record.id), lineage):
        return None
    owned = str(row['origin']) == 'authored'
    roles = evidence_roles({'facet_posteriors': json.loads(row['facet_posteriors']) if row['facet_posteriors'] else None,
                            'classifier_version': row['classifier_version'], 'tau_version': row['tau_version']})
    creator = creators.get(position.id)
    lifecycle, tier = lifecycle_and_tier(row, owned=owned, now_text=now_text)
    recorded_at, time_basis = recorded_time(record.origin, record.created_at, record.metadata)
    facts = RecordFacts(
        kind='owned_memory' if owned else 'source_projection', recorded_at=recorded_at,
        time_basis=time_basis, time_precision='instant',
        current=revision_is_current(invalid_at=row['invalid_at'], superseded_by=row['superseded_by'],
                                    pending_winner_for=row['pending_winner_for']),
        roles=tuple(roles) if roles is not None else None,
        content_types=tuple(json.loads(row['content_types'])) if row['content_types'] else None,
        workspace_id=row['workspace_id'], source_provider=row['source_provider'] if not owned else None,
        created_by=Creator(creator.get('client'), creator.get('model')) if creator else None,
        classification=(classification_state(contract=contract, labeled=row['label_input_digest'] is not None).value
                        if labels_readable else None),
        citations=int(row['citation_count'] or 0) if owned else None,
        lifecycle=lifecycle if owned else None, tier=tier if owned else None,
        invalid_at=format_time(record.invalid_at) if record.invalid_at else None,
        memory_revision=observation.memory_revision,
        memory_facts=memory_read.facts(observation),
        named_file=next(iter(name_read.files(record.id)), None) if name_read else None,
        named_file_match=next(iter(name_read.files(record.id).values()), None) if name_read else None,
        link_counts=link_read.link_counts(record.id) if link_read else None,
    )
    return ExactMatch(position.id, position, body, span, facts)


def passage_body(row) -> str:
    """A passage's own words: its parser frame is never searched."""
    from daecore.retrieval.context_composer import passage_body

    return passage_body({'text': row['content'], 'header_length': row['header_length']})


def corpus_match(row, *, contract, labels_readable, matcher, query):

    body = passage_body(row)
    span = matcher.first_span(query, body) if query else None
    if query is not None and span is None:
        return None
    position = Position(str(row['recorded_key']), str(row['id']))
    roles = evidence_roles({**row, 'facet_posteriors': json.loads(row['facet_posteriors']) if row['facet_posteriors'] else None})
    types = row.get('content_types')
    facts = RecordFacts(
        kind='source_projection', recorded_at=row['timeline_at'],
        time_basis=passage_basis(row['timeline_basis'], row['stored_basis']),
        time_precision=row['timeline_precision'], current=True,
        roles=tuple(roles) if roles is not None else None,
        content_types=tuple(json.loads(types)) if types else None,
        classification=(classification_state(contract=contract, labeled=row['label_input_digest'] is not None).value
                        if labels_readable else None),
        workspace_id=row['workspace_id'], source_path=row['source_path'], section_path=row['section_path'],
    )
    return ExactMatch(position.id, position, body, span, facts)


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


def _memory_predicate(filters: Filters, *, consent: dict, now_text: str, database: str = 'main',
                      contract: str | None = None, link_read=None) -> tuple[str, list[Any]]:
    from daecore.memory.filter_sql import memory_filter_sql
    from daecore.memory.policy import canonical_selection_sql

    eligibility, eligible_params = canonical_selection_sql(consent, database=database)
    selected, params = memory_filter_sql(filters, now_text=now_text, database=database, contract=contract)
    clauses = [f'({eligibility})', selected]
    params = [*eligible_params, *params]
    if filters.links is not None:
        from daecore.server.reads.browse_links import link_candidates_sql

        linked, linked_params = link_candidates_sql(filters.links, consent=consent,
                                                    landed=link_read.landed_memories)
        clauses.append(linked)
        params.extend(linked_params)
    return ' AND '.join(clauses), params


def memory_rows(reader, filters: Filters, *, consent: dict, now_text: str, order: str,
                 after: tuple[str, str] | None, limit: int | None, include_payload: bool = False,
                 include_body: bool = False, include_citations: bool = True, include_retirement: bool = False,
                 include_size: bool = False, link_read=None, name_read=None, contract: str | None = None):
    """Ordered memory rows of the selection; ``include_retirement`` adds how each one ended and
    ``include_size`` the length of its own text."""
    if filters.links is not None and link_read is None:
        raise ValueError('a links filter requires the paired index and canonical snapshot')
    conn = link_read.conn if link_read is not None else reader._connection()
    database = 'canonical_memory' if link_read is not None else 'main'
    if include_size or filters.size is not None:
        read_memory_size(conn)
    predicate, params = _memory_predicate(filters, consent=consent, now_text=now_text,
                                          database=database, contract=contract, link_read=link_read)
    if filters.named_file is not None:
        if name_read is None:
            raise ValueError('a named-file filter requires its canonical presence read')
        predicate += ' AND r.id IN (SELECT value FROM json_each(?))'
        params.append(json.dumps(name_read.matching_ids()))
    direction = 'DESC' if order == 'newest_first' else 'ASC'
    if after is not None:
        comparison = '<' if direction == 'DESC' else '>'
        predicate += f' AND ({_RECORDED_KEY}, r.id) {comparison} (?, ?)'
        params.extend(after)
    # Chronology pages seek the time index. A phrase supplies its own small
    # candidate set, so make rowid lookups drive that query instead of scanning
    # the chronology and probing the text index once per unrelated record.
    if filters.query is not None and all(filters.query.candidate_groups):
        # Match the same normalized word sequence that the body was indexed
        # with. CROSS JOIN keeps selective text hits as the outer loop even
        # before SQLite has collected statistics for a newly built store.
        relation = (f'{database}.records_fts CROSS JOIN {database}.record_queries r ON r.rowid = records_fts.rowid '
                    f'CROSS JOIN {database}.records rec ON rec.id = r.id')
        predicate = 'records_fts MATCH ? AND ' + predicate
        params.insert(0, _fts_query(filters.query))
    else:
        relation = (f'{database}.record_queries r INDEXED BY idx_records_timeline '
                    f'CROSS JOIN {database}.records rec ON r.id = rec.id')
    bound = ''
    if limit is not None:
        bound = ' LIMIT ?'
        params.append(limit)
    # Text hits arrive unordered, so the page is chosen by its keys alone and
    # only its rows read their JSON columns. Bounding both orderings keeps each
    # sort to the page's rows.
    citations = ''
    if include_citations:
        from daecore.memory.citation_lookup import assertion_count_sql

        citations = ', ' + assertion_count_sql('rec.payload') + ' AS citation_count'
    extra = f', {retired_how_sql(database=database)} AS retired_how' if include_retirement else ''
    extra += f', {memory_size_sql()} AS size' if include_size else ''
    label_join, label_params = _label_join('rec.classifier_input_digest', contract, database=database)
    params.extend(label_params)
    if limit is not None:
        params.append(limit)
    sql = (
        f'WITH page AS MATERIALIZED (SELECT r.id, {_RECORDED_KEY} AS recorded_key FROM {relation} '
        f'WHERE {predicate} ORDER BY recorded_key {direction}, r.id {direction}{bound}) '
        f'SELECT {"rec.payload, " if include_payload else ""}{_STORED_BODY if include_body else ""}'
        f'{_MEMORY_COLUMNS}, {_label_columns(contract)}{citations}{extra} '
        f'FROM page CROSS JOIN {database}.record_queries r ON r.id = page.id '
        f'CROSS JOIN {database}.records rec ON rec.id = page.id {label_join} '
        f'ORDER BY page.recorded_key {direction}, page.id {direction}{bound}'
    )
    return conn.execute(sql, tuple(params))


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


def lifecycle_and_tier(row, *, owned: bool, now_text: str) -> tuple[str, str]:
    """The derived attention and tier labels of one row at the read instant.

    Both are derived from stored deadlines by the lifecycle engine's own
    rule. Mirrored records carry neither, and a retired memory keeps deadlines
    it no longer follows, so both are inapplicable.
    """
    from daecore.memory.records.lifecycle import tier_for_mode
    from daecore.memory.records.schema import revision_is_current

    current = revision_is_current(invalid_at=row['invalid_at'], superseded_by=row['superseded_by'],
                                  pending_winner_for=row['pending_winner_for'])
    if not owned or not current or row['dormant_at'] is None or row['tier_mode'] is None:
        return INAPPLICABLE, INAPPLICABLE
    lifecycle = 'active' if str(row['dormant_at']) > now_text else 'dormant'
    auto_long = row['auto_long_until'] is not None and str(row['auto_long_until']) > now_text
    return lifecycle, tier_for_mode(str(row['tier_mode']), auto_long=auto_long).value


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
    # A passage orders by its own date, else its document's date; one known
    # only by when its revision was first indexed comes after every date.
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
