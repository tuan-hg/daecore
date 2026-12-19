"""A topic's history through browse: every dated match pages in either order, with no semantic top-k cap."""
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.filter_request import compile_filters
from daecore.memory.filtering import FilterError
from daecore.server.reads.exact import PageLimits
from daecore.server.reads.pagination import PageError
from daecore.server.scoping import CorpusWorkspaceSelection
from daecore.time_utils import Calendar, DateSelection
from tests._helpers.records import commit_test_records, make_record
from tests.retrieval.test_unique_text_ranking import _put
from tests.server.test_exact_search import read_browse

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def read_words(text, *, match='all', recorded_from=None, recorded_to=None, order='oldest_first', **dependencies):
    """Every revision whose own text holds ``text``, as the chronology recipe asks: oldest first, retired included."""
    raw = {'contains': text, 'match': match, 'state': 'all'}
    raw.update({key: value for key, value in (('recorded_from', recorded_from), ('recorded_to', recorded_to))
                if value is not None})
    return read_browse(compile_filters(raw, resolve_workspace=lambda value: value), order=order, **dependencies)


@pytest.fixture
def chronology(native_text_searcher, tmp_path):
    database = CanonicalDatabase(tmp_path / 'memory', b't' * 32)
    policy = {'consent': {}, 'workspaces': ['a']}

    def page(**kwargs):
        return read_words('anchor', searcher=native_text_searcher, memory_database=database,
                          selection=CorpusWorkspaceSelection.pinned('a'),
                          policy_snapshot=lambda: dict(policy), **kwargs)

    yield native_text_searcher, database, policy, page
    database.close()


def _dated(searcher, path, text, day, *, workspace='a'):
    rowid = _put(searcher, path, text, workspace=workspace)
    searcher.conn.execute('UPDATE chunks SET corpus_date=? WHERE rowid=?', (day, rowid))
    searcher.conn.commit()
    return rowid


def test_excess_words_are_refused_without_silently_dropping_any(chronology):
    searcher, database, policy, _ = chronology
    _dated(searcher, 'single.md', 'x marks this source', '2026-09-01')
    kwargs = dict(searcher=searcher, memory_database=database,
                  selection=CorpusWorkspaceSelection.pinned('a'), policy_snapshot=lambda: dict(policy))
    with pytest.raises(FilterError, match='32') as error:
        read_words(' '.join(f'term{i}' for i in range(33)), **kwargs)
    assert error.value.code == 'invalid_filter'
    result = read_words(' '.join(['x'] * 40), **kwargs)
    assert len(result['items']) == 1


def test_every_match_is_pageable_in_both_orders_without_model_calls(chronology):
    searcher, database, _, page = chronology
    for i in range(61):
        _dated(searcher, f'{i}.md', f'ANCHOR source {i}', f'2026-09-{i % 20 + 1:02}')
    records = [make_record(f'anchor canonical only {i}', created_at=datetime(2026, 9, 1, tzinfo=UTC)
                           + timedelta(days=i)) for i in range(23)]
    commit_test_records(database, records)
    _dated(searcher, 'other.md', 'anchor other workspace', '2026-09-01', workspace='b')
    _dated(searcher, 'miss.md', 'unrelated text', '2026-09-01')
    _put(searcher, 'undated.md', 'anchor undated')
    searcher.hybrid_search = lambda *args, **kwargs: pytest.fail('browse must not run relevance retrieval')
    orders = []
    for order in ('oldest_first', 'newest_first'):
        output, cursor = [], None
        while True:
            result = page(order=order, cursor=cursor)
            assert len(result['items']) <= 20
            # The same cursor and unchanged state produce the exact same page; a
            # first page binds its own read instant into the cursor it returns.
            again = page(order=order, cursor=cursor)
            if cursor is None:
                again['cursor'] = result['cursor']
            assert result == again
            output.extend(result['items'])
            cursor = result['cursor']
            if cursor is None:
                break
        # A passage with no date is still listed, after every dated entry in
        # either order, so no matching document is left out.
        assert len(output) == 85
        assert len({item['id'] for item in output}) == 85
        assert {r.id for r in records} <= {item['id'] for item in output}
        assert [(item['time_basis'], item['time_precision']) for item in output
                if item.get('source_path') == 'undated.md'] == [('first_indexed', 'instant')]
        assert output[-1].get('source_path') == 'undated.md'
        orders.append([item['id'] for item in output])
    # Dated entries reverse exactly; the undated passage stays last both ways.
    assert orders[0][:-1] == list(reversed(orders[1][:-1])) and orders[0][-1] == orders[1][-1]


def test_pages_that_end_among_undated_passages_continue_in_both_orders(chronology):
    searcher, _, _, page = chronology
    for i in range(3):
        _dated(searcher, f'dated-{i}.md', f'anchor dated {i}', f'2026-09-{i + 1:02}')
    for i in range(45):
        _put(searcher, f'undated-{i}.md', f'anchor undated {i}')
    for order in ('oldest_first', 'newest_first'):
        output, cursor, pages = [], None, 0
        while True:
            result = page(order=order, cursor=cursor)
            output.extend(result['items'])
            cursor, pages = result['cursor'], pages + 1
            if cursor is None:
                break
        assert pages == 3
        assert len(output) == len({item['id'] for item in output}) == 48
        assert [item['time_basis'] for item in output[3:]] == ['first_indexed'] * 45


def test_date_bounds_include_the_whole_day_and_report_the_date_basis(chronology):
    searcher, database, _, page = chronology
    _dated(searcher, 'source.md', 'anchor dated source', '2026-09-02')
    records = [make_record(f'anchor instant {hour}', created_at=datetime(2026, 9, 2, hour, tzinfo=UTC))
               for hour in (0, 23)]
    records.append(make_record('anchor outside', created_at=datetime(2026, 9, 3, tzinfo=UTC)))
    commit_test_records(database, records)
    # Known only by when it was first indexed: no date for a bound to admit.
    _put(searcher, 'undated.md', 'anchor undated')
    result = page(recorded_from='2026-09-02', recorded_to='2026-09-02')
    assert len(result['items']) == 3
    # A document date stamped without its basis reads `unknown`.
    assert {(item['time_basis'], item['time_precision']) for item in result['items']} == {
        ('unknown', 'day'), ('recorded', 'instant')}
    # A day shows as that day; an instant, in UTC to the second.
    assert sorted(item['recorded_at'] for item in result['items']) == [
        '2026-09-02', '2026-09-02T00:00:00Z', '2026-09-02T23:00:00Z']


class _Gap(Calendar):
    """A calendar whose clock went back: 2026-09-02 holds two stretches of time with a gap between."""

    def select(self, first, last):
        return DateSelection((first, last), (('2026-09-02T00:00:00.000000Z', '2026-09-02T03:59:59.999999Z'),
                                             ('2026-09-02T08:00:00.000000Z', '2026-09-02T23:59:59.999999Z')))


def _gap_dependencies(chronology):
    searcher, database, policy, _ = chronology
    commit_test_records(database, [make_record(f'anchor memory at {hour}', created_at=datetime(2026, 9, 2, hour,
                                                                                               tzinfo=UTC))
                                  for hour in (1, 5, 9)])
    return dict(searcher=searcher, memory_database=database, selection=CorpusWorkspaceSelection.pinned('a'),
                policy_snapshot=lambda: dict(policy))


def test_a_date_selection_of_several_spans_holds_in_both_lanes_and_their_totals(chronology):
    from daecore.server.reads.exact import Request, fetch_stats

    searcher = chronology[0]
    _dated(searcher, 'day.md', 'anchor day-only source', '2026-09-02')
    for hour in (1, 5, 9):
        _dated(searcher, f'at-{hour}.md', f'anchor source at {hour}', f'2026-09-02T0{hour}:00:00Z')
    dependencies = _gap_dependencies(chronology)
    raw = {'contains': 'anchor', 'state': 'all', 'recorded_from': '2026-09-02', 'recorded_to': '2026-09-02'}
    filters = compile_filters(raw, resolve_workspace=lambda value: value, calendar=_Gap())
    # The day-only source matches by its date; instants in the gap fall outside in both lanes.
    items = read_browse(filters, order='oldest_first', **dependencies)['items']
    assert sorted(item['recorded_at'] for item in items) == [
        '2026-09-02', '2026-09-02T01:00:00Z', '2026-09-02T01:00:00Z', '2026-09-02T09:00:00Z', '2026-09-02T09:00:00Z']
    totals = fetch_stats(Request(filters), **dependencies)['totals']
    assert (totals['corp_'], totals['mem_']) == (3, 2)


def test_a_contribution_window_of_several_spans_keeps_only_their_events(chronology):
    dependencies = _gap_dependencies(chronology)
    raw = {'contains': 'anchor', 'contributed_by': {'action': 'created', 'from': '2026-09-02', 'to': '2026-09-02'}}
    filters = compile_filters(raw, resolve_workspace=lambda value: value, calendar=_Gap())
    items = read_browse(filters, order='oldest_first', **dependencies)['items']
    assert [item['recorded_at'] for item in items] == ['2026-09-02T01:00:00Z', '2026-09-02T09:00:00Z']


@pytest.mark.parametrize('fraction', ['', '.999999'])
def test_a_source_written_late_west_of_utc_is_found_by_its_instant_not_its_written_day(
        chronology, tmp_path, fraction):
    from types import SimpleNamespace

    from daecore.documents.markdown_reader import read_markdown
    from daecore.retrieval import file_ingest
    from daecore.storage.index import chunk_projection
    from tests._helpers.chunks import make_chunk, project_chunks

    searcher, _, _, page = chronology
    raw = (f'---\ntitle: Late note\ndate: 2026-09-22T23:30:00{fraction}-07:00\n---\n\n'
           '## Anchor\n\nAn anchor note written late in the evening west of UTC.\n').encode()
    result = read_markdown(raw, 'late.md')
    corpus_date, basis = file_ingest.packed_files.file_date(SimpleNamespace(repo_root=tmp_path),
                                                            SimpleNamespace(parser_options={}, origin='discovered'),
                                                            'late.md', result)
    # The written day is the 22nd; the instant falls on the 23rd in UTC.
    assert (corpus_date, basis) == (f'2026-09-23T06:30:00{fraction}Z', 'dated_in_document')
    chunk = project_chunks([make_chunk(
        'An anchor note written late in the evening west of UTC.', source='docs', source_path='late.md',
        section_path='Anchor', workspace_id='a',
    )], source_name='docs')[0]
    # Each passage carries its file's date and basis, as the index writes them.
    chunk['corpus_date'], chunk['corpus_date_basis'] = corpus_date, basis
    chunk_projection.insert_chunk(searcher.conn, chunk=chunk, embedding=(1.0, 0.0, 0.0), now_epoch=1)
    searcher.conn.commit()

    # The passage is found on the day its instant falls on in UTC, not on the day written beside its offset.
    [item] = page(recorded_from='2026-09-23', recorded_to='2026-09-23')['items']
    assert (item['recorded_at'], item['time_basis'], item['time_precision']) == (
        '2026-09-23T06:30:00Z', 'dated_in_document', 'instant')
    assert page(recorded_from='2026-09-22', recorded_to='2026-09-22')['items'] == []


def test_one_unreadable_memory_does_not_hide_other_dated_evidence(chronology):
    searcher, database, _, page = chronology
    _dated(searcher, 'source.md', 'anchor healthy source', '2026-09-02')
    records = [make_record(f'anchor canonical {i}', created_at=datetime(2026, 9, 2, tzinfo=UTC)) for i in range(2)]
    commit_test_records(database, records)
    conn = database._connection()
    conn.execute('UPDATE records SET payload=? WHERE id=?', ('{"content": false}', records[0].id))
    conn.commit()
    result = page()
    assert len(result['items']) == 2
    assert records[1].id in {item['id'] for item in result['items']}
    assert result['degradations'] == ['memory_record_unreadable']
    assert conn.execute('SELECT count(*) FROM record_holds').fetchone()[0] == 0


def test_damaged_runs_keep_bounded_pages_and_a_continuation_to_healthy_evidence(chronology, monkeypatch):
    searcher, database, _, page = chronology
    at = datetime(2026, 9, 1, tzinfo=UTC)
    damaged = [make_record(f'anchor damaged {i}', created_at=at + timedelta(seconds=i)) for i in range(45)]
    healthy = make_record('anchor later healthy memory', created_at=at + timedelta(days=2))
    commit_test_records(database, [*damaged, healthy])
    conn = database._connection()
    conn.executemany("UPDATE records SET payload='{}' WHERE id=?", [(r.id,) for r in damaged])
    conn.commit()
    _dated(searcher, 'healthy.md', 'anchor later corpus', '2026-09-02')
    from daecore.memory.canonical import record_holds

    read = record_holds.decode_record
    reads = []

    def counted(identity, payload):
        reads.append(identity)
        return read(identity, payload)

    monkeypatch.setattr(record_holds, 'decode_record', counted)
    cursor, output, pages = None, [], 0
    while True:
        reads.clear()
        result = page(cursor=cursor)
        pages += 1
        assert len(reads) <= 21
        assert 'memory_record_unreadable' in result['degradations']
        assert not any('_omitted' in item for item in result['items'])
        if pages == 1:
            assert result['items'] == [] and result['cursor']
        output.extend(result['items'])
        cursor = result['cursor']
        if cursor is None:
            break
        assert pages < 4
    assert pages == 3
    assert len(output) == 2
    assert {item['content'] for item in output} == {healthy.content, 'anchor later corpus'}


def test_unrelated_workspace_writes_and_vector_work_do_not_stale_a_cursor(chronology):
    from daecore.storage.index import vector_encoding

    searcher, _, _, page = chronology
    for i in range(22):
        rowid = _dated(searcher, f'{i}.md', f'anchor source {i}', '2026-09-01')
    first = page()
    continuation = page(cursor=first['cursor'])
    _dated(searcher, 'other.md', 'anchor other workspace', '2026-09-01', workspace='b')
    from daecore.storage.index.search_atoms import replace_chunk_vector

    replace_chunk_vector(searcher.conn, rowid, vector_encoding.pack_embedding([0., 1., 0.]))
    searcher.conn.commit()
    assert page(cursor=first['cursor']) == continuation


@pytest.mark.parametrize('mutation', ['date', 'memory', 'access'])
def test_same_generation_changes_invalidate_continuation(chronology, mutation):
    searcher, database, policy, page = chronology
    for i in range(22):
        rowid = _dated(searcher, f'{i}.md', f'anchor source {i}', '2026-09-01')
    cursor = page()['cursor']
    if mutation == 'date':
        searcher.conn.execute('UPDATE chunks SET corpus_date=? WHERE rowid=?', ('2026-09-04', rowid))
        searcher.conn.commit()
    elif mutation == 'memory':
        commit_test_records(database, [make_record('anchor new canonical record')])
    else:
        # A newly eligible import source changes what the reader may see.
        policy['consent'] = {'imported:codex': {'enabled': True, 'source_id': 'src_' + '1' * 32}}
    with pytest.raises(PageError) as exc:
        page(cursor=cursor)
    assert exc.value.code == 'cursor_stale'


def test_cursor_rejects_changed_request_and_tampering(chronology):
    searcher, _, _, page = chronology
    for i in range(22):
        _dated(searcher, f'{i}.md', f'anchor source {i}', '2026-09-01')
    cursor = page()['cursor']
    with pytest.raises(PageError) as exc:
        page(cursor=cursor, order='newest_first')
    assert exc.value.code == 'invalid_cursor'
    with pytest.raises(PageError) as exc:
        page(cursor=('A' if cursor[0] != 'A' else 'B') + cursor[1:])
    assert exc.value.code == 'invalid_cursor'


def test_reader_does_not_provision_an_absent_canonical_store(chronology):
    _, database, _, page = chronology
    assert not database.store_path.exists()
    assert page()['items'] == []
    assert not database.store_path.exists()


def test_missing_index_still_serves_canonical_word_matches(chronology):
    _, database, policy, _ = chronology
    record = make_record('anchor canonical chronology')
    commit_test_records(database, [record])
    result = read_words('anchor', searcher=None, memory_database=database,
                        selection=CorpusWorkspaceSelection.pinned('a'), policy_snapshot=lambda: policy)
    assert [item['id'] for item in result['items']] == [record.id]
    assert result['degradations'] == ['corpus_index_unavailable']


def test_revoked_population_is_scanned_once_and_does_not_hide_later_matches(chronology, monkeypatch):
    from contextlib import contextmanager

    _, database, policy, _ = chronology
    at = datetime(2026, 9, 1, tzinfo=UTC)
    revoked = [make_record(f'anchor revoked {i}', origin='imported', origin_subtype='codex',
                           created_at=at, updated_at=at) for i in range(257)]
    wanted = make_record('anchor allowed after revoked population', created_at=at + timedelta(days=1))
    commit_test_records(database, [*revoked, wanted])
    statements = []
    original = database.query_snapshot

    @contextmanager
    def traced(**options):
        with original(**options) as reader:
            conn = reader._connection()
            conn.set_trace_callback(statements.append)
            try:
                yield reader
            finally:
                conn.set_trace_callback(None)

    monkeypatch.setattr(database, 'query_snapshot', traced)
    result = read_words('anchor', searcher=None, memory_database=database,
                        selection=CorpusWorkspaceSelection.pinned('a'), policy_snapshot=lambda: policy)
    assert [item['id'] for item in result['items']] == [wanted.id]
    population_reads = [sql for sql in statements if 'FROM main.records_fts WHERE records_fts MATCH' in sql]
    assert len(population_reads) == 1
    with original() as reader:
        plan = [row[3] for row in reader._connection().execute('EXPLAIN QUERY PLAN ' + population_reads[0])]
        opcodes = {row[1] for row in reader._connection().execute('EXPLAIN ' + population_reads[0])}
    # The text hits of the body and note indexes drive the read; records are reached by rowid.
    assert plan[:2] == ['MATERIALIZE page', 'CO-ROUTINE hits'], plan
    assert {step.split(' VIRTUAL')[0] for step in plan if 'VIRTUAL TABLE' in step} == {
        'SCAN main.records_fts', 'SCAN main.notes_fts'}, plan
    assert any('SEARCH r USING INTEGER PRIMARY KEY (rowid=?)' in step for step in plan), plan
    assert 'SorterOpen' not in opcodes, opcodes


@pytest.mark.parametrize('words', ['anchor', None])
def test_a_date_bound_never_moves_a_word_lookup_onto_the_timeline_index(chronology, monkeypatch, words):
    """Matched words drive the passage lookup and dates are checked afterwards.
    Without planner statistics a date bound would pull the lookup onto the
    timeline index and rescan every dated passage once per matched word. A
    read by date alone keeps its seek on that index."""
    from contextlib import contextmanager

    searcher, database, policy, _ = chronology
    for day in range(1, 6):
        _dated(searcher, f'{day}.md', f'anchor passage {day}', f'2026-09-0{day}')
    raw = {'recorded_from': '2026-09-02', 'id_prefix': ['corp_'],
           **({'contains': words} if words is not None else {})}
    statements = []
    original = searcher.read_snapshot

    @contextmanager
    def traced(*args, **kwargs):
        # The page reads through the snapshot's own handle.
        with original(*args, **kwargs) as revision:
            searcher.conn.set_trace_callback(statements.append)
            try:
                yield revision
            finally:
                searcher.conn.set_trace_callback(None)

    monkeypatch.setattr(searcher, 'read_snapshot', traced)
    result = read_browse(compile_filters(raw, resolve_workspace=lambda value: value), order='oldest_first',
                         searcher=searcher, memory_database=database,
                         selection=CorpusWorkspaceSelection.pinned('a'), policy_snapshot=lambda: dict(policy))
    assert len(result['items']) == 4
    page_sql = next(sql for sql in statements if ' AS recorded_key' in sql and 'search_occurrences c' in sql)
    plan = [row[3] for row in searcher.conn.execute('EXPLAIN QUERY PLAN ' + page_sql)]
    if words is None:
        assert any('search_occurrence_timeline' in step for step in plan), plan
    else:
        assert any('PRIMARY KEY (atom_id=?)' in step for step in plan), plan
        assert not any('search_occurrence_timeline' in step for step in plan), plan


@pytest.mark.parametrize(('query', 'text'), [('resume', 'résumé'), ('A', 'a'), ('beta delta', 'beta delta')])
def test_word_rules_agree_across_corpus_and_canonical_memory(chronology, query, text):
    searcher, database, policy, _ = chronology
    _dated(searcher, 'words.md', text, '2026-09-02')
    record = make_record(text, created_at=datetime(2026, 9, 2, tzinfo=UTC))
    commit_test_records(database, [record])
    result = read_words(query, searcher=searcher, memory_database=database,
                        selection=CorpusWorkspaceSelection.pinned('a'), policy_snapshot=lambda: policy)
    assert len(result['items']) == 2
    assert {item['content'] for item in result['items']} == {text}
    assert {item['time_precision'] for item in result['items']} == {'day', 'instant'}


@pytest.mark.parametrize('kwargs', [{'recorded_from': '2026-02-30'},
                                    {'recorded_from': '2026-09-02', 'recorded_to': '2026-09-01'},
                                    {'recorded_to': '2026-09-02T12:00:00Z'}])
def test_invalid_date_bounds_are_explicit(chronology, kwargs):
    with pytest.raises(FilterError) as exc:
        chronology[3](**kwargs)
    assert exc.value.code == 'invalid_filter'


def _modes(searcher, database, policy, query, match):
    return read_words(query, searcher=searcher, memory_database=database,
                      selection=CorpusWorkspaceSelection.pinned('a'),
                      policy_snapshot=lambda: dict(policy), match=match)


def test_match_modes_mean_the_same_thing_on_sources_and_on_memory(chronology):
    """all is every word, any is one of them, phrase is the words in order.

    The source index records which words a passage carries but not their
    order, so a phrase is confirmed against the passage text through the
    index's own tokenizer and must agree with memory exactly.
    """
    searcher, database, policy, _ = chronology
    at = datetime(2026, 9, 1, tzinfo=UTC)
    _dated(searcher, 'ordered.md', 'the retry limit is three', '2026-09-01')
    _dated(searcher, 'reversed.md', 'the limit on every retry attempt', '2026-09-02')
    _dated(searcher, 'partial.md', 'the limit is unchanged', '2026-09-03')
    ordered = make_record('the retry limit is three', created_at=at, updated_at=at)
    reversed_words = make_record('the limit on every retry attempt', created_at=at, updated_at=at)
    partial = make_record('the limit is unchanged', created_at=at, updated_at=at)
    commit_test_records(database, [ordered, reversed_words, partial])

    def lanes(match):
        items = _modes(searcher, database, policy, 'retry limit', match)['items']
        sources = {item['source_path'] for item in items if item['id'].startswith('corp_')}
        memories = {item['id'] for item in items if not item['id'].startswith('corp_')}
        return sources, memories

    assert lanes('phrase') == ({'ordered.md'}, {ordered.id})
    assert lanes('all') == ({'ordered.md', 'reversed.md'}, {ordered.id, reversed_words.id})
    every = lanes('any')
    assert every == ({'ordered.md', 'reversed.md', 'partial.md'},
                     {ordered.id, reversed_words.id, partial.id})


def test_a_phrase_ignores_case_accents_and_the_punctuation_between_words(chronology):
    searcher, database, policy, _ = chronology
    at = datetime(2026, 9, 1, tzinfo=UTC)
    _dated(searcher, 'accented.md', 'the Naive  Résumé, reviewed', '2026-09-01')
    record = make_record('the Naive  Résumé, reviewed', created_at=at, updated_at=at)
    commit_test_records(database, [record])
    for query in ('naive resume', 'NAIVE, RESUME', 'naive résumé'):
        items = _modes(searcher, database, policy, query, 'phrase')['items']
        assert len(items) == 2, query
    assert _modes(searcher, database, policy, 'resume naive', 'phrase')['items'] == []


def test_a_short_final_phrase_batch_needs_no_exhaustion_query(chronology, monkeypatch):
    from contextlib import contextmanager

    searcher, database, policy, _ = chronology
    _dated(searcher, 'match.md', 'the retry limit is three', '2026-09-01')
    _dated(searcher, 'nonmatch.md', 'the limit for each retry', '2026-09-02')
    statements = []
    original = searcher.read_snapshot

    @contextmanager
    def traced(**kwargs):
        with original(**kwargs) as revision:
            searcher.conn.set_trace_callback(statements.append)
            try:
                yield revision
            finally:
                searcher.conn.set_trace_callback(None)

    monkeypatch.setattr(searcher, 'read_snapshot', traced)
    result = _modes(searcher, database, policy, 'retry limit', 'phrase')
    assert [item['source_path'] for item in result['items']] == ['match.md']
    assert result['cursor'] is None
    assert len([sql for sql in statements if 'WITH page AS MATERIALIZED' in sql]) == 1


def test_phrase_batches_share_one_posting_intersection(chronology, monkeypatch):
    from daecore.retrieval import lexical

    searcher, database, policy, _ = chronology
    for number in range(90):
        _dated(searcher, f'noise-{number}.md', f'limit then retry separately {number}', '2026-09-01')
    _dated(searcher, 'wanted.md', 'the retry limit', '2026-08-01')
    calls = []
    original = lexical.matching_query

    def observed(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(lexical, 'matching_query', observed)
    result = _modes(searcher, database, policy, 'retry limit', 'phrase')
    assert [item['source_path'] for item in result['items']] == ['wanted.md']
    assert result['cursor'] is None and len(calls) == 1


@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
@pytest.mark.parametrize('text', ['Café naïve résumé', 'foo_bar', "don't O’Reilly", 'abc123 123abc x9',
                                  '中文字符 日本語', 'café résumé', 'Straße İstanbul',
                                  'İstanbul', 'résumé'])
def test_source_and_memory_word_matching_agree(chronology, text, mode):
    from daecore.storage.index.text_match import TextMatcher

    searcher, database, policy, _ = chronology
    conn = database._connection()
    conn.execute("CREATE VIRTUAL TABLE temp.phrase_tokens USING fts5(content, tokenize='unicode61')")
    conn.execute("CREATE VIRTUAL TABLE temp.phrase_vocab USING fts5vocab('temp', 'phrase_tokens', 'instance')")
    conn.execute('INSERT INTO phrase_tokens(content) VALUES (?)', (text,))
    memory_words = [row[0] for row in conn.execute('SELECT term FROM phrase_vocab ORDER BY offset')]
    with TextMatcher(searcher.conn) as matcher:
        assert [word for word, _ in matcher.tokens(text)] == memory_words
    conn.rollback()
    _dated(searcher, 'words.md', text, '2026-09-01')
    at = datetime(2026, 9, 1, tzinfo=UTC)
    record = make_record(text, created_at=at, updated_at=at)
    commit_test_records(database, [record])
    items = _modes(searcher, database, policy, text, mode)['items']
    assert len(items) == 2
    assert record.id in {item['id'] for item in items}
    assert any(item.get('source_path') == 'words.md' for item in items)


@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
def test_an_exact_word_is_a_whole_chinese_run(chronology, mode):
    """Recall's index holds a run as pairs. Holding a word's pairs, or the word inside a longer run, is no match."""
    searcher, database, policy, _ = chronology
    _dated(searcher, 'word.md', '数据库 已升级', '2026-09-01')
    _dated(searcher, 'longer.md', '数据库连接', '2026-09-02')
    _dated(searcher, 'pairs.md', '数据 据库', '2026-09-03')
    assert [item['source_path'] for item in _modes(searcher, database, policy, '数据库', mode)['items']] == ['word.md']


def test_an_unknown_match_mode_is_refused_before_any_read(chronology):
    searcher, database, policy, _ = chronology
    with pytest.raises(FilterError, match='match must be'):
        _modes(searcher, database, policy, 'anchor', 'substring')


def test_a_phrase_page_that_spends_its_budget_continues_where_it_looked(chronology, monkeypatch):
    """A phrase of common words examines candidates; a short page still pages on."""

    searcher, database, policy, _ = chronology
    for index in range(12):
        _dated(searcher, f'noise-{index}.md', 'limit then retry separately', f'2026-09-{index + 1:02d}')
    _dated(searcher, 'wanted.md', 'the retry limit is three', '2026-09-20')

    dependencies = dict(searcher=searcher, memory_database=database,
                        selection=CorpusWorkspaceSelection.pinned('a'), policy_snapshot=lambda: dict(policy),
                        match='phrase', limits=PageLimits(ordinary_confirmations=4))
    seen, page, guard = [], read_words('retry limit', **dependencies), 0
    assert page['items'] == [] and page['cursor']
    while True:
        seen.extend(item['source_path'] for item in page['items'])
        if not page.get('cursor'):
            break
        guard += 1
        assert guard < 12, 'paging must terminate'
        page = read_words('retry limit', **dependencies, cursor=page['cursor'])
    assert seen == ['wanted.md'], 'a spent budget never drops a later match'


@pytest.mark.parametrize('order', ['oldest_first', 'newest_first'])
def test_a_phrase_budget_spent_among_undated_passages_continues_where_it_looked(chronology, monkeypatch, order):

    searcher, database, policy, _ = chronology
    for index in range(12):
        _put(searcher, f'noise-{index}.md', 'limit then retry separately')
    _put(searcher, 'wanted.md', 'the retry limit is three')

    seen, cursor, guard = [], None, 0
    while True:
        page = read_words('retry limit', searcher=searcher, memory_database=database,
                          selection=CorpusWorkspaceSelection.pinned('a'),
                          policy_snapshot=lambda: dict(policy), match='phrase',
                          order=order, cursor=cursor, limits=PageLimits(ordinary_confirmations=4))
        seen.extend(item['source_path'] for item in page['items'])
        cursor = page.get('cursor')
        if not cursor:
            break
        guard += 1
        assert guard < 12, 'paging must terminate'
    assert seen == ['wanted.md'], 'a spent budget never drops a later match'


def test_backdated_independent_creation_invalidates_a_live_cursor(chronology):
    _, database, _, page = chronology
    at = datetime(2026, 9, 2, tzinfo=UTC)
    records = [make_record(f'anchor recorded {i}', created_at=at, updated_at=at) for i in range(22)]
    commit_test_records(database, records)
    cursor = page()['cursor']
    earlier = make_record('anchor after a backward clock step', created_at=at - timedelta(days=1),
                          updated_at=at - timedelta(days=1))
    commit_test_records(database, [earlier])
    with pytest.raises(PageError) as exc:
        page(cursor=cursor)
    assert exc.value.code == 'cursor_stale'
    assert page()['items'][0]['id'] == earlier.id
