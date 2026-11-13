"""Aggregates count the same confirmed bodies as complete exact-search walks."""
import json
import time
from contextlib import contextmanager, nullcontext

import pytest

from daecore.memory.filter_request import compile_filters
from daecore.memory.records.contracts import correction_revision_identity
from daecore.request_deadline import RequestDeadline, bind_deadline, read_budget
from daecore.server.reads.exact import Request, fetch_stats, read_exact_page
from tests._helpers.labels import label, put_label
from tests._helpers.records import commit_test_records, make_record, source_id_fixture
from tests.server.test_exact_search import add_passage

pytest_plugins = ('tests.server.test_exact_search',)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _observe_memory_queries(monkeypatch, database, callback):
    acquire = database.query_snapshot

    @contextmanager
    def observed(*args, **kwargs):
        with acquire(*args, **kwargs) as reader:
            conn = reader._connection()
            conn.set_trace_callback(callback)
            try:
                yield reader
            finally:
                conn.set_trace_callback(None)

    monkeypatch.setattr(database, 'query_snapshot', observed)


def test_default_counts_skip_optional_reports_and_facet_parsing(exact_population, monkeypatch):
    import daecore.server.reads._exact_memory_facts as memory_facts

    searcher, database, deps = exact_population
    commit_test_records(database, [make_record('one memory')])
    add_passage(searcher, 'a.md', 'one passage', '2026-10-17')
    statements = []
    acquire = searcher.read_snapshot

    @contextmanager
    def observed(**kwargs):
        with acquire(**kwargs) as revision:
            searcher.conn.set_trace_callback(statements.append)
            try:
                yield revision
            finally:
                searcher.conn.set_trace_callback(None)

    def unused(*args, **kwargs):
        pytest.fail('an unrequested report was computed')

    monkeypatch.setattr(searcher, 'read_snapshot', observed)
    _observe_memory_queries(monkeypatch, database, statements.append)
    monkeypatch.setattr(memory_facts, 'strong_facets', unused)
    result = fetch_stats(Request(compile_filters(None, resolve_workspace=lambda value: value)), **deps)
    assert result['complete'] and result['totals']['records'] == 2
    assert not {'attribution', 'classification', 'citations', 'labels', 'links'} & result.keys()
    assert not any('COUNT(DISTINCT c.id)' in sql or 'SUM(CASE WHEN' in sql for sql in statements)
    assert not any('SELECT record_id, event_type' in sql or "json_each(rec.payload, '$.citations')" in sql
                   for sql in statements)


def test_requested_citation_report_includes_uncited_records(exact_population):
    _, database, deps = exact_population
    commit_test_records(database, [make_record('uncited memory')])
    result = fetch_stats(Request(compile_filters({'id_prefix': ['mem_']}, resolve_workspace=lambda value: value),
                                 reports=frozenset({'citations'})), **deps)
    assert result['complete'] and result['citations'] == {
        'cited': 0, 'population': 1, 'unit': 'owned records of the population with at least one citation',
    }


def test_malformed_memory_labels_raise_without_poisoning_later_reads(exact_population):
    """Unreadable label JSON must not become a tier error or an empty report."""
    _, database, deps = exact_population
    record = make_record('memory with a damaged label')
    commit_test_records(database, [record])
    put_label(database, record, label('decision'))
    conn = database._connection()
    conn.execute("UPDATE facet_labels SET content_types='['")
    conn.commit()
    filters = compile_filters({'id_prefix': ['mem_']}, resolve_workspace=lambda value: value)

    with pytest.raises(json.JSONDecodeError):
        fetch_stats(Request(filters, reports=frozenset({'labels'})), **deps)

    # Default counts do not read optional labels, and the failed report must
    # have released its snapshot and SQL budget before another read begins.
    commit_test_records(database, [make_record('memory after the failed report')])
    result = fetch_stats(Request(filters), **deps)
    assert result['complete'] and result['totals'] == {'records': 2, 'mem_': 2}
    assert 'labels' not in result


def test_requested_report_failure_is_not_hidden_by_default_counts(exact_population, monkeypatch):
    _, database, deps = exact_population
    commit_test_records(database, [make_record('one memory')])
    filters = compile_filters({'id_prefix': ['mem_']}, resolve_workspace=lambda value: value)
    now = [0.0]

    def expire_attribution(sql):
        if 'SELECT record_id, event_type' in sql:
            now[0] = 100.0

    _observe_memory_queries(monkeypatch, database, expire_attribution)
    assert fetch_stats(Request(filters), **deps, clock=lambda: now[0])['complete']
    requested = fetch_stats(Request(filters, reports=frozenset({'attribution'})), **deps, clock=lambda: now[0])
    assert not requested['complete'] and requested['reason'] == 'the aggregate exceeded its time budget'
    assert 'totals' not in requested


def test_browse_totals_finishing_after_their_deadline_are_incomplete(exact_population, monkeypatch):
    """The SQL budget interrupts statements only, and the source-passage count
    checks no clock of its own, so the counting core must check its deadline
    once it has finished."""
    searcher, _database, deps = exact_population
    add_passage(searcher, 'a.md', 'one passage', '2026-10-17')
    now = [0.0]
    original = searcher.read_snapshot

    @contextmanager
    def observed(**kwargs):
        with original(**kwargs) as revision:
            def expire_count(sql):
                if 'COUNT(*)' in sql and 'search_occurrences' in sql:
                    now[0] = 28.0

            searcher.conn.set_trace_callback(expire_count)
            try:
                yield revision
            finally:
                searcher.conn.set_trace_callback(None)

    monkeypatch.setattr(searcher, 'read_snapshot', observed)
    filters = compile_filters({'id_prefix': ['corp_']}, resolve_workspace=lambda value: value)
    with read_budget(clock=lambda: now[0]):
        page = read_exact_page(Request(filters, include=frozenset({'totals'})), **deps)
    assert page.totals == {'complete': False, 'reason': 'the aggregate exceeded its time budget'}


def test_creator_grouping_still_reads_attribution_without_a_report(exact_population, monkeypatch):
    _, database, deps = exact_population
    commit_test_records(database, [make_record('one memory')])
    statements = []
    _observe_memory_queries(monkeypatch, database, statements.append)
    result = fetch_stats(Request(compile_filters({'id_prefix': ['mem_']}, resolve_workspace=lambda value: value),
                                 group=('creator_model',)), **deps)
    assert result['complete'] and result['groups']['buckets']
    assert sum('SELECT record_id, event_type' in sql for sql in statements) == 1
    assert 'attribution' not in result


@pytest.mark.parametrize('primary', ['original-workspace', None])
@pytest.mark.parametrize('view', ['matches', 'groups'])
def test_workspace_filters_and_groups_include_corroborated_origins(exact_population, primary, view):
    _, database, deps = exact_population
    record = make_record('shared knowledge', workspace_id=primary,
                         metadata={'corroboration_origins': ['later-workspace', 'later-workspace']})
    commit_test_records(database, [record])
    raw = {'id_prefix': ['mem_']}
    if view == 'matches':
        raw['origin_workspace'] = 'later-workspace'
    filters = compile_filters(raw, resolve_workspace=lambda value: value)
    page = read_exact_page(Request(filters), **deps)
    report = fetch_stats(Request(filters, group=('origin_workspace',)), **deps)
    assert report['complete'] and report['totals']['mem_'] == 1
    assert [item.id for item in page.matches] == [record.id]
    assert report['groups']['overlapping'] is True
    assert {(bucket['key']['origin_workspace'], bucket['records'])
            for bucket in report['groups']['buckets']} == {(primary, 1), ('later-workspace', 1)}


@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
def test_every_report_counts_confirmed_occurrences(exact_population, mode):
    searcher, database, deps = exact_population
    bodies = ['AS_OF anchor', 'as of anchor', 'my_as_of anchor', 'as_of_date anchor', 'different']
    records = [make_record(body) for body in bodies]
    commit_test_records(database, records)
    for index, body in enumerate(bodies):
        add_passage(searcher, f'{index}.md', body, '2026-09-01')
    frame = 'Generated as_of\n\n'
    add_passage(searcher, 'framed.md', frame + 'different body', '2026-09-02', header_length=len(frame))
    filters = compile_filters({'contains': 'as_of', 'match': mode}, resolve_workspace=lambda value: value)
    page = read_exact_page(Request(filters), **deps)
    report = fetch_stats(Request(filters, group=('id_prefix',), reports=frozenset(['attribution', 'labels'])), **deps)
    assert report['complete']
    assert report['totals'] == {'records': 2, 'mem_': 1, 'imp_': 0, 'corp_': 1}
    assert sum(bucket['records'] for bucket in report['groups']['buckets']) == len(page.matches) == 2
    assert report['labels']['unscored'] == 2
    assert report['attribution']['creator_model']['unknown'] == 1


@pytest.mark.parametrize('cause', ['deadline', 'unreadable', 'rewritten', 'rewritten_with_revision'])
def test_incomplete_statistics_never_publish_partial_counts(exact_population, cause):
    _, database, deps = exact_population
    records = [make_record(f'as_of item {index}') for index in range(2)]
    # An imported identity names its source, not its words, so only the stored
    # revision binds a mirrored record's words.
    records.append(make_record('as_of item 2', origin='imported', origin_subtype='codex')
                   if cause == 'rewritten' else make_record('as_of item 2'))
    commit_test_records(database, records)
    deps['policy_snapshot']()['consent'] = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
    filters = compile_filters({'contains': 'as_of'}, resolve_workspace=lambda value: value)
    if cause == 'unreadable':
        database._connection().execute("UPDATE records SET payload='{}' WHERE id=?", (records[-1].id,))
        database._connection().commit()
    elif cause.startswith('rewritten'):
        # Both copies of the words change while the identity, and first the
        # stored revision too, still name the original words.
        words = 'as_of item rewritten'
        revision = correction_revision_identity(records[-1].id, words) if cause.endswith('revision') else None
        database._connection().execute(
            "UPDATE records SET content=?, payload=json_set(payload, '$.content', ?, "
            "'$.correction_revision_identity', coalesce(?, json_extract(payload, '$.correction_revision_identity'))) "
            'WHERE id=?', (words, words, revision, records[-1].id))
        database._connection().commit()
        page = read_exact_page(Request(filters), **deps)
        assert [omission.code for omission in page.omissions] == ['memory_record_unreadable']
    with bind_deadline(RequestDeadline(time.perf_counter(), 3)) if cause == 'deadline' else nullcontext():
        result = fetch_stats(Request(filters), **deps)
    assert result['complete'] is False and result['reason']
    assert set(result) == {'complete', 'reason', 'snapshot', 'unit', 'degradations'}


def test_a_count_by_links_names_a_memory_it_could_not_read_for_its_links(exact_population):
    from daecore.memory.index_projection import project_record

    searcher, database, deps = exact_population
    records = [make_record(f'Record {index} mentions `guide.md`.') for index in range(2)]
    commit_test_records(database, records)
    for record in records:
        project_record(searcher.conn, record, [1., 0., 0.])
    searcher.conn.commit()
    database._connection().execute("UPDATE records SET payload='{}' WHERE id=?", (records[-1].id,))
    database._connection().commit()
    filters = compile_filters({'links': [{'kind': 'mentions', 'direction': 'out'}]}, resolve_workspace=lambda value: value)
    result = fetch_stats(Request(filters), **deps)
    assert result['complete'] is False
    assert result['reason'] == 'a candidate memory could not be read for its links'


def test_a_count_by_link_occurrences_counts_every_link_not_only_the_first(exact_population):
    from daecore.memory.index_projection import project_record

    searcher, database, deps = exact_population
    target = make_record('The held target.')
    twice = make_record(f'See {target.id}, and again {target.id}.')
    once = make_record(f'See {target.id}.')
    commit_test_records(database, [target, twice, once])
    for record in (target, twice, once):
        project_record(searcher.conn, record, [1., 0., 0.])
    searcher.conn.commit()
    filters = compile_filters({'links': [{'kind': 'mentions', 'direction': 'out', 'occurrences': {'min': 2}}]},
                              resolve_workspace=lambda value: value)
    result = fetch_stats(Request(filters), **deps)
    assert result['complete'] and result['totals']['records'] == 1


def test_a_whole_identifier_keeps_the_symbols_its_words_join_in_both_lanes(exact_population):
    searcher, database, deps = exact_population
    brain = '\U0001f9e0'
    commit_test_records(database, [make_record(f'as_of{brain} memory'), make_record('as_of memory')])
    add_passage(searcher, 'joined.md', f'as_of{brain} passage', '2026-09-01')
    add_passage(searcher, 'plain.md', 'as_of passage', '2026-09-02')
    for text in (f'as_of{brain}', 'as_of'):
        filters = compile_filters({'contains': text}, resolve_workspace=lambda value: value)
        page = read_exact_page(Request(filters), **deps)
        assert sorted(match.body.split()[0] for match in page.matches) == [text, text]
        assert fetch_stats(Request(filters), **deps)['totals'] == {'records': 2, 'mem_': 1, 'imp_': 0, 'corp_': 1}


@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
def test_an_identifier_keeps_a_symbol_the_index_reads_as_its_own_word_in_both_lanes(exact_population, mode):
    searcher, database, deps = exact_population
    brain = '\U0001f9e0'
    whole, apart, alone = f'foo_{brain} whole', f'foo_ {brain} apart', f'{brain} alone'
    commit_test_records(database, [make_record(body) for body in (whole, apart, alone)])
    for index, body in enumerate((whole, apart, alone)):
        add_passage(searcher, f'{index}.md', body, '2026-09-01')
    term = f'foo_{brain}'
    filters = compile_filters({'contains': term, 'match': mode}, resolve_workspace=lambda value: value)
    for order in ('newest_first', 'oldest_first'):
        assert [match.body for match in read_exact_page(Request(filters, order=order), **deps).matches] == [
            whole, whole]
    assert fetch_stats(Request(filters), **deps)['totals'] == {'records': 2, 'mem_': 1, 'imp_': 0, 'corp_': 1}


def test_aggregate_confirmation_does_not_stop_at_page_caps(exact_population):
    searcher, database, deps = exact_population
    commit_test_records(database, [make_record('as_of remembered')])
    for index in range(205):
        add_passage(searcher, f'{index}.md', f'retry unrelated limit {index}', '2026-09-01')
    add_passage(searcher, 'wanted.md', 'the retry limit', '2026-09-02')
    filters = compile_filters({'contains': 'retry limit', 'match': 'phrase'}, resolve_workspace=lambda value: value)
    result = fetch_stats(Request(filters), **deps)
    assert result['complete'] and result['totals']['corp_'] == 1


def test_injected_deadline_applies_during_confirmation_and_closes_snapshots(exact_population):
    _, database, deps = exact_population
    commit_test_records(database, [make_record(f'as of candidate {i}') for i in range(30)])
    instants = iter([0.0] * 5 + [28.0] * 100)
    filters = compile_filters({'contains': 'as_of'}, resolve_workspace=lambda value: value)
    result = fetch_stats(Request(filters), **deps, clock=lambda: next(instants))
    assert not result['complete'] and 'totals' not in result
    commit_test_records(database, [make_record('AS_OF arrived')])
    assert fetch_stats(Request(filters), **deps)['totals']['records'] == 1


@pytest.mark.parametrize(('query', 'body'), [('STRASSE_name', 'Straße_name'),
                                           ('ffi_name', 'ﬃ_name'), ('a\u0345_name', 'a\u03b9_name')])
def test_statistics_keep_unicode_literal_matches(exact_population, query, body):
    searcher, database, deps = exact_population
    commit_test_records(database, [make_record(body)])
    add_passage(searcher, 'unicode.md', body, '2026-09-01')
    filters = compile_filters({'contains': query}, resolve_workspace=lambda value: value)
    result = fetch_stats(Request(filters), **deps)
    assert result['complete'] and result['totals']['records'] == 2
