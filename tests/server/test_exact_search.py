"""Complete walks exercise shared frontiers and delivered-prefix continuations."""
import re
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.canonical.backend import SqlcipherBackend
from daecore.memory.filtering import FilterError, compile_filters
from daecore.server.reads.browse import browse_projection, browse_request
from daecore.server.reads.exact import PageLimits, continuation_for, fetch_stats, read_exact_page
from daecore.server.reads.pagination import PageError
from daecore.server.reads.timeline import timeline_projection, timeline_request
from daecore.server.scoping import CorpusWorkspaceSelection
from tests._helpers.records import commit_test_records, make_record, source_id_fixture
from tests.retrieval.test_unique_text_ranking import _put

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def read_browse(filters, *, order='recorded_desc', **dependencies):
    return browse_projection(read_exact_page(browse_request(filters, order=order), **dependencies).prefix())


def read_timeline(text, *, match='all', from_date=None, to_date=None, direction='oldest_first', **dependencies):
    request = timeline_request(text, match=match, from_date=from_date, to_date=to_date, direction=direction)
    return timeline_projection(read_exact_page(request, **dependencies).prefix())


@pytest.fixture
def exact_population(native_text_searcher, tmp_path):
    backend = SqlcipherBackend(tmp_path / 'memory', b'e' * 32)
    policy = {'consent': {}, 'registry': {'workspaces': []}}
    dependencies = dict(searcher=native_text_searcher, memory_backend=backend,
                        selection=CorpusWorkspaceSelection.pinned('a'), policy_snapshot=lambda: policy)
    yield native_text_searcher, backend, dependencies
    backend.close()


def add_passage(searcher, path, text, at, *, header_length=0, state='live'):
    rowid = _put(searcher, path, text, workspace='a', state=state)
    searcher.conn.execute('UPDATE chunks SET corpus_date=?, header_length=? WHERE rowid=?',
                          (at, header_length, rowid))
    searcher.conn.commit()
    return searcher.conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]


@pytest.mark.parametrize('direction', ['recorded_asc', 'recorded_desc'])
@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
def test_tiny_shared_budgets_and_fitted_prefixes_never_skip_across_lanes(exact_population, direction, mode):
    searcher, backend, deps = exact_population
    expected = []
    start = datetime(2026, 9, 1, tzinfo=UTC)
    records = []
    for index in range(26):
        at = start + timedelta(seconds=index // 2)
        # All candidates carry the posting words; only whole literals qualify.
        hit = index % 5 == 0
        text = f'{"as_of" if hit else "as of"} candidate {index}'
        record = make_record(text, created_at=at)
        records.append(record)
        ident = add_passage(searcher, f'{index}.md', text, at.isoformat())
        if hit:
            expected.extend((record.id, ident))
    commit_test_records(backend, records)
    request = browse_request(compile_filters({'contains': 'as_of', 'match': mode}, resolve_workspace=lambda x: x),
                             order=direction)
    cursor, seen, empty, reduced = None, [], False, False
    for _ in range(100):
        page = read_exact_page(request, **deps, cursor=cursor,
                               limits=PageLimits(3, ordinary_confirmations=4, identifier_confirmations=4))
        assert page.work.memory_confirmations + page.work.corpus_confirmations <= 4
        prefix = page.prefix(min(1, len(page.matches)))
        reduced |= len(page.matches) > len(prefix.matches)
        empty |= not page.matches
        seen.extend(match.id for match in prefix.matches)
        next_cursor = continuation_for(prefix)
        assert next_cursor is None or next_cursor != cursor
        cursor = next_cursor
        if cursor is None:
            break
    else:
        pytest.fail('the frontier did not make progress')
    assert len(seen) == len(set(seen)) and set(seen) == set(expected)
    assert empty and reduced


@pytest.mark.parametrize('direction', ['recorded_asc', 'recorded_desc'])
def test_growing_batches_resume_after_the_last_delivered_position(exact_population, monkeypatch, direction):
    _, backend, deps = exact_population
    start = datetime(2026, 9, 1, tzinfo=UTC)
    # Every record carries the posting words and only whole literals confirm.
    # From either end the lane reads 3, 6 and then 12 rows, and fills its three
    # positions inside that third batch.
    hits = {0, 9, 14, 25, 30, 39}
    records = [make_record(f'{"as_of" if index in hits else "as of"} candidate {index}',
                           created_at=start + timedelta(seconds=index)) for index in range(40)]
    commit_test_records(backend, records)
    statements = []
    original = backend.query_snapshot

    @contextmanager
    def traced():
        with original() as reader:
            connection = reader._connection()
            connection.set_trace_callback(statements.append)
            try:
                yield reader
            finally:
                connection.set_trace_callback(None)

    monkeypatch.setattr(backend, 'query_snapshot', traced)
    request = browse_request(compile_filters({'id_prefix': ['mem_'], 'contains': 'as_of'},
                                             resolve_workspace=lambda value: value), order=direction)
    cursor, seen = None, []
    for _ in range(20):
        page = read_exact_page(request, **deps, cursor=cursor, limits=PageLimits(2))
        if cursor is None:
            sizes = [int(found.group(1)) for sql in statements
                     if (found := re.search(r'LIMIT (\d+)\) SELECT', sql))]
            assert sizes == [3, 6, 12] and len(page.matches) == 2
        prefix = page.prefix(min(1, len(page.matches)))
        seen.extend(match.id for match in prefix.matches)
        cursor = continuation_for(prefix)
        if cursor is None:
            break
    else:
        pytest.fail('the frontier did not make progress')
    assert seen == [records[index].id for index in sorted(hits, reverse=direction == 'recorded_desc')]


def test_page_and_prefix_are_detached_and_projections_are_fresh(exact_population):
    searcher, backend, deps = exact_population
    body = 'left ' * 150 + 'as_of' + ' right' * 150
    records = [make_record(body + str(i)) for i in range(3)]
    commit_test_records(backend, records)
    request = browse_request(compile_filters({'contains': 'as_of'}, resolve_workspace=lambda x: x))
    page = read_exact_page(request, **deps)
    assert page.matches
    with pytest.raises(FrozenInstanceError):
        page.matches[0].body = 'changed'
    with pytest.raises(TypeError):
        page.request.population.public['contains'] = 'changed'
    with pytest.raises(ValueError):
        page.prefix(0)
    with pytest.raises(ValueError):
        page.prefix(True)
    prefix = page.prefix(1)
    first = browse_projection(prefix)
    first['items'][0]['excerpt'] = 'changed'
    second = browse_projection(prefix)
    assert 'as_of' in second['items'][0]['excerpt'] and len(second['items'][0]['excerpt']) == 240
    assert second['full_text'][0]['content'] == prefix.matches[0].body
    assert continuation_for(prefix) == continuation_for(prefix)
    following = read_exact_page(request, **deps, cursor=continuation_for(prefix))
    assert {m.id for m in following.matches} == {m.id for m in page.matches[1:]}


@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
def test_framing_is_not_searchable_and_spans_address_the_body(exact_population, mode):
    searcher, _, deps = exact_population
    frame = 'Generated anchor title\n\n'
    add_passage(searcher, 'header.md', frame + 'other content', '2026-09-01', header_length=len(frame))
    wanted = add_passage(searcher, 'body.md', frame + 'é 😀 anchor body', '2026-09-02', header_length=len(frame))
    request = timeline_request('anchor', match=mode)
    page = read_exact_page(request, **deps)
    assert [m.id for m in page.matches] == [wanted]
    assert page.matches[0].body[page.matches[0].first_span.start:page.matches[0].first_span.end] == 'anchor'
    assert 'Generated' not in timeline_projection(page.prefix())['items'][0]['text']


@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
def test_mirrored_framing_is_neither_matched_nor_projected(exact_population, mode):
    _, backend, deps = exact_population
    frame = 'Generated anchor title\n\n'
    records = [make_record(frame + body, origin='imported', origin_subtype='codex',
                           metadata={'_daecore_header_length': len(frame)})
               for body in ('other words', 'é 😀 anchor body')]
    commit_test_records(backend, records)
    deps['policy_snapshot']()['consent'] = {
        'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
    filters = compile_filters({'contains': 'anchor', 'match': mode}, resolve_workspace=lambda value: value)
    page = read_exact_page(browse_request(filters), **deps)
    assert [m.id for m in page.matches] == [records[1].id]
    projected = browse_projection(page.prefix())
    assert projected['full_text'] == [{'id': records[1].id, 'content': 'é 😀 anchor body'}]
    assert projected['items'][0]['excerpt'] == 'é 😀 anchor body'
    counted = fetch_stats(compile_filters({'id_prefix': ['imp_'], 'contains': 'anchor', 'match': mode},
                                          resolve_workspace=lambda value: value), **deps)
    assert counted['complete'] and counted['totals']['imported'] == 1, 'the count reads the same own words'


def test_timeline_centers_its_bounded_text_on_the_match(exact_population):
    _, backend, deps = exact_population
    body = 'before ' * 300 + 'needle' + ' after' * 300
    commit_test_records(backend, [make_record(body)])
    result = read_timeline('needle', **deps)
    assert len(result['items'][0]['text']) == 800
    assert 'needle' in result['items'][0]['text'] and result['items'][0]['truncated'] is True


@pytest.mark.parametrize('raw', [
    {'match': 'all'}, {'contains': 'x', 'match': 'unknown'}, {'contains': ''}, {'archived': 'yes'},
    # Archived documents hold source passages only, so a population without them cannot ask.
    {'archived': True, 'id_prefix': ['mem_', 'imp_']}, {'archived': True, 'lifecycle': 'active'},
])
def test_invalid_filters_are_refused_before_reads(raw):
    with pytest.raises(FilterError) as error:
        compile_filters(raw, resolve_workspace=lambda x: x)
    assert error.value.code == 'invalid_filter'


def test_archived_passages_join_only_when_asked_and_bind_the_cursor(exact_population):
    searcher, _, deps = exact_population
    live = add_passage(searcher, 'live.md', 'anchor live', '2026-09-01')
    archived = add_passage(searcher, 'old.md', 'anchor archived', '2026-09-02', state='sealed')

    def browse(raw, **options):
        return read_exact_page(browse_request(compile_filters(raw, resolve_workspace=lambda value: value)),
                               **deps, **options)

    def count(raw):
        return fetch_stats(compile_filters(raw, resolve_workspace=lambda value: value), **deps)['totals']['corpus']

    assert [match.id for match in browse({'contains': 'anchor'}).matches] == [live]
    items = browse_projection(browse({'contains': 'anchor', 'archived': True}).prefix())['items']
    assert [(item['id'], item.get('archived')) for item in items] == [(archived, True), (live, None)]
    assert [item['reference'] for item in read_timeline('anchor', **deps)['items']] == [live]
    dated = timeline_projection(read_exact_page(timeline_request('anchor', archived=True), **deps).prefix())
    assert [(item['reference'], item.get('archived')) for item in dated['items']] == [(live, None), (archived, True)]
    assert (count({'id_prefix': ['corp_']}), count({'id_prefix': ['corp_'], 'archived': True})) == (1, 2)
    # A continuation belongs to the population it was issued for.
    first = browse({'contains': 'anchor', 'archived': True}, limits=PageLimits(1))
    with pytest.raises(PageError) as error:
        browse({'contains': 'anchor'}, cursor=continuation_for(first.prefix()))
    assert error.value.code == 'invalid_cursor'


@pytest.mark.parametrize(('query', 'body'), [('STRASSE_name', 'Straße_name'),
                                           ('ffi_name', 'ﬃ_name'), ('a\u0345_name', 'a\u03b9_name')])
@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
def test_unicode_literal_candidates_never_exclude_confirmed_bodies(exact_population, query, body, mode):
    searcher, backend, deps = exact_population
    record = make_record(body)
    commit_test_records(backend, [record])
    passage = add_passage(searcher, 'unicode.md', body, '2026-09-01')
    filters = compile_filters({'contains': query, 'match': mode}, resolve_workspace=lambda value: value)
    page = read_exact_page(browse_request(filters), **deps)
    assert {match.id for match in page.matches} == {record.id, passage}


@pytest.mark.parametrize('order', ['recorded_asc', 'recorded_desc'])
def test_unrestricted_literal_candidates_still_have_bounded_progress(exact_population, order):
    searcher, backend, deps = exact_population
    records = [make_record(f'unrelated {index}') for index in range(7)] + [make_record('ﬃ_')]
    commit_test_records(backend, records)
    for index, record in enumerate(records):
        add_passage(searcher, f'{index}.md', record.content, '2026-09-01')
    # A joiner makes a whole identifier whose only component is unsafe to narrow.
    request = browse_request(compile_filters({'contains': 'ffi_'}, resolve_workspace=lambda value: value), order=order)
    cursor, seen, empty = None, [], False
    for _ in range(30):
        page = read_exact_page(request, **deps, cursor=cursor,
                               limits=PageLimits(2, identifier_confirmations=2))
        assert page.work.memory_confirmations + page.work.corpus_confirmations <= 2
        empty |= not page.matches
        seen.extend(match.body for match in page.matches)
        cursor = continuation_for(page.prefix())
        if cursor is None:
            break
    else:
        pytest.fail('unrestricted candidates did not advance')
    assert empty and seen == ['ﬃ_', 'ﬃ_']


def test_presets_bind_their_own_revision_and_not_the_fitted_length(exact_population):
    _, backend, deps = exact_population
    records = [make_record(f'anchor item {index}') for index in range(3)]
    commit_test_records(backend, records)
    browse = browse_request(compile_filters({'contains': 'anchor'}, resolve_workspace=lambda value: value))
    timeline = timeline_request('anchor')
    first_browse = read_exact_page(browse, **deps, limits=PageLimits(1))
    first_timeline = read_exact_page(timeline, **deps, limits=PageLimits(1))
    query_revision, record_revision = backend.query_revision(), backend.record_revision()
    commit_test_records(backend, [replace(records[0], content_types=['decision'])])
    assert backend.query_revision() == query_revision and backend.record_revision() > record_revision
    with pytest.raises(PageError) as error:
        read_exact_page(browse, **deps, cursor=continuation_for(first_browse.prefix()))
    assert error.value.code == 'cursor_stale'
    rest = read_exact_page(timeline, **deps, cursor=continuation_for(first_timeline.prefix()), limits=PageLimits(2))
    assert len(rest.matches) == 2


def test_access_recheck_compares_to_the_original_binding(exact_population, monkeypatch):
    from daecore.storage.index.text_match import TextMatcher

    _, backend, deps = exact_population
    commit_test_records(backend, [make_record('anchor item')])
    read_span = TextMatcher.first_span

    def changed(matcher, query, body):
        span = read_span(matcher, query, body)
        # A callback may return the same registry/consent object each time.
        # Mutation must not rewrite the value the final recheck compares with.
        deps['policy_snapshot']()['consent']['imported:codex'] = {
            'enabled': True, 'source_id': source_id_fixture()}
        return span

    monkeypatch.setattr(TextMatcher, 'first_span', changed)
    with pytest.raises(PageError) as error:
        read_exact_page(timeline_request('anchor'), **deps)
    assert error.value.code == 'cursor_stale'
