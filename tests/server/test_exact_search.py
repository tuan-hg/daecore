"""Complete walks exercise shared frontiers and delivered-prefix continuations."""
import re
from contextlib import contextmanager
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.filter_request import compile_filters
from daecore.memory.filtering import FilterError
from daecore.request_deadline import read_budget
from daecore.server.reads.browse import browse_projection
from daecore.server.reads.exact import (
    PageLimits,
    Request,
    continuation_for,
    fetch_stats,
    read_exact_page,
)
from daecore.server.reads.pagination import PageError
from daecore.server.scoping import CorpusWorkspaceSelection
from daecore.time_utils import UTC_CALENDAR
from tests._helpers.annotations import make_annotation
from tests._helpers.labels import CONTRACT, label, put_label
from tests._helpers.records import commit_test_records, make_record, source_id_fixture
from tests.retrieval.test_unique_text_ranking import _put

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def read_browse(filters, *, order='newest_first', calendar=UTC_CALENDAR, **dependencies):
    request = Request(filters, order=order, calendar=calendar)
    return browse_projection(read_exact_page(request, **dependencies).prefix())


def words(raw):
    return compile_filters(raw, resolve_workspace=lambda value: value)


@pytest.fixture
def exact_population(native_text_searcher, tmp_path, monkeypatch):
    database = CanonicalDatabase(tmp_path / 'memory', b'e' * 32)
    database._connection()
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)
    policy = {'consent': {}, 'registry': {'workspaces': []}}
    dependencies = dict(searcher=native_text_searcher, memory_database=database,
                        selection=CorpusWorkspaceSelection.pinned('a'), policy_snapshot=lambda: policy)
    yield native_text_searcher, database, dependencies
    database.close()


def add_passage(searcher, path, text, at, *, header_length=0):
    rowid = _put(searcher, path, text, workspace='a')
    searcher.conn.execute('UPDATE chunks SET corpus_date=?, header_length=? WHERE rowid=?',
                          (at, header_length, rowid))
    searcher.conn.commit()
    return searcher.conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]


@pytest.mark.parametrize('absent', [False, True])
def test_sparse_confirmed_links_keep_every_match_across_short_pages(exact_population, absent):
    from daecore.memory.index_projection import project_record

    searcher, database, deps = exact_population
    start = datetime(2026, 9, 1, tzinfo=UTC)
    target = make_record('The held target.', created_at=start)
    expected = {target.id} if absent else set()
    records = [target]
    for number in range(25):
        hit = number in (9, 23)
        # Both candidates are mentions; only the held id resolves.
        reference = target.id if hit != absent else '`missing.md`'
        record = make_record(f'Record {number}: {reference}.',
                             created_at=start + timedelta(seconds=number + 1))
        records.append(record)
        if hit:
            expected.add(record.id)
    commit_test_records(database, records)
    for record in records:
        project_record(searcher.conn, record, [1., 0., 0.])
    searcher.conn.commit()
    filters = words({'links': [{'kind': 'mentions', 'direction': 'out', 'absent': absent}]})
    request = Request(filters, order='oldest_first')
    cursor, seen, empty = None, [], False
    for _ in range(20):
        page = read_exact_page(request, **deps, cursor=cursor,
                               limits=PageLimits(3, ordinary_confirmations=4))
        assert page.work.memory_confirmations <= 4
        empty |= not page.matches
        seen.extend(match.id for match in page.matches)
        next_cursor = continuation_for(page.prefix())
        assert next_cursor is None or next_cursor != cursor
        cursor = next_cursor
        if cursor is None:
            break
    else:
        pytest.fail('link confirmation stopped advancing')
    assert empty and len(seen) == len(set(seen)) and set(seen) == expected
    counted = fetch_stats(Request(filters), **deps)
    assert counted['complete'] and counted['totals']['records'] == len(expected)


@pytest.mark.parametrize('order', ['oldest_first', 'newest_first'])
def test_a_deadline_before_the_shared_frontier_can_resume_without_losing_rows(exact_population, monkeypatch, order):
    searcher, database, deps = exact_population
    records = [make_record(f'anchor memory {index}') for index in range(5)]
    commit_test_records(database, records)
    passages = [add_passage(searcher, f'{index}.md', f'anchor passage {index}', '2026-10-17') for index in range(5)]
    now, expired = [0.0], []
    original = database.query_snapshot

    @contextmanager
    def observed(**kwargs):
        with original(**kwargs) as reader:
            def expire_first_query(sql):
                if not expired and sql.startswith('WITH page AS MATERIALIZED'):
                    expired.append(True)
                    now[0] = 28.0

            conn = reader._connection()
            conn.set_trace_callback(expire_first_query)
            try:
                yield reader
            finally:
                conn.set_trace_callback(None)

    monkeypatch.setattr(database, 'query_snapshot', observed)
    request = Request(words({'contains': 'anchor'}), order=order)
    with read_budget(clock=lambda: now[0]):
        first = read_exact_page(request, **deps, limits=PageLimits(3))
    cursor = continuation_for(first.prefix())
    assert expired and first.work.budget_exhausted and cursor and not first.matches
    seen = []
    for _ in range(10):
        page = read_exact_page(request, **deps, limits=PageLimits(3), cursor=cursor)
        seen.extend(match.id for match in page.matches)
        cursor = continuation_for(page.prefix())
        if cursor is None:
            break
    else:
        pytest.fail('a deadline continuation did not finish')
    assert len(seen) == len(set(seen)) and set(seen) == {*(record.id for record in records), *passages}


def test_a_native_sql_stop_after_a_match_preserves_the_prefix_and_continuation(exact_population, monkeypatch):
    from daecore.storage.index.text_match import TextMatcher

    _searcher, database, deps = exact_population
    records = [make_record(f'anchor memory {index}') for index in range(7)]
    commit_test_records(database, records)
    now, reads, connections = [0.0], [], []
    original_snapshot, original_span = database.query_snapshot, TextMatcher.first_span

    @contextmanager
    def observed(**kwargs):
        with original_snapshot(**kwargs) as reader:
            connections.append(reader._connection())
            yield reader

    def expensive_span(matcher, query, body):
        reads.append(body)
        if len(reads) == 2:
            # Real SQLite work, stopped by the installed progress handler
            # after one result was confirmed. The matcher itself stays real.
            now[0] = 28.0
            connections[-1].execute('WITH RECURSIVE work(n) AS (VALUES(1) UNION ALL '
                                    'SELECT n+1 FROM work WHERE n<1000000) SELECT sum(n) FROM work').fetchone()
            pytest.fail('the native SQL progress handler did not interrupt')
        return original_span(matcher, query, body)

    monkeypatch.setattr(database, 'query_snapshot', observed)
    monkeypatch.setattr(TextMatcher, 'first_span', expensive_span)
    request = Request(words({'contains': 'anchor', 'id_prefix': ['mem_']}))
    with read_budget(clock=lambda: now[0]):
        first = read_exact_page(request, **deps)
    assert first.work.budget_exhausted and len(first.matches) == 1
    cursor = continuation_for(first.prefix())
    assert cursor
    second = read_exact_page(request, **deps, cursor=cursor)
    seen = [match.id for page in (first, second) for match in page.matches]
    assert len(seen) == len(set(seen)) and set(seen) == {record.id for record in records}
    assert continuation_for(second.prefix()) is None


@pytest.mark.parametrize('direction', ['oldest_first', 'newest_first'])
@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
def test_tiny_shared_budgets_and_fitted_prefixes_never_skip_across_lanes(exact_population, direction, mode):
    searcher, database, deps = exact_population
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
    commit_test_records(database, records)
    request = Request(compile_filters({'contains': 'as_of', 'match': mode}, resolve_workspace=lambda x: x),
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


@pytest.mark.parametrize('direction', ['oldest_first', 'newest_first'])
def test_growing_batches_resume_after_the_last_delivered_position(exact_population, monkeypatch, direction):
    _, database, deps = exact_population
    start = datetime(2026, 9, 1, tzinfo=UTC)
    # Every record carries the posting words and only whole literals confirm.
    # From either end the lane reads 3, 6 and then 12 rows, and fills its three
    # positions inside that third batch.
    hits = {0, 9, 14, 25, 30, 39}
    records = [make_record(f'{"as_of" if index in hits else "as of"} candidate {index}',
                           created_at=start + timedelta(seconds=index)) for index in range(40)]
    commit_test_records(database, records)
    statements = []
    original = database.query_snapshot

    @contextmanager
    def traced(**kwargs):
        with original(**kwargs) as reader:
            connection = reader._connection()
            connection.set_trace_callback(statements.append)
            try:
                yield reader
            finally:
                connection.set_trace_callback(None)

    monkeypatch.setattr(database, 'query_snapshot', traced)
    request = Request(compile_filters({'id_prefix': ['mem_'], 'contains': 'as_of'},
                                             resolve_workspace=lambda value: value), order=direction)
    cursor, seen = None, []
    for _ in range(20):
        page = read_exact_page(request, **deps, cursor=cursor, limits=PageLimits(2))
        if cursor is None:
            # Only the candidate page query; each delivered memory's own reads are separate.
            sizes = [int(found.group(1)) for sql in statements
                     if (found := re.search(r'WITH page AS MATERIALIZED .*?LIMIT (\d+)\) SELECT', sql, re.S))]
            assert sizes == [3, 6, 12] and len(page.matches) == 2
        prefix = page.prefix(min(1, len(page.matches)))
        seen.extend(match.id for match in prefix.matches)
        cursor = continuation_for(prefix)
        if cursor is None:
            break
    else:
        pytest.fail('the frontier did not make progress')
    assert seen == [records[index].id for index in sorted(hits, reverse=direction == 'newest_first')]


def test_page_and_prefix_are_detached_and_projections_are_fresh(exact_population):
    searcher, database, deps = exact_population
    body = 'left ' * 150 + 'as_of' + ' right' * 150
    records = [make_record(body + str(i)) for i in range(3)]
    commit_test_records(database, records)
    request = Request(compile_filters({'contains': 'as_of'}, resolve_workspace=lambda x: x))
    page = read_exact_page(request, **deps)
    assert page.matches
    with pytest.raises(FrozenInstanceError):
        page.matches[0].body = 'changed'
    with pytest.raises(TypeError):
        page.request.where.public['contains'] = 'changed'
    with pytest.raises(ValueError):
        page.prefix(0)
    with pytest.raises(ValueError):
        page.prefix(True)
    prefix = page.prefix(1)
    first = browse_projection(prefix)
    first['items'][0]['content'] = 'changed'
    second = browse_projection(prefix)
    preview = second['items'][0]
    assert 'as_of' in preview['content'] and len(preview['content']) <= 240 and preview['shortened']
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
    page = read_exact_page(Request(words({'contains': 'anchor', 'match': mode})), **deps)
    assert [m.id for m in page.matches] == [wanted]
    assert page.matches[0].body[page.matches[0].first_span.start:page.matches[0].first_span.end] == 'anchor'
    assert 'Generated' not in browse_projection(page.prefix())['items'][0]['content']


@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
def test_mirrored_framing_is_neither_matched_nor_projected(exact_population, mode):
    _, database, deps = exact_population
    frame = 'Generated anchor title\n\n'
    records = [make_record(frame + body, origin='imported', origin_subtype='codex',
                           metadata={'_daecore_header_length': len(frame)})
               for body in ('other words', 'é 😀 anchor body')]
    commit_test_records(database, records)
    deps['policy_snapshot']()['consent'] = {
        'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
    filters = compile_filters({'contains': 'anchor', 'match': mode}, resolve_workspace=lambda value: value)
    page = read_exact_page(Request(filters), **deps)
    assert [m.id for m in page.matches] == [records[1].id]
    projected = browse_projection(page.prefix())
    assert projected['full_text'] == [{'id': records[1].id, 'content': 'é 😀 anchor body'}]
    assert projected['items'][0]['content'] == 'é 😀 anchor body'
    counted = fetch_stats(Request(compile_filters({'id_prefix': ['imp_'], 'contains': 'anchor', 'match': mode},
                                          resolve_workspace=lambda value: value)), **deps)
    assert counted['complete'] and counted['totals']['imp_'] == 1, 'the count reads the same own words'


@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
def test_a_note_s_own_words_find_its_memory_and_the_item_names_the_note(exact_population, mode):
    _, database, deps = exact_population
    note = make_annotation('The winter timetable starts in October.')
    noted = make_record('The ferry schedule.', metadata={'annotations': [make_annotation('Ask the harbour.'), note]})
    written = make_record('The winter timetable is printed on the pier.')
    commit_test_records(database, [noted, written, make_record('Nothing about ferries.')])

    page = read_exact_page(Request(words({'contains': 'winter timetable', 'match': mode})), **deps)
    items = {item['id']: item for item in browse_projection(page.prefix())['items']}

    assert set(items) == {noted.id, written.id}
    # The memory's own text came first when it held the words; otherwise the item names the note.
    assert items[noted.id]['matched_note'] == note['note_id'] and 'matched_note' not in items[written.id]
    assert items[noted.id]['content'] == 'The ferry schedule.'
    counted = fetch_stats(Request(words({'id_prefix': ['mem_'], 'contains': 'winter timetable', 'match': mode})),
                          **deps)
    assert counted['complete'] and counted['totals']['mem_'] == 2, 'the count reads the same notes'


@pytest.mark.parametrize(('query', 'mode'), [
    ('winter timetable', 'phrase'), ('winter timetable', 'all'), ('ferry winter', 'all'),
], ids=['phrase-across-two-notes', 'words-across-two-notes', 'words-across-text-and-note'])
def test_words_split_between_notes_or_a_note_and_the_text_match_nothing(exact_population, query, mode):
    _, database, deps = exact_population
    commit_test_records(database, [make_record('The ferry schedule.', metadata={'annotations': [
        make_annotation('It starts in winter'), make_annotation('Timetable is on the wall.')]})])

    page = read_exact_page(Request(words({'contains': query, 'match': mode})), **deps)
    counted = fetch_stats(Request(words({'id_prefix': ['mem_'], 'contains': query, 'match': mode})), **deps)

    assert not page.matches and counted['totals']['mem_'] == 0


@pytest.mark.parametrize(('damage', 'query'), [('revision', 'winter'), ('shape', 'café_id')])
def test_a_note_reading_its_record_would_refuse_leaves_the_count_incomplete(exact_population, damage, query):
    import json

    _, database, deps = exact_population
    record = make_record('The ferry schedule.', metadata={'annotations': [make_annotation('Winter timetable.')]})
    commit_test_records(database, [record])
    conn = database._connection()
    payload = json.loads(conn.execute('SELECT payload FROM records WHERE id=?', (record.id,)).fetchone()[0])
    if damage == 'revision':
        payload['metadata']['annotations'][0]['revision'] = 'nrv1_' + '0' * 32
    else:
        payload['metadata']['annotations'] = 42
    conn.execute('UPDATE records SET payload=? WHERE id=?', (json.dumps(payload), record.id))
    conn.commit()

    counted = fetch_stats(Request(words({'id_prefix': ['mem_'], 'contains': query})), **deps)

    # A page reports the record as unreadable; the count says it could not finish rather than count it.
    assert counted['complete'] is False


@pytest.mark.parametrize('raw', [
    {'contains': 'x', 'match': 'unknown'}, {'match': 'unknown'}, {'contains': 5}, {'archived': True},
])
def test_invalid_filters_are_refused_before_reads(raw):
    with pytest.raises(FilterError) as error:
        compile_filters(raw, resolve_workspace=lambda x: x)
    assert error.value.code == 'invalid_filter'


@pytest.mark.parametrize(('query', 'body'), [('STRASSE_name', 'Straße_name'),
                                           ('ffi_name', 'ﬃ_name'), ('a\u0345_name', 'a\u03b9_name')])
@pytest.mark.parametrize('mode', ['all', 'any', 'phrase'])
def test_unicode_literal_candidates_never_exclude_confirmed_bodies(exact_population, query, body, mode):
    searcher, database, deps = exact_population
    record = make_record(body)
    commit_test_records(database, [record])
    passage = add_passage(searcher, 'unicode.md', body, '2026-09-01')
    filters = compile_filters({'contains': query, 'match': mode}, resolve_workspace=lambda value: value)
    page = read_exact_page(Request(filters), **deps)
    assert {match.id for match in page.matches} == {record.id, passage}


@pytest.mark.parametrize('order', ['oldest_first', 'newest_first'])
def test_unrestricted_literal_candidates_still_have_bounded_progress(exact_population, order):
    searcher, database, deps = exact_population
    records = [make_record(f'unrelated {index}') for index in range(7)] + [make_record('ﬃ_')]
    commit_test_records(database, records)
    for index, record in enumerate(records):
        add_passage(searcher, f'{index}.md', record.content, '2026-09-01')
    # A joiner makes a whole identifier whose only component is unsafe to narrow.
    request = Request(compile_filters({'contains': 'ffi_'}, resolve_workspace=lambda value: value), order=order)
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


def test_a_new_label_restarts_the_cursor_but_a_longer_page_does_not(exact_population):
    _, database, deps = exact_population
    records = [make_record(f'anchor item {index}') for index in range(3)]
    commit_test_records(database, records)
    browse = Request(words({'contains': 'anchor'}))
    first = read_exact_page(browse, **deps, limits=PageLimits(1))
    # A cursor binds the population, not the length of the page that issued it.
    rest = read_exact_page(browse, **deps, cursor=continuation_for(first.prefix()), limits=PageLimits(2))
    assert len(rest.matches) == 2
    query_revision, record_revision = database.query_revision(), database.record_revision()
    put_label(database, records[0], label('decision'))
    assert database.query_revision() == query_revision and database.record_revision() == record_revision
    assert database.label_revision() > 0
    # A new label changes displayed facts without changing records or recall eligibility.
    with pytest.raises(PageError) as error:
        read_exact_page(browse, **deps, cursor=continuation_for(first.prefix()))
    assert error.value.code == 'cursor_stale'


def test_access_recheck_compares_to_the_original_binding(exact_population, monkeypatch):
    from daecore.storage.index.text_match import TextMatcher

    _, database, deps = exact_population
    commit_test_records(database, [make_record('anchor item')])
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
        read_exact_page(Request(words({'contains': 'anchor'})), **deps)
    assert error.value.code == 'cursor_stale'
