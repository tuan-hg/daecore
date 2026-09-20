"""Real encrypted pagination cannot lose matches behind a semantic top-k cap."""
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.sqlcipher_backend import SqlcipherBackend
from daecore.server.scoping import CorpusWorkspaceSelection
from daecore.server.search.timeline import TimelineError, timeline_page
from tests._helpers.records import commit_test_records, make_record
from tests.retrieval.test_unique_text_ranking import _put

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def timeline(native_text_searcher, tmp_path):
    backend = SqlcipherBackend(tmp_path / 'memory', b't' * 32)
    policy = {'consent': {}, 'workspaces': ['a']}

    def page(**kwargs):
        return timeline_page('anchor', searcher=native_text_searcher, memory_backend=backend,
                             selection=CorpusWorkspaceSelection.pinned('a'),
                             policy_snapshot=lambda: dict(policy), **kwargs)

    yield native_text_searcher, backend, policy, page
    backend.close()


def _dated(searcher, path, text, day, *, workspace='a'):
    rowid = _put(searcher, path, text, workspace=workspace)
    searcher.conn.execute('UPDATE chunks SET corpus_date=? WHERE rowid=?', (day, rowid))
    searcher.conn.commit()
    return rowid


def test_timeline_rejects_excess_terms_without_silently_dropping_keywords(timeline):
    searcher, backend, policy, _ = timeline
    _dated(searcher, 'single.md', 'x marks this source', '2026-09-01')
    kwargs = dict(searcher=searcher, memory_backend=backend,
                  selection=CorpusWorkspaceSelection.pinned('a'), policy_snapshot=lambda: dict(policy))
    with pytest.raises(TimelineError, match='32') as error:
        timeline_page(' '.join(f'term{i}' for i in range(33)), **kwargs)
    assert error.value.code == 'invalid_request'
    result = timeline_page(' '.join(['x'] * 40), **kwargs)
    assert len(result['items']) == 1


def test_every_match_is_pageable_in_both_directions_without_model_calls(timeline):
    searcher, backend, _, page = timeline
    for i in range(61):
        _dated(searcher, f'{i}.md', f'ANCHOR source {i}', f'2026-09-{i % 20 + 1:02}')
    records = [make_record(f'anchor canonical only {i}', created_at=datetime(2026, 9, 1, tzinfo=UTC)
                           + timedelta(days=i)) for i in range(23)]
    commit_test_records(backend, records)
    _dated(searcher, 'other.md', 'anchor other workspace', '2026-09-01', workspace='b')
    _dated(searcher, 'miss.md', 'unrelated text', '2026-09-01')
    _put(searcher, 'undated.md', 'anchor undated')
    searcher.hybrid_search = lambda *args, **kwargs: pytest.fail('timeline must not run relevance retrieval')
    orders = []
    for direction in ('oldest_first', 'newest_first'):
        output, cursor = [], None
        while True:
            result = page(direction=direction, cursor=cursor)
            assert len(result['items']) <= 20
            # The same cursor and unchanged state produce the exact same page.
            assert result == page(direction=direction, cursor=cursor)
            output.extend(result['items'])
            cursor = result['cursor']
            if cursor is None:
                break
        assert len(output) == 84
        assert len({item['reference'] for item in output}) == 84
        assert {r.id for r in records} <= {item['reference'] for item in output}
        orders.append([item['reference'] for item in output])
    assert orders[0] == list(reversed(orders[1]))


def test_date_bounds_include_the_whole_day_and_report_the_date_basis(timeline):
    searcher, backend, _, page = timeline
    _dated(searcher, 'source.md', 'anchor dated source', '2026-09-02')
    records = [make_record(f'anchor instant {hour}', created_at=datetime(2026, 9, 2, hour, tzinfo=UTC))
               for hour in (0, 23)]
    records.append(make_record('anchor outside', created_at=datetime(2026, 9, 3, tzinfo=UTC)))
    commit_test_records(backend, records)
    result = page(from_date='2026-09-02', to_date='2026-09-02')
    assert len(result['items']) == 3
    assert {(item['time_basis'], item['time_precision']) for item in result['items']} == {
        ('corpus_date', 'day'), ('created_at', 'instant')}
    assert all(item['timeline_at'].startswith('2026-09-02T') for item in result['items'])


def test_one_unreadable_memory_does_not_hide_other_timeline_evidence(timeline):
    searcher, backend, _, page = timeline
    _dated(searcher, 'source.md', 'anchor healthy source', '2026-09-02')
    records = [make_record(f'anchor canonical {i}', created_at=datetime(2026, 9, 2, tzinfo=UTC)) for i in range(2)]
    commit_test_records(backend, records)
    conn = backend._connection()
    conn.execute('UPDATE records SET payload=? WHERE id=?', ('{"content": false}', records[0].id))
    conn.commit()
    result = page()
    assert len(result['items']) == 2
    assert records[1].id in {item['reference'] for item in result['items']}
    assert result['degradations'] == ['memory_record_unreadable']
    assert conn.execute('SELECT count(*) FROM record_holds').fetchone()[0] == 0


def test_damaged_runs_keep_bounded_pages_and_a_continuation_to_healthy_evidence(timeline, monkeypatch):
    searcher, backend, _, page = timeline
    at = datetime(2026, 9, 1, tzinfo=UTC)
    damaged = [make_record(f'anchor damaged {i}', created_at=at + timedelta(seconds=i)) for i in range(45)]
    healthy = make_record('anchor later healthy memory', created_at=at + timedelta(days=2))
    commit_test_records(backend, [*damaged, healthy])
    conn = backend._connection()
    conn.executemany("UPDATE records SET payload='{}' WHERE id=?", [(r.id,) for r in damaged])
    conn.commit()
    _dated(searcher, 'healthy.md', 'anchor later corpus', '2026-09-02')
    read = SqlcipherBackend.get_record
    reads = []

    def counted(owner, identity):
        reads.append(identity)
        return read(owner, identity)

    monkeypatch.setattr(SqlcipherBackend, 'get_record', counted)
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
    assert {item['text'] for item in output} == {healthy.content, 'anchor later corpus'}


def test_unrelated_workspace_writes_and_vector_work_do_not_stale_timeline(timeline):
    from daecore import storage

    searcher, _, _, page = timeline
    for i in range(22):
        rowid = _dated(searcher, f'{i}.md', f'anchor source {i}', '2026-09-01')
    first = page()
    continuation = page(cursor=first['cursor'])
    _dated(searcher, 'other.md', 'anchor other workspace', '2026-09-01', workspace='b')
    from daecore.storage.search_atoms import replace_chunk_vector

    replace_chunk_vector(searcher.conn, rowid, storage.pack_embedding([0., 1., 0.]))
    searcher.conn.commit()
    assert page(cursor=first['cursor']) == continuation


@pytest.mark.parametrize('mutation', ['date', 'memory', 'policy'])
def test_same_generation_changes_invalidate_continuation(timeline, mutation):
    searcher, backend, policy, page = timeline
    for i in range(22):
        rowid = _dated(searcher, f'{i}.md', f'anchor source {i}', '2026-09-01')
    cursor = page()['cursor']
    if mutation == 'date':
        searcher.conn.execute('UPDATE chunks SET corpus_date=? WHERE rowid=?', ('2026-09-04', rowid))
        searcher.conn.commit()
    elif mutation == 'memory':
        commit_test_records(backend, [make_record('anchor new canonical record')])
    else:
        policy['workspaces'] = ['b']
    with pytest.raises(TimelineError) as exc:
        page(cursor=cursor)
    assert exc.value.code == 'cursor_stale'


def test_cursor_rejects_changed_request_and_tampering(timeline):
    searcher, _, _, page = timeline
    for i in range(22):
        _dated(searcher, f'{i}.md', f'anchor source {i}', '2026-09-01')
    cursor = page()['cursor']
    with pytest.raises(TimelineError) as exc:
        page(cursor=cursor, direction='newest_first')
    assert exc.value.code == 'invalid_cursor'
    with pytest.raises(TimelineError) as exc:
        page(cursor=('A' if cursor[0] != 'A' else 'B') + cursor[1:])
    assert exc.value.code == 'invalid_cursor'


def test_reader_does_not_provision_an_absent_canonical_store(timeline):
    _, backend, _, page = timeline
    assert not backend.store_path.exists()
    assert page()['items'] == []
    assert not backend.store_path.exists()


def test_missing_index_still_serves_canonical_keyword_matches(timeline):
    _, backend, policy, _ = timeline
    record = make_record('anchor canonical chronology')
    commit_test_records(backend, [record])
    result = timeline_page('anchor', searcher=None, memory_backend=backend,
                           selection=CorpusWorkspaceSelection.pinned('a'), policy_snapshot=lambda: policy)
    assert [item['reference'] for item in result['items']] == [record.id]
    assert result['degradations'] == ['corpus_index_unavailable']


def test_revoked_population_is_scanned_once_and_does_not_hide_later_matches(timeline):
    from daecore.server.search.timeline import _memory_page, _terms

    _, backend, _, _ = timeline
    at = datetime(2026, 9, 1, tzinfo=UTC)
    revoked = [make_record(f'anchor revoked {i}', origin='imported', origin_subtype='codex',
                           created_at=at, updated_at=at) for i in range(257)]
    wanted = make_record('anchor allowed after revoked population', created_at=at + timedelta(days=1))
    commit_test_records(backend, [*revoked, wanted])
    statements = []
    with backend.query_snapshot() as reader:
        conn = reader._connection()
        conn.set_trace_callback(statements.append)
        try:
            items, unreadable = _memory_page(reader, {}, _terms('anchor'), None, None, None, 'oldest_first')
        finally:
            conn.set_trace_callback(None)
    assert [item['reference'] for item in items] == [wanted.id]
    assert not unreadable
    population_reads = [sql for sql in statements if sql.startswith('SELECT r.id,')]
    assert len(population_reads) == 1
    with backend.query_snapshot() as reader:
        plan = [row[3] for row in reader._connection().execute('EXPLAIN QUERY PLAN ' + population_reads[0])]
        opcodes = {row[1] for row in reader._connection().execute('EXPLAIN ' + population_reads[0])}
    assert plan[0].startswith('SCAN records_fts '), plan
    assert any('SEARCH r USING INTEGER PRIMARY KEY (rowid=?)' in step for step in plan), plan
    assert 'SorterOpen' not in opcodes, opcodes


@pytest.mark.parametrize(('query', 'text'), [('resume', 'résumé'), ('A', 'a'), ('beta_delta', 'beta delta')])
def test_keyword_token_rules_agree_across_corpus_and_canonical_memory(timeline, query, text):
    searcher, backend, policy, _ = timeline
    _dated(searcher, 'words.md', text, '2026-09-02')
    record = make_record(text, created_at=datetime(2026, 9, 2, tzinfo=UTC))
    commit_test_records(backend, [record])
    result = timeline_page(query, searcher=searcher, memory_backend=backend,
                           selection=CorpusWorkspaceSelection.pinned('a'), policy_snapshot=lambda: policy)
    assert len(result['items']) == 2
    assert {item['text'] for item in result['items']} == {text}
    assert {item['time_precision'] for item in result['items']} == {'day', 'instant'}


@pytest.mark.parametrize('kwargs', [{'from_date': '2026-02-30'}, {'from_date': '2026-09-02', 'to_date': '2026-09-01'},
                                    {'direction': 'desc'}, {'to_date': '2026-09-02T12:00:00Z'}])
def test_invalid_temporal_arguments_are_explicit(timeline, kwargs):
    with pytest.raises(TimelineError) as exc:
        timeline[3](**kwargs)
    assert exc.value.code == 'invalid_request'


def test_backdated_independent_creation_invalidates_a_live_timeline_cursor(timeline):
    _, backend, _, page = timeline
    at = datetime(2026, 9, 2, tzinfo=UTC)
    records = [make_record(f'anchor recorded {i}', created_at=at, updated_at=at) for i in range(22)]
    commit_test_records(backend, records)
    cursor = page()['cursor']
    earlier = make_record('anchor after a backward clock step', created_at=at - timedelta(days=1),
                          updated_at=at - timedelta(days=1))
    commit_test_records(backend, [earlier])
    with pytest.raises(TimelineError) as exc:
        page(cursor=cursor)
    assert exc.value.code == 'cursor_stale'
    assert page()['items'][0]['reference'] == earlier.id
