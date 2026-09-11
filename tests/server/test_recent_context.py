"""Current activity comes from canonical events and observed source changes."""
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.schema import MemoryEvent, MemoryEventType
from daecore.memory.sqlcipher_backend import SqlcipherBackend
from daecore.retrieval import candidate_cache
from daecore.server.scoping import CorpusWorkspaceSelection
from daecore.server.search import recent_context as activity
from tests._helpers.records import commit_test_records, make_record
from tests.retrieval.test_unique_text_ranking import _put

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
BASE = datetime(2026, 9, 1, tzinfo=UTC)


@pytest.fixture
def recent(native_text_searcher, tmp_path, monkeypatch):
    monkeypatch.setattr(candidate_cache, "ACTIVITY_BODIES", type(candidate_cache.ACTIVITY_BODIES)(candidate_cache.ACTIVITY_BODIES.capacity))
    backend = SqlcipherBackend(tmp_path / 'activity-memory', b'a' * 32)
    policy = {'consent': {}, 'workspaces': ['a']}

    def snapshot(selection=None):
        return activity.recent_context_snapshot(
            searcher=native_text_searcher, memory_backend=backend,
            selection=selection or CorpusWorkspaceSelection.pinned('a'),
            policy_snapshot=lambda: dict(policy),
        )

    yield native_text_searcher, backend, policy, snapshot
    backend.close()


def _source(searcher, path, text, at, *, workspace='a'):
    rowid = _put(searcher, path, text, workspace=workspace)
    searcher.conn.execute('UPDATE chunks SET observed_at=? WHERE rowid=?', (at.isoformat(timespec='microseconds').replace('+00:00', 'Z'), rowid))
    searcher.conn.commit()
    return rowid


def _record(text, at, **kwargs):
    return make_record(text, created_at=at, updated_at=at, **kwargs)


def test_observed_source_changes_collapse_and_merge_with_global_memory(recent):
    searcher, backend, _, snapshot = recent
    for i in range(12):
        _source(searcher, 'large.md', f'passage {i}', BASE + timedelta(hours=1))
    _source(searcher, 'old.md', 'old source with a future authored date', BASE)
    searcher.conn.execute("UPDATE chunks SET corpus_date='2099-01-01' WHERE source_path='old.md'")
    searcher.conn.commit()
    _source(searcher, 'foreign.md', 'foreign workspace private', BASE + timedelta(days=10), workspace='b')
    memory = _record('global owned memory', BASE + timedelta(hours=2), workspace_id='b')
    commit_test_records(backend, [memory])
    result = snapshot()
    assert len(result['items']) == 3
    assert result['items'][0]['reference'] == memory.id
    assert [item.get('source_path') for item in result['items'][1:]] == ['large.md', 'old.md']
    assert all('inspect_ref' not in item and 'memory_id' not in item for item in result['items'])
    assert snapshot() == result
    assert result['degradations'] == []


def test_ten_logical_entries_and_bounded_bodies(recent):
    _, backend, _, snapshot = recent
    records = [_record(f'activity {i} ' + 'x' * 1000, BASE + timedelta(minutes=i)) for i in range(13)]
    commit_test_records(backend, records)
    items = snapshot()['items']
    assert [item['reference'] for item in items] == [record.id for record in reversed(records[-10:])]
    assert all(len(item['excerpt']) == 800 and item['truncated'] for item in items)
    assert all(not {'text', 'content', 'score', 'rank'} & item.keys() for item in items)


def test_merge_into_existing_head_uses_transition_time_once(recent):
    _, backend, _, snapshot = recent
    head = _record('existing current winner', BASE)
    losers = [_record(f'merged old {i}', BASE) for i in range(2)]
    commit_test_records(backend, [head, *losers])
    at = BASE + timedelta(days=2)
    events = []
    for loser in losers:
        loser.superseded_by = head.id
        loser.superseded_at = loser.invalid_at = at
        events.append(MemoryEvent(record_id=loser.id, event_type=MemoryEventType.SUPERSEDED,
                                  created_at=at, metadata={'winner_id': head.id, 'merge': True}))
    backend.commit_correction(losers, events)
    result = snapshot()
    assert len(result['items']) == 1
    item = result['items'][0]
    assert item['reference'] == head.id
    assert item['activity_kind'] == 'merged'
    assert item['activity_at'] == '2026-09-03T00:00:00.000000Z'


def test_maintenance_does_not_create_activity_or_change_snapshot(recent):
    searcher, backend, _, snapshot = recent
    _source(searcher, 'guide.md', 'source unchanged by rebuild', BASE)
    record = _record('memory unchanged by classification', BASE)
    commit_test_records(backend, [record])
    before = snapshot()
    record.updated_at = BASE + timedelta(days=3)
    backend.commit_correction([record], [MemoryEvent(
        record_id=record.id, event_type=MemoryEventType.RESTAMPED, created_at=record.updated_at,
    )], enqueue_projection=False)
    assert snapshot() == before


def test_unresolved_workspace_keeps_only_global_memory_and_names_the_gap(recent):
    searcher, backend, _, snapshot = recent
    _source(searcher, 'private.md', 'must not widen scope', BASE)
    record = _record('global remains available', BASE)
    commit_test_records(backend, [record])
    result = snapshot(CorpusWorkspaceSelection.unresolved('outside', None))
    assert [item['reference'] for item in result['items']] == [record.id]
    assert result['degradations'] == ['corpus_workspace_unresolved']


def test_absent_memory_is_not_provisioned(recent):
    _, backend, _, snapshot = recent
    assert not backend.store_path.exists()
    assert snapshot()['items'] == []
    assert not backend.store_path.exists()


def test_held_or_unreadable_memory_cannot_hide_healthy_source_activity(recent):
    from daecore.memory.record_holds import PayloadFailure, create_hold

    searcher, backend, _, snapshot = recent
    _source(searcher, 'healthy.md', 'healthy source', BASE)
    held = _record('held body stays hidden', BASE)
    malformed = _record('malformed body stays hidden', BASE)
    commit_test_records(backend, [held, malformed])
    writer = backend._connection()
    create_hold(writer, record_id=held.id, raw_payload='{}',
                failure=PayloadFailure('payload_schema_invalid', None), current_runtime_identity='test')
    writer.execute("UPDATE records SET payload='{}' WHERE id=?", (malformed.id,))
    writer.commit()
    result = snapshot()
    assert len(result['items']) == 1
    assert result['items'][0]['source_path'] == 'healthy.md'
    assert result['degradations'] == ['memory_record_unreadable']


def test_disabled_imports_do_not_starve_the_bounded_read(recent):
    _, backend, policy, snapshot = recent
    imported = [_record(f'import {i}', BASE + timedelta(minutes=i), origin='imported', origin_subtype='codex')
                for i in range(80)]
    owned = _record('older owned still eligible', BASE - timedelta(days=1))
    commit_test_records(backend, [owned, *imported])
    policy['consent'] = {'imported:codex': {'enabled': False}}
    result = snapshot()
    assert [item['reference'] for item in result['items']] == [owned.id]
    policy['consent'] = {'imported:codex': {'enabled': True}}
    enabled = snapshot()
    assert len(enabled['items']) == 10
    assert enabled['activity_snapshot_id'] != result['activity_snapshot_id']


def test_imported_file_is_one_activity_and_disabled_or_retired_records_disappear(recent):
    searcher, backend, policy, snapshot = recent
    rowid = _source(searcher, 'removed.md', 'removed source', BASE)
    imported = [_record(f'imported section {i}', BASE, origin='imported', origin_subtype='codex',
                        metadata={'_daecore_source_path': 'notes/MEMORY.md'}) for i in range(70)]
    owned = _record('current until retired', BASE)
    commit_test_records(backend, [owned, *imported])
    policy['consent'] = {'imported:codex': {'enabled': True}}
    result = snapshot()
    assert len(result['items']) == 3
    assert len([item for item in result['items'] if item.get('source_path') == 'notes/MEMORY.md']) == 1
    assert len([item for item in result['items'] if item['reference'] == owned.id]) == 1
    owned.invalid_at = BASE + timedelta(days=1)
    backend.commit_correction([owned], [])
    policy['consent'] = {'imported:codex': {'enabled': False}}
    searcher.conn.execute('DELETE FROM chunks WHERE rowid=?', (rowid,))
    searcher.conn.commit()
    after = snapshot()
    assert after['items'] == []
    assert after['activity_snapshot_id'] != result['activity_snapshot_id']


def test_activity_order_uses_indexes_and_hydrates_one_imported_file_once(recent, monkeypatch):
    searcher, backend, policy, snapshot = recent
    for i in range(25):
        _source(searcher, f'{i}.md', f'source {i}', BASE + timedelta(minutes=i))
    imports = [_record(f'imported section {i}', BASE, origin='imported', origin_subtype='codex',
                       metadata={'_daecore_source_path': 'notes/MEMORY.md'}) for i in range(70)]
    commit_test_records(backend, imports)
    policy['consent'] = {'imported:codex': {'enabled': True}}
    reads = []
    read = SqlcipherBackend.get_record

    def record_read(owner, identity):
        reads.append(identity)
        return read(owner, identity)

    monkeypatch.setattr(SqlcipherBackend, 'get_record', record_read)
    with searcher.read_snapshot(), backend.query_snapshot() as reader:
        statements = []
        conn = reader._connection()
        conn.set_trace_callback(statements.append)
        try:
            memory, unreadable = activity._memory_activity(reader, policy['consent'])
        finally:
            conn.set_trace_callback(None)
        assert len(memory) == len(reads) == 1
        assert not unreadable
        memory_query = next(sql for sql in statements if 'FROM event_activity e ' in sql)
        plan = [row[3] for row in conn.execute('EXPLAIN QUERY PLAN ' + memory_query)]
        assert any('idx_events_activity' in step for step in plan), plan
        assert not any('TEMP B-TREE' in step for step in plan), plan

        statements.clear()
        searcher.conn.set_trace_callback(statements.append)
        try:
            assert len(activity._corpus_activity(searcher.conn, ('a',))) == 10
        finally:
            searcher.conn.set_trace_callback(None)
        plan = [row[3] for row in searcher.conn.execute('EXPLAIN QUERY PLAN ' + statements[0])]
        assert any('search_occurrence_activity' in step for step in plan), plan
        assert any('search_occurrence_source' in step for step in plan), plan
        assert not any('TEMP B-TREE' in step for step in plan), plan


@pytest.mark.parametrize('change', ['content_event', 'maintenance', 'policy'])
def test_concurrent_activity_changes_are_refused_but_maintenance_is_ignored(recent, monkeypatch, change):
    _, backend, policy, snapshot = recent
    record = _record('activity remains exact', BASE)
    commit_test_records(backend, [record])
    original = activity._memory_activity

    def mutate(reader, consent):
        result = original(reader, consent)
        if change == 'policy':
            policy['workspaces'] = ['disabled']
        else:
            event_type = MemoryEventType.CORRECTION_REVERTED if change == 'content_event' else MemoryEventType.RESTAMPED
            backend.commit_correction([], [MemoryEvent(record_id=record.id, event_type=event_type,
                                                       created_at=BASE + timedelta(days=1))], enqueue_projection=False)
        return result

    monkeypatch.setattr(activity, '_memory_activity', mutate)
    if change == 'maintenance':
        assert snapshot()['items'][0]['reference'] == record.id
    else:
        with pytest.raises(activity.ActivityChanged):
            snapshot()


def test_snapshot_bodies_are_reused_until_a_watermark_moves(recent):
    searcher, backend, _, snapshot = recent
    _source(searcher, 'guide.md', 'source body reused', BASE)
    commit_test_records(backend, [_record('memory body reused', BASE + timedelta(hours=1))])
    first = snapshot()
    before = candidate_cache.ACTIVITY_BODIES.snapshot()
    second = snapshot()
    assert second == first
    assert candidate_cache.ACTIVITY_BODIES.snapshot()['hits'] == before['hits'] + 1
    second['items'][0]['excerpt'] = 'mutated by a caller'
    assert snapshot() == first
    commit_test_records(backend, [_record('new memory activity', BASE + timedelta(hours=2))])
    third = snapshot()
    assert third != first and third['items'][0]['excerpt'] == 'new memory activity'
    assert candidate_cache.ACTIVITY_BODIES.snapshot()['misses'] == before['misses'], 'memory activity never invalidates the corpus page'
    _source(searcher, 'later.md', 'source moved the watermark', BASE + timedelta(hours=3))
    fourth = snapshot()
    assert fourth['items'][0]['source_path'] == 'later.md'
    assert candidate_cache.ACTIVITY_BODIES.snapshot()['misses'] >= before['misses'] + 1


def test_an_unreadable_record_is_reported_on_every_read_beside_the_cached_corpus_page(recent):
    searcher, backend, _, snapshot = recent
    _source(searcher, 'healthy.md', 'healthy source', BASE)
    malformed = _record('malformed body stays hidden', BASE)
    commit_test_records(backend, [malformed])
    writer = backend._connection()
    writer.execute("UPDATE records SET payload='{}' WHERE id=?", (malformed.id,))
    writer.commit()
    assert snapshot()['degradations'] == ['memory_record_unreadable']
    assert snapshot()['degradations'] == ['memory_record_unreadable']
    assert candidate_cache.ACTIVITY_BODIES.snapshot()['entries'] == 1, 'only the corpus page is cached'


def test_a_record_that_becomes_unreadable_after_a_cached_read_is_reported(recent):
    searcher, backend, _, snapshot = recent
    _source(searcher, 'healthy.md', 'healthy source', BASE)
    record = _record('readable at first', BASE + timedelta(hours=1))
    commit_test_records(backend, [record])
    healthy = snapshot()
    assert healthy['degradations'] == [] and healthy['items'][0]['excerpt'] == 'readable at first'
    writer = backend._connection()
    writer.execute("UPDATE records SET payload='{}' WHERE id=?", (record.id,))
    writer.commit()
    result = snapshot()
    assert result['degradations'] == ['memory_record_unreadable']
    assert [item['source_path'] for item in result['items']] == ['healthy.md']


def test_body_cache_keys_include_the_workspace_scope(recent):
    searcher, backend, _, snapshot = recent
    _source(searcher, 'a.md', 'workspace a activity', BASE)
    _source(searcher, 'b.md', 'workspace b activity', BASE + timedelta(hours=1), workspace='b')
    scoped_a = snapshot(CorpusWorkspaceSelection.pinned('a'))
    scoped_b = snapshot(CorpusWorkspaceSelection.pinned('b'))
    assert [item['source_path'] for item in scoped_a['items']] == ['a.md']
    assert [item['source_path'] for item in scoped_b['items']] == ['b.md']
    assert snapshot(CorpusWorkspaceSelection.pinned('a')) == scoped_a


def test_memory_policy_is_checked_without_invalidating_the_corpus_cache(recent):
    searcher, backend, policy, snapshot = recent
    _source(searcher, 'a.md', 'first', BASE)
    snapshot()
    snapshot()
    assert candidate_cache.ACTIVITY_BODIES.snapshot()['entries'] == 1
    hits = candidate_cache.ACTIVITY_BODIES.snapshot()['hits']
    policy['workspaces'] = ['a', 'b']
    snapshot()
    after = candidate_cache.ACTIVITY_BODIES.snapshot()
    assert after['entries'] == 1 and after['hits'] == hits + 1, 'canonical policy cannot change a corpus page at the same scope and watermark'


def test_closing_searcher_retires_cached_activity(recent):
    searcher, _, _, snapshot = recent
    _source(searcher, 'a.md', 'body owned by this searcher', BASE)
    snapshot()
    assert candidate_cache.ACTIVITY_BODIES.snapshot()['entries'] == 1
    searcher.close()
    assert candidate_cache.ACTIVITY_BODIES.snapshot()['entries'] == 0
