"""Current activity comes from canonical events and observed source changes."""
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.schema import MemoryEvent
from daecore.retrieval import candidate_cache
from daecore.server.reads import recent_context as activity
from daecore.server.scoping import CorpusWorkspaceSelection
from daecore.time_utils import sortable_time
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.records import (
    commit_test_records,
    make_arrival_event,
    make_record,
    source_id_fixture,
)
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
BASE = datetime(2026, 9, 1, tzinfo=UTC)


@pytest.fixture
def activity_store(tmp_path):
    from contextlib import closing

    from daecore.memory.store import MemoryStore
    from tests._helpers.memory_store import store_config

    with closing(MemoryStore(store_config(tmp_path), encryption_key=b'a' * 32)) as store:
        yield store


@pytest.fixture
def recent(native_text_searcher, activity_store, monkeypatch):
    monkeypatch.setattr(candidate_cache, "ACTIVITY_BODIES", type(candidate_cache.ACTIVITY_BODIES)(candidate_cache.ACTIVITY_BODIES.capacity))
    database = activity_store.database
    policy = {'consent': {}, 'workspaces': ['a']}

    def snapshot(selection=None, cursor=None, **arguments):
        return activity.recent_context_snapshot(
            searcher=native_text_searcher, memory_database=database,
            selection=selection or CorpusWorkspaceSelection.pinned('a'),
            policy_snapshot=lambda: dict(policy), cursor=cursor, **arguments,
        )

    return native_text_searcher, database, policy, snapshot


def _source(searcher, path, text, at, *, workspace='a'):
    from daecore.storage.index import chunk_projection
    from daecore.storage.index.document_reads import read_document
    from tests._helpers.chunks import write_source_document

    if read_document(searcher.conn, workspace, path) is None:
        write_source_document(searcher.conn, workspace_id=workspace, source_path=path, text=text)
    chunk = project_chunks([make_chunk(text, source_path=path, workspace_id=workspace)])[0]
    chunk['updated_at'] = at.isoformat().replace('+00:00', 'Z')
    rowid = chunk_projection.insert_chunk(searcher.conn, chunk=chunk, embedding=[1.0, 0.0, 0.0], now_epoch=1)
    searcher.conn.commit()
    return rowid


def test_whole_second_source_times_are_normalized_before_indexed_pagination(recent):
    searcher, _, _, snapshot = recent
    for index in range(activity.ACTIVITY_LIMIT + 1):
        _source(searcher, f'whole-{index}.md', f'Whole second source {index}', BASE)
    _source(searcher, 'fraction.md', 'A later fractional source', BASE + timedelta(microseconds=1))
    first = snapshot()
    second = snapshot(cursor=first['cursor'])
    assert first['items'][0]['source_path'] == 'fraction.md'
    assert len(first['items']) == activity.ACTIVITY_LIMIT and len(second['items']) == 2
    assert len({item['reference'] for item in first['items'] + second['items']}) == activity.ACTIVITY_LIMIT + 2


def _record(text, at, **kwargs):
    return make_record(text, created_at=at, updated_at=at, **kwargs)


def test_a_changed_document_is_its_id_path_and_title_not_a_passage(recent):
    import hashlib

    from daecore.documents.identity import document_id
    from daecore.documents.outline import outline_document
    from daecore.storage.index.document_writers import IndexedDocument, write_document

    searcher, _, _, snapshot = recent
    guide = '# Cache guide\n\nIntro.\n\n## Rebuilds\n\nNightly.\n\n## Restores\n\nHourly.\n\n### Checks\n\nx\n\n## Limits\n\ny\n'
    write_document(searcher.conn, IndexedDocument(
        workspace_id='a', source_path='docs/cache.md', corpus_state='live',
        input_sha256=hashlib.sha256(guide.encode()).hexdigest(), outline=outline_document(guide, markdown=True),
    ))
    _source(searcher, 'docs/cache.md', 'Nightly rebuild passage text.', BASE)
    _source(searcher, 'notes.txt', 'A plain text file has no headings.', BASE - timedelta(hours=1))
    section = '## Only a section\n\nNo top heading here.\n'
    write_document(searcher.conn, IndexedDocument(
        workspace_id='a', source_path='docs/section.md', corpus_state='live',
        input_sha256=hashlib.sha256(section.encode()).hexdigest(), outline=outline_document(section, markdown=True),
    ))
    _source(searcher, 'docs/section.md', 'No top heading here.', BASE - timedelta(hours=2))
    items = snapshot()['items']
    document, plain, untitled = items
    # A document whose first heading is not the top level has no title.
    assert untitled['source_path'] == 'docs/section.md' and 'title' not in untitled
    assert (document['reference'], document['source_path']) == (document_id('a', 'docs/cache.md'), 'docs/cache.md')
    assert (document['activity_kind'], document['title']) == ('source_changed', 'Cache guide')
    # Neither a passage's words nor its id stand for the document.
    assert not {'text', 'outline', 'source_uid'} & (document.keys() | plain.keys())
    assert all(not item['reference'].startswith('corp_') for item in items)
    assert (plain['reference'], plain['source_path']) == (document_id('a', 'notes.txt'), 'notes.txt')
    assert 'title' not in plain


def test_an_added_or_edited_note_shows_its_memory_with_that_note_and_a_withdrawal_none(recent):
    from tests._helpers.annotations import make_annotation

    _, database, _, snapshot = recent
    body = 'The memory body is the creation activity.'
    record = _record(body, BASE)
    commit_test_records(database, [record])
    note = make_annotation('A later confirmation of the claim.', at='2026-09-01T01:00:00Z')
    record.metadata['annotations'] = [note]
    database.commit_correction([record], [], enqueue_projection=False)
    (item,) = snapshot()['items']
    # The note is shown in its own field, beside the memory it was left on.
    assert (item['reference'], item['activity_kind'], item['text']) == (record.id, 'annotated', body)
    assert item['note'] == {'note_id': note['note_id'], 'content': note['content'], 'at': note['at']}
    assert item['activity_at'] == '2026-09-01T01:00:00.000000Z'
    edited = make_annotation('Confirmed again.', note_id=note['note_id'], at='2026-09-01T02:00:00Z')
    record.metadata['annotations'] = [edited]
    database.commit_correction([record], [], enqueue_projection=False)
    (item,) = snapshot()['items']
    assert (item['activity_at'], item['note']['content']) == ('2026-09-01T02:00:00.000000Z', 'Confirmed again.')
    record.metadata['annotations'] = []
    database.commit_correction([record], [], enqueue_projection=False)
    (item,) = snapshot()['items']
    assert (item['activity_kind'], item['text']) == ('created', body)
    assert 'note' not in item and 'Confirmed again.' not in str(item)


def _merge_into(store, head, targets, at):
    from daecore.memory.correction import merge_records
    from daecore.memory.correction_request import CorrectionRequest, Replacement
    from tests._helpers.memory_revisions import reviewed_revisions

    ids = [target.id for target in targets]
    merge_records(store, ids, CorrectionRequest(reason='One current version.', now=at,
                  expected_revisions=reviewed_revisions(store, ids, winner=head)), replacement=Replacement(head))


def test_a_memory_appears_once_at_its_newest_change_whether_note_or_event(recent, activity_store):
    from tests._helpers.annotations import make_annotation

    _, database, _, snapshot = recent
    head = _record('existing current winner', BASE)
    losers = [_record(f'merged old {i}', BASE) for i in range(2)]
    commit_test_records(database, [head, *losers])
    head.metadata['annotations'] = [make_annotation('Noted before the merge.', at='2026-09-01T01:00:00Z')]
    database.commit_correction([head], [], enqueue_projection=False)
    at = BASE + timedelta(days=2)
    _merge_into(activity_store, head, losers, at)
    (item,) = snapshot()['items']
    assert (item['reference'], item['activity_kind']) == (head.id, 'merged')
    head = activity_store.get(head.id)
    head.metadata['annotations'] = [*head.metadata['annotations'], make_annotation('Noted after the merge.', at='2026-09-04T00:00:00Z')]
    database.commit_correction([head], [], enqueue_projection=False)
    (item,) = snapshot()['items']
    assert (item['reference'], item['activity_kind'], item['note']['content']) == (
        head.id, 'annotated', 'Noted after the merge.')


def test_a_noted_imported_section_represents_its_file_once_across_pages(recent):
    from tests._helpers.annotations import make_annotation

    _, database, policy, snapshot = recent
    sections = [_record(f'imported section {index}', BASE + timedelta(minutes=index), origin='imported',
                        origin_subtype='codex', metadata={'_daecore_source_path': 'notes/MEMORY.md'})
                for index in range(3)]
    owned = [_record(f'an owned memory {index}', BASE + timedelta(hours=1, minutes=index))
             for index in range(activity.ACTIVITY_LIMIT + 2)]
    commit_test_records(database, [*sections, *owned])
    policy['consent'] = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
    sections[0].metadata['annotations'] = [make_annotation('Noted on the oldest section.', at='2026-09-01T00:30:00Z')]
    database.commit_correction([sections[0]], [], enqueue_projection=False)
    first = snapshot()
    second = snapshot(cursor=first['cursor'])
    assert not second['cursor']
    seen = first['items'] + second['items']
    assert [(item['reference'], item['activity_kind'], item['note']['content']) for item in seen
            if item.get('source_path') == 'notes/MEMORY.md'] == [(sections[0].id, 'annotated', 'Noted on the oldest section.')]
    assert len(seen) == activity.ACTIVITY_LIMIT + 3 and len({item['reference'] for item in seen}) == activity.ACTIVITY_LIMIT + 3
    assert [item['activity_at'] for item in seen] == sorted((item['activity_at'] for item in seen), reverse=True)


def test_observed_source_changes_collapse_and_merge_with_global_memory(recent):
    searcher, database, _, snapshot = recent
    for i in range(12):
        _source(searcher, 'large.md', f'passage {i}', BASE + timedelta(hours=1))
    _source(searcher, 'old.md', 'old source with a future authored date', BASE)
    searcher.conn.execute("UPDATE chunks SET corpus_date='2099-01-01' WHERE source_path='old.md'")
    searcher.conn.commit()
    _source(searcher, 'foreign.md', 'foreign workspace private', BASE + timedelta(days=10), workspace='b')
    memory = _record('global owned memory', BASE + timedelta(hours=2), workspace_id='b')
    commit_test_records(database, [memory])
    result = snapshot()
    assert len(result['items']) == 3
    assert result['items'][0]['reference'] == memory.id
    assert [item.get('source_path') for item in result['items'][1:]] == ['large.md', 'old.md']
    assert all('inspect_ref' not in item and 'memory_id' not in item for item in result['items'])
    assert snapshot() == result
    assert result['degradations'] == []


def test_a_page_of_logical_entries_and_bounded_bodies_that_state_their_length(recent):
    from daecore.server.packets import activity_packet

    _, database, _, snapshot = recent
    count = activity.ACTIVITY_LIMIT + 3
    records = [_record(f'activity {i} ' + 'x' * 1000, BASE + timedelta(minutes=i)) for i in range(count)]
    commit_test_records(database, records)
    page = snapshot()
    assert [item['reference'] for item in page['items']] == [record.id for record in reversed(records[-activity.ACTIVITY_LIMIT:])]
    items = activity_packet(page, duration_ms=0)['items']
    shown = range(count - 1, count - 1 - activity.ACTIVITY_LIMIT, -1)
    # The next unbroken word is longer than the allowance and no word ends near
    # the bound, so the opening keeps the part that fits rather than dropping it.
    assert [item['content'] for item in items] == [(f'activity {i} ' + 'x' * 1000)[:800] for i in shown]
    assert all(item['shortened'] and item['original_chars'] == len(f'activity {i} ' + 'x' * 1000)
               for i, item in zip(shown, items, strict=True))
    assert all(not {'text', 'excerpt', 'score', 'rank'} & item.keys() for item in items)


def test_merge_into_existing_head_uses_transition_time_once(recent, activity_store):
    _, database, _, snapshot = recent
    head = _record('existing current winner', BASE)
    losers = [_record(f'merged old {i}', BASE) for i in range(2)]
    commit_test_records(database, [head, *losers])
    at = BASE + timedelta(days=2)
    _merge_into(activity_store, head, losers, at)
    result = snapshot()
    assert len(result['items']) == 1
    item = result['items'][0]
    assert item['reference'] == head.id
    assert item['activity_kind'] == 'merged'
    assert item['activity_at'] == '2026-09-03T00:00:00.000000Z'


def test_maintenance_does_not_create_activity_or_change_snapshot(recent):
    searcher, database, _, snapshot = recent
    _source(searcher, 'guide.md', 'source unchanged by rebuild', BASE)
    record = _record('memory unchanged by classification', BASE)
    commit_test_records(database, [record])
    before = snapshot()
    record.updated_at = BASE + timedelta(days=3)
    database.commit_correction([record], [MemoryEvent(
        record_id=record.id, event_type=MemoryEventType.RESTAMPED, created_at=record.updated_at,
    )], enqueue_projection=False)
    assert snapshot() == before


def test_unresolved_workspace_keeps_only_global_memory_and_names_the_gap(recent):
    searcher, database, _, snapshot = recent
    _source(searcher, 'private.md', 'must not widen scope', BASE)
    record = _record('global remains available', BASE)
    commit_test_records(database, [record])
    result = snapshot(CorpusWorkspaceSelection.unresolved('outside', None))
    assert [item['reference'] for item in result['items']] == [record.id]
    assert result['degradations'] == ['corpus_workspace_unresolved']


def test_absent_memory_is_not_provisioned(recent):
    _, database, _, snapshot = recent
    assert not database.store_path.exists()
    assert snapshot()['items'] == []
    assert not database.store_path.exists()


def test_held_or_unreadable_memory_cannot_hide_healthy_source_activity(recent):
    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold

    searcher, database, _, snapshot = recent
    _source(searcher, 'healthy.md', 'healthy source', BASE)
    held = _record('held body stays hidden', BASE)
    malformed = _record('malformed body stays hidden', BASE)
    commit_test_records(database, [held, malformed])
    writer = database._connection()
    create_hold(writer, record_id=held.id, raw_payload='{}',
                failure=PayloadFailure('payload_schema_invalid', None), current_runtime_identity='test')
    writer.execute("UPDATE records SET payload='{}' WHERE id=?", (malformed.id,))
    writer.commit()
    result = snapshot()
    assert len(result['items']) == 1
    assert result['items'][0]['source_path'] == 'healthy.md'
    assert result['degradations'] == ['memory_record_unreadable']


@pytest.mark.parametrize('shared_time', [False, True], ids=['distinct-times', 'one-time'])
def test_unreadable_activity_is_bounded_and_advances_to_older_records(recent, monkeypatch, shared_time):
    _, database, _, snapshot = recent
    # Sharing one time, the omitted positions must still resume after the right record.
    damaged = [_record(f'damaged activity {i}', BASE + timedelta(minutes=0 if shared_time else i))
               for i in range(2 * activity.ACTIVITY_LIMIT + 5)]
    healthy = _record('older healthy activity', BASE - timedelta(days=1))
    commit_test_records(database, [healthy, *damaged])
    writer = database._connection()
    writer.executemany("UPDATE records SET payload='{}' WHERE id=?", [(record.id,) for record in damaged])
    writer.commit()
    reads = []
    original = CanonicalDatabase.observe_record

    def observed(owner, identity):
        reads.append(identity)
        return original(owner, identity)

    monkeypatch.setattr(CanonicalDatabase, 'observe_record', observed)
    cursor, found, pages = None, [], 0
    while True:
        reads.clear()
        page = snapshot(cursor=cursor)
        assert len(reads) <= activity.ACTIVITY_LIMIT + 1
        assert page['degradations'] == ['memory_record_unreadable']
        found.extend(item['reference'] for item in page['items'])
        pages += 1
        cursor = page['cursor']
        if cursor is None:
            break
        assert pages < 4, 'damaged positions must advance the continuation'
    assert pages == 3 and found == [healthy.id]


@pytest.mark.parametrize('disconnected', [True, False], ids=['disabled-source', 'different-source-identity'])
def test_ineligible_imports_do_not_starve_the_bounded_read(recent, disconnected):
    from daecore.memory.consent import imported_record_is_eligible

    _, database, policy, snapshot = recent
    imported = [_record(f'import {i}', BASE + timedelta(minutes=i), origin='imported', origin_subtype='codex')
                for i in range(80)]
    owned = _record('older owned still eligible', BASE - timedelta(days=1))
    commit_test_records(database, [owned, *imported])
    policy['consent'] = {'imported:codex': {'enabled': not disconnected, 'source_id': 'src_' + '0' * 32}}
    assert not imported_record_is_eligible(imported[0], policy['consent'])
    result = snapshot()
    assert [item['reference'] for item in result['items']] == [owned.id]
    policy['consent'] = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
    assert imported_record_is_eligible(imported[0], policy['consent'])
    enabled = snapshot()
    assert len(enabled['items']) == activity.ACTIVITY_LIMIT


def test_imported_file_is_one_activity_and_disabled_or_retired_records_disappear(recent, activity_store):
    searcher, database, policy, snapshot = recent
    rowid = _source(searcher, 'removed.md', 'removed source', BASE)
    imported = [_record(f'imported section {i}', BASE, origin='imported', origin_subtype='codex',
                        metadata={'_daecore_source_path': 'notes/MEMORY.md'}) for i in range(70)]
    owned = _record('current until retired', BASE)
    commit_test_records(database, [owned, *imported])
    policy['consent'] = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
    result = snapshot()
    assert len(result['items']) == 3
    assert len([item for item in result['items'] if item.get('source_path') == 'notes/MEMORY.md']) == 1
    assert len([item for item in result['items'] if item['reference'] == owned.id]) == 1
    supersede_record(activity_store, owned.id, CorrectionRequest(
        reason='No longer current.', now=BASE + timedelta(days=1),
        expected_revisions=reviewed_revisions(activity_store, owned.id),
    ))
    policy['consent'] = {'imported:codex': {'enabled': False}}
    searcher.conn.execute('DELETE FROM chunks WHERE rowid=?', (rowid,))
    searcher.conn.commit()
    after = snapshot()
    # The disabled imports and the memory's own entry are gone; its standing
    # retirement is reported once instead, as recent retirements are.
    assert [(item['reference'], item['activity_kind']) for item in after['items']] == [(owned.id, 'retired_outright')]
    assert set(after) == {'items', 'cursor', 'degradations', 'span'}, 'no internal snapshot id leaves the read'
    assert set(after['span']) == {'from', 'to'}
    assert after['span']['to'] == sortable_time('2026-09-02T00:00:00Z')


def test_activity_order_uses_indexes_and_hydrates_one_imported_file_once(recent, monkeypatch):
    searcher, database, policy, snapshot = recent
    for i in range(activity.ACTIVITY_LIMIT + 5):
        _source(searcher, f'{i}.md', f'source {i}', BASE + timedelta(minutes=i))
    imports = [_record(f'imported section {i}', BASE, origin='imported', origin_subtype='codex',
                       metadata={'_daecore_source_path': 'notes/MEMORY.md'}) for i in range(70)]
    commit_test_records(database, imports)
    policy['consent'] = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
    reads = []
    read = CanonicalDatabase.observe_record

    def record_read(owner, identity):
        reads.append(identity)
        return read(owner, identity)

    monkeypatch.setattr(CanonicalDatabase, 'observe_record', record_read)
    from contextlib import contextmanager

    memory_statements, corpus_statements, memory_plan, note_plan = [], [], [], []
    query_snapshot = database.query_snapshot

    @contextmanager
    def traced_snapshot(**kwargs):
        with query_snapshot(**kwargs) as reader:
            conn = reader._connection()
            conn.set_trace_callback(memory_statements.append)
            try:
                yield reader
                query = next(sql for sql in memory_statements if 'FROM event_activity e ' in sql)
                memory_plan.extend(row[3] for row in conn.execute('EXPLAIN QUERY PLAN ' + query))
                query = next(sql for sql in memory_statements if 'INDEXED BY idx_records_noted' in sql)
                note_plan.extend(row[3] for row in conn.execute('EXPLAIN QUERY PLAN ' + query))
            finally:
                conn.set_trace_callback(None)

    corpus_plan = []
    read_snapshot = searcher.read_snapshot

    @contextmanager
    def traced_corpus(**kwargs):
        with read_snapshot(**kwargs) as revision:
            conn = searcher.conn
            conn.set_trace_callback(corpus_statements.append)
            try:
                yield revision
                query = next(sql for sql in corpus_statements if 'ORDER BY c.updated_at DESC' in sql)
                assert f'LIMIT {activity.ACTIVITY_LIMIT + 1}' in query, 'the corpus read is bounded to one lookahead'
                corpus_plan.extend(row[3] for row in conn.execute('EXPLAIN QUERY PLAN ' + query))
            finally:
                conn.set_trace_callback(None)

    monkeypatch.setattr(database, 'query_snapshot', traced_snapshot)
    monkeypatch.setattr(searcher, 'read_snapshot', traced_corpus)
    page = snapshot()
    assert len(page['items']) == activity.ACTIVITY_LIMIT and page['cursor']
    assert len(reads) == 1
    assert not page['degradations']
    assert any('idx_events_activity' in step for step in memory_plan), memory_plan
    assert not any('TEMP B-TREE' in step for step in memory_plan), memory_plan
    assert not any('SCAN record_queries' in step for step in memory_plan), memory_plan
    assert any('idx_records_source_file' in step for step in memory_plan), memory_plan
    assert any('idx_records_noted' in step for step in note_plan), note_plan
    assert not any('TEMP B-TREE' in step for step in note_plan), note_plan

    assert any('search_occurrence_activity' in step for step in corpus_plan), corpus_plan
    assert any('search_occurrence_source' in step for step in corpus_plan), corpus_plan
    assert not any('TEMP B-TREE' in step for step in corpus_plan), corpus_plan


@pytest.mark.parametrize('change', ['content_event', 'maintenance', 'access', 'sync_bookkeeping'])
def test_concurrent_activity_changes_are_refused_but_maintenance_is_ignored(recent, monkeypatch, change):
    _, database, policy, snapshot = recent
    record = _record('activity remains exact', BASE)
    commit_test_records(database, [record])
    source = {'enabled': True, 'lifecycle': 'current', 'source_id': source_id_fixture(),
              'last_indexed_at': '2026-09-01T00:00:00Z', 'updated_at': '2026-09-01T00:00:00Z', 'imported_count': 1}
    policy['consent'] = {'imported:codex': dict(source)}
    original = CanonicalDatabase.observe_record

    def mutate(reader, identity):
        result = original(reader, identity)
        if change == 'access':
            policy['consent'] = {'imported:codex': {**source, 'enabled': False, 'lifecycle': 'disconnected'}}
        elif change == 'sync_bookkeeping':
            # A completed sync restamps when it ran and what it mirrored; no
            # reader's access changes.
            policy['consent'] = {'imported:codex': {
                **source, 'last_indexed_at': '2026-09-02T00:00:00Z', 'updated_at': '2026-09-02T00:00:00Z',
                'imported_count': 7,
            }}
        else:
            at = BASE + timedelta(days=1)
            event = (make_arrival_event(record, at=at) if change == 'content_event' else
                     MemoryEvent(record_id=record.id, event_type=MemoryEventType.RESTAMPED, created_at=at))
            database.commit_correction([], [event], enqueue_projection=False)
        return result

    monkeypatch.setattr(CanonicalDatabase, 'observe_record', mutate)
    if change in ('maintenance', 'sync_bookkeeping'):
        assert snapshot()['items'][0]['reference'] == record.id
    else:
        with pytest.raises(activity.ActivityChanged):
            snapshot()


def test_snapshot_bodies_are_reused_until_a_watermark_moves(recent):
    searcher, database, _, snapshot = recent
    _source(searcher, 'guide.md', 'source body reused', BASE)
    commit_test_records(database, [_record('memory body reused', BASE + timedelta(hours=1))])
    first = snapshot()
    before = candidate_cache.ACTIVITY_BODIES.snapshot()
    second = snapshot()
    assert second == first
    assert candidate_cache.ACTIVITY_BODIES.snapshot()['hits'] == before['hits'] + 1
    second['items'][0]['text'] = 'mutated by a caller'
    assert snapshot() == first
    commit_test_records(database, [_record('new memory activity', BASE + timedelta(hours=2))])
    third = snapshot()
    assert third != first and third['items'][0]['text'] == 'new memory activity'
    assert candidate_cache.ACTIVITY_BODIES.snapshot()['misses'] == before['misses'], 'memory activity never invalidates the corpus page'
    _source(searcher, 'later.md', 'source moved the watermark', BASE + timedelta(hours=3))
    fourth = snapshot()
    assert fourth['items'][0]['source_path'] == 'later.md'
    assert candidate_cache.ACTIVITY_BODIES.snapshot()['misses'] >= before['misses'] + 1


def test_an_unreadable_record_is_reported_on_every_read_beside_the_cached_corpus_page(recent):
    searcher, database, _, snapshot = recent
    _source(searcher, 'healthy.md', 'healthy source', BASE)
    malformed = _record('malformed body stays hidden', BASE)
    commit_test_records(database, [malformed])
    writer = database._connection()
    writer.execute("UPDATE records SET payload='{}' WHERE id=?", (malformed.id,))
    writer.commit()
    assert snapshot()['degradations'] == ['memory_record_unreadable']
    assert snapshot()['degradations'] == ['memory_record_unreadable']
    assert candidate_cache.ACTIVITY_BODIES.snapshot()['entries'] == 1, 'only the corpus page is cached'


def test_a_record_that_becomes_unreadable_after_a_cached_read_is_reported(recent):
    searcher, database, _, snapshot = recent
    _source(searcher, 'healthy.md', 'healthy source', BASE)
    record = _record('readable at first', BASE + timedelta(hours=1))
    commit_test_records(database, [record])
    healthy = snapshot()
    assert healthy['degradations'] == [] and healthy['items'][0]['text'] == 'readable at first'
    writer = database._connection()
    writer.execute("UPDATE records SET payload='{}' WHERE id=?", (record.id,))
    writer.commit()
    result = snapshot()
    assert result['degradations'] == ['memory_record_unreadable']
    assert [item['source_path'] for item in result['items']] == ['healthy.md']


def test_body_cache_keys_include_the_workspace_scope(recent):
    searcher, database, _, snapshot = recent
    _source(searcher, 'a.md', 'workspace a activity', BASE)
    _source(searcher, 'b.md', 'workspace b activity', BASE + timedelta(hours=1), workspace='b')
    scoped_a = snapshot(CorpusWorkspaceSelection.pinned('a'))
    scoped_b = snapshot(CorpusWorkspaceSelection.pinned('b'))
    assert [item['source_path'] for item in scoped_a['items']] == ['a.md']
    assert [item['source_path'] for item in scoped_b['items']] == ['b.md']
    assert snapshot(CorpusWorkspaceSelection.pinned('a')) == scoped_a


def test_memory_policy_is_checked_without_invalidating_the_corpus_cache(recent):
    searcher, database, policy, snapshot = recent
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


def test_a_continuation_reaches_older_changes_and_keeps_one_entry_per_file(recent):
    """One page of changes is not the whole history a caller may need.

    The de-duplication that makes a document or an imported file one entry
    has to hold across pages too, otherwise a second page re-reports what
    the first already showed under a different record.
    """
    searcher, database, policy, snapshot = recent
    for index in range(activity.ACTIVITY_LIMIT + 2):
        _source(searcher, f'doc-{index}.md', f'source body {index}', BASE + timedelta(minutes=index))
    commit_test_records(database, [
        _record(f'imported section {index}', BASE + timedelta(minutes=30 + index), origin='imported',
                origin_subtype='codex', metadata={'_daecore_source_path': 'notes/MEMORY.md'})
        for index in range(4)
    ])
    commit_test_records(database, [_record(f'an owned memory {index}', BASE + timedelta(minutes=50 + index))
                                 for index in range(3)])
    policy['consent'] = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}

    seen, page, guard = [], snapshot(), 0
    while True:
        assert len(page['items']) <= activity.ACTIVITY_LIMIT
        seen.extend(page['items'])
        if not page.get('cursor'):
            break
        guard += 1
        assert guard < 10, 'paging must terminate'
        page = snapshot(cursor=page['cursor'])

    references = [item['reference'] for item in seen]
    assert len(references) == len(set(references)), 'no entry is reported twice'
    assert sum(1 for item in seen if item.get('origin') == 'imported'
               and item.get('source_path') == 'notes/MEMORY.md') == 1, 'one imported file, one entry'
    assert len([item for item in seen if item['activity_kind'] == 'source_changed']) == activity.ACTIVITY_LIMIT + 2
    assert [item['activity_at'] for item in seen] == sorted(
        (item['activity_at'] for item in seen), reverse=True), 'one newest-first history'
    assert guard >= 1, 'the population needed more than one page'


def test_a_continuation_survives_new_activity_counts_it_and_ends_only_on_an_access_change(recent):
    searcher, database, policy, snapshot = recent
    for index in range(activity.ACTIVITY_LIMIT + 2):
        _source(searcher, f'doc-{index}.md', f'source body {index}', BASE + timedelta(minutes=index))
    first = snapshot()
    assert first['cursor'] and 'newer_changes' not in first

    commit_test_records(database, [_record('a memory written between pages', BASE + timedelta(hours=2))])
    second = snapshot(cursor=first['cursor'])
    # The second page continues where the first ended and counts the change it does not list.
    assert [item['source_path'] for item in second['items']] == ['doc-1.md', 'doc-0.md']
    assert second['newer_changes'] == 1 and second['cursor'] is None
    with pytest.raises(activity.PageError) as invalid:
        snapshot(cursor='not-a-cursor')
    assert invalid.value.code == 'invalid_cursor'
    with pytest.raises(activity.PageError) as wrong_scope:
        snapshot(selection=CorpusWorkspaceSelection.pinned('b'), cursor=first['cursor'])
    assert wrong_scope.value.code == 'invalid_cursor'
    policy['consent'] = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
    with pytest.raises(activity.PageError) as access:
        snapshot(cursor=first['cursor'])
    assert access.value.code == 'cursor_stale'


def test_every_change_is_listed_or_counted_and_none_twice_when_activity_lands_between_pages(recent):
    from tests._helpers.annotations import make_annotation

    searcher, database, _policy, snapshot = recent
    plan = _source(searcher, 'docs/plan.md', 'The old plan.', BASE - timedelta(days=1))
    _source(searcher, 'docs/notes.md', 'Older notes.', BASE - timedelta(days=2))
    memories = [_record(f'memory {index}', BASE + timedelta(minutes=index)) for index in range(activity.ACTIVITY_LIMIT + 4)]
    commit_test_records(database, memories)
    first = snapshot()
    shown_first = [item['reference'] for item in first['items']]
    due = [memory.id for memory in reversed(memories[:4])]
    assert len(shown_first) == activity.ACTIVITY_LIMIT and not set(due) & set(shown_first)

    # Between the pages: a new memory, a note on a memory due on the next page, and an edit of a due document.
    commit_test_records(database, [_record('a memory written between pages', BASE + timedelta(days=1))])
    noted = memories[2]
    noted.metadata['annotations'] = [make_annotation('Seen again.', at='2026-09-03T00:00:00Z')]
    database.commit_correction([noted], [], enqueue_projection=False)
    searcher.conn.execute('DELETE FROM chunks WHERE rowid=?', (plan,))
    searcher.conn.commit()
    _source(searcher, 'docs/plan.md', 'The new plan.', BASE + timedelta(days=3))

    second = snapshot(cursor=first['cursor'])
    shown_second = [item['reference'] for item in second['items']]
    # What moved above the first page's point is counted there, not listed; nothing appears twice.
    assert noted.id not in shown_second and not set(shown_first) & set(shown_second)
    assert [item.get('source_path') for item in second['items'] if item['activity_kind'] == 'source_changed'] == [
        'docs/notes.md']
    assert second['newer_changes'] == 3
    # Six were due; the noted memory and the edited document moved above the point and are counted instead.
    assert len(shown_second) == 4


def test_since_ends_the_listing_and_names_the_kinds_whose_history_begins_later(recent):
    searcher, database, _policy, snapshot = recent
    _source(searcher, 'docs/plan.md', 'The plan.', BASE + timedelta(days=5))
    old, recent_memory = _record('an old memory', BASE), _record('a recent memory', BASE + timedelta(days=6))
    commit_test_records(database, [old, recent_memory])

    page = snapshot(since=sortable_time('2026-09-04T00:00:00Z'))
    everything = snapshot(since=sortable_time('2026-08-01T00:00:00Z'))

    assert [item['reference'] for item in page['items']][:1] == [recent_memory.id]
    assert old.id not in [item['reference'] for item in page['items']] and page['cursor'] is None
    # The listing reached `since`, so the span runs from it; memory history begins before it, documents after.
    assert page['span']['from'] == sortable_time('2026-09-04T00:00:00Z')
    assert page['history_starts'] == {'documents': sortable_time((BASE + timedelta(days=5)).isoformat())}
    assert set(everything['history_starts']) == {'memory', 'documents'}
    assert 'history_starts' not in snapshot()


def test_a_document_stamped_before_the_first_page_but_published_after_it_is_counted(recent):
    searcher, database, _policy, snapshot = recent
    _source(searcher, 'docs/old.md', 'An old document.', BASE - timedelta(days=1))
    memories = [_record(f'memory {index}', BASE + timedelta(minutes=index)) for index in range(activity.ACTIVITY_LIMIT + 2)]
    commit_test_records(database, memories)
    first = snapshot()

    # An index build stamps its documents when it starts and publishes them when it ends: these
    # started before the first page's newest memory, one even before where the page ended, and
    # published after the first page was read.
    _source(searcher, 'docs/late.md', 'Published late.', BASE + timedelta(minutes=10))
    _source(searcher, 'docs/early.md', 'Published late, stamped earlier still.', BASE + timedelta(seconds=30))
    second = snapshot(cursor=first['cursor'])

    # Both are newer than every document the first page could see: counted, never listed.
    assert [item.get('source_path') or item['reference'] for item in second['items']] == [
        memories[1].id, memories[0].id, 'docs/old.md']
    assert second['newer_changes'] == 2


def test_a_memory_saved_after_the_first_page_with_an_earlier_time_is_counted_not_listed(recent):
    searcher, database, _policy, snapshot = recent
    old = _record('an old memory', BASE - timedelta(days=1))
    commit_test_records(database, [old])
    for index in range(activity.ACTIVITY_LIMIT + 2):
        _source(searcher, f'doc-{index}.md', f'source body {index}', BASE + timedelta(minutes=index))
    first = snapshot()

    # Stamped below where the first page ended, as a clock set back would stamp it.
    commit_test_records(database, [_record('a memory stamped early', BASE + timedelta(seconds=30))])
    second = snapshot(cursor=first['cursor'])

    assert [item.get('source_path') or item['reference'] for item in second['items']] == [
        'doc-1.md', 'doc-0.md', old.id]
    assert second['newer_changes'] == 1


def test_history_start_reads_only_the_kinds_asked_for_and_consented(recent):
    _searcher, database, policy, snapshot = recent
    owned = _record('the oldest owned memory', BASE + timedelta(days=2))
    imported = _record('an older import', BASE, origin='imported', origin_subtype='codex',
                       metadata={'_daecore_source_path': 'notes/MEMORY.md'})
    commit_test_records(database, [owned, imported])
    policy['consent'] = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
    since = sortable_time((BASE + timedelta(days=1)).isoformat())
    owned_start = {'memory': sortable_time((BASE + timedelta(days=2)).isoformat())}

    # Owned memory alone begins after `since`, though an import is older.
    assert snapshot(kinds=('mem_',), since=since)['history_starts'] == owned_start
    assert 'history_starts' not in snapshot(since=since)
    # An import whose source is disconnected is not this reader's history.
    policy['consent'] = {'imported:codex': {'enabled': False}}
    assert snapshot(since=since)['history_starts'] == owned_start


def test_a_page_of_documents_read_without_since_is_not_reused_for_it(recent):
    searcher, _database, _policy, snapshot = recent
    _source(searcher, 'docs/new.md', 'A new document.', BASE + timedelta(days=5))
    _source(searcher, 'docs/old.md', 'An old document.', BASE + timedelta(days=1))

    unbounded = snapshot()
    bounded = snapshot(since=sortable_time('2026-09-04T00:00:00Z'))

    assert [item['source_path'] for item in unbounded['items']] == ['docs/new.md', 'docs/old.md']
    assert [item['source_path'] for item in bounded['items']] == ['docs/new.md']


def test_a_cursor_from_one_since_is_refused_with_another(recent):
    searcher, _database, _policy, snapshot = recent
    for index in range(activity.ACTIVITY_LIMIT + 2):
        _source(searcher, f'doc-{index}.md', f'source body {index}', BASE + timedelta(minutes=index))
    first = snapshot(since=sortable_time('2026-08-01T00:00:00Z'))

    with pytest.raises(activity.PageError) as other:
        snapshot(cursor=first['cursor'], since=sortable_time('2026-08-02T00:00:00Z'))
    assert other.value.code == 'invalid_cursor' and 'since' in str(other.value)


def test_a_representative_dropped_after_hydration_never_leaves_the_feed_silent(recent):
    """A record the projection still admits but the canonical row has retired.

    The representative of a page position is chosen in SQL, before any payload
    is read, so a row dropped at hydration takes its position with it. The
    omission is correct; a response that does not say so is not.
    """
    searcher, database, _, snapshot = recent
    _source(searcher, 'healthy.md', 'healthy source', BASE)
    retired = _record('canonical row moved ahead of its projection', BASE)
    commit_test_records(database, [retired])
    writer = database._connection()
    at = (BASE + timedelta(hours=1)).isoformat().replace('+00:00', 'Z')
    writer.execute("UPDATE records SET invalid_at=?,route_state='terminal' WHERE id=?", (at, retired.id))
    # Plant the stale eligibility row after the canonical state trigger has run.
    writer.execute('UPDATE record_queries SET invalid_at=NULL WHERE id=?', (retired.id,))
    writer.commit()

    result = snapshot()
    assert [item['source_path'] for item in result['items']] == ['healthy.md']
    assert result['degradations'] == ['memory_activity_stale']


def _mixed_population(searcher, database, policy):
    """One document, one owned memory and one imported memory, each its own kind of change."""
    _source(searcher, 'docs/plan.md', 'The plan changed.', BASE)
    owned = _record('An owned decision.', BASE + timedelta(minutes=1))
    imported = _record('An imported note.', BASE + timedelta(minutes=2), origin='imported', origin_subtype='codex',
                       metadata={'_daecore_source_path': 'notes/MEMORY.md'})
    commit_test_records(database, [owned, imported])
    policy['consent'] = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
    return owned, imported


@pytest.mark.parametrize('kinds, expected', [
    (('mem_',), ['owned']), (('imp_',), ['imported']), (('doc_',), ['document']),
    (('mem_', 'doc_'), ['owned', 'document']), (('mem_', 'imp_', 'doc_'), ['imported', 'owned', 'document']),
])
def test_each_kind_of_change_is_listed_only_when_asked_for(recent, kinds, expected):
    from daecore.documents.identity import document_id

    searcher, database, policy, snapshot = recent
    owned, imported = _mixed_population(searcher, database, policy)
    names = {owned.id: 'owned', imported.id: 'imported', document_id('a', 'docs/plan.md'): 'document'}

    page = snapshot(kinds=kinds)

    assert [names[item['reference']] for item in page['items']] == expected


def test_documents_left_out_say_nothing_about_why_documents_could_not_be_read(recent):
    _searcher, database, policy, snapshot = recent
    commit_test_records(database, [_record('An owned decision.', BASE)])
    unresolved = CorpusWorkspaceSelection.unresolved('no_workspace_matches', 'elsewhere')

    assert snapshot(selection=unresolved)['degradations'] == ['corpus_workspace_unresolved']
    assert snapshot(selection=unresolved, kinds=('mem_', 'imp_'))['degradations'] == []


def test_a_cursor_continues_only_the_listing_it_came_from(recent):
    searcher, database, policy, snapshot = recent
    for index in range(activity.ACTIVITY_LIMIT + 2):
        _source(searcher, f'doc-{index}.md', f'source body {index}', BASE + timedelta(minutes=index))
    first = snapshot()

    with pytest.raises(activity.PageError) as other_kinds:
        snapshot(cursor=first['cursor'], kinds=('doc_',))
    assert other_kinds.value.code == 'invalid_cursor' and 'id_prefix' in str(other_kinds.value)
    assert len(snapshot(cursor=first['cursor'])['items']) == 2


def test_a_page_ends_where_the_reply_bound_does_and_the_next_page_continues_there(recent):
    from daecore.server.packets import (
        ACTIVITY_BUDGET_BYTES,
        activity_fits,
        activity_packet,
        reply_body,
    )
    from daecore.time_utils import UTC_CALENDAR
    from tests._helpers.annotations import make_annotation

    _, database, _, snapshot = recent
    records = [_record(f'memory {index} ' + 'y' * 900, BASE + timedelta(minutes=index))
               for index in range(activity.ACTIVITY_LIMIT)]
    for index, record in enumerate(records):
        record.metadata['annotations'] = [make_annotation(f'note {index} ' + 'z' * 480, at=f'2026-09-02T00:{index:02d}:00Z')]
    commit_test_records(database, records)

    def fits(page):
        return activity_fits(page, calendar=UTC_CALENDAR, view=None)

    seen, cursor, sizes = [], None, []
    while True:
        page = snapshot(cursor=cursor, fits=fits)
        packet = activity_packet(page, duration_ms=0)
        sizes.append(len(reply_body(packet, None, automatic=False).encode('utf-8')))
        seen.extend(item['reference'] for item in page['items'])
        cursor = page['cursor']
        if cursor is None:
            break

    # Twenty such entries are larger than one reply, so the page ends early and loses nothing.
    assert len(sizes) > 1 and max(sizes) <= ACTIVITY_BUDGET_BYTES
    assert seen == [record.id for record in reversed(records)]


@pytest.mark.parametrize('arguments, field', [
    ({'id_prefix': ['corp_']}, 'id_prefix'), ({'id_prefix': ['mem_', 'mem_']}, 'id_prefix'),
    ({'id_prefix': []}, 'id_prefix'), ({'workspaces': ['no-such-workspace']}, 'workspaces[0]'),
])
def test_the_tool_refuses_kinds_and_workspaces_it_cannot_list(served, arguments, field):
    from tests._helpers.replies import rendered

    tools, _base, _store = served
    refusal = rendered(tools['recent_context'](**arguments))

    assert (refusal['outcome'], refusal['error']['code'], refusal['error']['field']) == (
        'refused', 'invalid_request', field)


def test_the_tool_lists_only_the_kinds_asked_for_in_a_reply_its_schema_accepts(served):
    from typing import get_type_hints

    from jsonschema import Draft202012Validator

    from daecore.agent_use.features import AgentFeatures
    from daecore.server.result_catalog import public_result_schema
    from tests._helpers.replies import rendered

    tools, _base, store = served
    store.remember('An owned decision listed by kind.')
    tool = tools['recent_context']
    schema = public_result_schema('recent_context', get_type_hints(tool)['return'],
                                  AgentFeatures(classifier_installed=False))

    memory_only = rendered(tool(id_prefix=['mem_']))
    documents_only = rendered(tool(id_prefix=['doc_']))

    Draft202012Validator(schema).validate(memory_only)
    Draft202012Validator(schema).validate(documents_only)
    assert memory_only['items'] and all(item['id'].startswith('mem_') for item in memory_only['items'])
    assert all(item['id'].startswith('doc_') for item in documents_only['items'])


def test_a_listing_of_documents_alone_reads_no_memory(recent, monkeypatch):
    searcher, database, policy, snapshot = recent
    _mixed_population(searcher, database, policy)

    def unexpected(**_arguments):
        raise AssertionError('documents alone need no memory read')

    monkeypatch.setattr(database, 'query_snapshot', unexpected)
    assert [item['source_path'] for item in snapshot(kinds=('doc_',))['items']] == ['docs/plan.md']


def _indexed_guide(base):
    """Give the served guide document a passage, so it has a change to list."""
    from contextlib import closing

    from daecore.storage.index import chunk_projection, connections
    from tests.server.test_recall_support import WS

    with closing(connections.open_db(base)) as writer:
        (chunk,) = project_chunks([make_chunk('Run the installer twice.', source_path='docs/guide.md',
                                              workspace_id=WS)])
        chunk_projection.insert_chunk(writer, chunk=chunk, embedding=[1.0, 0.0, 0.0], now_epoch=1)
        writer.commit()


def test_a_memory_listing_judges_its_citations_as_the_full_listing_does(served):
    from daecore.memory.records.citations import CitationInput
    from tests._helpers.evidence_ids import shown
    from tests._helpers.replies import rendered
    from tests.server.test_recall_support import GUIDE, GUIDE_ID, _remember, _write

    tools, base, store = served
    cited = shown(_remember(store, base, 'The installer guide is short.',
                           CitationInput(GUIDE_ID, target_quote='Keep the logs')))
    _write(base, GUIDE.replace('Keep the logs.', 'Keep the logs for a week.'))
    tool = tools['recent_context']

    def support(reply):
        return {item['id']: item.get('support', {}).get('status') for item in reply['items']
                if item['id'].startswith('mem_')}

    # Leaving documents out of the listing leaves the judgment of a memory's citations in.
    assert support(rendered(tool(workspaces='all'))) == {cited: 'changed'}
    assert support(rendered(tool(id_prefix=['mem_'], workspaces='all'))) == {cited: 'changed'}


def test_a_document_withdrawn_while_memory_is_listed_refuses_the_listing(recent, tmp_path, monkeypatch):
    from contextlib import closing

    from daecore.storage.index import connections

    searcher, database, _policy, snapshot = recent
    rowid = _source(searcher, 'guide.md', 'The guide a memory cites.', BASE)
    commit_test_records(database, [_record('A memory listed beside the guide.', BASE)])
    original = CanonicalDatabase.observe_record

    def withdraw_the_guide(reader, identity):
        result = original(reader, identity)
        with closing(connections.open_db(tmp_path / 'index.db')) as writer:
            writer.execute('UPDATE chunks SET invalid_at=? WHERE rowid=?', ('2026-09-02T00:00:00Z', rowid))
            writer.commit()
        return result

    monkeypatch.setattr(CanonicalDatabase, 'observe_record', withdraw_the_guide)
    # Memory judges its citations against the index snapshot documents are listed from, so a document
    # withdrawn during the read refuses a memory-only listing as it refuses the full one.
    with pytest.raises(activity.ActivityChanged):
        snapshot(kinds=('mem_',))


def test_a_note_entry_shows_its_note_time_as_it_shows_its_activity(served, monkeypatch):
    from datetime import timedelta, timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone
    from tests._helpers.evidence_ids import shown
    from tests._helpers.replies import rendered

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    tools, _base, store = served
    saved = store.remember('The installer runs twice.').record
    tools['annotate_memory'](id=saved.id, content='Checked again on a second machine.', model=None,
                             memory_revision=store.observe(saved.id).memory_revision)

    (item,) = rendered(tools['recent_context'](id_prefix=['mem_']))['items']

    assert (item['id'], item['activity_kind']) == (shown(saved.id), 'annotated')
    assert item['note']['at'] == item['activity_at'] and item['note']['at'].endswith('-05:00')


def test_the_tool_lists_the_documents_of_the_workspaces_asked_for(served):
    from tests._helpers.evidence_ids import shown
    from tests._helpers.replies import rendered
    from tests.server.test_recall_support import GUIDE_ID

    tools, base, _store = served
    _indexed_guide(base)
    tool = tools['recent_context']

    every = rendered(tool(id_prefix=['doc_'], workspaces='all'))
    own = rendered(tool(id_prefix=['doc_']))

    # A request without a workspace of its own lists documents only from the workspaces it names.
    assert [item['id'] for item in every['items']] == [shown(GUIDE_ID)]
    assert own['items'] == [] and [notice['code'] for notice in own['notices']] == ['corpus_workspace_unresolved']


def test_a_workspace_disabled_during_the_read_asks_for_a_retry(served, monkeypatch):
    from daecore.server import scoping
    from daecore.server.refusals import InvalidField
    from tests._helpers.replies import rendered

    tools, _base, _store = served
    resolve = scoping.resolve_workspace_selection
    calls = []

    def disabled_after_the_first_look(workspaces='current', *, cwd=None):
        calls.append(workspaces)
        if len(calls) > 1:
            raise InvalidField('workspaces[0]', 'workspaces[0] names a disabled workspace')
        return resolve(workspaces, cwd=cwd)

    monkeypatch.setattr(scoping, 'resolve_workspace_selection', disabled_after_the_first_look)
    reply = rendered(tools['recent_context'](workspaces='all'))

    assert (reply['error']['code'], reply['error']['retryable']) == ('activity_changed', True), reply


@pytest.mark.parametrize('since', ['yesterday', '2026-13-01', '2026-11-14T09:00:00'])
def test_the_tool_refuses_a_since_that_is_neither_a_day_nor_a_time_with_its_offset(served, since):
    from tests._helpers.replies import rendered

    tools, _base, _store = served
    refusal = rendered(tools['recent_context'](since=since))

    assert (refusal['outcome'], refusal['error']['code'], refusal['error']['field']) == (
        'refused', 'invalid_request', 'since')


@pytest.mark.parametrize('since, starts', [('2000-01-01', '2000-01-01T00:00:00'),
                                           ('2000-01-01T00:00:00+00:00', '2000-01-01')])
def test_the_tool_takes_a_day_or_a_time_and_says_where_kept_history_begins(served, since, starts):
    from typing import get_type_hints

    from jsonschema import Draft202012Validator

    from daecore.agent_use.features import AgentFeatures
    from daecore.server.result_catalog import public_result_schema
    from tests._helpers.evidence_ids import shown
    from tests._helpers.replies import rendered

    tools, _base, store = served
    saved = store.remember('A decision saved after the day asked for.')
    tool = tools['recent_context']

    reply = rendered(tool(since=since, id_prefix=['mem_']))

    Draft202012Validator(public_result_schema('recent_context', get_type_hints(tool)['return'],
                                              AgentFeatures(classifier_installed=False))).validate(reply)
    assert [item['id'] for item in reply['items']] == [shown(saved.record.id)]
    # A day starts at its local midnight in the calendar replies are shown in.
    assert set(reply['history_starts']) == {'memory'} and reply['span']['from'].startswith(starts)
