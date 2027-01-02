"""Canonical memory eligibility precedes native candidate limits and scoring."""
from datetime import timedelta

import pytest

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.correction import CorrectionRequest, Replacement, supersede_record
from daecore.memory.index_projection import record_to_chunk
from daecore.memory.records.succession import TERMINAL_SUCCESSION, SuccessionEndpoint
from daecore.retrieval.selection import ChunkSelection
from daecore.storage.index import chunk_projection, connections, metadata, vector_encoding
from daecore.time_utils import format_time, utc_now
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config
from tests._helpers.records import commit_test_records, make_record
from tests._helpers.reranking import RerankerSession, serving_reranker
from tests.retrieval.test_unique_text_ranking import _put

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def database(tmp_path):
    value = CanonicalDatabase(tmp_path / 'memory', b'm' * 32)
    yield value
    value.close()


@pytest.fixture
def correction_store(tmp_path):
    from contextlib import closing

    from daecore.memory.store import MemoryStore

    with closing(MemoryStore(store_config(tmp_path), encryption_key=b'm' * 32)) as store:
        yield store


def _review_retirement(store, record):
    from functools import partial

    return partial(supersede_record, store, record.id, CorrectionRequest(
        reason='Withdraw this result.', expected_revisions=reviewed_revisions(store, record.id),
    ))


def _project(native_text_searcher, record, vector=(1.0, 0.0, 0.0)):
    chunk_projection.upsert_memory_chunk(
        native_text_searcher.conn, chunk=record_to_chunk(record), embedding=vector, now_epoch=1,
    )
    native_text_searcher.conn.commit()


def test_query_cache_budget_includes_both_canonical_read_handles(native_text_searcher, database):
    from daecore.retrieval.search_cache import search_cache_budget

    commit_test_records(database, [make_record('initialize the canonical store')])
    with native_text_searcher.read_snapshot(), database.query_snapshot() as reader:
        index = native_text_searcher.conn
        reader.attach_query_snapshot(index)
        count = native_text_searcher._query_readers._capacity
        budget = search_cache_budget()['components']
        assert count == database._query_readers._capacity
        assert -int(index.execute('PRAGMA main.cache_size').fetchone()[0]) * 1024 * count == budget['index_readers']
        assert -int(index.execute('PRAGMA canonical_memory.cache_size').fetchone()[0]) * 1024 * count == budget['canonical_attachments']
        assert -int(reader._connection().execute('PRAGMA cache_size').fetchone()[0]) * 1024 * count == budget['canonical_readers']
        assert -int(index.payloads.catalog._conn.execute('PRAGMA cache_size').fetchone()[0]) * 1024 * (count + 1) == budget['shared_payload_readers']


def test_unknown_memory_revision_recomputes_both_lanes(native_text_searcher, database, monkeypatch):
    from contextlib import contextmanager

    from daecore.retrieval import allowed_passages

    record = make_record('anchor current memory')
    commit_test_records(database, [record])
    _project(native_text_searcher, record)
    _put(native_text_searcher, 'a.md', 'anchor corpus')
    original_snapshot = database.query_snapshot
    original_mask = allowed_passages.eligibility_mask
    reads = []

    @contextmanager
    def unknown_revision():
        with original_snapshot() as reader:
            del reader.snapshot_revision
            yield reader

    def counted(*args):
        reads.append(1)
        return original_mask(*args)

    monkeypatch.setattr(database, 'query_snapshot', unknown_revision)
    monkeypatch.setattr(allowed_passages, 'eligibility_mask', counted)
    first = native_text_searcher.hybrid_search('anchor', [1., 0., 0.], memory_database=database, rerank=False)
    first_reads = len(reads)
    assert first_reads >= 2 and {row['text'] for row in first} == {record.content, 'anchor corpus'}
    record.invalid_at = utc_now() + timedelta(seconds=1)
    record.succession = TERMINAL_SUCCESSION
    commit_test_records(database, [record])
    second = native_text_searcher.hybrid_search('anchor', [1., 0., 0.], memory_database=database, rerank=False)
    assert len(reads) > first_reads, 'neither lane may reuse an eligibility mask without its canonical revision'
    assert [row['text'] for row in second] == ['anchor corpus']
    assert not first.stages.get('first_stage_cached') and not second.stages.get('first_stage_cached')


def test_a_memory_change_keeps_what_is_known_of_the_files_and_every_selection_exact(native_text_searcher, database, monkeypatch):
    """Files and memories are judged apart, so a saved or retired memory is read alone, also one that shares its text
    with a file, and each selection still returns what a fresh read of everything returns."""
    from daecore.retrieval import allowed_passages
    from daecore.retrieval.index_vectors import CodePartitions

    searcher = native_text_searcher
    files = ChunkSelection.corpus() & ChunkSelection.workspaces(('a',))
    selections = {'files': files, 'memories': ChunkSelection.memory(), 'both': ChunkSelection.memory() | files}
    shared = make_record('anchor text a file holds too')
    kept, retired = make_record('anchor kept memory'), make_record('anchor memory to retire')
    commit_test_records(database, [shared, kept, retired])
    for path, text, workspace in (('a.md', 'anchor file', 'a'), ('twin.md', shared.content, 'a'), ('b.md', 'anchor elsewhere', 'b')):
        _put(searcher, path, text, workspace=workspace)
    for record in (shared, kept, retired):
        _project(searcher, record)
    judged, original = [], CodePartitions.offsets
    monkeypatch.setattr(CodePartitions, 'offsets', lambda self, scope, block: judged.append(scope) or original(self, scope, block))
    monkeypatch.setattr(allowed_passages, 'eligibility_mask', lambda *_: pytest.fail('read every passage of a block'))

    def found():
        return {name: {row['text'] for row in searcher.hybrid_search(
            'anchor', [1., 0., 0.], selection=selection, memory_database=database, rerank=False)}
                for name, selection in selections.items()}

    paths = {'anchor file', shared.content}
    memories = {shared.content, kept.content, retired.content}
    assert found() == {'files': paths, 'memories': memories, 'both': paths | memories}
    judged.clear()
    late = make_record('anchor saved later')
    commit_test_records(database, [late])
    _project(searcher, late)
    for record in (shared, retired):
        record.invalid_at = utc_now() + timedelta(seconds=1)
        record.succession = TERMINAL_SUCCESSION
    commit_test_records(database, [shared, retired])
    memories = {kept.content, late.content}
    assert found() == {'files': paths, 'memories': memories, 'both': paths | memories}
    assert not judged, 'no file passage changed'
    _put(searcher, 'c.md', 'anchor new file')
    assert found()['both'] == paths | memories | {'anchor new file'}
    assert judged == ['corpus:a'], 'one list of files is renewed, once for all three selections'


@pytest.mark.parametrize('retirement', ['invalidated', 'superseded'])
def test_retired_projection_rows_cannot_fill_the_memory_candidate_window(native_text_searcher, database, retirement):
    records = [make_record(f'anchor retired {number}') for number in range(60)]
    wanted = make_record('anchor still current')
    for record in records:
        _project(native_text_searcher, record)
        if retirement == 'invalidated':
            record.invalid_at = utc_now() + timedelta(seconds=1)
            record.succession = TERMINAL_SUCCESSION
        else:
            record.superseded_by = wanted.id
            record.succession = SuccessionEndpoint('successor', wanted.id, wanted.incarnation_id)
            record.invalid_at = utc_now() + timedelta(seconds=1)
    _project(native_text_searcher, wanted, vector=(0.5, 0.5, 0.0))
    commit_test_records(database, [*records, wanted])
    results = native_text_searcher.hybrid_search(
        'anchor', [1.0, 0.0, 0.0], selection=ChunkSelection.memory(), memory_database=database,
    )
    assert [row['memory_id'] for row in results] == [wanted.id]
    assert set(results.memory_observations) == {wanted.id}
    assert results.memory_observations[wanted.id].record.content == results[0]['text']


def test_memory_projection_repairs_the_vector_shared_with_corpus(native_text_searcher, database):
    record = make_record('anchor repaired shared text')
    commit_test_records(database, [record])
    _put(native_text_searcher, 'a.md', record.content)
    _project(native_text_searcher, record)
    import struct

    native_text_searcher.conn.execute('UPDATE vec_chunks SET embedding_ref=?',
                                     (native_text_searcher.conn.payloads.stage(struct.pack('<f', float('nan')) + bytes(3)),))
    native_text_searcher.conn.commit()
    _project(native_text_searcher, record, vector=(0.0, 1.0, 0.0))
    expected = vector_encoding.pack_embedding([0.0, 1.0, 0.0])
    assert native_text_searcher.conn.payloads.read(row[0] for row in native_text_searcher.conn.execute('SELECT embedding_ref FROM chunk_vectors')) == [expected] * 2
    results = native_text_searcher.hybrid_search('anchor', [0.0, 1.0, 0.0], memory_database=database)
    assert len(results) == 1
    assert results[0]['provenance_count'] == 2


def test_unreadable_memory_without_a_corpus_copy_preserves_other_corpus_results(native_text_searcher, database):
    record = make_record('anchor unreadable memory only')
    commit_test_records(database, [record])
    _project(native_text_searcher, record)
    _put(native_text_searcher, 'healthy.md', 'anchor healthy corpus')
    connection = database._connection()
    connection.execute("UPDATE records SET payload=json_set(payload, '$.schema_version', -1) WHERE id=?", (record.id,))
    connection.commit()
    result = native_text_searcher.hybrid_search('anchor', None, memory_database=database)
    assert [row['text'] for row in result] == ['anchor healthy corpus']
    assert result.memory_degradation == 'memory_record_unreadable'


def test_query_snapshot_reopens_after_database_resources_are_released(database):
    record = make_record('anchor remains after closing handles')
    commit_test_records(database, [record])
    with database.query_snapshot() as first:
        assert first.get_record(record.id).content == record.content
    database.close()
    with database.query_snapshot() as second:
        assert second is not first
        assert second.get_record(record.id).content == record.content


def test_memory_change_during_scoring_invalidates_the_whole_candidate_order(native_text_searcher, correction_store, monkeypatch):
    database = correction_store.database
    record = correction_store.remember('anchor deleted while scoring').record
    retire = _review_retirement(correction_store, record)
    _project(native_text_searcher, record)
    _put(native_text_searcher, 'a.md', 'anchor corpus survives')
    calls = []

    class Reranker(RerankerSession):
        def rerank(self, _query, passages):
            calls.append(list(passages))
            if len(calls) == 1:
                retire()
            return [1.0] * len(passages)

    native_text_searcher.reranker = serving_reranker(monkeypatch, Reranker())
    result = native_text_searcher.hybrid_search('anchor', [1.0, 0.0, 0.0], memory_database=database)
    assert len(calls) == 2
    assert [row['text'] for row in result] == ['anchor corpus survives']


def test_a_correction_during_scoring_retries_without_returning_the_retired_body(native_text_searcher, tmp_path, monkeypatch):
    from contextlib import closing

    from daecore.memory.store import MemoryStore

    with closing(MemoryStore(store_config(tmp_path), encryption_key=b'm' * 32)) as store:
        old = store.remember('anchor old interval is ten seconds.').record
        winner = store.remember('anchor new interval is two seconds.').record
        _project(native_text_searcher, old)
        _project(native_text_searcher, winner)
        calls = []

        class Reranker(RerankerSession):
            def rerank(self, _query, passages):
                calls.append(list(passages))
                if len(calls) == 1:
                    supersede_record(store, old.id, CorrectionRequest(
                        reason='The interval changed.',
                        expected_revisions=reviewed_revisions(store, old.id, winner=winner),
                    ), replacement=Replacement(winner),
                    )
                return [1.0] * len(passages)

        native_text_searcher.reranker = serving_reranker(monkeypatch, Reranker())
        result = native_text_searcher.hybrid_search('anchor', [1., 0., 0.], memory_database=store.database)
        assert len(calls) == 2 and set(calls[0]) == {old.content, winner.content}
        assert calls[1] == [winner.content]
        assert [row['memory_id'] for row in result] == [winner.id]
        assert result.memory_observations[winner.id].record.content == winner.content
        assert store.get(old.id).content == old.content and not store.get(old.id).is_current


def test_query_cannot_observe_or_roll_back_an_uncommitted_writer(native_text_searcher, database):
    record = make_record('anchor committed memory')
    commit_test_records(database, [record])
    _project(native_text_searcher, record)
    writer = database._connection()
    writer.execute('BEGIN IMMEDIATE')
    try:
        record.invalid_at = utc_now() + timedelta(seconds=1)
        record.succession = TERMINAL_SUCCESSION
        import json

        from daecore.memory.canonical.query_projection import write_record_query

        payload = record.to_dict()
        writer.execute('UPDATE records SET invalid_at=?, payload=? WHERE id=?',
                       (payload['invalid_at'], json.dumps(payload, sort_keys=True), record.id))
        rowid = writer.execute('SELECT rowid FROM records WHERE id=?', (record.id,)).fetchone()[0]
        write_record_query(writer, rowid, record.id, payload)
        result = native_text_searcher.hybrid_search('anchor', [1.0, 0.0, 0.0], memory_database=database)
        assert [row['memory_id'] for row in result] == [record.id]
        assert writer.in_transaction
    finally:
        writer.rollback()


def test_malformed_memory_is_excluded_without_losing_healthy_corpus(native_text_searcher, database):
    from daecore.retrieval.channel_fusion import RerankChannel

    record = make_record('anchor malformed memory')
    commit_test_records(database, [record])
    _project(native_text_searcher, record)
    _put(native_text_searcher, 'a.md', 'anchor healthy corpus')
    writer = database._connection()
    writer.execute('UPDATE records SET payload=? WHERE id=?', ('{"content": false}', record.id))
    writer.commit()
    result = native_text_searcher.fused_channel_search(
        'anchor', [1.0, 0.0, 0.0], memory_database=database,
        channels=[RerankChannel('corpus', ChunkSelection.corpus()),
                  RerankChannel('memory', ChunkSelection.memory())],
    )
    assert [row['text'] for row in result['corpus']] == ['anchor healthy corpus']
    assert result['memory'] == []
    assert result.memory_degradation == 'memory_record_unreadable'
    assert writer.execute('SELECT payload FROM records WHERE id=?', (record.id,)).fetchone()[0] == '{"content": false}'


def test_unreadable_memory_keeps_its_healthy_shared_corpus_occurrence(native_text_searcher, database):
    import json

    record = make_record('anchor shared evidence')
    commit_test_records(database, [record])
    _project(native_text_searcher, record)
    _put(native_text_searcher, 'shared.md', record.content)
    expected = native_text_searcher.hybrid_search('anchor', None, memory_database=database)[0]
    payload = record.to_dict()
    payload['schema_version'] = -1
    writer = database._connection()
    writer.execute('UPDATE records SET payload=? WHERE id=?', (json.dumps(payload), record.id))
    writer.commit()

    result = native_text_searcher.hybrid_search('anchor', None, memory_database=database)
    assert len(result) == 1
    assert result[0]['memory_id'] is None
    assert result[0]['source_path'] == 'shared.md'
    assert result[0]['search_text_id'] == expected['search_text_id']
    assert result[0]['score'] == expected['score']
    assert result[0]['hybrid_rank'] == expected['hybrid_rank']
    assert result.memory_degradation == 'memory_record_unreadable'
    assert result.memory_observations == {}


@pytest.mark.parametrize('withdraw_during_rerank', [False, True])
def test_repeated_queries_reuse_independent_validated_read_handles(
    native_text_searcher, correction_store, monkeypatch, withdraw_during_rerank,
):
    database = correction_store.database
    record = correction_store.remember('anchor reusable reader').record
    retire = _review_retirement(correction_store, record)
    _project(native_text_searcher, record)
    if withdraw_during_rerank:
        _put(native_text_searcher, 'a.md', 'anchor healthy corpus')

        class Reranker(RerankerSession):
            def rerank(self, _query, passages):
                if correction_store.get(record.id).is_current:
                    retire()
                return [1.] * len(passages)

        native_text_searcher.reranker = serving_reranker(monkeypatch, Reranker())
    # Discard the reader used to review the correction so the first search starts with a cold pool.
    database.close()
    index_opens, memory_opens = [], []
    open_index = connections.open_db_readonly
    from daecore.memory.canonical import connections as memory_connections

    open_memory = memory_connections.open_encrypted_db

    def index_reader(*args, **kwargs):
        connection = open_index(*args, **kwargs)
        index_opens.append(connection)
        return connection

    def memory_reader(*args, **kwargs):
        connection = open_memory(*args, **kwargs)
        if kwargs.get('mode') == 'recovery-ro':
            memory_opens.append(connection)
        return connection

    monkeypatch.setattr(connections, 'open_db_readonly', index_reader)
    monkeypatch.setattr(memory_connections, 'open_encrypted_db', memory_reader)
    for _ in range(5):
        rows = native_text_searcher.hybrid_search('anchor', None, memory_database=database)
        assert [row['memory_id'] for row in rows] == ([None] if withdraw_during_rerank else [record.id])
    assert len(index_opens) == len(memory_opens) == 1
    assert index_opens[0] is not native_text_searcher.conn
    assert memory_opens[0] is not database._connection()
    assert not index_opens[0].in_transaction and not memory_opens[0].in_transaction
    assert [row[1] for row in index_opens[0].execute('PRAGMA database_list')] == ['main']


def test_native_eligibility_decodes_only_the_bounded_result_set(native_text_searcher, database, monkeypatch):
    records = [make_record(f'anchor eligible memory {number}') for number in range(1100)]
    commit_test_records(database, records)
    for record in records:
        _project(native_text_searcher, record)
    reads = []
    original = CanonicalDatabase.observe_record

    def read(owner, record_id):
        reads.append(record_id)
        return original(owner, record_id)

    monkeypatch.setattr(CanonicalDatabase, 'observe_record', read)
    result = native_text_searcher.hybrid_search(
        'What is anchor?', [1.0, 0.0, 0.0], memory_database=database,
        query_variants=[
            ('What is anchor?', [1.0, 0.0, 0.0]),
            ('How is anchor?', [1.0, 0.0, 0.0]),
            ('Why is anchor?', [1.0, 0.0, 0.0]),
        ],
    )
    assert len(result) == 50
    assert reads == [row['memory_id'] for row in result]
    assert result.memory_degradation is None


def test_canonical_change_before_attachment_retries_before_reranking(native_text_searcher, correction_store, monkeypatch):
    database = correction_store.database
    record = correction_store.remember('anchor withdrawn between canonical snapshots').record
    retire = _review_retirement(correction_store, record)
    _project(native_text_searcher, record)
    _put(native_text_searcher, 'a.md', 'anchor corpus survives')
    attach = CanonicalDatabase.attach_query_snapshot
    attachments, scores = [], []

    def raced_attach(owner, connection):
        attachments.append(connection)
        if len(attachments) == 1:
            retire()
        return attach(owner, connection)

    class Reranker(RerankerSession):
        def rerank(self, _query, passages):
            scores.append(list(passages))
            return [1.0] * len(passages)

    monkeypatch.setattr(CanonicalDatabase, 'attach_query_snapshot', raced_attach)
    native_text_searcher.reranker = serving_reranker(monkeypatch, Reranker())
    result = native_text_searcher.hybrid_search('anchor', None, memory_database=database)
    assert len(attachments) == 2
    assert attachments[0] is attachments[1]
    assert scores == [['anchor corpus survives']]
    assert [row['text'] for row in result] == ['anchor corpus survives']


@pytest.mark.parametrize('failure_at', ['open', 'attach', 'hydrate', 'close'])
def test_canonical_reader_failure_preserves_native_corpus_recall(
    native_text_searcher, database, monkeypatch, request, failure_at,
):
    from pathlib import Path
    from types import SimpleNamespace

    from daecore_core import sqlcipher

    from daecore.server.lifecycle import ServingContext
    from daecore.server.reads import recall as server_search
    from daecore.server.reads.recall import MEMORY_STORE_UNAVAILABLE
    from daecore.server.scoping import CorpusWorkspaceSelection
    from tests._helpers.serving_index import config_for_index

    record = make_record('anchor memory reader fails')
    commit_test_records(database, [record])
    _project(native_text_searcher, record)
    _put(native_text_searcher, 'a.md', 'anchor healthy corpus')
    serving = ServingContext(config_for_index(Path(native_text_searcher.resolved_db_path)))
    request.addfinalizer(serving.close)
    monkeypatch.setattr(server_search, 'get_context', lambda: serving)
    monkeypatch.setattr(serving, 'query_searcher', lambda: native_text_searcher)
    monkeypatch.setattr(serving, 'memory_store', lambda: SimpleNamespace(database=database))
    method_name = {
        'open': '_open_query_reader', 'attach': 'attach_query_snapshot',
        'hydrate': 'observe_record', 'close': 'query_revision',
    }[failure_at]
    original = getattr(CanonicalDatabase, method_name)
    connections = []
    failures = []
    revision_reads = []

    def fail(owner, *args):
        if failure_at == 'close':
            revision_reads.append(owner)
            if len(revision_reads) < 3:
                return original(owner, *args)
        failures.append(owner)
        if failure_at == 'attach':
            original(owner, *args)
            connections.append(args[0])
        raise sqlcipher.OperationalError('canonical read interrupted')

    if failure_at == 'open':
        monkeypatch.setattr(database._query_readers, '_factory', lambda: fail(database))
    else:
        monkeypatch.setattr(CanonicalDatabase, method_name, fail)
    corpus, memory_hits, metadata = server_search.search_channels(
        'anchor', [('anchor', [1.0, 0.0, 0.0])],
        resolved_scoping=CorpusWorkspaceSelection.pinned('a'),
    )
    assert [row['text'] for row in corpus] == ['anchor healthy corpus']
    assert memory_hits is MEMORY_STORE_UNAVAILABLE
    assert len(failures) == 1
    assert metadata == {}
    assert native_text_searcher.conn.execute('SELECT count(*) FROM chunks').fetchone()[0] == 2
    for connection in connections:
        # Failure retires this query handle; the canonical attachment and key
        # cannot survive in the reusable pool after a failed statement.
        with pytest.raises(sqlcipher.ProgrammingError, match='closed'):
            connection.execute('PRAGMA database_list')


def test_recorded_replies_and_operational_commits_do_not_rerun_a_healthy_query(native_text_searcher, database, monkeypatch):
    record = make_record('anchor memory remains current')
    commit_test_records(database, [record])
    _project(native_text_searcher, record)
    _put(native_text_searcher, 'a.md', 'anchor corpus remains current')
    index_writer = native_text_searcher.conn
    query_revision = database.query_revision()
    calls = []

    class Reranker(RerankerSession):
        def rerank(self, query, passages):
            calls.append(list(passages))
            # Another reply that delivered this memory is recorded mid-query.
            at = format_time(utc_now())
            database.commit_return(
                response_id=f'resp_{len(calls)}', committed_at=at,
                occurrence={'schema_version': 1, 'occurrence_id': f'occ_{len(calls)}', 'created_at': at},
                links=[{'memory_id': record.id, 'revision_identity': record.correction_revision_identity,
                        'incarnation_id': record.incarnation_id, 'kind': 'owned_memory', 'final_rank': 1,
                        'score_kind': 'hybrid_fused', 'selection_confident': True}])
            metadata.set_meta(index_writer, 'maintenance_progress', str(len(calls)))
            index_writer.commit()
            return [1.0] * len(passages)

    native_text_searcher.reranker = serving_reranker(monkeypatch, Reranker())
    result = native_text_searcher.hybrid_search('anchor', [1.0, 0.0, 0.0], memory_database=database)
    assert len(calls) == 1
    assert len(result) == 2
    assert database.query_revision() == query_revision
    assert database.query_occurrence_count_for_record(record.id) == 1


def test_hold_changes_invalidate_an_existing_canonical_query_snapshot(database):
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold

    record = make_record('held after query began')
    commit_test_records(database, [record])
    with pytest.raises(MemoryQueryChanged), database.query_snapshot() as reader:
        assert reader.get_record(record.id) is not None
        writer = database._connection()
        create_hold(writer, record_id=record.id, raw_payload='{}',
                    failure=PayloadFailure('payload_schema_invalid', None), current_runtime_identity='test')
        writer.commit()
