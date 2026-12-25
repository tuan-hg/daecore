"""Import projects only the canonical changes that its own transaction committed."""
from contextlib import closing
from uuid import uuid4

import pytest

from daecore.config import load_config
from daecore.memory.projection_outbox import (
    IndexQueryWithdrawalJournal,
    enqueue_query_result_withdrawals,
)
from daecore.memory.store import MemoryStore
from daecore.security.key_material import derive_transfer_key
from daecore.storage.index import connections
from daecore.storage.index.pointer import resolve_index_path
from daecore.time_utils import utc_now
from daecore.transfer.contracts import PUBLICATION_OPERATION_TYPE, TransferError
from daecore.transfer.export_file import ExportFileReader
from daecore.transfer.publication import complete_publication, plan_publication, prepare_publication
from daecore.transfer.verification import verify_in_fresh_process
from tests._helpers.evidence_ids import corp_ref
from tests._helpers.operation_authority import offline_store_operation
from tests.transfer._harness import DESTINATION_USER
from tests.transfer._job_inputs import stage_export
from tests.transfer.test_import_classification import exported_file

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def publish_checked(homes):
    from daecore.operation_files.work_area import WorkArea
    from daecore.security.key_material import derive_index_key
    from daecore.storage.index.snapshots import ProjectionUndo
    from daecore.transfer.journal import ROLLBACK_FAMILY

    path, code = exported_file(homes)
    master = homes.destination_master()
    with path.open('rb') as stream, homes.receiving() as config, offline_store_operation(PUBLICATION_OPERATION_TYPE):
        reader = ExportFileReader(stream)
        reader.unlock(code)
        with stage_export(homes.destination, derive_transfer_key(master), reader) as job:
            args = dict(home=homes.destination, state=job, master_key=master)
            plan = plan_publication(config, **args, at=utc_now())
            binding = dict(journal_id=uuid4().hex, operation_id=uuid4().hex)
            with (prepare_publication(config, **args, plan=plan) as prepared,
                  WorkArea(homes.destination).allocate('transfer-rollback', reason='testing publication') as group):
                key = derive_index_key(master)
                with ProjectionUndo.create(group, key, binding['operation_id']) as writer:
                    result = complete_publication(config, home=homes.destination, master_key=master, prepared=prepared,
                                                  report=lambda *_: None, undo=writer)
                with ProjectionUndo.read(group.payload, key, binding['operation_id']) as evidence:
                    evidence.settle(config.index_path, key, undo=False)
                job.bind_publication(**binding)
                job.record_verified(**binding, journal_sha256=ROLLBACK_FAMILY.snapshot_sha256(group.payload), result=result)
                job.release(**binding)
                return result['publication_identity']


def test_first_generation_serves_memories_without_a_workspace(homes):
    from daecore.storage.index.lexical import require_coverage
    from daecore.workspace.registry import load_registry
    from tests._authority_fixtures import sync_authority_with_registry

    seeded = homes.seed_source(imported=False, owned=1)
    homes.destination.mkdir()
    with homes.as_destination():
        sync_authority_with_registry({})
    _, added = homes.move()
    assert added.verified, added.to_dict()
    with homes.as_destination():
        assert not load_registry().workspaces
        with closing(connections.open_db_readonly(load_config().index_path)) as conn:
            require_coverage(conn)
            assert [r[0] for r in conn.execute('SELECT memory_id FROM chunks')] == seeded['owned_ids']


def test_catalog_commits_follow_storage_windows_independently_of_embedding_batches(homes, monkeypatch):
    from pathlib import Path

    from daecore_core import sqlcipher

    from daecore.memory import index_projection
    from daecore.retrieval.embedders import BuildEmbedderLease

    homes.seed_source(imported=False, owned=0, bulk_records=513)
    homes.prepare_destination()
    commits = 0
    windows = []
    batches = []
    connect = sqlcipher.connect
    project = index_projection.project_selected

    def opened(path, **kwargs):
        def trace(sql):
            nonlocal commits
            if sql == 'COMMIT':
                commits += 1
        conn = connect(path, **kwargs)
        if '.objects-' in Path(path).name:
            conn.set_trace_callback(trace)
        return conn

    def project_window(*args, **kwargs):
        before = commits
        result = project(*args, **kwargs)
        windows.append(commits - before)
        return result

    class Embedder:
        def embed(self, texts, *, batch_size):
            batches.append(len(texts))
            for text in texts:
                number = int(text.split(':')[0].split()[-1])
                yield [float(number + 1)] + [0.] * 767

    monkeypatch.setattr(BuildEmbedderLease, 'session', lambda self: Embedder())
    monkeypatch.setattr(sqlcipher, 'connect', opened)
    monkeypatch.setattr(index_projection, 'project_selected', project_window)
    publish_checked(homes)
    assert sum(windows) == 4  # One text commit and one vector commit per storage window.
    assert batches == [64] * 8 + [1]
    with homes.as_destination(), closing(connections.open_db_readonly(load_config().index_path)) as conn:
        assert conn.execute('SELECT count(DISTINCT embedding_ref) FROM vec_chunks').fetchone()[0] == 513


def test_registered_documents_remain_unindexed_and_retired_additions_are_absent(homes):
    seeded = homes.seed_source(imported=False, owned=2)
    homes.prepare_destination()
    retired, current = seeded['owned_ids']
    homes.retire_on_source(retired)
    _, added = homes.move()
    assert added.verified, added.to_dict()
    with homes.as_destination(), closing(connections.open_db_readonly(load_config().index_path)) as conn:
        assert [r[0] for r in conn.execute('SELECT memory_id FROM chunks')] == [current]
    assert retired in homes.read_store(homes.destination, DESTINATION_USER)['records']


def test_existing_generation_keeps_corpus_mirror_and_unrelated_obligations(homes):
    from daecore.retrieval.rebuild import rebuild_index
    from daecore.workspace.registry import load_registry

    homes.seed_source(imported=False, owned=1)
    homes.prepare_destination()
    homes.connect_local_claude_on_destination()
    kept = homes.seed_destination_record()
    homes.remember_on_source('A record the destination already holds.')
    with homes.receiving(embedding_value=0.5) as config, offline_store_operation(PUBLICATION_OPERATION_TYPE):
        rebuild_index(config, load_registry(), cold=True, persist_workspace_availability=False)
        generation = resolve_index_path(config.index_path)
        with closing(connections.open_db(config.index_path)) as conn:
            enqueue_query_result_withdrawals(conn, [corp_ref('unrelated')])
            conn.commit()
        def retained_chunks():
            with closing(connections.open_db_readonly(config.index_path)) as conn:
                return [tuple(r) for r in conn.execute(
                    'SELECT c.*,v.embedding_ref FROM chunks c JOIN chunk_vectors v ON c.rowid=v.rowid '
                    "WHERE c.memory_id IS NULL OR c.memory_id LIKE 'imp_%' ORDER BY c.id")]

        def file_ledger():
            # The documents' rows and each workspace's record: a transfer reads and indexes no document.
            with closing(connections.open_db_readonly(config.index_path)) as conn:
                return ([tuple(r) for r in conn.execute('SELECT * FROM ledger_files ORDER BY workspace_id, source_path')],
                        [tuple(r) for r in conn.execute('SELECT * FROM ledger_workspaces ORDER BY workspace_id')])
        mirror = next(r for r in homes.read_store(homes.destination, DESTINATION_USER)['records'].values()
                      if r.id.startswith('imp_'))
        homes.remember_on_source(mirror.content)
        before_chunks = retained_chunks()
        before_ledger = file_ledger()
        assert before_ledger[0] and before_ledger[1]
        with closing(connections.open_db_readonly(config.index_path)) as conn:
            assert conn.execute('SELECT 1 FROM chunks WHERE memory_id IS NULL').fetchone()
            assert conn.execute("SELECT 1 FROM chunks WHERE memory_id LIKE 'imp_%'").fetchone()
        withdrawals = IndexQueryWithdrawalJournal(config.index_path)
        before_withdrawals = withdrawals.pending()
        assert before_withdrawals
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        acknowledged, pending, failed = (store.remember(text).record for text in ('Done.', 'Pending.', 'Failed.'))
        work = {o.record_id: o for o in store.database.pending_projection()}
        store.database.complete_projection(work[acknowledged.id].seq)
        store.database.record_projection_failure(work[failed.id].seq, 'temporarily unavailable')
        before_work = store.database.pending_projection()
        assert {pending.id, failed.id} <= {o.record_id for o in before_work}
        revision = store.observe(kept).memory_revision
    proof = publish_checked(homes)
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        assert resolve_index_path(load_config().index_path) == generation
        assert retained_chunks() == before_chunks
        assert file_ledger() == before_ledger
        assert withdrawals.pending() == before_withdrawals
        assert store.database.pending_projection() == before_work
        assert store.observe(kept).memory_revision == revision
        assert sum(e.is_duplicate_arrival for e in store.subject_events_for_record(kept)) == 1
        assert proof['counts']['records'] == 2


def test_verifier_refuses_another_generation_with_identical_memory_rows(homes):
    from daecore.storage.index.generations import candidates, lease, publication

    homes.seed_source(imported=False, owned=1)
    homes.prepare_destination()
    proof = publish_checked(homes)
    with homes.receiving() as config, offline_store_operation(PUBLICATION_OPERATION_TYPE):
        from daecore.storage.index.connections import snapshot_index_copy

        with lease.generation_lease(config.index_path):
            other = candidates.begin_generation(config.index_path)
            snapshot_index_copy(resolve_index_path(config.index_path), other)
            publication.commit_generation(config.index_path, other)
        with pytest.raises(TransferError, match='different index generation'):
            verify_in_fresh_process(homes.destination, expected=proof, payload_bytes=1)

@pytest.mark.parametrize(('fault', 'reason'), [
    ('chunk', 'served projection'), ('vector', 'served projection'), ('zero vector', 'served projection'),
    ('written link', 'written links'), ('citation judgement', 'citation judgements'),
    ('pending', 'not acknowledged'), ('kept revision', 'edit revisions'),
    ('kept history', 'earlier history'), ('audit', 'duplicate arrival history'),
])
def test_fresh_verifier_detects_scoped_damage_even_with_the_same_identity_count(homes, fault, reason):
    from daecore.memory.records.citations import CitationInput
    from daecore.security.key_material import derive_memory_key
    from daecore.storage.database import open_encrypted_db
    from tests._helpers.document_targets import document_target

    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    kept = homes.seed_destination_record('Same saved wording.')
    homes.remember_on_source('Same saved wording.')
    target = corp_ref('a source passage')
    passage = document_target(target, '# Details\n\nThe full details.\n', words='The full details.')
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        new = store.remember('See [guide](docs/guide.md) for details.', citations=(CitationInput(target, target_quote='The full details.'),),
                             corpus_resolver={target: passage}.get).record
    proof = publish_checked(homes)
    with homes.as_destination():
        if fault == 'zero vector':
            from daecore.storage.index.search_atoms import replace_chunk_vector
            from daecore.storage.index.vector_encoding import pack_embedding

            with closing(connections.open_db(load_config().index_path)) as conn:
                rowid, = conn.execute('SELECT rowid FROM chunks WHERE memory_id=?', (new.id,)).fetchone()
                assert replace_chunk_vector(conn, rowid, pack_embedding([0.0] * 768))
                conn.commit()
        elif fault in ('chunk', 'vector', 'written link', 'citation judgement'):
            statements = {
                'chunk': "UPDATE chunks SET title='wrong title' WHERE memory_id=?",
                'vector': 'DELETE FROM vec_chunks WHERE rowid=(SELECT a.atom_id FROM chunk_search_atoms a '
                          'JOIN chunks c ON c.id=a.chunk_id WHERE c.memory_id=?)',
                'written link': 'DELETE FROM memory_links WHERE memory_id=?',
                'citation judgement': """UPDATE citation_statuses SET heading='["Wrong"]' WHERE memory_id=?""",
            }
            with closing(connections.open_db(load_config().index_path)) as conn:
                assert conn.execute(statements[fault], (new.id,)).rowcount == 1
                conn.commit()
        else:
            key = derive_memory_key(homes.destination_master())
            with closing(open_encrypted_db(homes.destination / 'projects' / 'default' / 'store.enc', key)) as conn:
                if fault == 'kept revision':
                    changed = conn.execute('UPDATE records SET state_revision=state_revision+1 WHERE id=?', (kept,))
                elif fault == 'pending':
                    changed = conn.execute("INSERT INTO projection_outbox(record_id,op,enqueued_at,attempts) "
                                           "VALUES (?,'upsert',?,0)", (new.id, '2026-01-01T00:00:00Z'))
                elif fault == 'kept history':
                    changed = conn.execute("UPDATE events SET payload=json_set(payload,'$.reason','changed') "
                                           "WHERE record_id=? AND rowid<=?", (kept, proof['store_before']['events']))
                else:
                    changed = conn.execute('DELETE FROM events WHERE record_id=? AND rowid>?',
                                           (kept, proof['store_before']['added_through']))
                assert changed.rowcount == 1
                conn.commit()
        with pytest.raises(TransferError, match=reason):
            verify_in_fresh_process(homes.destination, expected=proof, projects=(new.citations[0]['target_binding']['scope'],))


def test_a_superseded_obligation_refuses_the_whole_acknowledgement(homes):
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from tests._helpers.records import make_record

    homes.prepare_destination()
    first, second = (make_record(text) for text in ('First.', 'Second.'))
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        with offline_store_operation(PUBLICATION_OPERATION_TYPE):
            written = store.database.publish_transfer([('record', first), ('record', second)], erasure_generation=0,
                                                      export_id='1' * 32, manifest_digest='a' * 64)
        store.database.enqueue_projection(second.id)
        pending = store.database.pending_projection()
        assert len(pending) == 2 and pending[1].seq != written.obligations[1][0]
        with offline_store_operation(PUBLICATION_OPERATION_TYPE), pytest.raises(MemoryStoreIntegrityError,
                                                                               match='obligation changed'):
            store.database.acknowledge_import_projection(written.obligations)
        assert store.database.pending_projection() == pending


def test_a_bad_private_generation_is_never_activated(homes, monkeypatch):
    from daecore.memory import index_projection
    from daecore.storage.index import pointer
    from daecore.storage.index.generations import publication

    homes.seed_source(imported=False, owned=1)
    homes.prepare_destination()
    project = index_projection.project_selected
    def lose_vector(conn, batch, **kwargs):
        project(conn, batch, **kwargs)
        assert conn.execute('DELETE FROM vec_chunks').rowcount == 1

    activations = []
    commit = publication.commit_generation
    def observe(*args, **kwargs):
        activations.append(args[1])
        return commit(*args, **kwargs)

    monkeypatch.setattr(index_projection, 'project_selected', lose_vector)
    monkeypatch.setattr(publication, 'commit_generation', observe)
    _, outcome = homes.move()
    assert outcome.refusal_code == 'publication_failed' and activations == []
    with homes.as_destination():
        assert not pointer.index_exists(load_config().index_path)


def test_new_correction_history_verifies_beside_an_existing_correction(homes):
    from tests.transfer.test_import_classification import correct

    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        local = store.remember('Prior local memory.').record
        correct(store, 'replace', [local.id], 'Prior local correction.')
        before = store.database.pending_projection()
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        added = store.remember('Another device’s first wording.').record
        correct(store, 'replace', [added.id], 'Another device’s corrected wording.')
    proof = publish_checked(homes)
    assert proof['counts']['corrections'] == 1 and proof['counts']['records'] == 2
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        assert store.database.pending_projection() == before
        assert not store.get(local.id).is_current and not store.get(added.id).is_current


def test_first_import_preserves_an_unserved_build_candidate(homes):
    from daecore.storage.index import pointer
    from daecore.storage.index.chunk_projection import init_schema
    from daecore.storage.index.generations import candidates, lease

    homes.seed_source(imported=False, owned=1)
    homes.prepare_destination()
    homes.destination_master()
    with homes.receiving() as config, offline_store_operation(PUBLICATION_OPERATION_TYPE):
        with lease.generation_lease(config.index_path):
            candidate = candidates.begin_generation(config.index_path)
            with closing(connections.open_db(candidate)) as conn:
                init_schema(conn)
                conn.commit()
        before = candidate.read_bytes()
    file = exported_file(homes)
    outcome = homes.import_file(*file, approve=lambda _: pytest.fail('an unfinished build was offered for publication'))
    assert outcome.refusal_code == 'destination_not_ready' and outcome.recovery_command == 'daecore refresh --all'
    assert candidate.read_bytes() == before
    with homes.as_destination():
        assert not pointer.index_exists(load_config().index_path)
