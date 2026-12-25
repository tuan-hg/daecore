"""Each change to an imported file's record queues one publication of that file, and the search worker publishes
the file whole from its record once the memories it holds are in search; a full rebuild and an update publish the
same."""
from __future__ import annotations

import contextvars
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.config import Config
from daecore.inference.model.registry import embed_model_fingerprint
from daecore.memory import mirrored_documents, projection_convergence, projection_outbox
from daecore.memory.canonical.record_holds import PayloadFailure, create_hold, runtime_identity
from daecore.memory.native_import import (
    NativeReconciliation,
    discover_native_memory_sources,
    import_native_memory_sources,
    native_mirror_record_ids,
    remove_native_mirror,
)
from daecore.memory.projection_convergence import converge_projection
from daecore.memory.projection_outbox import OutboxDrainer
from daecore.memory.store import MemoryStore
from daecore.operations.errors import OperationAuthorityError
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.server.memory_projection import MemoryProjection
from daecore.storage.index import connections, metadata, model_policy
from daecore.storage.index.document_writers import clear_mirrored_documents
from tests._helpers.native_import import _config, _grant_consent, _revoke_consent, _wire_home
from tests._helpers.operation_authority import offline_store_operation
from tests._helpers.serving_index import create_index

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

VECTOR = [0.25] * model_policy.infer_embed_dim(model_policy.EMBED_MODEL)


class _Folder:
    """One consented Codex memory folder, its store and a serving index the real search worker publishes to."""

    def __init__(self, tmp_path, monkeypatch, *, store='memories', note='MEMORY.md') -> None:
        self.tmp_path = tmp_path
        self.home = _wire_home(monkeypatch, tmp_path)
        monkeypatch.setenv('CODEX_HOME', str(self.home / '.codex'))
        self.path = self.home / '.codex' / store
        self.path.mkdir(parents=True)
        self.write(note, 'A seeded note.\n')
        _grant_consent(discover_native_memory_sources(self.home)[0])
        self.config = _config(tmp_path)
        self.index = tmp_path / 'index.db'
        create_index(self.index)

    def write(self, name: str, text: str) -> None:
        file = self.path / name
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(text.encode('utf-8'))

    def sync(self, **options):
        return import_native_memory_sources(self.config, [discover_native_memory_sources(self.home)[0]], **options)

    def queued(self) -> dict[str, int]:
        """The publications queued, by file path, with their sequence numbers."""
        return {item.path: item.seq for item in self.pending()}

    def pending(self) -> list:
        with closing(MemoryStore(self.config)) as store:
            return store.database.pending_file_publications()

    def projection(self, store) -> MemoryProjection:
        """The daemon's search writer over this folder's index."""
        settings = SimpleNamespace(index_path=self.index, embedder_model=model_policy.EMBED_MODEL)
        return MemoryProjection(config=lambda: settings, model=lambda: SimpleNamespace(embed=lambda *_a, **_k: [VECTOR]),
                                store=lambda: store, handoff=SimpleNamespace(take=lambda *_a, **_k: None,
                                                                             discard_record=lambda _id: None))

    @contextmanager
    def worker(self, *, files: bool = True):
        """The daemon's real search worker, on its own connection to the store; without ``files`` it stops after the
        memories, as a daemon stopped between the two does."""
        with closing(MemoryStore(self.config)) as store, closing(store.database.projection_worker_database()) as worker:
            projection = self.projection(store)
            yield store, OutboxDrainer(worker, project=projection.project, remove=projection.remove,
                                       project_links=projection.links,
                                       publish_file=projection.publish_file if files else None)

    def drain(self, *, files: bool = True, settled: bool = True) -> None:
        """Run the worker until it has nothing left to do now; ``settled`` asserts that no work is left at all."""
        with self.worker(files=files) as (store, drainer):
            while drainer.drain_once():
                pass
            assert store.database.pending_projection() == []
            assert not (files and settled) or store.database.pending_file_publications() == []

    def converge(self, on_progress=None) -> None:
        """Bring the index up to date as an update does, with the daemon stopped."""
        config = Config(self.tmp_path, None, self.index, model_policy.EMBED_MODEL, model_policy.RERANKER_MODEL, (),
                        memory_root=self.config.memory_root)
        with closing(connections.open_db(self.index)) as conn:
            metadata.set_meta(conn, 'embedder_fingerprint', embed_model_fingerprint(config.embedder_model))
            conn.commit()
        with closing(MemoryStore(self.config)) as store, \
                offline_store_operation(INTERNAL_OPERATION_TYPES['runtime-update']) as context:
            converge_projection(config, store, fence=SimpleNamespace(operation_context=context),
                                embed_fn=lambda texts: [VECTOR for _ in texts], on_progress=on_progress)

    def rebuilt(self) -> dict:
        """The documents a full rebuild of a fresh index publishes from the same store."""
        return _documents(self.rebuild())

    def rebuild(self) -> Path:
        """A fresh index fully rebuilt from the same store."""
        from daecore.retrieval.build.memory import project_memory_records

        fresh = self.tmp_path / 'rebuilt.db'
        if fresh.exists():
            fresh.unlink()
        create_index(fresh)
        with closing(MemoryStore(self.config)) as store, closing(connections.open_db(fresh)) as conn:
            project_memory_records(
                conn, serving=None, record_batches=[store.list_records(include_inactive=True)],
                embedder=SimpleNamespace(embed=lambda texts, **_k: [VECTOR for _ in texts]),
                embed_batch_size=8, now_epoch=1, files=store.database)
        return fresh


def _documents(index) -> dict:
    """Each mirrored document by path: its digest, and its members, each with the digest of the text search holds
    for it and where its own words lie in the document."""
    with closing(connections.open_db(index)) as conn:
        found = {}
        for row in conn.execute("SELECT id, source_path, input_sha256_bytes FROM documents WHERE origin = 'imported'"):
            members = sorted((str(member[0]), str(member[1]), member[2], member[3]) for member in conn.execute(
                'SELECT m.memory_id, c.content_ref, m.words_start, m.words_end FROM document_members m '
                'JOIN chunks c ON c.memory_id = m.memory_id WHERE m.document_id = ?', (row[0],)))
            found[str(row[1])] = (bytes(row[2]).hex(), members)
        return found


def _statuses(index) -> set[tuple]:
    """Every cached citation judgement, whole."""
    from daecore.storage.index.citation_reading import read_judged_statuses

    with closing(connections.open_db(index)) as conn:
        cited = [str(row[0]) for row in conn.execute('SELECT DISTINCT memory_id FROM citation_statuses')]
        return read_judged_statuses(conn, cited)


def _members(documents: dict, path: str) -> set[str]:
    return {member[0] for member in documents[path][1]}


def _locked(monkeypatch, name: str) -> None:
    """Make reads of the host file ``name`` fail as a file another program holds open does."""
    read = mirrored_documents.read_bounded_regular

    def held_open(path, **kwargs):
        if Path(path).name == name:
            raise PermissionError(13, 'The process cannot access the file because another process is using it')
        return read(path, **kwargs)

    monkeypatch.setattr(mirrored_documents, 'read_bounded_regular', held_open)


def _look(epoch: str, *gone) -> NativeReconciliation:
    return NativeReconciliation(epoch_id=epoch, observed_at=datetime.now(tz=UTC), minimum_epoch_separation=timedelta(0),
                                positive_removed_paths=tuple(gone))


@pytest.fixture
def folder(tmp_path, monkeypatch) -> _Folder:
    return _Folder(tmp_path, monkeypatch)


def test_each_change_to_a_file_queues_one_publication_under_a_fresh_number(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    first = folder.queued()
    folder.write('MEMORY.md', '## A\n\nAlpha, edited.\n\n## B\n\nBeta.\n')
    folder.sync()
    second = folder.queued()

    assert list(first) == list(second) == ['MEMORY.md'] and second['MEMORY.md'] > first['MEMORY.md']
    # An unchanged replay owes nothing new.
    folder.sync()
    assert folder.queued() == second


def test_a_publication_acknowledged_late_leaves_the_newer_one_queued(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.sync()
    stale = folder.queued()['MEMORY.md']
    folder.write('MEMORY.md', '## A\n\nAlpha, edited.\n')
    folder.sync()
    newer = folder.queued()['MEMORY.md']

    with closing(MemoryStore(folder.config)) as store:
        store.database.complete_file_publication(stale)
        assert not store.database.file_publication_current(stale)
    assert folder.queued() == {'MEMORY.md': newer}


def test_only_a_placed_memorys_deletion_queues_its_files_publication(folder):
    folder.write('memory_summary.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    folder.write('memory_summary.md', '## A\n\nAlpha.\n')
    folder.sync(reconciliation=_look('cut'))
    folder.drain()
    # The memory that left the file waits in no document: its withdrawal owes search nothing.
    assert folder.sync(reconciliation=_look('confirm')).records_withdrawn == 1
    assert folder.queued() == {}

    path = folder.path / 'memory_summary.md'
    path.unlink()
    assert folder.sync(file=path, reconciliation=_look('gone', path)).records_withdrawn == 1
    assert list(folder.queued()) == ['memory_summary.md']


def test_disconnecting_a_source_queues_each_of_its_files(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.write('memory_summary.md', '## B\n\nBeta.\n')
    folder.sync()
    folder.drain()
    source = discover_native_memory_sources(folder.home)[0]
    _revoke_consent(source)

    remove_native_mirror(folder.config, source.consent_key, native_mirror_record_ids(folder.config, source.consent_key))

    assert sorted(folder.queued()) == ['MEMORY.md', 'memory_summary.md']


def test_the_worker_publishes_each_file_whole_and_agrees_with_a_rebuild(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.write('memory_summary.md', '## S\n\nSummary.\n')
    folder.sync()
    folder.drain()
    published = _documents(folder.index)
    assert sorted(published) == ['MEMORY.md', 'memory_summary.md'] and len(published['MEMORY.md'][1]) == 2
    assert published == folder.rebuilt()

    # A passage added at the top, one cut, and the other file emptied: the worker and a rebuild still agree.
    folder.write('MEMORY.md', '## New\n\nFirst now.\n\n## A\n\nAlpha.\n')
    folder.write('memory_summary.md', '\n')
    folder.sync()
    folder.drain()
    published = _documents(folder.index)
    assert sorted(published) == ['MEMORY.md'] and len(published['MEMORY.md'][1]) == 2
    assert published == folder.rebuilt()


def test_a_superseded_publication_writes_nothing(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.sync()
    folder.drain()
    before = _documents(folder.index)
    folder.write('MEMORY.md', '## A\n\nAlpha, edited.\n')
    folder.sync()
    settings = SimpleNamespace(index_path=folder.index, embedder_model=model_policy.EMBED_MODEL)
    with closing(MemoryStore(folder.config)) as store:
        (current,) = store.database.pending_file_publications()
        projection = MemoryProjection(config=lambda: settings, model=lambda: None, store=lambda: store,
                                      handoff=None)
        stale = SimpleNamespace(seq=current.seq - 1, source_id=current.source_id, path=current.path)

        projection.publish_file(stale, store.database)

    assert _documents(folder.index) == before


def _hold(folder: _Folder, words: str) -> str:
    """Hold the memory holding ``words`` as this runtime's validator would, which takes it out of search; its id."""
    with closing(MemoryStore(folder.config)) as store:
        (record,) = [record for record in store.list_records() if words in record.content]
        connection = store.database._connection()
        payload = connection.execute('SELECT payload FROM records WHERE id = ?', (record.id,)).fetchone()[0]
        assert create_hold(connection, record_id=record.id, raw_payload=payload,
                           failure=PayloadFailure('payload_schema_invalid', record.schema_version),
                           current_runtime_identity=runtime_identity())
        connection.commit()
        store.database.enqueue_projection(record.id, 'delete')
    return record.id


def test_a_released_memory_rejoins_its_files_document(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    folder.drain()
    held = _hold(folder, 'Alpha')
    folder.drain()
    assert held not in _members(_documents(folder.index), 'MEMORY.md')

    # An update whose validator accepts the held bytes releases them when it next opens the store.
    with closing(MemoryStore(folder.config)) as store:
        connection = store.database._connection()
        connection.execute("UPDATE record_holds SET runtime_identity = 'an-older-runtime' WHERE record_id = ?", (held,))
        connection.commit()
    folder.drain()

    published = _documents(folder.index)
    assert held in _members(published, 'MEMORY.md') and len(published['MEMORY.md'][1]) == 2
    assert published == folder.rebuilt()


def test_a_file_changed_since_its_sync_has_no_document_until_a_sync_accepts_it(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.sync()
    folder.drain()
    folder.write('MEMORY.md', '## A\n\nAlpha, edited.\n')
    folder.sync()
    # The file changes again before its publication runs, and the store keeps no copy of the bytes it accepted.
    folder.write('MEMORY.md', '## A\n\nAlpha, edited twice.\n')

    folder.drain()
    assert _documents(folder.index) == {} == folder.rebuilt()

    folder.sync()
    folder.drain()
    published = _documents(folder.index)
    assert list(published) == ['MEMORY.md'] and published == folder.rebuilt()


def test_an_update_publishes_each_file_the_daemon_left_queued(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.write('memory_summary.md', '## S\n\nSummary.\n')
    folder.sync()
    folder.drain(files=False)
    assert sorted(folder.queued()) == ['MEMORY.md', 'memory_summary.md'] and _documents(folder.index) == {}

    folder.converge()

    assert folder.queued() == {}
    published = _documents(folder.index)
    assert sorted(published) == ['MEMORY.md', 'memory_summary.md'] and published == folder.rebuilt()


def test_an_update_publishes_every_file_again_even_one_with_nothing_queued(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.sync()
    folder.drain()
    published = _documents(folder.index)
    # The index lost the document, and nothing queued says so.
    with closing(connections.open_db(folder.index)) as conn:
        clear_mirrored_documents(conn)
        conn.commit()

    folder.converge()

    assert _documents(folder.index) == published and folder.queued() == {}


def test_the_worker_publishes_what_is_committed_while_a_sync_is_mid_write(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.sync()
    folder.drain(files=False)
    (queued,) = folder.pending()
    with closing(MemoryStore(folder.config)) as live:
        # A sync replaces the file's publication inside its transaction, which then rolls back.
        connection = live.database._connection()
        connection.execute('BEGIN IMMEDIATE')
        connection.execute('DELETE FROM imported_file_publications WHERE seq = ?', (queued.seq,))
        try:
            with closing(live.database.projection_worker_database()) as worker:
                folder.projection(live).publish_file(queued, worker)
        finally:
            connection.rollback()

    assert list(_documents(folder.index)) == ['MEMORY.md'] and folder.queued() == {'MEMORY.md': queued.seq}


def test_a_file_waits_while_an_edited_passage_still_has_its_old_search_text(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    folder.drain()
    before = _documents(folder.index)
    folder.write('MEMORY.md', '## A\n\nAlpha, edited.\n\n## B\n\nBeta, edited.\n')
    folder.sync()

    with folder.worker() as (_store, drainer):
        drainer.drain_once(limit=1)
    # One passage's search text is new and the other's is old: the file keeps its document until both are current.
    assert _documents(folder.index)['MEMORY.md'][0] == before['MEMORY.md'][0]

    folder.drain()
    published = _documents(folder.index)
    assert _members(published, 'MEMORY.md') == _members(before, 'MEMORY.md'), 'an edit keeps each passage its memory'
    assert published['MEMORY.md'][0] != before['MEMORY.md'][0] and published == folder.rebuilt()


def test_a_file_that_cannot_be_read_keeps_its_document_and_publishes_once_it_can(folder, monkeypatch):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.sync()
    folder.drain()
    before = _documents(folder.index)
    folder.write('MEMORY.md', '## A\n\nAlpha, edited.\n')
    folder.sync()
    monkeypatch.setattr(projection_outbox, '_UNREADABLE_FILE_RETRY_SECONDS', 0.0)
    with monkeypatch.context() as held_open:
        _locked(held_open, 'MEMORY.md')
        folder.drain(settled=False)
        (paused,) = folder.pending()
        assert (paused.attempts, paused.retry_at is not None) == (0, True) and 'could not be read' in paused.last_error
        assert _documents(folder.index)['MEMORY.md'][0] == before['MEMORY.md'][0]

    # Once the file can be read again, the same publication goes out with no further edit.
    folder.drain()
    published = _documents(folder.index)
    assert published['MEMORY.md'][0] != before['MEMORY.md'][0] and published == folder.rebuilt()


def test_a_rebuild_publishes_every_file_it_can_read(folder, monkeypatch):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.write('memory_summary.md', '## S\n\nSummary.\n')
    folder.sync()
    _locked(monkeypatch, 'memory_summary.md')

    assert sorted(folder.rebuilt()) == ['MEMORY.md']


def test_an_update_leaves_a_file_it_cannot_read_for_the_daemon(folder, monkeypatch):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.write('memory_summary.md', '## S\n\nSummary.\n')
    folder.sync()
    _locked(monkeypatch, 'memory_summary.md')

    folder.converge()

    assert sorted(_documents(folder.index)) == ['MEMORY.md'] and list(folder.queued()) == ['memory_summary.md']


def test_the_publication_queue_writers_refuse_outside_an_admitted_operation(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.sync()
    with closing(MemoryStore(folder.config)) as store:
        (queued,) = store.database.pending_file_publications()
        for write in (lambda: store.database.complete_file_publication(queued.seq),
                      lambda: store.database.record_file_publication_failure(queued.seq, 'failed'),
                      store.database.queue_every_file_publication):
            with pytest.raises(OperationAuthorityError):
                contextvars.Context().run(write)
        assert store.database.pending_file_publications() == [queued]


def test_an_unchanged_file_with_no_passage_queues_nothing(folder):
    folder.write('memory_summary.md', '# Only a heading\n')
    folder.sync()
    folder.drain()
    folder.sync()
    folder.sync()

    assert folder.queued() == {}


def test_an_update_finishes_when_a_file_it_cannot_read_is_its_only_work(folder, monkeypatch):
    folder.sync()
    folder.drain(files=False)
    _locked(monkeypatch, 'MEMORY.md')
    # Its pause ends at once, as one would during a long update: the update still tries it only once.
    monkeypatch.setattr(projection_outbox, '_UNREADABLE_FILE_RETRY_SECONDS', 0.0)

    folder.converge()

    (paused,) = folder.pending()
    assert (paused.path, paused.attempts) == ('MEMORY.md', 0) and _documents(folder.index) == {}


def test_an_update_reaches_a_readable_file_after_a_page_of_unreadable_ones(folder, monkeypatch):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.write('memory_summary.md', '## S\n\nSummary.\n')
    folder.sync()
    folder.drain(files=False)
    _locked(monkeypatch, 'MEMORY.md')
    # One file to a pass and to a save, so the locked file fills a whole pass on its own.
    monkeypatch.setattr(projection_convergence, '_FILES_PER_SAVE', 1)
    monkeypatch.setattr(OutboxDrainer.drain_once, '__kwdefaults__',
                        {**OutboxDrainer.drain_once.__kwdefaults__, 'limit': 1})

    folder.converge()

    assert list(_documents(folder.index)) == ['memory_summary.md'] and list(folder.queued()) == ['MEMORY.md']


def test_a_file_that_keeps_failing_to_read_does_not_hold_back_the_others(folder, monkeypatch):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.write('memory_summary.md', '## S\n\nSummary.\n')
    folder.sync()
    folder.write('memory_summary.md', '## S\n\nSummary, edited.\n')
    folder.sync()
    folder.drain(files=False)
    assert folder.queued()['MEMORY.md'] < folder.queued()['memory_summary.md']
    _locked(monkeypatch, 'MEMORY.md')
    monkeypatch.setattr(projection_outbox, '_UNREADABLE_FILE_RETRY_SECONDS', 0.0)

    with folder.worker() as (_store, drainer):
        for _pass in range(3):
            drainer.drain_once(limit=1)

    assert list(_documents(folder.index)) == ['memory_summary.md'] and list(folder.queued()) == ['MEMORY.md']


def test_a_file_publishes_the_bytes_it_holds_when_the_index_is_written(folder, monkeypatch):
    from daecore.storage.index.generations import lease as index_lease

    accepted = '## A\n\nAlpha.\n'
    folder.write('MEMORY.md', accepted)
    folder.sync()
    folder.drain(files=False)
    folder.write('MEMORY.md', '## A\n\nAlpha, edited.\n')
    lease = index_lease.generation_lease

    @contextmanager
    def lease_after_the_file_returns(path, *args, **kwargs):
        # The file goes back to its accepted bytes while the worker waits for the index.
        folder.write('MEMORY.md', accepted)
        with lease(path, *args, **kwargs):
            yield

    monkeypatch.setattr(index_lease, 'generation_lease', lease_after_the_file_returns)
    folder.drain()

    assert list(_documents(folder.index)) == ['MEMORY.md']


def test_a_changed_file_loses_its_document_even_while_a_passage_waits(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    folder.drain()
    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta, edited.\n')
    folder.sync()
    # The file changes again before the edited passage reaches search.
    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta, edited twice.\n')

    with folder.worker() as (store, _drainer), closing(store.database.projection_worker_database()) as worker:
        (queued,) = worker.pending_file_publications()
        folder.projection(store).publish_file(queued, worker)

    assert _documents(folder.index) == {}


def test_paused_files_are_tried_again_in_the_order_their_pauses_end(folder, monkeypatch):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.write('memory_summary.md', '## S\n\nSummary.\n')
    folder.sync()
    folder.drain(files=False)
    queued = folder.queued()
    first, later = sorted(queued.values())
    # Both pauses are over; the file queued later was paused for less time.
    with closing(MemoryStore(folder.config)) as store:
        store.database.record_file_publication_failure(first, 'held open', spend_attempt=False, retry_at=2.0)
        store.database.record_file_publication_failure(later, 'held open', spend_attempt=False, retry_at=1.0)

    with folder.worker() as (_store, drainer):
        drainer.drain_once(limit=1)

    (published,) = _documents(folder.index)
    assert queued[published] == later


def test_the_worker_and_a_rebuild_judge_a_citation_of_an_imported_memory_alike(folder):
    """A memory citing an imported memory is judged the same whether the worker brought search up to date step by
    step or a rebuild made it at once: same file, same words, same status."""
    from daecore.memory.records.citations import CitationInput

    folder.write('MEMORY.md', '## A\n\nAlpha holds the first rule.\n\n## B\n\nBeta holds the second rule.\n')
    folder.sync()
    with closing(MemoryStore(folder.config)) as store:
        (beta,) = [record for record in store.list_records() if 'Beta holds' in record.content]
        store.remember('The second rule is held by beta.',
                       citations=(CitationInput(beta.id, target_quote='the second rule'),))
    folder.drain()

    statuses = _statuses(folder.index)
    assert [row[10] for row in statuses] == ['current']
    assert _statuses(folder.rebuild()) == statuses
