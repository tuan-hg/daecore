"""A memory saved while a candidate is private must survive the switch."""
from contextlib import closing
from types import SimpleNamespace

import pytest

from daecore.memory.projection_outbox import OutboxDrainer
from daecore.memory.store import MemoryStore
from daecore.server.memory_projection import MemoryProjection
from daecore.storage.index import connections
from daecore.storage.index.generations import lease
from tests.indexing.test_ledger_candidate import _Embedder, _note, _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def _worker(config, store):
    model = _Embedder()
    projection = MemoryProjection(config=lambda: config, model=lambda: model, store=lambda: store,
                                  handoff=SimpleNamespace(take=lambda *a, **kw: None, discard_record=lambda _id: None))
    return OutboxDrainer(store.database, project=projection.project, remove=projection.remove,
                         project_links=projection.links)


def _ids(path):
    with closing(connections.open_db_readonly(path, allow_wal=True)) as conn:
        return [row[0] for row in conn.execute('SELECT memory_id FROM chunks WHERE memory_id IS NOT NULL')]


@pytest.mark.parametrize('cold', [True, False])
def test_memory_projects_between_document_and_memory_work_and_after_the_snapshot(tmp_path, monkeypatch, cold):
    from daecore.testing import crashpoints

    work = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    original = work.served_path()
    expected = []
    with closing(MemoryStore(work.config)) as store:
        worker = _worker(work.config, store)

        def save(point):
            if point not in ('build-corpus-complete', 'build-memory-projection-committed'):
                return
            expected.append(store.remember(f'A searchable memory recorded at {point}.').record.id)
            with pytest.raises(lease.GenerationLeaseHeldError), lease.generation_lease(work.config.index_path):
                pytest.fail('a second builder got in')
            assert worker.drain_once() == 1
            assert work.served_path() == original
            assert sorted(_ids(original)) == sorted(expected)

        monkeypatch.setattr(crashpoints, 'crashpoint', save)
        result = work.full_build(cold=cold)
        assert not store.database.pending_projection(limit=1)
    assert len(expected) == result['memory_rows'] == 2
    assert work.served_path() != original
    assert sorted(_ids(work.served_path())) == sorted(expected)
    for path in (original, work.served_path()):
        with closing(connections.open_db_readonly(path, allow_wal=True)) as db:
            assert db.execute("SELECT 1 FROM daecore_meta WHERE key GLOB 'building_memory/*'").fetchone() is None


@pytest.mark.parametrize('action', ['retire', 'erase'])
def test_late_withdrawal_cannot_return_at_cutover(tmp_path, monkeypatch, action):
    from datetime import timedelta

    from daecore.memory.correction import supersede_record
    from daecore.memory.correction_request import CorrectionRequest
    from daecore.memory.forget import execute_due_forgets, plan_forget, schedule_forget
    from daecore.testing import crashpoints
    from tests._helpers.memory_revisions import reviewed_revisions

    work = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    original = work.served_path()
    with closing(MemoryStore(work.config)) as store:
        worker = _worker(work.config, store)
        record = store.remember('The manual refers to [the old page](guide.md).').record
        assert worker.drain_once() == 1
        assert _ids(original) == [record.id]

        def withdraw(point):
            if point != 'build-memory-projection-committed':
                return
            now = record.created_at + timedelta(minutes=1)
            if action == 'retire':
                supersede_record(store, record.id, CorrectionRequest(
                    reason='This advice is no longer current.', now=now,
                    expected_revisions=reviewed_revisions(store, record.id)))
                assert not store.get(record.id).is_current
            else:
                request = schedule_forget(work.config, plan_forget(work.config, reference=record.id), now=now)
                execute_due_forgets(work.config, now=request.execute_after, store=store)
                assert store.get(record.id) is None
            assert worker.drain_once() == 1
            assert _ids(original) == []

        monkeypatch.setattr(crashpoints, 'crashpoint', withdraw)
        assert work.full_build()['memory_rows'] == 0
    assert work.served_path() != original
    assert _ids(work.served_path()) == []


def test_failure_after_live_commit_leaves_the_old_index_searchable_and_resumes(tmp_path, monkeypatch):
    from daecore.testing import crashpoints

    work = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    original = work.served_path()
    ids = []
    with closing(MemoryStore(work.config)) as store:
        worker = _worker(work.config, store)

        def interrupt(point):
            if point == 'build-memory-projection-committed':
                ids.append(store.remember('Survive an interrupted publication.').record.id)
                assert worker.drain_once() == 1
                raise InterruptedError('stop after live projection')

        with monkeypatch.context() as mp:
            mp.setattr(crashpoints, 'crashpoint', interrupt)
            with pytest.raises(InterruptedError, match='stop after live projection'):
                work.full_build()
        assert work.served_path() == original
        assert _ids(original) == ids
        assert not store.database.pending_projection()
        # The abandoned window must not authorize projection during a different operation.
        ids.append(store.remember('A second record while the builder is gone.').record.id)
        with lease.generation_lease(work.config.index_path):
            assert worker.drain_once() == 0
            pending, = store.database.pending_projection()
            assert pending.attempts == 0
        assert worker.drain_once() == 1
        result = work.full_build()
    assert result['metrics']['candidate_adopted']
    assert sorted(_ids(work.served_path())) == sorted(ids)


def test_unaccounted_predecessor_change_refuses_the_switch(tmp_path, monkeypatch):
    from daecore.storage.index import search_atoms
    from daecore.testing import crashpoints

    work = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    original = work.served_path()

    def bypass(point):
        if point == 'build-memory-projection-committed':
            with closing(connections.open_db(original)) as conn:
                search_atoms.advance_search_revision(conn)
                conn.commit()

    monkeypatch.setattr(crashpoints, 'crashpoint', bypass)
    with pytest.raises(ValueError, match='changed outside memory projection'):
        work.full_build()
    assert work.served_path() == original


def test_save_after_sealing_is_replayed_only_on_the_selected_generation(tmp_path, monkeypatch):
    from daecore.testing import crashpoints

    work = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    original = work.served_path()
    ids = []
    with closing(MemoryStore(work.config)) as store:
        worker = _worker(work.config, store)

        def after_seal(point):
            if point == 'build-finalized':
                ids.append(store.remember('A new save during the actual switch.').record.id)
                assert worker.drain_once() == 0

        monkeypatch.setattr(crashpoints, 'crashpoint', after_seal)
        work.full_build()
        assert work.served_path() != original
        assert _ids(original) == _ids(work.served_path()) == []
        assert worker.drain_once() == 1
        assert _ids(work.served_path()) == ids
        assert _ids(original) == []


def test_links_only_change_after_the_memory_pass_is_replayed(tmp_path, monkeypatch):
    from daecore.memory.annotation_writes import annotate_record
    from daecore.memory.citation_upkeep import workspace_roots
    from daecore.memory.projection_readback import verify_selected_projection
    from daecore.testing import crashpoints
    from tests._helpers.memory_revisions import reviewed_revisions

    work = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    with closing(MemoryStore(work.config)) as store:
        worker = _worker(work.config, store)
        record = store.remember('An observation with an additional qualification.').record
        assert worker.drain_once() == 1

        def annotate(point):
            if point != 'build-memory-projection-committed':
                return
            annotate_record(store, record.id, content='Check [this page](manual.md) too.',
                            expected_revisions=reviewed_revisions(store, record.id))
            pending, = store.database.pending_projection()
            assert pending.op == 'links'
            assert worker.drain_once() == 1

        monkeypatch.setattr(crashpoints, 'crashpoint', annotate)
        assert work.full_build()['memory_rows'] == 1
        with closing(connections.open_db_readonly(work.served_path(), allow_wal=True)) as conn:
            verify_selected_projection(conn, [store.get(record.id)], dimensions=768, citation_roots=workspace_roots(store=store))


def test_acknowledgement_retry_does_not_duplicate_a_late_save(tmp_path, monkeypatch):
    from daecore.testing import crashpoints

    work = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    ids = []
    with closing(MemoryStore(work.config)) as store:
        def stop_ack(_seq):
            raise OSError('could not acknowledge a committed projection')

        def save(point):
            if point != 'build-memory-projection-committed':
                return
            ids.append(store.remember('A memory delivered twice.').record.id)
            with monkeypatch.context() as mp:
                mp.setattr(store.database, 'complete_projection', stop_ack)
                assert _worker(work.config, store).drain_once() == 0
            assert _ids(work.served_path()) == ids
            assert _worker(work.config, store).drain_once() == 1
            assert _ids(work.served_path()) == ids

        monkeypatch.setattr(crashpoints, 'crashpoint', save)
        assert work.full_build()['memory_rows'] == 1
        assert _ids(work.served_path()) == ids
        assert not store.database.pending_projection()
