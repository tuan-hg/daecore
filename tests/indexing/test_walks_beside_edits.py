"""A walk lists, compares and records while edits go ahead of it, and loses nothing they change."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import replace
from threading import Event, get_ident

import pytest

from daecore.server.lifecycle import ServingContext
from daecore.storage.index import file_ledger
from tests.indexing.test_file_turns import _backlog
from tests.indexing.test_sweep import (
    _DISCOVERY,
    _NOTE,
    _T0,
    _embed,
    _Embedder,
    _Workspace,
)

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def _stored_files(workspace):
    with workspace.connect() as conn:
        return file_ledger.read_files(conn, 'ws-a')


@pytest.mark.parametrize('change', ['settings', 'ignore'])
def test_a_live_survey_overtaken_by_policy_cannot_mark_a_loss(tmp_path, monkeypatch, change):
    from daecore.eligibility import survey_walk

    workspace = _Workspace(tmp_path, {'keep.md': _NOTE, 'gone.md': _NOTE}, stanza='', git=True)
    old = _stored_files(workspace)
    previous = workspace.workspace()
    (workspace.root / 'gone.md').unlink()
    survey = survey_walk.survey_workspace

    def overtaken(*args, **kwargs):
        result = survey(*args, **kwargs)
        if change == 'settings':
            workspace.declare('[workspace."ws-a".ignore]\npatterns = ["keep.md"]\n')
        else:
            (workspace.root / '.gitignore').write_text('keep.md\n', encoding='utf-8')
        return result

    monkeypatch.setattr(survey_walk, 'survey_workspace', overtaken)
    with ServingContext(workspace.config) as serving:
        assert serving.file_turns.check_workspace(workspace.config, trigger='timer').end == 'policy'
    assert _stored_files(workspace) == old
    assert workspace.workspace().sweep_requested == previous.sweep_requested + 1


def test_foreground_file_finishes_while_survey_is_listing(tmp_path, monkeypatch):
    from daecore.eligibility import survey_walk

    workspace, (key,) = _backlog(tmp_path, count=1)
    entered, resume = Event(), Event()
    survey = survey_walk.survey_workspace

    def listing(*args, **kwargs):
        looked = survey(*args, **kwargs)
        entered.set()
        assert resume.wait(20)
        return looked

    monkeypatch.setattr(survey_walk, 'survey_workspace', listing)
    with ServingContext(workspace.config) as serving, ThreadPoolExecutor(2) as workers:
        turns = serving.file_turns
        pending = workers.submit(copy_context().run, turns.check_workspace, workspace.config, trigger='timer')
        assert entered.wait(20)
        try:
            edit = workers.submit(copy_context().run, turns.foreground, workspace.config, key, embed=_embed, now=_T0)
            assert edit.result(timeout=5) == 'indexed'
        finally:
            resume.set()
        # The overtaken scan compares its listing again from a fresh snapshot, so it finishes without undoing the edit.
        assert pending.result(timeout=20).end == 'complete'
    row = _stored_files(workspace)[key]
    assert row.verdict == 'indexed' and row.pending is None


@pytest.mark.parametrize('overlap', [False, True], ids=['different-row', 'same-row'])
def test_publication_rechecks_only_the_rows_it_will_change(tmp_path, monkeypatch, overlap):
    changed, other = 'docs/edit.md', 'docs/other.md'
    workspace = _Workspace(tmp_path, {changed: _NOTE, other: _NOTE})
    workspace.write(changed, _NOTE + b'changed')
    target = changed if overlap else other
    writer = ServingContext.index_updates
    listed = updated = False

    def collect(walk):
        from daecore.filesystem_walk import walk_shared

        nonlocal listed
        result = walk.finish(walk_shared(walk.root, walk.rules, containment_root=walk.root))
        listed = True
        return result

    @contextmanager
    def intervening_write(serving):
        nonlocal updated
        if listed and not updated:
            with workspace.connect() as conn:
                row = file_ledger.read_file(conn, 'ws-a', target)
                file_ledger.write_files(conn, [replace(row, notes='concurrent observation')])
                conn.commit()
            updated = True
        with writer(serving):
            yield

    monkeypatch.setattr(ServingContext, 'index_updates', intervening_write)
    scans = []
    read = file_ledger.iter_files
    monkeypatch.setattr(file_ledger, 'iter_files', lambda *args: scans.append(args[1:]) or read(*args))
    with ServingContext(workspace.config) as serving:
        result = serving.file_turns.check_workspace(workspace.config, trigger='timer', survey_with=collect)
    assert updated and workspace.row(target).notes == 'concurrent observation'
    # Only a write to a row the pass would change makes it compare its listing again, from a fresh snapshot.
    assert len(scans) == (2 if overlap else 1)
    assert result.end == 'complete' and workspace.row(changed).pending


def test_a_lost_edit_after_its_listing_is_found_by_the_next_hourly_start(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from daecore.eligibility import survey_walk
    from daecore.server.watch import corpus_mutation

    key = 'docs/first.md'
    workspace = _Workspace(tmp_path, {key: _NOTE})
    original = workspace.row(key).stored_fingerprint
    clock = [100.]
    starts = []
    survey = survey_walk.survey_workspace

    def timed(*args, **kwargs):
        starts.append(clock[0])
        result = survey(*args, **kwargs)
        if len(starts) == 1:
            workspace.write(key, _NOTE + b'no watcher event')
        clock[0] += 36
        return result

    monkeypatch.setattr(corpus_mutation, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(survey_walk, 'survey_workspace', timed)
    with ServingContext(workspace.config) as serving:
        mutation = corpus_mutation.CorpusMutation(None, serving, stopping=Event())
        monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())

        def tick():
            return mutation.reconcile(workspace.config, trigger='timer', after_survey=lambda: None)

        assert tick() == 'complete'
        assert workspace.row(key).stored_fingerprint == original
        clock[0] = starts[0] + 3599
        assert tick() == 'complete' and len(starts) == 1
        clock[0] += 1
        assert tick() == 'complete'
        assert workspace.row(key).stored_fingerprint != original
    assert starts == [100, 3700] and clock[0] - starts[0] <= 61 * 60


def test_waiting_edit_interrupts_a_large_mark_transaction_without_partial_rows(tmp_path, monkeypatch):
    workspace, (due,) = _backlog(tmp_path, count=1)
    new = [f'docs/new-{n}.md' for n in range(300)]
    for key in new:
        workspace.write(key, _NOTE)
    publishing, queued = Event(), Event()
    foreground_id = []
    add = file_ledger.add_files
    writer = ServingContext.index_updates

    def pause_after_insert(conn, rows):
        add(conn, rows)
        if rows and not publishing.is_set():
            publishing.set()
            assert queued.wait(15)

    @contextmanager
    def observed_writer(serving):
        if foreground_id == [get_ident()]:
            queued.set()
        with writer(serving):
            yield

    def edit(turns):
        foreground_id.append(get_ident())
        return turns.foreground(workspace.config, due, embed=_embed, now=_T0)

    monkeypatch.setattr(file_ledger, 'add_files', pause_after_insert)
    monkeypatch.setattr(ServingContext, 'index_updates', observed_writer)
    with ServingContext(workspace.config) as serving, ThreadPoolExecutor(2) as workers:
        turns = serving.file_turns
        pending = workers.submit(copy_context().run, turns.check_workspace, workspace.config, trigger='timer')
        assert publishing.wait(15)
        assert workers.submit(copy_context().run, edit, turns).result(timeout=15) == 'indexed'
        assert pending.result(timeout=15).end == 'incomplete'
        rows = _stored_files(workspace)
        assert rows[due].pending is None and new[0] not in rows
        assert turns.check_workspace(workspace.config, trigger='timer').end == 'complete'
        rows = _stored_files(workspace)
        assert all(rows[key].pending == 'read' for key in new)


def test_timer_services_an_already_due_edit_before_its_cold_listing(tmp_path, monkeypatch):
    from daecore.eligibility import survey_walk
    from daecore.server.watch.corpus_mutation import CorpusMutation

    workspace, (key,) = _backlog(tmp_path, count=1)
    survey = survey_walk.survey_workspace
    observations = []

    def looked(*args, **kwargs):
        row = workspace.row(key)
        observations.append((row.verdict, row.pending))
        return survey(*args, **kwargs)

    monkeypatch.setattr(survey_walk, 'survey_workspace', looked)
    with ServingContext(workspace.config) as serving:
        mutation = CorpusMutation(None, serving, stopping=Event())
        monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
        assert mutation.reconcile(workspace.config, trigger='timer', after_survey=lambda: None) == 'complete'
    assert observations == [('indexed', None)]


def test_sync_reusing_a_policy_listing_leaves_a_concurrent_loss_owed(tmp_path, monkeypatch):
    from daecore.eligibility import survey_walk

    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    workspace.declare(_DISCOVERY)
    listed, resume = Event(), Event()
    survey = survey_walk.survey_workspace

    def paused(*args, **kwargs):
        result = survey(*args, **kwargs)
        listed.set()
        assert resume.wait(15)
        return result

    monkeypatch.setattr(survey_walk, 'survey_workspace', paused)
    with ServingContext(workspace.config) as serving, ThreadPoolExecutor(2) as workers:
        turns = serving.file_turns
        scan = workers.submit(copy_context().run, turns.check_workspace, workspace.config, trigger='sync')
        assert listed.wait(15)
        try:
            request = workers.submit(copy_context().run, turns.request, workspace.config, 'late event')
            assert request.result(timeout=5) == 'owed'
        finally:
            resume.set()
        assert scan.result(timeout=15).end == 'complete'
    record = workspace.workspace()
    assert record.sweep_covered < record.sweep_requested and record.sweep_owed_reason == 'late event'
