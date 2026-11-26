"""Foreground edits and background ledger work share the served index one file at a time."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from contextvars import copy_context
from dataclasses import replace
from datetime import timedelta
from threading import Event, get_ident, local

import pytest

from daecore.server.lifecycle import ServingContext
from daecore.storage.index import connections, file_ledger, generations
from daecore.workspace.registry import load_registry, save_registry
from tests.indexing.test_sweep import _DECLARED, _NOTE, _T0, _embed, _locked, _opens, _Workspace

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def _backlog(tmp_path, count=97):
    workspace = _Workspace(tmp_path, {'docs/seed.md': _NOTE})
    keys = [f'docs/{i:03}.md' for i in range(count)]
    for key in keys:
        workspace.write(key, _NOTE + key.encode())
    assert set(workspace.sweep(_T0).due) == set(keys)
    return workspace, keys


def _stored_files(workspace):
    with closing(connections.open_db(workspace.config.index_path)) as conn:
        return file_ledger.read_files(conn, 'ws-a')


def test_file_turns_wait_while_another_writer_holds_the_generation(tmp_path):
    workspace, (first, second) = _backlog(tmp_path, 2)
    config = workspace.config
    before = _stored_files(workspace)

    with ServingContext(config) as serving:
        with generations.generation_lease(config.index_path):
            assert serving.file_turns.foreground(config, second, embed=_embed, now=_T0) is None
            assert serving.file_turns.drain(config, embed=_embed, now=_T0) == {}
            assert _stored_files(workspace) == before

        assert serving.file_turns.foreground(config, second, embed=_embed, now=_T0) == 'indexed'
        assert serving.file_turns.drain(config, embed=_embed, now=_T0) == {'indexed': 1}
    after = _stored_files(workspace)
    assert all(after[key].pending is None and after[key].verdict == 'indexed' for key in (first, second))


def test_a_drain_reports_what_it_finished_before_another_writer_took_the_generation(tmp_path):
    workspace, (first, second) = _backlog(tmp_path, 2)
    config = workspace.config
    waiting = workspace.row(second)
    with ServingContext(config) as serving:
        with ExitStack() as other_writer:
            def take_lease(key, action):
                assert (key, action) == (first, 'indexed')
                other_writer.enter_context(generations.generation_lease(config.index_path))

            assert serving.file_turns.drain(config, embed=_embed, now=_T0, on_turn=take_lease) == {'indexed': 1}
            assert workspace.row(second) == waiting
        assert serving.file_turns.drain(config, embed=_embed, now=_T0) == {'indexed': 1}
    assert workspace.row(second).pending is None


@pytest.mark.parametrize('state', ['missing', 'catchup', 'moved', 'disabled'])
def test_file_turns_wait_until_the_registration_serves_the_callers_root(tmp_path, state):
    workspace, (_, key) = _backlog(tmp_path, 2)
    config = workspace.config
    before = _stored_files(workspace)
    registry = load_registry()
    entry, = registry.workspaces
    # Leave the caller's files readable in every case so only the registration can stop the turn.
    if state == 'moved':
        other = tmp_path / 'other'
        other.mkdir()
        blocked = replace(entry, root_path=str(other))
    elif state == 'disabled':
        blocked = replace(entry, disabled=True)
    else:
        blocked = replace(entry, availability=state)

    with ServingContext(config) as serving:
        save_registry(replace(registry, workspaces=(blocked,)))
        with _opens() as opened:
            assert serving.file_turns.foreground(config, key, embed=_embed, now=_T0) is None
            assert serving.file_turns.drain(config, embed=_embed, now=_T0) == {}
        assert not any(name.endswith('.md') for name in opened)
        assert _stored_files(workspace) == before

        save_registry(registry)
        assert serving.file_turns.foreground(config, key, embed=_embed, now=_T0) == 'indexed'
        assert serving.file_turns.drain(config, embed=_embed, now=_T0) == {'indexed': 1}


def test_a_foreground_turn_reads_just_its_key_and_preserves_the_backlog(tmp_path, monkeypatch):
    workspace, keys = _backlog(tmp_path)
    key = keys[-1]
    with workspace.connect() as conn:
        before = file_ledger.read_files(conn, 'ws-a')
    statements = []
    open_db = connections.open_db

    def traced(*args, **kwargs):
        conn = open_db(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    with ServingContext(workspace.config) as serving, _opens() as opened, monkeypatch.context() as patch:
        patch.setattr(connections, 'open_db', traced)
        assert serving.file_turns.foreground(workspace.config, key, embed=_embed, now=_T0) == 'indexed'
        assert serving.file_turns.foreground(workspace.config, key, embed=_embed, now=_T0) is None
    reads = [s.lower() for s in statements if s.lstrip().lower().startswith('select') and 'from ledger_files' in s.lower()]
    assert reads
    assert all('source_path = ' in s and key in s and "'ws-a'" in s for s in reads), reads
    assert [name for name in opened if name.endswith('.md')] == ['096.md']
    with workspace.connect() as reopened:
        after = file_ledger.read_files(reopened, 'ws-a')
    settled = after.pop(key)
    assert settled.verdict == 'indexed' and settled.pending is None
    assert before.pop(key).pending == 'read'
    assert after == before


def test_a_foreground_retry_waits_for_its_deadline_and_the_current_policy(tmp_path):
    key = 'docs/a.md'
    workspace = _Workspace(tmp_path, {key: _NOTE})
    workspace.write(key, _NOTE + b'edit')
    assert key in workspace.sweep(_T0).due
    with ServingContext(workspace.config) as serving:
        turn = serving.file_turns.foreground
        with _locked('a.md'):
            assert turn(workspace.config, key, embed=_embed, now=_T0) == 'attempt'
        waiting = workspace.row(key)
        ready = _T0 + timedelta(minutes=15)
        with _opens() as opened:
            assert turn(workspace.config, key, embed=_embed, now=ready - timedelta(seconds=1)) is None
            workspace.declare(_DECLARED.format(name='docs') + '[workspace."ws-a".ignore]\npatterns = ["other/"]\n')
            assert turn(workspace.config, key, embed=_embed, now=ready) is None
        assert 'a.md' not in opened
        assert workspace.row(key) == waiting
        assert workspace.apply_policy(ready).applied
        assert turn(workspace.config, key, embed=_embed, now=ready) == 'indexed'


def test_a_waiting_foreground_key_gets_the_writer_after_the_current_background_file(tmp_path, monkeypatch):
    workspace, keys = _backlog(tmp_path)
    # Leave runnable files on this page and the next two, with the edit alone on the last page.
    runnable = [keys[i] for i in (0, 1, 32, 64, 96)]
    held = set(keys) - set(runnable)
    with workspace.connect() as conn:
        file_ledger.mark(conn, 'ws-a', dict.fromkeys(held, 'held'), _T0.isoformat())
        conn.commit()
        before = file_ledger.read_files(conn, 'ws-a')
    first_read, waiting, released = Event(), Event(), Event()
    foreground_thread = None
    writer = ServingContext.index_updates
    thread_state = local()

    @contextmanager
    def observed_writer(serving):
        if get_ident() == foreground_thread:
            waiting.set()
            assert released.wait(15), 'the background turn kept its fences past its file commit'
        with writer(serving):
            thread_state.writing = True
            try:
                yield
            finally:
                thread_state.writing = False

    monkeypatch.setattr(ServingContext, 'index_updates', observed_writer)
    background = []

    def embed(chunks):
        assert thread_state.writing
        with pytest.raises(generations.GenerationLeaseHeldError), generations.generation_lease(workspace.config.index_path):
            pytest.fail('a second writer acquired the generation inside a file turn')
        if get_ident() != foreground_thread and not first_read.is_set():
            first_read.set()
            assert waiting.wait(15), 'the edit could not request its turn while the background file was running'
        return _embed(chunks)

    def finished(key, action):
        assert action == 'indexed'
        background.append(key)
        if key == keys[0]:
            assert not thread_state.writing
            with generations.generation_lease(workspace.config.index_path), workspace.connect() as conn:
                rows = file_ledger.read_files(conn, 'ws-a')
                assert rows[key].pending is None
                assert {k for k, row in rows.items() if row.pending} == set(keys[1:])
            released.set()

    def edit():
        nonlocal foreground_thread
        foreground_thread = get_ident()
        return serving.file_turns.foreground(workspace.config, keys[-1], embed=embed, now=_T0)

    with ServingContext(workspace.config) as serving, _opens() as opened, ThreadPoolExecutor(2) as workers:
        drain = serving.file_turns.drain
        background_run = workers.submit(copy_context().run, drain, workspace.config, embed=embed,
                                        now=_T0, on_turn=finished)
        assert first_read.wait(15)
        foreground_run = workers.submit(copy_context().run, edit)
        assert foreground_run.result(timeout=30) == 'indexed'
        assert background_run.result(timeout=30) == {'indexed': len(runnable) - 1}
    assert background == runnable[:-1]
    assert [name for name in opened if name.endswith('.md')] == [
        key.split('/')[-1] for key in [runnable[0], runnable[-1], *runnable[1:-1]]]
    with workspace.connect() as reopened:
        after = file_ledger.read_files(reopened, 'ws-a')
    assert all(after[key].verdict == 'indexed' and after[key].pending is None for key in runnable)
    assert {key for key, row in after.items() if row.pending} == held
    assert all(after[key] == before[key] for key in held)
