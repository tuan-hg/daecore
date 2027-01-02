"""Foreground edits and background ledger work share the served index one file at a time."""
from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from contextvars import copy_context
from dataclasses import replace
from datetime import timedelta
from threading import Event, get_ident, local
from unittest import mock

import pytest

from daecore.server.lifecycle import ServingContext
from daecore.storage.index import connections, file_ledger, pointer
from daecore.storage.index.generations import lease, retention
from daecore.workspace.registry import load_registry
from tests._helpers.workspace_registry import save_registry
from tests.indexing.test_sweep import (
    _DECLARED,
    _DISCOVERY,
    _NOTE,
    _T0,
    _embed,
    _Embedder,
    _locked,
    _opens,
    _unlistable,
    _Workspace,
)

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


def test_an_index_fault_precedes_each_served_document_write(tmp_path, monkeypatch):
    from daecore.server.watch import event_log

    events = []
    monkeypatch.setattr(event_log, "append_reindex_event", events.append)
    workspace, keys = _backlog(tmp_path, 2)
    cfg = workspace.config
    before = _stored_files(workspace), workspace.workspace()
    with ServingContext(cfg) as serving:
        serving.readiness.record_index_fault(pointer.generation_token(cfg.index_path), 'damaged index')
        assert serving.file_turns.foreground(cfg, keys[0], embed=_embed) is None
        assert serving.file_turns.drain_pass(cfg, embed=_embed).end == 'index-fault'
        assert serving.file_turns.observe(cfg, keys[1], embed=_embed) == 'index-fault'
        assert serving.file_turns.request(cfg, 'lost events') == 'index-fault'
        for trigger in ('startup', 'timer'):
            assert serving.file_turns.check_workspace(cfg, trigger=trigger).end == 'index-fault'
        faults = [e['scope'] for e in events if e.get('reason') == 'index-fault']
        assert faults == ['*'] * 6
        assert (_stored_files(workspace), workspace.workspace()) == before
        with workspace.connect() as conn:
            assert not any(conn.execute('SELECT 1 FROM chunks WHERE source_path = ?', (key,)).fetchone()
                           for key in keys)


@pytest.mark.parametrize(('field', 'reason'), [
    ('passage_total_tokens', 'passage_geometry_drift'),
    ('embed_compat_contract', 'embedding_compatibility_drift'),
])
def test_only_compatible_generations_accept_edits_and_a_repair_clears_the_pause(tmp_path, field, reason):
    from daecore.config import load_config
    from daecore.corpus_pause import read_corpus_pause
    from daecore.retrieval.rebuild import rebuild_index
    from daecore.storage.index import metadata

    workspace = _Workspace(tmp_path, {'docs/seed.md': _NOTE})
    key = 'docs/seed.md'
    with ServingContext(workspace.config) as serving:
        assert serving.file_turns.observe(workspace.config, key, embed=_embed) == 'reused'
        original = workspace.row(key)
        with workspace.connect() as conn:
            metadata.set_meta(conn, field, 'incompatible')
            conn.commit()
        assert serving.file_turns.observe(workspace.config, key, embed=_embed) == 'contract'
        pause = read_corpus_pause(scope='*')
        assert (pause.reason, pause.required_action) == (reason, 'daecore refresh --all')
        assert workspace.row(key) == original
        result = rebuild_index(load_config(repo_root=workspace.root), load_registry(), cold=True)
        assert not result.get('publication_incomplete')
        assert read_corpus_pause(scope='*') is None
        workspace.write(key, _NOTE + b'after repair')
        assert serving.file_turns.observe(workspace.config, key, embed=_embed) == 'indexed'


@pytest.mark.parametrize('collect', [False, True], ids=['both-generations', 'idle-collection'])
def test_edit_marked_before_publication_takes_its_turn_on_the_new_generation(tmp_path, collect):
    from daecore.config import load_config
    from daecore.retrieval.rebuild import rebuild_index
    from daecore.storage.index.pointer import resolve_index_path
    from tests.indexing.test_ledger_candidate import _texts

    workspace = _Workspace(tmp_path, {'docs/seed.md': _NOTE})
    cfg = workspace.config
    key = 'docs/new.md'
    old = resolve_index_path(cfg.index_path)
    with ServingContext(cfg) as serving:
        workspace.write(key, _NOTE)
        mark = serving.file_turns.mark_edit(cfg, key)
        assert mark.action is None and workspace.row(key).pending == 'read'  # Queued in A, not read there.
        rebuild_index(load_config(repo_root=workspace.root), load_registry(), cold=True)
        new = resolve_index_path(cfg.index_path)
        assert new != old and _texts(new, key) and not _texts(old, key)
        if collect:
            # The idle dispatcher last opened A. Its payload root and descriptor must be reclaimable now.
            retention.prune_generations(cfg.index_path, keep=1)
            assert not old.exists()

        revised = _NOTE + b'\nThe replacement generation owns this edit.\n'
        workspace.write(key, revised)
        assert serving.file_turns.observe(cfg, key, marked=mark, embed=_embed) == 'indexed'
        row = workspace.row(key)
        assert (row.pending, row.stored_fingerprint) == (None, hashlib.sha256(revised).hexdigest())
        assert any('replacement generation' in text for text in _texts(new, key))
        if not collect:
            assert not _texts(old, key)

    if not collect:
        # Shutdown releases the last generation that actually applied a turn as well.
        rebuild_index(load_config(repo_root=workspace.root), load_registry(), cold=True)
        assert resolve_index_path(cfg.index_path) != new
        retention.prune_generations(cfg.index_path, keep=1)
        assert not new.exists()


def test_an_edit_is_durable_before_the_watchers_quiet_window_ends(tmp_path, monkeypatch):
    import os

    import watchdog.observers
    from watchdog.events import FileModifiedEvent
    from watchdog.observers.polling import PollingObserver

    from daecore.config import LiveReindexConfig
    from tests._helpers.watching import CorpusHarness
    from tests.indexing.test_sweep import _Embedder

    workspace = _Workspace(tmp_path, {'docs/seed.md': _NOTE})
    cfg = replace(workspace.config, live_reindex=LiveReindexConfig(quiet_window_ms=60000, max_wait_ms=60000))
    key = 'docs/seed.md'
    path = workspace.root / key
    original = workspace.row(key)
    stamp = path.stat()
    observers = []

    def observer():
        instance = PollingObserver(timeout=60)
        observers.append(instance)
        return instance

    monkeypatch.setattr(watchdog.observers, 'Observer', observer)
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    with ServingContext(cfg) as serving:
        serving.watchers.start_corpus()
        path.write_bytes(_NOTE[:-2] + b'x\n')
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        CorpusHarness(serving, workspace.root, observers).emit(FileModifiedEvent(str(path)))
        marked = workspace.row(key)
        assert marked.pending == 'read' and marked.stored_fingerprint == original.stored_fingerprint
        # A fresh service opens the index before the original queue can run or drain on shutdown.
        with ServingContext(cfg) as restarted:
            restarted.watchers.start_corpus()
        settled = workspace.row(key)
        assert settled.pending is None and settled.stored_fingerprint != original.stored_fingerprint


def test_live_drain_revisits_a_mark_behind_its_cursor_without_a_sweep(tmp_path):
    workspace, keys = _backlog(tmp_path, 34)
    config = workspace.config
    visited = []

    def again(key, action):
        visited.append(key)
        if key == keys[-1]:
            workspace.write(keys[0], b'# New text\n\nA file that changed again.')
            with workspace.connect() as conn:
                file_ledger.mark(conn, config.workspace_id, {keys[0]: 'read'}, _T0.isoformat())
                conn.commit()

    with ServingContext(config) as serving:
        result = serving.file_turns.drain_ready(config, embed=_embed, on_turn=again)
    assert result.end == 'empty'
    assert visited == [*keys, keys[0]]
    assert workspace.row(keys[0]).pending is None


def test_turning_discovery_off_holds_a_whole_workspace_loss_until_sync(tmp_path, monkeypatch):
    from argparse import Namespace

    from daecore.cli.commands.sync import cmd_sync
    from daecore.memory import native_import

    monkeypatch.setattr(native_import, 'discover_native_memory_sources', lambda **_kwargs: [])
    files = {f'docs/{n}.md': _NOTE for n in range(11)}
    workspace = _Workspace(tmp_path, files, stanza='')
    workspace.declare('[workspace."ws-a".discovery]\nenabled = false\n')
    with ServingContext(workspace.config) as serving:
        held = serving.file_turns.check_workspace(workspace.config, trigger='policy')
        assert held.end == 'held'
        assert set(_stored_files(workspace)) == set(files)
        before = pointer.generation_token(workspace.config.index_path)
        assert cmd_sync(Namespace(sync_mode='manual')) == 0
        assert pointer.generation_token(workspace.config.index_path) == before
        assert not _stored_files(workspace)


def test_sync_and_watched_edits_continue_while_a_nested_ignore_file_is_out_of_view(tmp_path, monkeypatch):
    from argparse import Namespace

    from daecore.cli.commands.sync import cmd_sync
    from daecore.memory import native_import
    from daecore.retrieval import embedders

    monkeypatch.setattr(native_import, 'discover_native_memory_sources', lambda **kwargs: [])
    monkeypatch.setattr(embedders, 'make_embedder', lambda **kwargs: _Embedder())
    hidden = 'private/old.md'
    workspace = _Workspace(tmp_path, {hidden: _NOTE, 'private/.gitignore': b'*.log\n', 'guide.md': _NOTE},
                           stanza=_DISCOVERY, git=True)
    before = workspace.row(hidden)
    workspace.write('private/.gitignore', b'old.md\n')
    workspace.write('guide.md', _NOTE + b'seen by sync')
    workspace.write('arrival.md', _NOTE + b'new file')
    with _unlistable(workspace, 'private'):
        # Sync reports incomplete coverage, but settles both visible files.
        assert cmd_sync(Namespace(sync_mode='manual')) != 0
        assert workspace.row('guide.md').stored_fingerprint == hashlib.sha256(_NOTE + b'seen by sync').hexdigest()
        assert workspace.row('arrival.md').verdict == 'indexed' and workspace.workspace().policy_owed is None
        with ServingContext(workspace.config) as serving:
            assert serving.file_turns.observe(workspace.config, hidden, embed=_embed) == 'survey'
            workspace.write('guide.md', _NOTE + b'watched edit')
            assert serving.file_turns.observe(workspace.config, 'guide.md', embed=_embed) == 'indexed'
        assert workspace.row(hidden) == before
    assert cmd_sync(Namespace(sync_mode='manual')) == 0
    assert workspace.row(hidden) is None


def test_a_reopened_turn_can_take_an_unrelated_file_beside_a_failed_declaration(tmp_path):
    key = 'notes/guide.md'
    work = _Workspace(tmp_path, {key: _NOTE, 'blind/seed.md': _NOTE}, stanza=_DISCOVERY)
    before = work.row(key)
    work.declare(_DECLARED.format(name='blind') + _DECLARED.format(name='notes') + _DISCOVERY)
    work.write(key, _NOTE + b'edited')
    with _unlistable(work, 'blind'):
        assert work.survey().files[key].source_name == 'notes'
        assert work.apply_policy(_T0).applied
        with ServingContext(work.config) as reopened:
            assert reopened.file_turns.observe(work.config, key, embed=_embed, now=_T0) == 'indexed'
        assert work.row(key).source_name == 'notes' and work.row(key).stored_fingerprint != before.stored_fingerprint


def test_a_settings_save_updates_membership_in_the_served_generation(tmp_path, monkeypatch):
    import json

    from daecore.config import authority_config_path, load_authority_document
    from daecore.server.config_observer import ConfigObserver
    from tests.indexing.test_sweep import _Embedder

    workspace = _Workspace(tmp_path, {'keep.md': _NOTE, 'hide.md': _NOTE}, stanza='')
    initial = pointer.generation_token(workspace.config.index_path)
    with ServingContext(workspace.config) as serving:
        monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
        observer = ConfigObserver(serving=serving, baseline_doc=load_authority_document(),
                                  apply_workspace_policy=serving.watchers.apply_workspace_policy,
                                  apply_all_workspace_policies=serving.watchers.apply_all_workspace_policies, synchronous=True)
        workspace.declare('[workspace."ws-a".ignore]\npatterns = ["hide.md"]\n')
        for _ in range(3):
            observer.poll()
        assert set(_stored_files(workspace)) == {'keep.md'}
        settings = authority_config_path()
        with settings.open('ab') as writer:
            writer.write(b'\n# A comment only.\n')
        for _ in range(3):
            observer.poll()
        events = [json.loads(line) for line in (settings.parent / 'reindex_events.jsonl').read_text().splitlines()]
        assert any(row['kind'] == 'config_rebuild_queued' and row['scope'] == 'ws-a' for row in events)
        assert events[-1]['kind'] == 'config_noop'
        assert pointer.generation_token(workspace.config.index_path) == initial


def test_file_turns_wait_while_another_writer_holds_the_generation(tmp_path):
    workspace, (first, second) = _backlog(tmp_path, 2)
    config = workspace.config
    before = _stored_files(workspace)

    with ServingContext(config) as serving:
        with lease.generation_lease(config.index_path):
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
                other_writer.enter_context(lease.generation_lease(config.index_path))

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
    from daecore.corpus_pause import read_corpus_pauses

    key = 'docs/a.md'
    workspace = _Workspace(tmp_path, {key: _NOTE})
    workspace.write(key, _NOTE + b'edit')
    assert key in workspace.sweep(_T0).due
    with ServingContext(workspace.config) as serving:
        turn = serving.file_turns.foreground
        with _locked('a.md'):
            assert turn(workspace.config, key, embed=_embed, now=_T0) == 'attempt'
        waiting = workspace.row(key)
        assert not read_corpus_pauses()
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
        with pytest.raises(lease.GenerationLeaseHeldError), lease.generation_lease(workspace.config.index_path):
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
            with lease.generation_lease(workspace.config.index_path), workspace.connect() as conn:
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


def _written_before(seconds: int = 60) -> int:
    """A modified time far enough back that reading the file sets no recheck mark."""
    return time.time_ns() - seconds * 1_000_000_000


def test_a_file_below_folders_named_in_other_scripts_is_indexed_by_discovery_on_every_route(tmp_path):
    from daecore.config import load_config
    from daecore.eligibility.path_verdict import decide_path
    from daecore.ignore_policy import WorkspaceIgnore
    from daecore.retrieval import embedders, rebuild

    key = 'Réunions/Ελληνικά/会议.md'
    # A declared source beside discovery: a name discovery once generated for such a folder made the loader refuse
    # the whole policy, so only the declared source was served.
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, key: _NOTE + b'meeting'},
                           stanza=_DECLARED.format(name='docs') + _DISCOVERY)
    row = workspace.row(key)
    assert (row.lane, row.source_name, row.verdict) == ('discovered', None, 'indexed')
    with workspace.connect() as conn:
        assert {tuple(found) for found in conn.execute(
            'SELECT DISTINCT source, origin FROM chunks WHERE source_path = ?', (key,))} == {('discovered', 'discovered')}

    workspace.write(key, _NOTE + b'meeting edited', mtime_ns=_written_before())
    with ServingContext(workspace.config) as serving:
        assert serving.file_turns.observe(workspace.config, key, embed=_embed) == 'indexed'
    assert workspace.row(key).stored_fingerprint == hashlib.sha256(_NOTE + b'meeting edited').hexdigest()

    workspace.write(key, _NOTE + b'meeting edited again', mtime_ns=_written_before())
    with mock.patch.object(embedders, 'make_embedder', return_value=_Embedder()):
        rebuild.rebuild_index(load_config(repo_root=workspace.root), load_registry(), workspace_id='ws-a')
    assert workspace.row(key).stored_fingerprint == hashlib.sha256(_NOTE + b'meeting edited again').hexdigest()

    policy = workspace.policy()
    verdict = decide_path(workspace.root, workspace.root / key, declarations=policy.sources, discovers=True,
                          ignore_rules=WorkspaceIgnore(workspace.root, policy.ignore_patterns))
    assert (verdict.lane, verdict.reason) == ('discovered', None)


@pytest.mark.parametrize('lane', ['declared', 'discovered'])
def test_a_one_file_edit_rewrites_its_own_row_and_nothing_else_the_workspace_holds(tmp_path, lane):
    from daecore.storage.index import metadata

    folder = 'docs' if lane == 'declared' else 'notes'
    files = {f'{folder}/{number}.md': _NOTE + f'note {number}'.encode() for number in range(5)}
    workspace = _Workspace(tmp_path, files, stanza=(_DECLARED.format(name='docs') if lane == 'declared' else '')
                           + _DISCOVERY)
    key = f'{folder}/2.md'
    assert workspace.row(key).lane == lane

    def state():
        with workspace.connect() as conn:
            return (file_ledger.read_files(conn, 'ws-a'), file_ledger.read_workspace(conn, 'ws-a'),
                    int(metadata.get_meta(conn, 'search_revision') or 0))

    rows, record, revision = state()
    # Log every ledger write, so a rewrite that leaves a row's values unchanged still shows.
    triggers = [f"CREATE TRIGGER logged_{table}_{event.lower()} AFTER {event} ON {table} "
                f"BEGIN INSERT INTO ledger_writes VALUES ('{table}', {row}.{column}); END;"
                for table, column in (('ledger_files', 'source_path'), ('ledger_workspaces', 'workspace_id'))
                for event, row in (('INSERT', 'NEW'), ('UPDATE', 'OLD'), ('DELETE', 'OLD'))]
    with workspace.connect() as conn:
        conn.executescript('CREATE TABLE ledger_writes (target TEXT, key TEXT);' + ''.join(triggers))
    workspace.write(key, _NOTE + b'note 2 edited', mtime_ns=_written_before())
    with ServingContext(workspace.config) as serving:
        assert serving.file_turns.observe(workspace.config, key, embed=_embed) == 'indexed'
    after, record_after, revision_after = state()

    # No membership, walk record or freshness list of the workspace is written for one file, nor any other row.
    with workspace.connect() as conn:
        assert {tuple(write) for write in conn.execute('SELECT target, key FROM ledger_writes')} == {
            ('ledger_files', key)}
    assert {path for path in rows.keys() | after.keys() if rows.get(path) != after.get(path)} == {key}
    assert after[key].stored_fingerprint == hashlib.sha256(_NOTE + b'note 2 edited').hexdigest()
    assert record_after == record
    assert revision_after > revision


def test_a_delete_hint_for_a_file_recreated_before_its_turn_reads_the_new_file(tmp_path):
    from daecore.retrieval.file_turns import MarkedEdit

    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b'})
    key = 'docs/b.md'
    (workspace.root / key).unlink()
    with ServingContext(workspace.config) as serving:
        # The watcher records the deletion's key at once; the file's turn comes after the quiet window.
        marked = serving.file_turns.mark_edit(workspace.config, key)
        assert isinstance(marked, MarkedEdit)
        workspace.write(key, _NOTE + b'b written again', mtime_ns=_written_before())
        assert serving.file_turns.observe(workspace.config, key, embed=_embed, marked=marked) == 'indexed'
    row = workspace.row(key)
    assert (row.stored_fingerprint, row.pending) == (hashlib.sha256(_NOTE + b'b written again').hexdigest(), None)
