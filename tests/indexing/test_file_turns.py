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
from daecore.storage.index import connections, file_ledger, generations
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


def test_folder_moves_before_one_tick_request_one_whole_workspace_comparison(tmp_path, monkeypatch):
    from watchdog.events import DirMovedEvent
    from watchdog.observers.api import BaseObserver, EventEmitter

    from daecore import file_watch

    class ManualEmitter(EventEmitter):
        def queue_events(self, timeout):
            self.stopped_event.wait()

    observer = BaseObserver(ManualEmitter)
    schedule = mock.Mock(wraps=observer.schedule)
    monkeypatch.setattr(observer, 'schedule', schedule)
    monkeypatch.setattr(file_watch, 'create_observer', lambda on_lost=None: observer)
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    files = {f'old-{i}/a.md': _NOTE for i in range(20)}
    work = _Workspace(tmp_path, {**files, 'anchor.md': _NOTE}, git=True, stanza=_DISCOVERY)
    with ServingContext(work.config) as serving:
        watchers = serving.watchers
        watchers.start_corpus()
        handler = schedule.call_args.args[0]
        assert watchers.reconcile_documents('startup') == {'ws-a': 'complete'}
        first = work.workspace()
        for i in range(20):
            old, new = work.root / f'old-{i}', work.root / f'new-{i}'
            old.rename(new)
            handler.dispatch(DirMovedEvent(str(old), str(new)))
        batch = work.workspace()
        assert batch.sweep_requested == first.sweep_requested + 40
        assert batch.sweep_covered == first.sweep_covered
        # Only a whole-workspace comparison can find this file. It received no event.
        work.write('unrelated/new.md', _NOTE)
        assert watchers.reconcile_documents('timer') == {'ws-a': 'complete'}
        after = work.workspace()
        assert after.sweep_covered == batch.sweep_requested
        assert after.membership_epoch == first.membership_epoch + 1
        rows = _stored_files(work)
        assert set(rows) == {'anchor.md', 'unrelated/new.md', *(f'new-{i}/a.md' for i in range(20))}
        assert all(row.verdict == 'indexed' and row.pending is None for row in rows.values())
        assert watchers.reconcile_documents('timer') == {'ws-a': 'complete'}
        assert work.workspace().membership_epoch == after.membership_epoch


def test_only_folders_a_walk_can_enter_request_a_comparison(tmp_path, monkeypatch):
    import json

    from watchdog.events import DirCreatedEvent, DirDeletedEvent, DirMovedEvent
    from watchdog.observers.api import BaseObserver, EventEmitter

    from daecore import file_watch
    from daecore.observability import query_log

    class ManualEmitter(EventEmitter):
        def queue_events(self, timeout):
            self.stopped_event.wait()

    observer = BaseObserver(ManualEmitter)
    schedule = mock.Mock(wraps=observer.schedule)
    monkeypatch.setattr(observer, 'schedule', schedule)
    monkeypatch.setattr(file_watch, 'create_observer', lambda on_lost=None: observer)
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    reports = '[[workspace."ws-a".sources]]\nname = "reports"\npath = "build/reports"\nfiles = ["*"]\n'
    work = _Workspace(tmp_path, {'anchor.md': _NOTE, '.gitignore': b'/build/\n'}, git=True,
                      stanza=_DISCOVERY + reports)
    build = work.root / 'build'
    with ServingContext(work.config) as serving:
        watchers = serving.watchers
        watchers.start_corpus()
        handler = schedule.call_args.args[0]
        assert watchers.reconcile_documents('startup') == {'ws-a': 'complete'}
        first = work.workspace().sweep_requested
        # Build output the ignore file excludes, and the repository's own folder: nothing below them is taken.
        for event in (DirCreatedEvent(str(build / 'out')), DirDeletedEvent(str(build / 'out')),
                      DirMovedEvent(str(build / 'a'), str(build / 'b')),
                      DirCreatedEvent(str(work.root / '.git' / 'objects' / 'ab'))):
            handler.dispatch(event)
        assert work.workspace().sweep_requested == first
        # A declaration selects below `build` and inside `build/reports`, and a move can leave the ignored folder.
        for event in (DirCreatedEvent(str(build / 'reports' / 'q1')), DirCreatedEvent(str(build)),
                      DirMovedEvent(str(build / 'c'), str(work.root / 'docs')),
                      DirDeletedEvent(str(work.root / 'notes'))):
            handler.dispatch(event)
        assert work.workspace().sweep_requested == first + 4
        # A rescan the index cannot record yet names what asked for it.
        monkeypatch.setattr(serving.file_turns, 'request', lambda _config, _reason: 'deferred')
        handler.dispatch(DirDeletedEvent(str(work.root / 'notes')))
        handed = []
        watchers.reconcile_corpus(on_available=handed.append)
        assert handed == ['ws-a']
        events = query_log.reindex_log_path()
        queued = [row for line in events.read_text(encoding='utf-8').splitlines()
                  if (row := json.loads(line))['kind'] == 'config_rebuild_queued']
        assert queued[-1]['trigger'] == 'folder-changed'


def test_a_folder_the_index_still_holds_is_compared_until_a_walk_applies_its_new_rules(tmp_path, monkeypatch):
    from watchdog.events import DirCreatedEvent, FileCreatedEvent
    from watchdog.observers.api import BaseObserver, EventEmitter

    from daecore import file_watch

    class ManualEmitter(EventEmitter):
        def queue_events(self, timeout):
            self.stopped_event.wait()

    observer = BaseObserver(ManualEmitter)
    schedule = mock.Mock(wraps=observer.schedule)
    monkeypatch.setattr(observer, 'schedule', schedule)
    monkeypatch.setattr(file_watch, 'create_observer', lambda on_lost=None: observer)
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    work = _Workspace(tmp_path, {'anchor.md': _NOTE, 'notes/guide.md': _NOTE}, git=True, stanza=_DISCOVERY)
    with ServingContext(work.config) as serving:
        watchers = serving.watchers
        watchers.start_corpus()
        handler = schedule.call_args.args[0]
        assert watchers.reconcile_documents('startup') == {'ws-a': 'complete'}
        assert 'notes/guide.md' in _stored_files(work)
        # A new ignore line covers a folder the index holds, and no event reports it. A folder change
        # elsewhere makes the watcher read its rules again.
        work.write('.gitignore', b'notes/\n')
        first = work.workspace().sweep_requested
        for folder in ('docs', 'notes/drafts', 'notes/later'):
            handler.dispatch(DirCreatedEvent(str(work.root / folder)))
        # One comparison applies the new rules to every folder, so a second such folder adds nothing.
        assert work.workspace().sweep_requested == first + 2
        assert watchers.reconcile_documents('timer') == {'ws-a': 'complete'}
        assert 'notes/guide.md' not in _stored_files(work)
        # The index now agrees with the rules, at once: a new note in that folder waits for no turn.
        waiting = watchers.snapshot()['corpus']['queue_depth']
        handler.dispatch(FileCreatedEvent(str(work.write('notes/new.md', _NOTE))))
        assert watchers.snapshot()['corpus']['queue_depth'] == waiting


# A walk reads the nested ignore file when it decides a note beside it, or the output folder itself.
@pytest.mark.parametrize('walked', ['sub/readme.md', 'sub/target/old.txt'], ids=['note-beside', 'output-present'])
def test_build_output_a_nested_ignore_file_excludes_asks_for_nothing(tmp_path, monkeypatch, walked):
    from watchdog.events import DirCreatedEvent, FileCreatedEvent
    from watchdog.observers.api import BaseObserver, EventEmitter

    from daecore import file_watch

    class ManualEmitter(EventEmitter):
        def queue_events(self, timeout):
            self.stopped_event.wait()

    observer = BaseObserver(ManualEmitter)
    schedule = mock.Mock(wraps=observer.schedule)
    monkeypatch.setattr(observer, 'schedule', schedule)
    monkeypatch.setattr(file_watch, 'create_observer', lambda on_lost=None: observer)
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    work = _Workspace(tmp_path, {'anchor.md': _NOTE, 'sub/.gitignore': b'/target/\n', walked: _NOTE}, git=True,
                      stanza=_DISCOVERY)
    with ServingContext(work.config) as serving:
        watchers = serving.watchers
        watchers.start_corpus()
        handler = schedule.call_args.args[0]
        assert watchers.reconcile_documents('startup') == {'ws-a': 'complete'}
        before = (watchers.snapshot()['corpus']['queue_depth'], work.workspace().sweep_requested)
        for key in ('sub/target/out/a.md', 'sub/target/b.md'):
            handler.dispatch(FileCreatedEvent(str(work.write(key, _NOTE))))
        handler.dispatch(DirCreatedEvent(str(work.root / 'sub' / 'target' / 'release')))
        assert (watchers.snapshot()['corpus']['queue_depth'], work.workspace().sweep_requested) == before


def test_a_file_whose_removal_a_guard_holds_still_waits_for_its_turn(tmp_path, monkeypatch):
    from watchdog.events import FileModifiedEvent
    from watchdog.observers.api import BaseObserver, EventEmitter

    from daecore import file_watch

    class ManualEmitter(EventEmitter):
        def queue_events(self, timeout):
            self.stopped_event.wait()

    observer = BaseObserver(ManualEmitter)
    schedule = mock.Mock(wraps=observer.schedule)
    monkeypatch.setattr(observer, 'schedule', schedule)
    monkeypatch.setattr(file_watch, 'create_observer', lambda on_lost=None: observer)
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    notes = {f'notes/{i:02}.md': _NOTE + bytes([65 + i]) for i in range(12)}
    work = _Workspace(tmp_path, notes, git=True, stanza=_DISCOVERY)
    with ServingContext(work.config) as serving:
        watchers = serving.watchers
        watchers.start_corpus()
        handler = schedule.call_args.args[0]
        assert watchers.reconcile_documents('startup') == {'ws-a': 'complete'}
        # The new line would remove every file at once: the walk records it, and a guard holds the removals.
        work.write('.gitignore', b'notes/\n')
        handler.dispatch(FileModifiedEvent(str(work.root / '.gitignore')))
        assert watchers.reconcile_documents('timer') == {'ws-a': 'held'}
        assert {row.pending for row in _stored_files(work).values()} == {'held'}
        # The index still holds the file the rule excludes, so its edit is not skipped.
        before = watchers.snapshot()['corpus']['queue_depth']
        handler.dispatch(FileModifiedEvent(str(work.write('notes/00.md', _NOTE))))
        assert watchers.snapshot()['corpus']['queue_depth'] == before + 1


@pytest.mark.parametrize('changed', [False, True], ids=['rules-walked', 'rules-changed'])
def test_a_burst_into_an_ignored_folder_asks_the_index_once(tmp_path, monkeypatch, changed):
    from watchdog.events import DirCreatedEvent
    from watchdog.observers.api import BaseObserver, EventEmitter

    from daecore import file_watch
    from daecore.retrieval import applied_rules
    from daecore.server.watch import relevance

    class ManualEmitter(EventEmitter):
        def queue_events(self, timeout):
            self.stopped_event.wait()

    observer = BaseObserver(ManualEmitter)
    schedule = mock.Mock(wraps=observer.schedule)
    monkeypatch.setattr(observer, 'schedule', schedule)
    monkeypatch.setattr(file_watch, 'create_observer', lambda on_lost=None: observer)
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    asked, walked_under = [], applied_rules.index_walked_under
    monkeypatch.setattr(applied_rules, 'index_walked_under', lambda config, files: asked.append(1) or walked_under(config, files))
    compared, matters = [], relevance.folder_event_matters
    monkeypatch.setattr(relevance, 'folder_event_matters',
                        lambda config, folder: (result := matters(config, folder)) and compared.append(folder) or result)
    work = _Workspace(tmp_path, {'anchor.md': _NOTE, '.gitignore': b'/build/\n'}, git=True, stanza=_DISCOVERY)
    with ServingContext(work.config) as serving:
        watchers = serving.watchers
        watchers.start_corpus()
        handler = schedule.call_args.args[0]
        assert watchers.reconcile_documents('startup') == {'ws-a': 'complete'}
        folder = 'build'
        if changed:
            # A new line no walk has applied, read since by the watcher.
            work.write('.gitignore', b'/build/\n/out/\n')
            relevance.forget_ignore_rules(work.root)
            folder = 'out'
        asked.clear()
        for i in range(20):
            handler.dispatch(DirCreatedEvent(str(work.root / folder / f'run-{i}')))
        # Under walked rules every one is skipped. Under changed rules one asks for a comparison, which applies them
        # to every folder. Either way the index is asked once, not once per folder.
        assert (len(compared), len(asked)) == ((1, 1) if changed else (0, 1))


def test_only_files_a_walk_can_take_wait_for_their_turn(tmp_path, monkeypatch):
    from watchdog.events import FileCreatedEvent, FileDeletedEvent
    from watchdog.observers.api import BaseObserver, EventEmitter

    from daecore import file_watch

    class ManualEmitter(EventEmitter):
        def queue_events(self, timeout):
            self.stopped_event.wait()

    observer = BaseObserver(ManualEmitter)
    schedule = mock.Mock(wraps=observer.schedule)
    monkeypatch.setattr(observer, 'schedule', schedule)
    monkeypatch.setattr(file_watch, 'create_observer', lambda on_lost=None: observer)
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    reports = '[[workspace."ws-a".sources]]\nname = "reports"\npath = "build/reports"\nfiles = ["*"]\n'
    work = _Workspace(tmp_path, {'anchor.md': _NOTE, '.gitignore': b'/build/\nsecret.md\n'}, git=True,
                      stanza=_DISCOVERY + reports)
    with ServingContext(work.config) as serving:
        watchers = serving.watchers
        watchers.start_corpus()
        handler = schedule.call_args.args[0]
        assert watchers.reconcile_documents('startup') == {'ws-a': 'complete'}

        def waiting():
            return watchers.snapshot()['corpus']['queue_depth']

        before = waiting()
        # Build output the ignore file excludes, a file it names and a note in `.git`: no walk takes them.
        unread = [work.write(key, _NOTE) for key in ('build/out/readme.md', 'secret.md', '.git/notes.md')]
        for path in unread:
            handler.dispatch(FileCreatedEvent(str(path)))
        handler.dispatch(FileDeletedEvent(str(work.root / 'build' / 'out' / 'gone.txt')))
        assert waiting() == before
        # A declared file inside the ignored folder and an ordinary note still wait for their turn.
        for key in ('build/reports/q1.md', 'docs/new.md'):
            handler.dispatch(FileCreatedEvent(str(work.write(key, _NOTE))))
        assert waiting() == before + 2


def test_a_loss_report_makes_events_read_the_ignore_rules_again(tmp_path, monkeypatch):
    from watchdog.events import FileCreatedEvent
    from watchdog.observers.api import BaseObserver, EventEmitter

    from daecore import file_watch

    class ManualEmitter(EventEmitter):
        def queue_events(self, timeout):
            self.stopped_event.wait()

    observer, lost = BaseObserver(ManualEmitter), []
    schedule = mock.Mock(wraps=observer.schedule)
    monkeypatch.setattr(observer, 'schedule', schedule)
    monkeypatch.setattr(file_watch, 'create_observer', lambda on_lost=None: lost.append(on_lost) or observer)
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    # A note beside the ignore file, so the first walk reads that file and the index records its rules.
    work = _Workspace(tmp_path, {'anchor.md': _NOTE, 'docs/a.md': _NOTE, 'docs/.gitignore': b'b.md\n'}, git=True,
                      stanza=_DISCOVERY)
    with ServingContext(work.config) as serving:
        watchers = serving.watchers
        watchers.start_corpus()
        handler = schedule.call_args.args[0]
        assert watchers.reconcile_documents('startup') == {'ws-a': 'complete'}

        def waiting():
            return watchers.snapshot()['corpus']['queue_depth']

        def created():
            handler.dispatch(FileCreatedEvent(str(work.write('docs/b.md', _NOTE))))
            return waiting()

        before = waiting()
        assert created() == before
        # The ignore file goes, but its event is among those the system dropped.
        (work.root / 'docs' / '.gitignore').unlink()
        assert created() == before
        lost[0](str(work.root))
        assert created() == before + 1


@pytest.mark.parametrize('route', ['watcher', 'delete-create', 'sync', 'marked-then-sync'])
@pytest.mark.parametrize('lane', ['declared', 'discovered'])
@pytest.mark.parametrize(('old_name', 'new_name'), [('guide.md', 'Guide.md'), ('Guide.md', 'guide.md')])
def test_a_case_only_rename_moves_the_searchable_file_and_reuses_its_text(
        tmp_path, monkeypatch, route, lane, old_name, new_name):
    from argparse import Namespace

    import watchdog.observers
    from watchdog.events import FileCreatedEvent, FileDeletedEvent, FileMovedEvent
    from watchdog.observers.polling import PollingObserver

    from daecore.cli.commands.sync import cmd_sync
    from daecore.config import LiveReindexConfig
    from daecore.memory import native_import
    from daecore.retrieval import embedders
    from tests._helpers.watching import CorpusHarness

    old_key, new_key = f'docs/{old_name}', f'docs/{new_name}'
    stanza = (_DECLARED.format(name='docs') if lane == 'declared' else '') + _DISCOVERY
    workspace = _Workspace(tmp_path, {old_key: _NOTE}, stanza=stanza)
    owner = 'docs' if lane == 'declared' else None
    assert (workspace.row(old_key).verdict, workspace.row(old_key).source_name) == ('indexed', owner)
    old, new = workspace.root / old_key, workspace.root / new_key

    def searchable():
        with workspace.connect() as conn:
            return [tuple(row) for row in conn.execute(
                'SELECT c.source_path, v.embedding_ref FROM chunks c LEFT JOIN chunk_search_atoms a ON a.chunk_id = c.id '
                'LEFT JOIN vec_chunks v ON v.rowid = a.atom_id WHERE c.workspace_id = ? ORDER BY c.content_ref',
                ('ws-a',))]

    before = searchable()
    assert before and all(key == old_key and vector is not None for key, vector in before)
    embedded = []

    class CountingEmbedder(_Embedder):
        def embed(self, texts, **kwargs):
            embedded.extend(texts)
            return super().embed(texts, **kwargs)

    model = CountingEmbedder()
    monkeypatch.setattr(embedders, 'make_embedder', lambda **kwargs: model)
    if route in {'watcher', 'delete-create'}:
        observers = []

        def observer():
            observers.append(PollingObserver(timeout=60))
            return observers[-1]

        monkeypatch.setattr(watchdog.observers, 'Observer', observer)
        monkeypatch.setattr(ServingContext, 'delta_embedder', model)
        config = replace(workspace.config, live_reindex=LiveReindexConfig(quiet_window_ms=60000, max_wait_ms=60000))
        with ServingContext(config) as serving:
            serving.watchers.start_corpus()
            old.rename(new)
            watcher = CorpusHarness(serving, workspace.root, observers)
            if route == 'watcher':
                watcher.emit(FileMovedEvent(str(old), str(new)))
            else:
                watcher.emit(FileDeletedEvent(str(old)), FileCreatedEvent(str(new)))
        # Closing drains the event queue, including any survey the events requested.
    else:
        monkeypatch.setattr(native_import, 'discover_native_memory_sources', lambda **kwargs: [])
        if route == 'marked-then-sync':
            # A delivered edit can already be marked when the case-only move goes unreported.
            with ServingContext(workspace.config) as serving:
                marked = serving.file_turns.mark_edit(workspace.config, old_key)
                old.rename(new)
                serving.file_turns.observe(workspace.config, old_key, marked=marked, embed=model.embed)
        else:
            old.rename(new)
        assert cmd_sync(Namespace(sync_mode='manual')) == 0

    assert [path.name for path in new.parent.iterdir()] == [new_name]
    assert set(_stored_files(workspace)) == {new_key}
    row = workspace.row(new_key)
    assert (row.lane, row.source_name, row.pending) == (lane, owner, None)
    assert searchable() == [(new_key, vector) for _, vector in before]
    assert embedded == []
    look = workspace.sweep(_T0)
    assert look.complete and not look.due and not look.held


def test_an_index_fault_precedes_each_served_document_write(tmp_path, monkeypatch):
    from daecore.server.watch import event_log

    events = []
    monkeypatch.setattr(event_log, "append_reindex_event", events.append)
    workspace, keys = _backlog(tmp_path, 2)
    cfg = workspace.config
    before = _stored_files(workspace), workspace.workspace()
    with ServingContext(cfg) as serving:
        serving.readiness.record_index_fault(generations.generation_token(cfg.index_path), 'damaged index')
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
        assert mark.action == 'survey'  # A has never selected this declared member.
        rebuild_index(load_config(repo_root=workspace.root), load_registry(), cold=True)
        new = resolve_index_path(cfg.index_path)
        assert new != old and _texts(new, key) and not _texts(old, key)
        if collect:
            # The idle dispatcher last opened A. Its payload root and descriptor must be reclaimable now.
            generations.prune_generations(cfg.index_path, keep=1)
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
        generations.prune_generations(cfg.index_path, keep=1)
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


def _hold_generation(base, channel):
    with channel, generations.generation_lease(base):
        channel.send('held')
        assert channel.recv() == 'release'


@pytest.mark.parametrize('due', [False, True])
def test_startup_retries_an_unreadable_file_only_after_its_deadline(tmp_path, monkeypatch, due):
    from datetime import UTC, datetime

    import watchdog.observers
    from watchdog.observers.polling import PollingObserver

    from tests.indexing.test_sweep import _Embedder

    key = 'docs/guide.md'
    workspace = _Workspace(tmp_path, {key: _NOTE})
    workspace.write(key, _NOTE + b'text saved while the reader could not open the file')
    attempt_at = datetime.now(UTC) - (timedelta(days=1) if due else timedelta())
    with _locked('guide.md'):
        assert workspace.settle(attempt_at) == {key: 'attempt'}
    failed = workspace.row(key)
    assert failed.attempt_cause and failed.next_attempt_at

    monkeypatch.setattr(watchdog.observers, 'Observer', lambda: PollingObserver(timeout=60))
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    with _opens() as opened, ServingContext(workspace.config) as serving:
        serving.watchers.start_corpus()
    row = workspace.row(key)
    assert ('guide.md' in opened) is due
    if due:
        assert row.verdict == 'indexed' and row.attempt_cause is None
        assert row.stored_fingerprint != failed.stored_fingerprint
    else:
        assert (row.attempt_count, row.next_attempt_at) == (failed.attempt_count, failed.next_attempt_at)


def test_startup_keeps_byte_specific_parser_refusals_until_the_input_changes(tmp_path, monkeypatch):
    import watchdog.observers
    from watchdog.observers.polling import PollingObserver

    from daecore import input_budget

    monkeypatch.setattr(input_budget, 'JSON_MAX_INPUT_BYTES', 16)
    bad, large = 'docs/bad.json', 'docs/large.json'
    workspace = _Workspace(tmp_path, {bad: b'{not-json', large: b'{"long": "a value too big"}'})
    for key, reason in ((bad, 'malformed'), (large, 'file_limit')):
        row = workspace.row(key)
        assert row.verdict == 'left_out' and row.reason == reason and row.next_attempt_at is None
    monkeypatch.setattr(watchdog.observers, 'Observer', lambda: PollingObserver(timeout=60))
    with _opens() as opened, ServingContext(workspace.config) as serving:
        serving.watchers.start_corpus()
    assert set(opened).isdisjoint({'bad.json', 'large.json'})


def test_startup_settles_an_edit_that_could_not_be_marked_before_shutdown(tmp_path, monkeypatch):
    import hashlib
    import multiprocessing

    import watchdog.observers
    from watchdog.events import FileModifiedEvent
    from watchdog.observers.polling import PollingObserver

    from tests._helpers.watching import CorpusHarness
    from tests.indexing.test_sweep import _Embedder

    workspace = _Workspace(tmp_path, {'docs/seed.md': _NOTE})
    key = 'docs/seed.md'
    new_text = _NOTE + b'a change the startup walk can see'
    observers = []

    def observer():
        observers.append(PollingObserver(timeout=60))
        return observers[-1]

    monkeypatch.setattr(watchdog.observers, 'Observer', observer)
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    ctx = multiprocessing.get_context('spawn')
    parent, child = ctx.Pipe()
    holder = ctx.Process(target=_hold_generation, args=(workspace.config.index_path, child))
    try:
        with ServingContext(workspace.config) as serving:
            serving.watchers.start_corpus()
            before = workspace.row(key)
            holder.start()
            child.close()
            assert parent.poll(30) and parent.recv() == 'held'
            workspace.write(key, new_text)
            CorpusHarness(serving, workspace.root, observers).emit(FileModifiedEvent(str(workspace.root / key)))
        assert workspace.row(key) == before
    finally:
        if holder.pid is not None:
            parent.send('release')
            holder.join(30)
            assert holder.exitcode == 0
        parent.close()
        child.close()
    with ServingContext(workspace.config) as restarted:
        restarted.watchers.start_corpus()
    after = workspace.row(key)
    assert after.mark_count > before.mark_count
    assert (after.pending, after.verdict, after.stored_fingerprint) == (
        None, 'indexed', hashlib.sha256(new_text).hexdigest())


def test_the_live_observers_loss_wakes_a_sweep_before_its_deadline(tmp_path, monkeypatch):
    from watchdog.observers.polling import PollingObserver

    from daecore import file_watch
    from tests.indexing.test_sweep import _Embedder

    workspace = _Workspace(tmp_path, {'docs/seed.md': _NOTE})
    callbacks = []

    def observer(on_lost=None):
        callbacks.append(on_lost)
        return PollingObserver(timeout=60)

    monkeypatch.setattr(file_watch, 'create_observer', observer)
    with ServingContext(workspace.config) as serving:
        monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
        serving.watchers.start_corpus()
        before = workspace.workspace()
        workspace.write('docs/later.md', _NOTE)
        callbacks[0](workspace.root)
        assert workspace.workspace().sweep_requested == before.sweep_requested + 1
        assert serving.watchers.reconcile_documents('timer') == {'ws-a': 'complete'}
        assert workspace.row('docs/later.md').verdict == 'indexed'
        after = workspace.workspace()
        assert after.sweep_covered == after.sweep_requested


def test_a_watched_catch_up_hears_the_look_the_comparison_and_every_read(tmp_path):
    # The daemon's in-place catch-up reports what a terminal's live row would show, so status can name it.
    from daecore.retrieval.ledger_comparison import SettleWatch

    workspace, keys = _backlog(tmp_path, 5)
    workspace.write('docs/later.md', _NOTE + b'later')
    heard = {'found': [], 'compared': [], 'reads': [], 'turns': [], 'turned': []}

    class Recorder(SettleWatch):
        def found(self, path):
            heard['found'].append(path)

        def compare(self, done, total, key):
            heard['compared'].append((done, total, key))

        def reads(self, total):
            heard['reads'].append(total)

        def turn(self, key):
            heard['turns'].append(key)

        def turned(self, key, outcome):
            heard['turned'].append((key, outcome))

    with ServingContext(workspace.config) as serving:
        watch = Recorder()
        serving.file_turns.check_workspace(workspace.config, trigger='policy', watch=watch)
        serving.file_turns.drain_ready(workspace.config, embed=_embed, watch=watch)

    files = {'docs/seed.md', 'docs/later.md', *keys}
    assert {path.rsplit('/docs/', 1)[-1] for path in heard['found']} == {key.removeprefix('docs/') for key in files}
    done, total, _key = heard['compared'][-1]
    assert done == total == len(files)
    assert heard['reads'][0] == len(heard['turns']) == len(set(keys) | {'docs/later.md'})
    assert [key for key, _outcome in heard['turned']] == heard['turns']
    assert {outcome for _key, outcome in heard['turned']} == {'indexed'}


def test_a_policy_catch_up_reports_its_workspace_without_writing_a_result_line(tmp_path, monkeypatch, capsys):
    import sys

    from daecore import term
    from daecore.server.watch.corpus_mutation import CorpusMutation
    from tests.indexing.test_sweep import _Embedder

    workspace, _keys = _backlog(tmp_path, 3)
    watches = []
    reconcile = CorpusMutation.reconcile

    def watched(self, config, **kwargs):
        watches.append(kwargs.get('watch'))
        return reconcile(self, config, **kwargs)

    monkeypatch.setattr(CorpusMutation, 'reconcile', watched)
    with ServingContext(workspace.config) as serving:
        monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
        serving.watchers.apply_all_workspace_policies()

    (watch,) = [watch for watch in watches if watch is not None]  # other reconciles are not catch-ups
    name = load_registry().get(workspace.config.workspace_id).display_name
    assert watch.heading == (name, None)  # one workspace needs no position
    assert watch.result() == f'4 files {term.glyph("·", sys.stderr)} 3 new'  # the seed was indexed already
    assert 'workspace 1 of 1' not in capsys.readouterr().err  # the service writes no result line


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
        before = generations.generation_token(workspace.config.index_path)
        assert cmd_sync(Namespace(sync_mode='manual')) == 0
        assert generations.generation_token(workspace.config.index_path) == before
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
    initial = generations.generation_token(workspace.config.index_path)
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
        assert generations.generation_token(workspace.config.index_path) == initial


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
