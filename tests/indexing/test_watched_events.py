"""Which file and folder events earn a turn or a comparison of the workspace, and which cost nothing."""
from __future__ import annotations

from unittest import mock

import pytest

from daecore.server.lifecycle import ServingContext
from daecore.storage.index import file_ledger
from tests.indexing.test_sweep import (
    _DISCOVERY,
    _NOTE,
    _Embedder,
    _Workspace,
)

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def _stored_files(workspace):
    with workspace.connect() as conn:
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
