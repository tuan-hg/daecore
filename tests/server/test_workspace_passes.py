"""A pass over the watched workspaces gives each one a turn, unless sync is off or other work holds Daecore."""
from __future__ import annotations

import json
from contextlib import contextmanager
from threading import Event

import pytest
from watchdog.events import FileModifiedEvent

from daecore.daemon import quiescence, sync_policy
from daecore.retrieval.file_turns import FileTurnDispatcher, Walked, WalkResult
from daecore.workspace.identity import root_key
from tests._helpers.two_workspaces import change_entry, two_workspace_service


@pytest.fixture
def service(tmp_path, monkeypatch):
    with two_workspace_service(tmp_path, monkeypatch) as service:
        service.watchers.start_corpus()
        yield service


@pytest.fixture
def compared(service, monkeypatch):
    """The workspaces compared, in order."""
    seen = []

    def walk(_turns, config, **_options):
        seen.append(config.workspace_id)
        return WalkResult(Walked.COMPLETE)

    monkeypatch.setattr(FileTurnDispatcher, 'check_workspace', walk)
    return seen


def test_a_pass_covers_every_watched_workspace_or_only_the_folders_asked_for(service, compared):
    assert service.watchers.reconcile_documents('startup') == {'ws-a': Walked.COMPLETE, 'ws-b': Walked.COMPLETE}
    compared.clear()
    asked = {root_key(service.folders['ws-b'])}
    assert service.watchers.reconcile_documents('startup', roots=asked) == {'ws-b': Walked.COMPLETE}
    assert compared == ['ws-b']


@pytest.mark.parametrize('held_by', ['sync is off', 'an unreadable setting', 'other work'])
def test_no_workspace_is_compared_while_sync_is_off_or_other_work_holds_daecore(service, compared, monkeypatch, held_by):
    def unreadable():
        raise sync_policy.SyncPolicyError('the setting cannot be read')

    @contextmanager
    def refused(*_args, **_options):
        yield False

    if held_by == 'sync is off':
        service.automatic = False
    elif held_by == 'an unreadable setting':
        monkeypatch.setattr(sync_policy, 'read_sync_policy', unreadable)
    else:
        monkeypatch.setattr(quiescence, 'background_mutation_unit', refused)
    ends = service.watchers.reconcile_documents('startup')
    assert (ends, compared) == ({'ws-a': Walked.DEFERRED, 'ws-b': Walked.DEFERRED}, [])


def test_a_read_made_before_the_comparison_starts_a_new_run_and_counts_in_the_log(tmp_path, monkeypatch):
    from daecore.observability.query_log import reindex_log_path
    from daecore.retrieval.file_ingest import FileRun

    renewed = []
    monkeypatch.setattr(FileTurnDispatcher, 'read_before_survey', lambda *_args, **_options: 'attempt')
    monkeypatch.setattr(FileRun, 'next_pass', lambda run: renewed.append(run.workspace_id))
    with two_workspace_service(tmp_path, monkeypatch) as service:
        service.watchers.reconcile_documents('startup')
    sweeps = [row for row in map(json.loads, reindex_log_path().read_text(encoding='utf-8').splitlines())
              if row['kind'] == 'watcher_sweep']
    assert renewed == ['ws-a', 'ws-b']
    assert [row['replay_count'] for row in sweeps] == [1, 1]


def test_a_startup_look_that_finds_nothing_changed_is_logged_and_a_later_one_is_not(tmp_path, monkeypatch):
    from daecore.observability.query_log import reindex_log_path

    monkeypatch.setattr(FileTurnDispatcher, 'settled', lambda *_args: None)
    with two_workspace_service(tmp_path, monkeypatch) as service:
        monkeypatch.setattr(FileTurnDispatcher, 'check_workspace', lambda *_args, **_options: WalkResult(Walked.CURRENT))
        for trigger in ('startup', 'timer'):
            assert service.watchers.reconcile_documents(trigger) == {'ws-a': Walked.COMPLETE, 'ws-b': Walked.COMPLETE}
    sweeps = [row for row in map(json.loads, reindex_log_path().read_text(encoding='utf-8').splitlines())
              if row['kind'] == 'watcher_sweep']
    assert [(row['trigger'], row['end']) for row in sweeps] == [('startup', 'current')] * 2


def test_no_folder_is_watched_while_sync_is_off(tmp_path, monkeypatch):
    with two_workspace_service(tmp_path, monkeypatch) as service:
        service.automatic = False
        service.watchers.start_corpus()
        assert service.observers == []


def test_an_edit_made_after_sync_was_turned_off_is_not_queued(service):
    service.automatic = False
    note = service.folders['ws-a'] / 'note.md'
    note.write_text('# Note', encoding='utf-8')
    service.emit(FileModifiedEvent(str(note)))
    assert service.watchers.snapshot()['corpus']['queue_depth'] == 0


def test_a_changed_ignore_file_is_never_queued_as_a_document(service):
    ignore = service.folders['ws-a'] / '.gitignore'
    ignore.write_text('drafts/\n', encoding='utf-8')
    service.emit(FileModifiedEvent(str(ignore)))
    assert service.requested and service.watchers.snapshot()['corpus']['queue_depth'] == 0


def test_an_edit_queued_before_its_workspace_was_disabled_is_dropped(service, monkeypatch):
    from daecore.server.watch.corpus_mutation import CorpusMutation
    from daecore.server.watch.queues import WatchQueues
    from daecore.server.watch.workspaces import WatchedWorkspaces

    applied = []
    monkeypatch.setattr(CorpusMutation, 'apply_delta_event', lambda _mutation, path, *_args, **_options: bool(applied.append(path)))
    workspaces, stopping = WatchedWorkspaces(service.serving), Event()
    queues = WatchQueues(workspaces, service.serving, stopping=stopping, native_sync=None, rescans=None,
                         mutation=CorpusMutation(workspaces, service.serving, stopping=stopping))
    queue = queues.corpus_queue(service.serving.config())
    for scope in ('ws-a', 'ws-b'):
        queue.enqueue(str(service.folders[scope] / 'note.md'), scope=scope, payload=None)
    change_entry('ws-a', disabled=True)
    queues.close(drain=True, timeout=10)
    assert applied == [service.folders['ws-b'] / 'note.md']


def test_a_pause_of_one_workspace_is_listed_while_the_watcher_stays_active(service):
    from daecore.corpus_pause import latch_corpus_pause

    cause = {'reason': 'rebuild-required', 'detail': 'its settings cannot be read', 'required_action': 'daecore doctor'}
    latch_corpus_pause(scope='ws-a', **cause)
    corpus = service.watchers.snapshot()['corpus']
    assert (corpus['state'], corpus['pause'], corpus['paused_scopes']) == ('active', None, 1)
    latch_corpus_pause(scope='*', **cause)
    corpus = service.watchers.snapshot()['corpus']
    assert (corpus['state'], corpus['pause']['scope']) == ('paused', '*')


def test_an_event_that_could_not_be_placed_is_delivered_when_watching_starts_again(tmp_path, monkeypatch):
    with two_workspace_service(tmp_path, monkeypatch) as service:
        service.watchers._queues.pending_replays((service.folders['ws-a'] / 'note.md',))
        service.watchers.start_corpus()
        assert service.watchers.snapshot()['corpus']['queue_depth'] == 1


def test_a_registry_that_cannot_be_read_never_reads_as_a_disabled_workspace(service, monkeypatch):
    from daecore.server.watch.workspaces import WatchedWorkspaces

    def unreadable(_workspaces):
        raise OSError('the registry is locked')

    change_entry('ws-a', disabled=True)
    assert WatchedWorkspaces(service.serving).is_disabled('ws-a') is True
    monkeypatch.setattr(WatchedWorkspaces, 'registry', unreadable)
    assert WatchedWorkspaces(service.serving).is_disabled('ws-a') is False


def test_a_part_that_fails_to_stop_leaves_none_of_the_others_running(service, monkeypatch):
    from daecore.server.watch.observer_lifetime import ObserverLifetime

    closed, close = [], ObserverLifetime.close

    def stuck(lifetime, deadline):
        closed.append(lifetime)
        if len(closed) == 1:
            raise TimeoutError('the observer did not stop')
        close(lifetime, deadline)

    queue = service.watchers._queues.corpus_queue(service.serving.config())
    with monkeypatch.context() as stopping:
        stopping.setattr(ObserverLifetime, 'close', stuck)
        with pytest.raises(ExceptionGroup, match='shutdown is incomplete'):
            service.watchers.close()
    assert len(closed) == 2
    assert queue.enqueue('later.md', scope='ws-a', payload=None) is False
