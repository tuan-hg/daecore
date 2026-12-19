"""An edit is recorded in the ledger before it waits to be read, and is queued unless the index can take no edits."""
from __future__ import annotations

from dataclasses import replace
from threading import Event

import pytest
from watchdog.events import FileModifiedEvent

from daecore.retrieval.file_turns import FileTurnDispatcher, Walked
from daecore.server.lifecycle import ServingContext
from tests._helpers.two_workspaces import change_entry, two_workspace_service
from tests._helpers.watching import wait_for


@pytest.fixture
def service(tmp_path, monkeypatch):
    with two_workspace_service(tmp_path, monkeypatch) as service:
        service.watchers.start_corpus()
        yield service


def _edited(service):
    path = service.folders['ws-a'] / 'note.md'
    path.write_text('# Note\n\nAn edit to index.\n', encoding='utf-8')
    service.emit(FileModifiedEvent(str(path)))
    return path


@pytest.mark.parametrize(('answer', 'queued'), [
    (OSError('the ledger is busy'), 1), ('deferred', 1), ('contract', 0), ('index-fault', 0),
])
def test_an_edit_the_ledger_did_not_record_is_queued_unless_the_index_needs_a_rebuild(service, monkeypatch, answer, queued):
    def mark(_turns, _config, _key):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(FileTurnDispatcher, 'mark_edit', mark)
    _edited(service)
    assert service.watchers.snapshot()['corpus']['queue_depth'] == queued


def test_an_edit_in_a_folder_not_yet_checked_is_put_off_rather_than_dropped(service):
    from daecore.server.watch.corpus_mutation import CorpusMutation
    from daecore.server.watch.workspaces import WatchedWorkspaces

    workspaces = WatchedWorkspaces(service.serving)
    workspaces.verify_with(lambda _entry: False)
    mutation = CorpusMutation(workspaces, service.serving, stopping=Event())
    assert mutation.apply_delta_event(service.folders['ws-a'] / 'note.md') is None
    # No workspace holds this one, so there is nothing to wait for.
    assert mutation.apply_delta_event(service.folders['ws-a'].with_name('elsewhere') / 'note.md') is True


@pytest.mark.parametrize('changes', [{'disabled': True}, {'availability': 'missing', 'missing_since': 1.0}])
def test_only_a_folder_that_will_be_served_once_checked_keeps_its_events(service, changes):
    from daecore.server.watch.workspaces import WatchedWorkspaces

    workspaces, note = WatchedWorkspaces(service.serving), service.folders['ws-a'] / 'note.md'
    workspaces.verify_with(lambda _entry: False)
    assert workspaces.unverified_owner(note).workspace_id == 'ws-a'
    change_entry('ws-a', **changes)
    assert workspaces.unverified_owner(note) is None


def test_a_stopping_service_makes_no_queue_that_nothing_would_close(service):
    from daecore.server.watch.queues import WatchQueues

    stopping, config = Event(), replace(service.serving.config())
    queues = WatchQueues(None, service.serving, stopping=stopping, native_sync=None, mutation=None, rescans=None)
    held = queues.native_queue(config)
    stopping.set()
    assert queues.native_queue(config) is held
    assert queues.corpus_queue(config) is None
    queues.close()


@pytest.mark.parametrize(('look', 'counts'), [
    (OSError('the registry cannot be read'), False), ('failed', False), (Walked.OVERTAKEN, False), (Walked.DEFERRED, False),
    (Walked.COMPLETE, True), (Walked.BUSY, True), (Walked.HELD, True),
])
def test_a_newly_watched_folder_is_looked_at_again_until_a_look_counts(tmp_path, monkeypatch, look, counts):
    """Edits made before it was watched have no event."""
    from daecore.server.watch.corpus_mutation import CorpusMutation

    with two_workspace_service(tmp_path, monkeypatch) as service:
        change_entry('ws-b', disabled=True)
        service.watchers.start_corpus()
        corpus, asked_again = service.watchers._corpus, []
        corpus.retry_through(lambda: asked_again.append(True))

        def compare(_mutation, _trigger, *, roots=None):
            assert len(roots) == 1
            if isinstance(look, Exception):
                raise look
            return {'ws-b': look}

        monkeypatch.setattr(CorpusMutation, 'reconcile_watched', compare)
        change_entry('ws-b', disabled=False)
        service.watchers.apply_workspace_policy('ws-b')
        assert service.watched == 2
        assert asked_again == ([] if counts else [True])
        assert corpus.ensure_coverage() is counts


def test_an_installation_without_workspaces_is_covered_without_a_watcher(tmp_path, monkeypatch):
    from daecore.server.watch.corpus_watch import CorpusWatch

    with two_workspace_service(tmp_path, monkeypatch) as service:
        for scope in service.folders:
            change_entry(scope, disabled=True)
        started = []
        monkeypatch.setattr(CorpusWatch, 'start', lambda _watch: started.append(True))
        assert service.watchers._corpus.refresh() is True
        assert started == []


def test_coverage_waits_for_an_index_build(service, monkeypatch):
    monkeypatch.setattr(ServingContext, 'index_build_in_progress', lambda _serving: True)
    assert service.watchers._corpus.refresh() is False


@pytest.mark.parametrize(('turn', 'walk', 'answer'), [
    ('attempt', None, True), ('retry_read', None, False), ('unexamined', None, False),
    ('deferred', None, None), ('no-index', None, None), ('index-fault', None, True), ('contract', None, True),
    ('policy', Walked.DEFERRED, None), ('survey', Walked.OVERTAKEN, None), ('policy', Walked.BUSY, True),
])
def test_a_files_turn_says_whether_its_event_is_finished_tried_again_or_put_off(service, monkeypatch, turn, walk, answer):
    """None puts an event off without a failed attempt. A walk that may succeed soon puts it off too."""
    from daecore.server.watch.corpus_mutation import CorpusMutation
    from daecore.server.watch.workspaces import WatchedWorkspaces

    monkeypatch.setattr(FileTurnDispatcher, 'observe', lambda *_args, **_options: turn)
    if walk is not None:
        service.ends['ws-a'] = walk
    mutation = CorpusMutation(WatchedWorkspaces(service.serving), service.serving, stopping=Event())
    assert mutation.apply_delta_event(service.folders['ws-a'] / 'note.md') is answer


@pytest.mark.parametrize('resumed_by', ['the next tick', 'the next edit'])
def test_edits_that_keep_failing_resume_once_a_new_index_is_served(watched_corpus, monkeypatch, resumed_by):
    from types import SimpleNamespace

    from daecore.server.watch.corpus_mutation import CorpusMutation
    from daecore.storage.index import pointer

    harness, compare = watched_corpus, CorpusMutation.reconcile
    watchers, file = harness.serving.watchers, harness.root / 'docs' / 'anchor.md'
    served = pointer.read_pointer(harness.serving.config().index_path).generation

    def unreadable(mutation, config, *, trigger, **options):
        if trigger == 'overflow':
            raise OSError('the folder cannot be read')
        return compare(mutation, config, trigger=trigger, **options)

    def edit():
        file.write_text(file.read_text(encoding='utf-8') + ' It changed.', encoding='utf-8')
        harness.emit(FileModifiedEvent(str(file)))

    # Neither the edit nor the comparison that stands in for it succeeds.
    monkeypatch.setattr(FileTurnDispatcher, 'mark_edit', lambda *_args: 'deferred')
    monkeypatch.setattr(CorpusMutation, 'apply_delta_event', lambda *_args, **_options: False)
    monkeypatch.setattr(CorpusMutation, 'reconcile', unreadable)
    edit()
    wait_for(lambda: [row for row in harness.receipts('error') if 'scope blocked' in row.get('error', '')])
    resume = watchers.reconcile_corpus if resumed_by == 'the next tick' else edit
    resume()
    assert watchers.snapshot()['corpus']['blocked_scopes'] == 1

    monkeypatch.setattr(pointer, 'read_pointer', lambda *_args, **_options: SimpleNamespace(generation=served + 1))
    resume()
    [resumed] = wait_for(lambda: harness.receipts('watcher_unblocked'))
    assert resumed['recovery'] == 'workspace-inventory-rescan'


def test_an_edit_in_a_folder_not_yet_checked_is_queued_without_reading_the_folders_rules(service, monkeypatch):
    from daecore.server.watch import relevance

    service.watchers._workspaces.verify_with(lambda _entry: False)
    monkeypatch.setattr(relevance, 'file_event_matters', lambda *_args: False)
    _edited(service)
    assert service.watchers.snapshot()['corpus']['queue_depth'] == 1


@pytest.mark.parametrize('refused_by', ['a full queue', 'a blocked workspace'])
def test_an_owed_event_the_queue_does_not_deliver_never_marks_a_later_edit_as_owed(service, monkeypatch, refused_by):
    from daecore.server.watch.change_queue import CoalescingChangeQueue
    from daecore.server.watch.queues import WatchQueues

    queues, note = service.watchers._queues, service.folders['ws-a'] / 'note.md'
    if refused_by == 'a full queue':
        monkeypatch.setattr(CoalescingChangeQueue, 'enqueue', lambda *_args, **_options: False)
    else:
        monkeypatch.setattr(WatchQueues, 'corpus_scope_blocked', lambda *_args: True)
        queues.claim_replay(note, 'ws-a')
    [(path, token)] = queues.pending_replays((note,))
    service.watchers._intake.deliver_owed([(path, token)])
    assert queues.consume_replay_claim(note) is False


def test_an_owed_event_is_marked_until_its_turn_so_the_log_tells_it_from_a_live_edit(service):
    queues, note = service.watchers._queues, service.folders['ws-a'] / 'note.md'
    service.watchers._intake.deliver_owed(queues.pending_replays((note,)))
    assert queues.pending_replays() == []
    assert queues.consume_replay_claim(note) is True
