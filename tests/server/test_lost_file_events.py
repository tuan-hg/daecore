"""When files may have changed without an event each, the workspace that holds them is owed one comparison.

The index's ledger records it. While it cannot, the settings observer rescans the workspace instead.
"""
from __future__ import annotations

import pytest
from watchdog.events import DirMovedEvent, FileModifiedEvent

from daecore.retrieval.file_turns import FileTurnDispatcher
from tests._helpers.two_workspaces import receipts, two_workspace_service

_LOST, _IGNORED = 'watch coverage lost', 'ignore files changed'


@pytest.fixture
def service(tmp_path, monkeypatch):
    with two_workspace_service(tmp_path, monkeypatch) as service:
        service.watchers.start_corpus()
        assert service.watched == 2
        service.requested.clear()
        yield service


def _moved(service) -> DirMovedEvent:
    folder = service.folders['ws-a']
    return DirMovedEvent(str(folder / 'notes'), str(folder / 'drafts'))


def test_a_moved_folder_asks_for_a_comparison_of_its_own_workspace(service):
    service.emit(_moved(service))
    assert set(service.requested) == {('ws-a', _LOST)}


def test_nothing_is_asked_for_while_automatic_sync_is_off(service):
    service.automatic = False
    service.emit(_moved(service))
    assert service.requested == []


def test_a_comparison_the_ledger_cannot_record_is_handed_to_the_settings_observer_once(service, monkeypatch):
    unrecorded, handed = [], []
    monkeypatch.setattr(FileTurnDispatcher, 'note_unrecorded', lambda _turns, config: unrecorded.append(config.workspace_id))
    service.recorded = 'deferred'
    service.emit(_moved(service))
    # A walk that waits for another one must not count as answering this.
    assert set(unrecorded) == {'ws-a'}

    def busy(_scope):
        raise OSError('the observer cannot take it now')

    service.watchers.reconcile_corpus(on_available=None)  # The observer runs from the second tick on.
    service.watchers.reconcile_corpus(on_available=busy)
    assert receipts(about='ws-a') == []
    for _ in range(2):
        service.watchers.reconcile_corpus(on_available=handed.append)
    assert handed == ['ws-a']
    assert receipts(about='ws-a') == [{'kind': 'config_rebuild_queued', 'trigger': 'folder-changed'}]


@pytest.mark.parametrize('file', ['.gitignore', '.git/info/exclude'])
def test_a_changed_ignore_file_asks_for_a_comparison(service, file):
    service.emit(FileModifiedEvent(str(service.folders['ws-a'] / file)))
    assert service.requested == [('ws-a', _IGNORED)]


def test_an_ignore_file_in_a_folder_no_walk_enters_asks_for_nothing(service):
    service.emit(FileModifiedEvent(str(service.folders['ws-a'] / 'node_modules/tool/.gitignore')))
    assert service.requested == []


def test_an_ignore_file_that_cannot_be_judged_asks_for_a_comparison(service, monkeypatch):
    def unreadable(_parts):
        raise OSError('the folder cannot be read now')

    monkeypatch.setattr('daecore.eligibility.boundaries.enters_intrinsic', unreadable)
    service.emit(FileModifiedEvent(str(service.folders['ws-a'] / 'docs/.gitignore')))
    assert service.requested == [('ws-a', _IGNORED)]


def test_ignore_files_do_not_matter_where_files_are_only_declared(tmp_path, monkeypatch):
    declared = '[[workspace."{scope}".sources]]\nname = "docs"\npath = "docs"\nfiles = ["*"]\n' \
               '[workspace."{scope}".discovery]\nenabled = false\n'
    with two_workspace_service(tmp_path, monkeypatch, stanza=declared) as service:
        service.watchers.start_corpus()
        service.requested.clear()
        service.emit(FileModifiedEvent(str(service.folders['ws-a'] / '.git/info/exclude')))
        assert service.requested == []


def test_events_after_an_ignore_file_changed_are_judged_by_its_new_lines(service, monkeypatch):
    folder = service.folders['ws-a']
    (folder / '.git').mkdir()
    (folder / '.git/HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    (folder / 'drafts').mkdir()
    monkeypatch.setattr('daecore.retrieval.applied_rules.index_walked_under', lambda _config, _files: True)

    def queued(name):
        path = folder / 'drafts' / name
        path.write_text('# Draft', encoding='utf-8')
        service.emit(FileModifiedEvent(str(path)))
        return service.watchers.snapshot()['corpus']['queue_depth']

    assert queued('first.md') == 1
    (folder / '.gitignore').write_text('drafts/\n', encoding='utf-8')
    service.emit(FileModifiedEvent(str(folder / '.gitignore')))
    assert queued('second.md') == 1


def test_more_edits_than_the_queue_holds_ask_for_a_comparison(service, monkeypatch):
    from daecore.server.watch import queues

    monkeypatch.setattr(queues, 'CORPUS_CHANGE_QUEUE_LIMIT', 1)
    for name in ('first.md', 'second.md'):
        path = service.folders['ws-a'] / name
        path.write_text('# Note', encoding='utf-8')
        service.emit(FileModifiedEvent(str(path)))
    assert service.requested == [('ws-a', _LOST)]
