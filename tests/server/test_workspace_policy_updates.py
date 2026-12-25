"""What the service answers when a workspace's changed settings are applied, and whether it watches the folder after.

The settings observer acts on the answer: True is finished, False is tried again after a growing delay, and None waits
for whatever holds the work up.
"""
from __future__ import annotations

import pytest

from daecore.retrieval import rebuild
from daecore.retrieval.build.vectors import BuildCancelled
from daecore.retrieval.file_turns import Walked
from daecore.server.lifecycle import ServingContext
from daecore.storage.index.generations.lease import GenerationLeaseHeldError
from tests._helpers.two_workspaces import change_entry, receipts, two_workspace_service


@pytest.fixture
def service(tmp_path, monkeypatch):
    with two_workspace_service(tmp_path, monkeypatch) as service:
        yield service


@pytest.mark.parametrize(('changes', 'reason'), [
    (None, 'unregistered'), ({'disabled': True}, 'disabled'),
    ({'availability': 'missing', 'missing_since': 1.0}, 'missing'),
])
def test_a_workspace_that_cannot_be_updated_is_skipped_and_named(service, changes, reason):
    scope = 'ws-gone' if changes is None else 'ws-a'
    if changes is not None:
        change_entry('ws-a', **changes)
    assert service.watchers.apply_workspace_policy(scope) is True
    assert service.walked == []
    assert receipts(about=scope) == [{'kind': 'watcher_rebuild_skipped', 'reason': reason}]


def test_an_unusable_index_takes_no_settings(service, monkeypatch):
    monkeypatch.setattr(ServingContext, 'index_fault', lambda _serving: 'fault in the served generation')
    assert service.watchers.apply_workspace_policy('ws-a') is True
    assert service.walked == []


@pytest.mark.parametrize(('end', 'answer'), [
    (Walked.COMPLETE, True), (Walked.HELD, True), (Walked.FOLDERS_UNLISTED, True), (Walked.EDIT_WAITING, True),
    (Walked.OVERTAKEN, False), (Walked.NEW_INDEX, False), (Walked.DEFERRED, None), (Walked.BUSY, None),
])
def test_how_the_walk_ended_says_whether_to_try_again_and_a_finished_one_is_watched(service, end, answer):
    service.ends['ws-a'] = end
    assert service.watchers.apply_workspace_policy('ws-a') is answer
    assert service.walked == ['ws-a']
    assert service.watched == (2 if answer else 0)


@pytest.mark.parametrize('ends', [(Walked.OVERTAKEN, Walked.DEFERRED), (Walked.DEFERRED, Walked.OVERTAKEN)])
def test_every_workspace_is_updated_and_one_to_try_again_outweighs_one_that_waits(service, ends):
    service.ends.update(zip(('ws-a', 'ws-b'), ends, strict=True))
    assert service.watchers.apply_all_workspace_policies() is False
    assert service.walked == ['ws-a', 'ws-b']
    service.ends.update({'ws-a': Walked.COMPLETE, 'ws-b': Walked.DEFERRED})
    assert service.watchers.apply_all_workspace_policies() is None
    service.ends['ws-b'] = Walked.COMPLETE
    assert service.watchers.apply_all_workspace_policies() is True


def _returning(service, monkeypatch, outcome) -> None:
    """``ws-a``'s folder is back. Its build raises or answers ``outcome``, and publishes a complete one."""
    change_entry('ws-a', availability='catchup')

    def build(_config, _registry, **options):
        service.builds.append(options)
        if isinstance(outcome, BaseException):
            raise outcome
        if not (outcome.get('publication_incomplete') or outcome.get('unavailable_workspaces')):
            change_entry('ws-a', availability='available')
        return outcome

    monkeypatch.setattr(rebuild, 'rebuild_index', build)


@pytest.mark.parametrize(('outcome', 'answer', 'receipt'), [
    (BuildCancelled('a manual refresh is waiting'), None,
     {'kind': 'watcher_rebuild_preempted', 'detail': 'a manual refresh is waiting'}),
    (GenerationLeaseHeldError('another process publishes'), None, None),
    (OSError('disk full'), False, {'kind': 'watcher_policy_rebuild_failed', 'detail': 'disk full'}),
    ({'publication_incomplete': 'two files wait'}, False,
     {'kind': 'watcher_rebuild_withheld', 'detail': 'two files wait', 'recovery': 'workspace-policy-rebuild'}),
])
def test_a_returning_workspace_waits_or_is_tried_again_until_it_is_published(service, monkeypatch, outcome, answer, receipt):
    _returning(service, monkeypatch, outcome)
    assert service.watchers.apply_workspace_policy('ws-a') is answer
    (options,) = service.builds
    # Background work steps aside for a refresh someone asked for.
    assert options['workspace_id'] == 'ws-a' and options['yield_to_manual_priority'] is True
    assert receipts(about='ws-a') == ([] if receipt is None else [receipt])
    assert service.walked == [] and service.watched == 0


@pytest.mark.parametrize(('outcome', 'receipt', 'watched'), [
    ({'scoped': True, 'chunk_count': 3},
     {'kind': 'watcher_recovered', 'recovery': 'workspace-policy-rebuild', 'path_count': 3}, 2),
    ({'scoped': False, 'chunk_count': 9},
     {'kind': 'watcher_recovered', 'recovery': 'global-policy-rebuild', 'path_count': 9}, 2),
    ({'unavailable_workspaces': {'ws-a': 'the folder left again'}},
     {'kind': 'watcher_rebuild_skipped', 'reason': 'workspace-unavailable-after-publication',
      'detail': 'the folder left again'}, 1),
])
def test_a_published_returning_workspace_is_watched_with_the_others(service, monkeypatch, outcome, receipt, watched):
    # Watching began while the folder was away, so only fresh routing can find it.
    _returning(service, monkeypatch, outcome)
    service.watchers.start_corpus()
    assert service.watched == 1
    assert service.watchers.apply_workspace_policy('ws-a') is True
    assert receipts(about='ws-a') == [receipt]
    assert service.watched == watched


def test_settings_that_wait_for_a_refresh_or_restart_are_tried_again(service, monkeypatch):
    from daecore.server.watch import update_policy

    monkeypatch.setattr(update_policy, 'automatic_corpus_config', lambda _config, _registry: None)
    assert service.watchers.apply_workspace_policy('ws-a') is False
    assert service.walked == []


def test_events_are_judged_by_the_settings_just_applied(tmp_path, monkeypatch):
    from watchdog.events import FileModifiedEvent

    from tests._authority_fixtures import sync_authority_with_registry
    from tests._helpers.two_workspaces import DISCOVERING

    with two_workspace_service(tmp_path, monkeypatch, stanza=DISCOVERING.replace('true', 'false')) as service:
        service.watchers.start_corpus()
        note = service.folders['ws-a'] / 'note.md'
        note.write_text('# Note', encoding='utf-8')
        monkeypatch.setattr('daecore.retrieval.applied_rules.index_walked_under', lambda _config, _files: True)

        def queued():
            service.emit(FileModifiedEvent(str(note)))
            return service.watchers.snapshot()['corpus']['queue_depth']

        assert queued() == 0  # No rule takes the file.
        sync_authority_with_registry({scope: DISCOVERING.format(scope=scope) for scope in service.folders})
        assert service.watchers.apply_workspace_policy('ws-a') is True
        assert queued() == 1
