"""Unavailable roots cannot erase memories, expire on an outage, or serve stale corpus."""
from dataclasses import replace

import pytest

from daecore.workspace.availability import (
    MISSING_GRACE_SECONDS,
    mark_caught_up,
    record_observation,
    removal_due,
)
from daecore.workspace.config_transaction import set_workspace_disabled
from daecore.workspace.filesystem import RootObservation
from daecore.workspace.registry import (
    Registry,
    WorkspaceEntry,
    load_registry,
    save_registry,
)


@pytest.fixture
def entry(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    root = tmp_path / 'root'
    root.mkdir()
    entry = WorkspaceEntry('ws-abcdefgh', 'example', str(root), root_identity='[1,2,3,""]')
    save_registry(Registry(workspaces=(entry,)))
    return entry


def observation(entry, state):
    return RootObservation(state, entry.root_path, entry.root_identity if state == 'present' else '')


def test_absence_survives_restart_but_expiry_requires_fresh_absence(entry):
    missing = observation(entry, 'missing')
    record_observation(entry, missing, now=100)
    persisted = load_registry().get(entry.workspace_id)
    assert persisted.missing_since == 100
    assert not removal_due(persisted, missing, now=100 + MISSING_GRACE_SECONDS - 1)
    assert removal_due(persisted, missing, now=100 + MISSING_GRACE_SECONDS)
    assert not removal_due(persisted, observation(entry, 'inaccessible'), now=100 + MISSING_GRACE_SECONDS)
    assert load_registry().signature() == Registry(workspaces=(entry,)).signature()


def test_healthy_observations_leave_the_build_revision_unchanged(entry):
    for now in (100, 200):
        assert record_observation(entry, observation(entry, 'present'), now=now) == entry
    assert load_registry().get(entry.workspace_id) == entry


def test_outage_does_not_start_expiry_and_return_requires_publication(entry):
    unavailable = record_observation(entry, observation(entry, 'inaccessible'), now=100)
    assert unavailable.missing_since == 0
    assert not load_registry().serving_workspaces()
    returned = record_observation(unavailable, observation(entry, 'present'), now=200)
    assert returned.availability == 'catchup'
    assert not load_registry().serving_workspaces()
    assert mark_caught_up(returned)
    assert load_registry().serving_workspaces()[0].workspace_id == entry.workspace_id


def test_disable_cancels_countdown_and_stale_probe_cannot_undo_it(entry):
    missing = record_observation(entry, observation(entry, 'missing'), now=100)
    disabled = set_workspace_disabled(entry.workspace_id, True)
    assert disabled.missing_since == 0
    assert record_observation(missing, observation(entry, 'present'), now=200) is None
    disabled = record_observation(disabled, observation(entry, 'missing'), now=200)
    assert disabled.disabled and disabled.missing_since == 0
    enabled = set_workspace_disabled(entry.workspace_id, False)
    missing_again = record_observation(enabled, observation(entry, 'missing'), now=300)
    assert missing_again.missing_since == 300


def test_old_build_cannot_reopen_after_a_second_outage(entry):
    unavailable = record_observation(entry, observation(entry, 'missing'), now=100)
    first_return = record_observation(unavailable, observation(entry, 'present'), now=200)
    unavailable = record_observation(first_return, observation(entry, 'missing'), now=300)
    second_return = record_observation(unavailable, observation(entry, 'present'), now=400)
    assert not mark_caught_up(first_return)
    assert load_registry().get(entry.workspace_id) == second_return
    assert mark_caught_up(second_return)


def test_replaced_directory_cannot_be_adopted_as_a_return(entry):
    with pytest.raises(ValueError, match='different directory'):
        record_observation(entry, RootObservation('present', entry.root_path, '[1,4,3,""]'), now=100)
    assert load_registry().get(entry.workspace_id) == entry


def test_recreated_directory_cancels_expiry_without_adopting_its_identity(entry):
    missing = record_observation(entry, observation(entry, 'missing'), now=100)
    replacement = RootObservation('replaced', entry.root_path, '[1,4,3,""]')
    blocked = record_observation(missing, replacement, now=200)
    assert blocked.availability == 'inaccessible' and blocked.missing_since == 0
    assert blocked.root_identity == entry.root_identity
    assert not removal_due(blocked, replacement, now=10 * MISSING_GRACE_SECONDS)
    assert not load_registry().serving_workspaces()


def test_registry_reads_and_scope_of_another_workspace_do_not_stat_offline_roots(entry, monkeypatch):
    from pathlib import Path

    from daecore.workspace.scope import resolve_request_scope

    missing = replace(entry, availability='inaccessible')
    other_root = Path(entry.root_path).parent / 'other'
    other_root.mkdir()
    other = WorkspaceEntry('ws-ijklmnop', 'other', str(other_root))
    save_registry(Registry(workspaces=(missing, other)))
    original = Path.resolve

    def guarded_resolve(path, *args, **kwargs):
        assert path != Path(entry.root_path), 'an unavailable root reached synchronous path resolution'
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', guarded_resolve)
    registry = load_registry()
    assert resolve_request_scope(registry, other_root).workspace_id == other.workspace_id
