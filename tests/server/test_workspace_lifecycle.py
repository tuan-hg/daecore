"""Real root observation and durable actions without refresh or auto sync."""
import os
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon.sync_policy import replace_sync_policy
from daecore.server.workspace_lifecycle import WorkspaceLifecycle
from daecore.workspace.availability import MISSING_GRACE_SECONDS
from daecore.workspace.config_transaction import (
    replace_workspace_if_current,
    set_workspace_disabled,
)
from daecore.workspace.filesystem import root_identity
from daecore.workspace.registry import load_registry
from tests.workspace.test_removal import installation as encrypted_installation

installation = encrypted_installation

pytestmark = pytest.mark.usefixtures('absorb_authority')

# A move is proven by the folder's creation time among other things. Daecore reads that time
# only where Python gives it in nanoseconds, which today is Windows: elsewhere a moved
# workspace reads as missing until `daecore add NEW_PATH --reattach WORKSPACE`.
follows_a_moved_folder = pytest.mark.skipif(
    not hasattr(os.stat(os.curdir), 'st_birthtime_ns'),
    reason='this system gives Daecore no creation time, so it does not follow a moved workspace',
)


def _identified(entry):
    updated = replace(entry, root_identity=root_identity(Path(entry.root_path)))
    assert replace_workspace_if_current(entry, updated)
    return updated


def _wait(monitor, predicate, *, dispatch=None):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        monitor.wake(on_available=dispatch)
        if predicate():
            return
        time.sleep(.02)
    pytest.fail(f'workspace lifecycle did not converge: {monitor.snapshot()}')


def _monitor(now):
    return WorkspaceLifecycle(SimpleNamespace(request=nullcontext, index_updates=nullcontext),
                              on_change=lambda: None, clock=lambda: now[0])


def test_missing_root_expires_across_restart_even_with_manual_sync(installation):
    first, second, _base, _memory = installation
    first = _identified(first)
    replace_sync_policy(automatic=False)
    root = Path(first.root_path)
    (root / 'source.md').unlink()
    root.rmdir()
    now = [1_800_000_000.]
    monitor = _monitor(now)
    try:
        _wait(monitor, lambda: load_registry().get(first.workspace_id).missing_since == now[0])
        assert load_registry().serving_workspaces()[0].workspace_id == second.workspace_id
    finally:
        monitor.close()
    now[0] += MISSING_GRACE_SECONDS + 1
    restarted = _monitor(now)
    try:
        _wait(restarted, lambda: load_registry().get(first.workspace_id) is None)
        assert load_registry().get(second.workspace_id) is not None
    finally:
        restarted.close()


def test_disabled_missing_workspace_never_starts_expiry(installation):
    first, _second, _base, _memory = installation
    first = _identified(first)
    set_workspace_disabled(first.workspace_id, True)
    root = Path(first.root_path)
    (root / 'source.md').unlink()
    root.rmdir()
    now = [1_800_000_000.]
    monitor = _monitor(now)
    try:
        _wait(monitor, lambda: load_registry().get(first.workspace_id).availability == 'missing')
        now[0] += 2 * MISSING_GRACE_SECONDS
        monitor.wake()
        disabled = load_registry().get(first.workspace_id)
        assert disabled.disabled and disabled.missing_since == 0
        set_workspace_disabled(first.workspace_id, False)
        _wait(monitor, lambda: load_registry().get(first.workspace_id).missing_since == now[0])
    finally:
        monitor.close()


@follows_a_moved_folder
def test_two_proven_moves_handoff_independently_without_manual_refresh(installation):
    first, second, _base, _memory = installation
    first, second = _identified(first), _identified(second)
    replace_sync_policy(automatic=False)
    set_workspace_disabled(second.workspace_id, True)
    destinations = {}
    for entry in (first, second):
        destination = Path(entry.root_path).with_name(entry.display_name + '-moved')
        Path(entry.root_path).rename(destination)
        destinations[entry.workspace_id] = str(destination)
    monitor = _monitor([1_800_000_000.])
    dispatched = []
    try:
        _wait(monitor, lambda: all(Path(load_registry().get(key).root_path) == Path(value)
                                  for key, value in destinations.items()), dispatch=dispatched.append)
        for entry in (first, second):
            moved = load_registry().get(entry.workspace_id)
            assert moved.source_ref == entry.source_ref
            assert moved.root_identity == entry.root_identity
            assert moved.availability == 'catchup' and moved.missing_since == 0
        assert load_registry().get(second.workspace_id).disabled
        assert not dispatched
        replace_sync_policy(automatic=True)
        _wait(monitor, lambda: bool(dispatched), dispatch=dispatched.append)
        assert dispatched == [first.workspace_id]
    finally:
        monitor.close()
    from daecore.workspace.project_membership import read_projects

    descriptors = read_projects(load_registry()).descriptors
    for key, path in destinations.items():
        assert descriptors[key].display_name == Path(path).name


@follows_a_moved_folder
def test_maintenance_defers_a_move_without_losing_its_queue_entry(installation):
    from daecore.storage.index.generations import manual_build_priority

    first, _second, base, _memory = installation
    first = _identified(first)
    destination = Path(first.root_path).with_name('deferred-move')
    Path(first.root_path).rename(destination)
    monitor = _monitor([1_800_000_000.])
    try:
        with manual_build_priority('test workspace action deferral'):
            _wait(monitor, lambda: first.workspace_id in monitor.snapshot()['pending'])
            assert Path(load_registry().get(first.workspace_id).root_path) != destination
        _wait(monitor, lambda: Path(load_registry().get(first.workspace_id).root_path) == destination)
    finally:
        monitor.close()


def test_one_observation_failure_does_not_drop_other_roots(installation, monkeypatch):
    from daecore.workspace.filesystem import RootObservation

    first, second, _base, _memory = installation
    monitor = _monitor([1_800_000_000.])
    observed = []
    monkeypatch.setattr(monitor._pool, 'poll', lambda *_args, **_kw: (
        (first, RootObservation('present', first.root_path)),
        (second, RootObservation('present', second.root_path)),
    ))

    def observe(entry, sample):
        if entry == first:
            raise OSError('one publication failed')
        observed.append(entry.workspace_id)

    monkeypatch.setattr(monitor, '_observe', observe)
    try:
        monitor.wake()
        assert observed == [second.workspace_id]
        errors = monitor.snapshot()['errors']
        assert 'one publication failed' in errors[first.workspace_id]['probe']
        assert 'registry' not in errors
    finally:
        monitor.close()


def test_wake_keeps_actions_for_a_registration_added_during_observation(installation, monkeypatch):
    from daecore.workspace.filesystem import RootObservation
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    first, _second, _base, _memory = installation
    new = WorkspaceEntry('ws-newentry', 'new', str(Path(first.root_path).with_name('new')),
                         availability='removing')
    monitor = _monitor([1.])
    monkeypatch.setattr(monitor._pool, 'poll', lambda *_args, **_kw: (
        (first, RootObservation('present', first.root_path)),
    ))
    monkeypatch.setattr(monitor, '_observe', lambda *_args: register_workspace(new))
    monkeypatch.setattr(monitor, '_start_actions', lambda: None)
    try:
        monitor.wake()
        assert new.workspace_id in monitor.snapshot()['pending']
    finally:
        monitor.close()


def test_shutdown_stops_helpers_even_while_registry_publication_is_blocked():
    import multiprocessing

    from daecore.workspace.probes import RootProbePool
    from daecore.workspace.registry import WorkspaceEntry
    from tests.workspace.test_root_probes import _probe

    monitor = _monitor([1.])
    monitor._pool = RootProbePool(timeout=20, workers=1, probe=_probe)
    monitor._pool.poll((WorkspaceEntry('ws-abcdefgh', 'blocked', 'blocked'),))
    pid = monitor._pool._slots[0].process.pid
    with monitor._poll_lock:
        with pytest.raises(TimeoutError, match='availability publication'):
            monitor.close(timeout=.5)
    assert pid not in {child.pid for child in multiprocessing.active_children()}


def test_healthy_probe_does_not_clear_a_pending_removal_failure_or_drop_watch_proof(installation, monkeypatch):
    from daecore.workspace.availability import request_removal
    from daecore.workspace.filesystem import RootObservation

    first, _second, _base, _memory = installation
    pending = request_removal(_identified(first))
    monitor = _monitor([1.])
    queued = []
    monkeypatch.setattr(monitor, '_queue', lambda *args, **kwargs: queued.append((args, kwargs)))
    try:
        monitor._error(first.workspace_id, 'index cannot be published', source='removal')
        monitor._observe(pending, RootObservation('present', pending.root_path, pending.root_identity))
        # The removal is still owed, so its failure is not up for clearing.
        assert monitor.snapshot()['errors'][first.workspace_id]['removal'] == 'index cannot be published'
        assert queued == []
        assert monitor.verified_for_watching(replace(pending, availability_revision=pending.availability_revision + 1))
    finally:
        monitor.close()


def test_a_failed_action_that_is_no_longer_needed_stops_being_reported(installation):
    first, _second, _base, _memory = installation
    first = _identified(first)
    monitor = _monitor([1.])
    try:
        # The folder sits at its registered path, so no move is owed any more.
        monitor._error(first.workspace_id, 'the move could not finish', source='move')
        _wait(monitor, lambda: first.workspace_id not in monitor.snapshot()['errors'])
    finally:
        monitor.close()


def test_a_failed_action_stays_reported_while_recovery_cannot_finish(installation):
    from daecore.workspace.reattach import reattach_journal_path

    first, _second, _base, _memory = installation
    first = _identified(first)
    reattach_journal_path().write_text('{', encoding='utf-8')
    monitor = _monitor([1.])
    try:
        monitor._error(first.workspace_id, 'the move could not finish', source='move')
        _wait(monitor, lambda: 'recovery is required' in monitor.snapshot()['errors'].get(
            first.workspace_id, {}).get('move', ''))
    finally:
        monitor.close()


@follows_a_moved_folder
def test_a_failed_move_and_a_failed_removal_are_each_reported_by_name(installation):
    from daecore.workspace.availability import request_removal
    from daecore.workspace.reattach import reattach_journal_path

    first, second, _base, _memory = installation
    first = _identified(first)
    Path(first.root_path).rename(Path(first.root_path).with_name('moved-while-blocked'))
    request_removal(_identified(second))
    reattach_journal_path().write_text('{', encoding='utf-8')
    monitor = _monitor([1.])
    try:
        _wait(monitor, lambda: {key: set(value) for key, value in monitor.snapshot()['errors'].items()} == {
            first.workspace_id: {'move'}, second.workspace_id: {'removal'}})
    finally:
        monitor.close()


def test_rename_discovery_cannot_cancel_an_explicit_pending_removal(installation, monkeypatch):
    from daecore.workspace.availability import request_removal
    from daecore.workspace.filesystem import RootObservation
    from daecore.workspace.reattach import ReattachRefused, plan_reattach

    first, _second, _base, _memory = installation
    first = _identified(first)
    pending = request_removal(first)
    moved = Path(first.root_path).with_name('moved-during-removal')
    Path(first.root_path).rename(moved)
    replace_sync_policy(automatic=False)
    monitor = _monitor([1.])
    queued = []
    monkeypatch.setattr(monitor, '_queue', lambda entry, sample: queued.append((entry, sample)))
    try:
        monitor._observe(pending, RootObservation('present', str(moved), first.root_identity))
        assert queued == []
        monitor._schedule_ready_work(load_registry())
        assert queued == [(pending, None)]
        assert load_registry().get(first.workspace_id) == pending
        for proof in (None, first.root_identity):
            with pytest.raises(ReattachRefused, match='--cancel'):
                plan_reattach(load_registry(), first.workspace_id, moved, verified_identity=proof)
    finally:
        monitor.close()
