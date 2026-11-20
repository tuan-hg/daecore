"""A checkpoint must not undo the surviving route sealed by permanent erasure."""
from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.correction_state import resolve_successor
from daecore.memory.forget import FORGET_DELAY, execute_due_forgets, plan_forget, schedule_forget
from daecore.memory.store import MemoryStore
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
from daecore.security.key_material import bootstrap_master, derive_memory_key
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import assert_retirements_match_decisions
from tests.backup.checkpoint._restore_fixtures import (  # noqa: F401
    _config,
    _offline_restore_host,
    _project_with,
    _restore,
)


def test_checkpoint_restore_keeps_an_early_forget_permanent(tmp_path, monkeypatch):
    from daecore.memory.forget import find_request, offer_outstanding_forgets

    home = tmp_path / 'destination'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    master = bootstrap_master(home=home).key
    config = _config(home)
    engine = CanonicalCheckpointEngine(home, master)
    checkpoint = tmp_path / 'historical'
    with (operation_scope('daecore.background.due_forget_sweep', initiator=Initiator.SCHEDULER),
          closing(MemoryStore(config, encryption_key=derive_memory_key(master))) as store):
        doomed = store.remember('Remove this old setting.').record
        kept = store.remember('Keep the current setting.').record
        engine.create_explicit(checkpoint)
        scheduled = schedule_forget(config, plan_forget(config, reference=doomed.id))
    offer_outstanding_forgets(config, master_key=master, ask=lambda _: True, progress=lambda *_: None)
    completed = find_request(config, scheduled.request_id)
    assert completed.created_at <= completed.early_approved_at <= completed.started_at < scheduled.execute_after
    _project_with(monkeypatch, tmp_path)
    result = _restore(engine, config, checkpoint)
    assert result.erasure_refused_count == 1
    with closing(MemoryStore(config, create=False, recovery_ro=True)) as restored:
        assert restored.get(doomed.id) is None and restored.get(kept.id) is not None
    assert find_request(config, scheduled.request_id) == completed


@pytest.mark.parametrize(('successor_in_checkpoint', 'route_unproved'), [(False, False), (True, False), (True, True)])
def test_restore_preserves_surviving_succession_without_recreating_a_missing_body(
    tmp_path, monkeypatch, successor_in_checkpoint, route_unproved,
):
    home = tmp_path / 'destination'
    master = bootstrap_master(home=home).key
    config = _config(home)
    engine = CanonicalCheckpointEngine(home, master)
    checkpoint = tmp_path / 'historical'
    now = datetime.now(UTC)
    with (operation_scope('daecore.background.due_forget_sweep', initiator=Initiator.SCHEDULER),
          closing(MemoryStore(config, encryption_key=derive_memory_key(master))) as store):
        b = store.remember('Use port 3002.', now=now).record
        schedule_forget(config, plan_forget(config, reference=b.id, now=now), now=now)
        a = store.remember('Use port 3001.', now=now).record
        c = store.remember('Use port 3003.', now=now).record if successor_in_checkpoint else None
        supersede_record(store, a.id, CorrectionRequest(
            reason='First configuration change.', now=now,
            expected_revisions=reviewed_revisions(store, a.id, winner=b),
        ), replacement=Replacement(b))
        # This backup knows A -> B, before the later B -> C decision.
        engine.create_explicit(checkpoint)
        if c is None:
            c = store.remember('Use port 3003.', now=now).record
        supersede_record(store, b.id, CorrectionRequest(
            reason='Second configuration change.', now=now,
            expected_revisions=reviewed_revisions(store, b.id, winner=c),
        ), replacement=Replacement(c))
        if route_unproved:
            from daecore.memory.canonical.record_holds import PayloadFailure, create_hold

            connection = store.database._connection()
            connection.execute("UPDATE records SET payload='{' WHERE id=?", (b.id,))
            create_hold(connection, record_id=b.id, raw_payload='{',
                        failure=PayloadFailure('payload_json_invalid', None), current_runtime_identity='test')
            connection.commit()
        assert execute_due_forgets(config, now=now + FORGET_DELAY + timedelta(seconds=1), store=store)
        if route_unproved:
            assert resolve_successor(store.get(a.id), store.get).state == 'unavailable'
        else:
            assert store.get(a.id).superseded_by == c.id

    _project_with(monkeypatch, tmp_path)
    _restore(engine, config, checkpoint)
    with closing(MemoryStore(config, encryption_key=derive_memory_key(master))) as restored:
        assert restored.get(b.id) is None
        a_now = restored.get(a.id)
        assert not a_now.is_current
        resolution = resolve_successor(a_now, restored.get)
        if successor_in_checkpoint and not route_unproved:
            assert a_now.superseded_by == c.id
            assert resolution.state == 'current' and resolution.last_available.id == c.id
        else:
            if not successor_in_checkpoint:
                assert restored.get(c.id) is None
            assert resolution.state == 'unavailable'
        if not successor_in_checkpoint:
            from daecore.memory.records.succession import SuccessionEndpoint

            assert a_now.succession == SuccessionEndpoint('unavailable', c.id, c.incarnation_id)
            recreated = restored.remember(c.content).record
            assert recreated.incarnation_id != c.incarnation_id
            assert resolve_successor(a_now, restored.get).state == 'unavailable'
            assert restored.database.replaced_memories(recreated.id) == ()
            assert plan_forget(config, reference=recreated.id).record_ids == (recreated.id,)
        assert_retirements_match_decisions(restored)
    from tests._helpers.assurance import memory_faults

    assert memory_faults(home, master)['consistency_faults'] == 0


@pytest.mark.parametrize('new_incarnation_present', [False, True])
def test_warm_open_and_restore_remove_excluded_hints_without_removing_a_new_saved_instance(
    tmp_path, monkeypatch, new_incarnation_present,
):
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority, ErasureTarget
    from daecore.memory.records.succession import TERMINAL_SUCCESSION, SuccessionEndpoint
    from tests._helpers.assurance import memory_faults
    from tests._helpers.erasure import seal_erasure
    from tests._helpers.records import make_record

    home = tmp_path / 'destination'
    master = bootstrap_master(home=home).key
    config = _config(home)
    engine = CanonicalCheckpointEngine(home, master)
    checkpoint = tmp_path / 'before-local-erasure'
    now = datetime.now(UTC)
    old = make_record('A missing old instance with a known successor role.', created_at=now, updated_at=now)
    hint = SuccessionEndpoint('unavailable', old.id, old.incarnation_id)
    with operation_scope('daecore.background.due_forget_sweep', initiator=Initiator.SCHEDULER):
        with closing(MemoryStore(config, encryption_key=derive_memory_key(master))) as store:
            a, b = [store.remember(text, now=now).record for text in ('Retained predecessor.', 'Removed intermediary.')]
            supersede_record(store, a.id, CorrectionRequest(
                reason='The configuration changed.', now=now,
                expected_revisions=reviewed_revisions(store, a.id, winner=b),
            ), replacement=Replacement(b))
            store.database.commit_erasure({b.id: b.incarnation_id}, erasure_generation=0,
                                         retained_successions={b.id: hint.as_proof()})
            assert store.get(a.id).succession == hint
            new = store.remember(old.content).record if new_incarnation_present else None
            engine.create_explicit(checkpoint)
        with ErasureAuthority.open(home, master_key=master, create=True) as authority:
            seal_erasure(authority, [ErasureTarget(old.id, old.incarnation_id)],
                         request_id='fg_' + '7' * 32, at=now,
                         successions={old.id: TERMINAL_SUCCESSION})
        with closing(MemoryStore(config)) as reopened:
            assert reopened.get(a.id).succession == TERMINAL_SUCCESSION
            if new is not None:
                assert reopened.get(new.id).incarnation_id == new.incarnation_id

    _project_with(monkeypatch, tmp_path)
    _restore(engine, config, checkpoint)
    with closing(MemoryStore(config, encryption_key=derive_memory_key(master))) as restored:
        assert restored.get(a.id).succession == TERMINAL_SUCCESSION
        if new is None:
            assert restored.get(old.id) is None
        else:
            assert restored.get(new.id).is_current
            assert restored.get(new.id).incarnation_id == new.incarnation_id != old.incarnation_id
    assert memory_faults(home, master)['consistency_faults'] == 0
