"""Accidental undo removes only a new isolated instance and restores its targets."""
import shutil
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.canonical.erasure_ledger import ErasureAuthority
from daecore.memory.canonical.errors import CancellationRecoveryPending
from daecore.memory.correction import CorrectionDependencyError, revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
_AT = datetime(2026, 10, 26, 12, tzinfo=UTC)


@pytest.fixture
def store(tmp_path):
    with closing(MemoryStore(store_config(tmp_path))) as value:
        yield value


def _replace(store):
    a = store.remember('Use port 3001.', now=_AT).record
    b = store.remember('Use port 3002.', _pending_winner_for=a.id, now=_AT).record
    changed = supersede_record(store, a.id, CorrectionRequest(
        reason='The service moved.', now=_AT,
        expected_revisions=reviewed_revisions(store, a.id, winner=b, winner_created=True),
    ), replacement=Replacement(b, created=True, activate=True))
    return a, b, changed['correction_id']


def test_undo_keeps_a_note_added_after_the_winner_arrived_from_another_clock(store):
    """A receipt starts a new local clock, so a note added here can be dated
    before a correction made on a machine whose clock ran ahead."""
    from daecore.memory.annotation_writes import annotate_record
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent
    from tests._helpers.memory_state import append_historical_events

    _a, b, correction = _replace(store)
    received = _AT - timedelta(hours=1)
    append_historical_events(store, [MemoryEvent(
        record_id=b.id, event_type=MemoryEventType.ARRIVED, created_at=received,
        metadata={'lifecycle_credit': True, 'current': True, 'tier_mode': 'auto', 'carried_notes': []},
    )])
    annotate_record(store, b.id, content='Added here after it arrived.', now=received + timedelta(minutes=10),
                    expected_revisions=reviewed_revisions(store, b.id))
    with pytest.raises(CorrectionDependencyError, match='Later authored work'):
        revert_correction(store, correction, now=_AT + timedelta(seconds=1))
    assert store.get(b.id) is not None


def test_a_write_that_lands_while_undo_waits_its_turn_does_not_date_the_undo_before_it(store, monkeypatch):
    """Undo may wait for publication as long as its call allows; its time is taken once it holds the store."""
    from contextlib import contextmanager

    from daecore.memory import publication
    from daecore.memory.annotation_writes import annotate_record, withdraw_annotation

    a = store.remember('Use port 3001.', now=_AT).record
    note = annotate_record(store, a.id, content='Written before the correction.', now=_AT,
                           expected_revisions=reviewed_revisions(store, a.id))
    b = store.remember('Use port 3002.', _pending_winner_for=a.id, now=_AT).record
    correction = supersede_record(store, a.id, CorrectionRequest(
        reason='The service moved.', now=_AT,
        expected_revisions=reviewed_revisions(store, a.id, winner=b, winner_created=True),
    ), replacement=Replacement(b, created=True, activate=True))['correction_id']
    real = publication.exclusive_publication

    @contextmanager
    def busy_publication(**kwargs):
        # Another writer withdraws a note from the retired memory while the undo waits.
        withdraw_annotation(store, a.id, note_id=note['note_id'], expected_revisions=reviewed_revisions(store, a.id))
        with real(**kwargs):
            yield

    monkeypatch.setattr(publication, 'exclusive_publication', busy_publication)
    revert_correction(store, correction)
    assert store.get(a.id).is_current


def test_undo_removes_created_instance_but_allows_a_new_intentional_save(store):
    a, b, correction = _replace(store)
    result = revert_correction(store, correction, now=_AT + timedelta(seconds=1))
    assert store.get(a.id).is_current
    assert store.get(b.id) is None
    assert result['removed_count'] == 1
    assert result['replacement_retired'] is False
    assert result['winner_id'] is None
    assert b.id not in result['memory_revisions']
    with ErasureAuthority.open(store.authority_config.memory_root.parent,
                               key_config=store.authority_config) as authority:
        assert authority.pending_cancellations() == ()
        assert authority.exclusions().matching(b.id, b.incarnation_id)
        assert not authority.exclusions().matching(b.id)
    later = store.remember(b.content, now=_AT + timedelta(seconds=2)).record
    assert later.id == b.id
    assert later.incarnation_id != b.incarnation_id


def test_opening_an_older_store_completes_the_inverse_before_it_can_be_read(store, tmp_path):
    a, b, correction = _replace(store)
    backup = store.backup_to(tmp_path / 'before-cancellation.enc')
    revert_correction(store, correction, now=_AT + timedelta(seconds=1))
    location = store.database.store_path
    config = store.authority_config
    store.close()
    shutil.copy2(backup, location)
    with closing(MemoryStore(config)) as restored:
        assert restored.get(a.id).is_current
        assert restored.get(b.id) is None
        assert restored.database.erasure_generation_floor() == 1


def test_failure_after_intent_reports_pending_and_open_recovers_forward(store, monkeypatch):
    from daecore.memory.canonical.errors import MemoryStoreWriteError

    a, b, correction = _replace(store)

    def fail(name):
        if name == 'correction-cancel-intent-committed':
            raise OSError('interrupted after durable intent')

    with monkeypatch.context() as failure:
        failure.setattr('daecore.testing.crashpoints.crashpoint', fail)
        with pytest.raises(CancellationRecoveryPending):
            revert_correction(store, correction, now=_AT + timedelta(seconds=1))
    with pytest.raises(MemoryStoreWriteError, match='recovery'):
        store.remember('A later saved reference to ' + b.id, now=_AT + timedelta(seconds=2))
    config = store.authority_config
    store.close()
    with closing(MemoryStore(config)) as recovered:
        assert recovered.get(a.id).is_current
        assert recovered.get(b.id) is None
    with ErasureAuthority.open(config.memory_root.parent, key_config=config) as authority:
        assert authority.pending_cancellations() == ()


def test_recovery_queues_only_the_target_and_replacement_of_the_outstanding_undo(store, monkeypatch):
    corrections = []
    for port in (3000, 4000):
        target = store.remember(f'Use port {port}.', now=_AT).record
        winner = store.remember(f'Use port {port + 1}.', now=_AT).record
        result = supersede_record(store, target.id, CorrectionRequest(
            reason='The service moved.', now=_AT,
            expected_revisions=reviewed_revisions(store, target.id, winner=winner),
        ), replacement=Replacement(winner))
        corrections.append((result['correction_id'], target.id, winner.id))

    # Recovery visits independent decisions in id order. Settle the first and acknowledge its projection.
    first, (pending, target_id, winner_id) = sorted(corrections)
    revert_correction(store, first[0], now=_AT + timedelta(seconds=1))
    for item in store.database.pending_projection():
        store.database.complete_projection(item.seq)

    def interrupt(name):
        if name == 'correction-cancel-intent-committed':
            raise OSError('interrupted before the canonical commit')

    with monkeypatch.context() as failure:
        failure.setattr('daecore.testing.crashpoints.crashpoint', interrupt)
        with pytest.raises(CancellationRecoveryPending):
            revert_correction(store, pending, now=_AT + timedelta(seconds=2))
    config = store.authority_config
    store.close()
    with closing(MemoryStore(config)) as recovered:
        assert recovered.get(target_id).is_current
        assert {(item.record_id, item.op) for item in recovered.database.pending_projection()} == {
            (target_id, 'upsert'), (winner_id, 'upsert')}


def test_reverse_order_undo_composes_from_a_backup_without_reviving_either_replacement(store, tmp_path):
    a, b, first = _replace(store)
    d = store.remember('Use port 3003.', _pending_winner_for=b.id, now=_AT + timedelta(seconds=1)).record
    second = supersede_record(store, b.id, CorrectionRequest(
        reason='A second accidental correction.', now=_AT + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, b.id, winner=d, winner_created=True),
    ), replacement=Replacement(d, created=True, activate=True))
    backup = store.backup_to(tmp_path / 'two-corrections.enc')
    revert_correction(store, second['correction_id'], now=_AT + timedelta(seconds=2))
    revert_correction(store, first, now=_AT + timedelta(seconds=3))
    assert store.get(a.id).is_current
    assert store.get(b.id) is None and store.get(d.id) is None
    config, location = store.authority_config, store.database.store_path
    store.close()
    shutil.copy2(backup, location)
    with closing(MemoryStore(config)) as restored:
        assert restored.get(a.id).is_current
        assert restored.get(b.id) is None and restored.get(d.id) is None
        assert restored.database.erasure_generation_floor() == 2


def test_recovery_refuses_an_unexplained_missing_target_without_deleting_the_winner(store, tmp_path):
    from daecore.security.key_material import derive_memory_key, resolve_master

    a, b, correction = _replace(store)
    backup = store.backup_to(tmp_path / 'missing-target.enc')
    revert_correction(store, correction, now=_AT + timedelta(seconds=1))
    config, location = store.authority_config, store.database.store_path
    key = derive_memory_key(resolve_master(config=config, home=config.memory_root.parent).key)
    store.close()
    shutil.copy2(backup, location)
    # A damaged candidate lost A without any permanent exclusion decision.
    # The controlled recovery reader exposes that candidate only to the test.
    with closing(MemoryStore(config, encryption_key=key)) as damaged:
        damaged.database.commit_erasure({a.id: a.incarnation_id})
        before = damaged.get(b.id).to_dict()
    with pytest.raises(CorrectionDependencyError, match='missing from a snapshot'):
        MemoryStore(config)
    with closing(MemoryStore(config, encryption_key=key, recovery_ro=True)) as untouched:
        assert untouched.get(b.id).to_dict() == before


@pytest.mark.parametrize('with_citation', [False, True])
def test_recovery_preserves_a_surviving_winners_later_independent_save(store, tmp_path, with_citation):
    from daecore.memory.records.citations import CitationInput
    from daecore.memory.records.lifecycle import SHORT_DORMANCY
    from daecore.security.key_material import derive_memory_key, resolve_master

    a = store.remember('The first policy.', now=_AT).record
    b = store.remember('The independent replacement policy.', now=_AT).record
    evidence = store.remember('Supporting evidence for the accidental correction.', now=_AT).record
    correction = supersede_record(store, a.id, CorrectionRequest(
        reason='An accidental replacement.', now=_AT,
        citations=(CitationInput(evidence.id),) if with_citation else (),
        expected_revisions=reviewed_revisions(store, a.id, winner=b),
    ), replacement=Replacement(b))
    backup = store.backup_to(tmp_path / 'before-remote-cancellation.enc')
    revert_correction(store, correction['correction_id'], now=_AT + timedelta(seconds=1))
    config, location = store.authority_config, store.database.store_path
    key = derive_memory_key(resolve_master(config=config, home=config.memory_root.parent).key)
    store.close()
    shutil.copy2(backup, location)
    later = _AT + timedelta(days=1)
    # Model independent work on an older copy before it receives the decision.
    with closing(MemoryStore(config, encryption_key=key)) as independent:
        independent.remember(b.content, now=later)
    with closing(MemoryStore(config)) as recovered:
        assert recovered.get(a.id).is_current
        winner = recovered.get(b.id)
        assert winner.updated_at == later
        assert winner.dormant_at == later + SHORT_DORMANCY
        assert winner.citations == []


@pytest.mark.parametrize(('restore', 'later_undo_first'), [(False, False), (True, False), (True, True)])
def test_repeated_reuse_cancellation_survives_forgetting_an_earlier_target(
    store, tmp_path, monkeypatch, restore, later_undo_first,
):
    from daecore.memory.forget import (
        FORGET_DELAY,
        execute_due_forgets,
        plan_forget,
        schedule_forget,
    )

    # Independent sealed undos replay in correction-ID order. Exercise both legal orders on the same history.
    digits = ('f', 'a') if later_undo_first else ('a', 'f')
    identities = iter('corr_' + digit * 64 for digit in digits)
    monkeypatch.setattr('daecore.memory.correction.new_correction_id', lambda: next(identities))
    a = store.remember('The first former policy.', now=_AT).record
    b = store.remember('The independent policy.', author=MemoryAuthor(workspace_id='ws-original'), now=_AT).record
    c = store.remember('The second former policy.', now=_AT).record

    def replace(target, workspace, at):
        return supersede_record(store, target.id, CorrectionRequest(
            reason='An accidental reuse.', author=MemoryAuthor(workspace_id=workspace), now=at,
            expected_revisions=reviewed_revisions(store, target.id, winner=store.get(b.id)),
        ), replacement=Replacement(store.get(b.id)))['correction_id']

    first = replace(a, 'ws-first-accident', _AT)
    revert_correction(store, first, now=_AT + timedelta(seconds=1))
    second = replace(c, 'ws-second-accident', _AT + timedelta(seconds=2))
    store.remember(b.content, author=MemoryAuthor(workspace_id='ws-independent'), now=_AT + timedelta(seconds=3))
    backup = store.backup_to(tmp_path / 'before-second-cancellation.enc') if restore else None
    if restore:
        revert_correction(store, second, now=_AT + timedelta(seconds=4))

    config, location = store.authority_config, store.database.store_path
    forget_at = _AT + timedelta(seconds=5)
    schedule_forget(config, plan_forget(config, reference=a.id, now=forget_at), now=forget_at)
    due = forget_at + FORGET_DELAY + timedelta(seconds=1)
    assert execute_due_forgets(config, now=due, store=store)
    assert store.get(a.id) is None
    with ErasureAuthority.open(config.memory_root.parent, key_config=config) as authority:
        decision = authority.exclusions().cancellations[first]
        assert decision.reference_map[decision.targets[0].commitment].record_id is None
        assert decision.snapshot(decision.winner) is not None
    if restore:
        store.close()
        shutil.copy2(backup, location)
    else:
        revert_correction(store, second, now=due + timedelta(seconds=1))
        store.close()
    with closing(MemoryStore(config)) as recovered:
        assert recovered.get(a.id) is None
        assert recovered.get(c.id).is_current
        winner = recovered.get(b.id)
        assert winner.is_current and winner.incarnation_id == b.incarnation_id
        assert winner.metadata['corroboration_origins'] == ['ws-original', 'ws-independent']


def test_a_cancellation_recovered_from_a_backup_keeps_who_made_it(store, tmp_path):
    from tests._helpers.stored_corrections import stored_decision

    a, _b, correction = _replace(store)
    backup = store.backup_to(tmp_path / 'before-cancellation.enc')
    config, location = store.authority_config, store.database.store_path
    revert_correction(store, correction, now=_AT + timedelta(seconds=1),
                      author=MemoryAuthor(client='the-client', model='the-model', session='the-session'))
    store.close()
    shutil.copy2(backup, location)

    with closing(MemoryStore(config)) as recovered:
        reverted = [event for event in recovered.subject_events_for_record(a.id)
                    if event.event_type.value == 'correction_reverted']

        decision = stored_decision(recovered.database, correction)
        entry, = reverted
        assert entry.event_id in {slot['undo_entry_id'] for slot in decision['participants']}
        author = decision['undo']['attribution']
        assert (author['client'], author['model'], author['session']) == ('the-client', 'the-model', 'the-session')


@pytest.mark.parametrize('forgotten_role', ['target', 'winner'])
def test_reverse_order_undo_survives_forgetting_a_later_participant(store, forgotten_role):
    from daecore.memory.forget import (
        FORGET_DELAY,
        execute_due_forgets,
        plan_forget,
        schedule_forget,
    )
    from daecore.memory.records.citations import CitationInput

    a, b, first = _replace(store)
    c = store.remember('Another accidentally replaced policy.', now=_AT + timedelta(seconds=1)).record
    evidence = store.remember('Independent evidence.', now=_AT).record
    target, winner = (c, b) if forgotten_role == 'target' else (b, c)
    second = supersede_record(store, target.id, CorrectionRequest(
        reason='An accidental reuse.', now=_AT + timedelta(seconds=1),
        citations=(CitationInput(evidence.id),),
        expected_revisions=reviewed_revisions(store, target.id, winner=store.get(winner.id)),
    ), replacement=Replacement(store.get(winner.id)))
    revert_correction(store, second['correction_id'], now=_AT + timedelta(seconds=2))
    config = store.authority_config
    forget_at = _AT + timedelta(seconds=3)
    schedule_forget(config, plan_forget(config, reference=c.id, now=forget_at), now=forget_at)
    due = forget_at + FORGET_DELAY + timedelta(seconds=1)
    assert execute_due_forgets(config, now=due, store=store)
    revert_correction(store, first, now=due + timedelta(seconds=1))
    assert store.get(a.id).is_current
    assert store.get(b.id) is None and store.get(c.id) is None
