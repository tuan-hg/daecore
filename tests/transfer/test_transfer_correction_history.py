"""Moving a store preserves the authored history needed for safe correction undo."""
from __future__ import annotations

from contextlib import closing
from datetime import timedelta

import pytest

from daecore.config import load_config
from daecore.memory.correction import CorrectionDependencyError, revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.lifecycle import derive_lifecycle, is_qualifying_event
from daecore.memory.store import MemoryStore
from daecore.time_utils import utc_now
from daecore.transfer.contracts import TransferRefusal
from daecore.transfer.members import MEMBER_CORRECTION, MemberValidator, carried_correction
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import assert_retirements_match_decisions
from tests.transfer._harness import DESTINATION_USER, TransferHomes

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_decisions_remap_captured_links_and_preserve_the_writers_exact_attribution(homes, tmp_path):
    homes.seed_source(imported=False, owned=0)
    imported = 'imp_' + 'e' * 64
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        target, winner, linked = [store.remember(text).record for text in ('Old route.', 'New route.', 'Source note.')]
        supersede_record(store, target.id, CorrectionRequest(
            reason='Use the new route.', author=MemoryAuthor(model=imported, session='local-only'),
            expected_revisions=reviewed_revisions(store, target.id, winner=winner)), replacement=Replacement(winner))
        members = [(kind, item.to_dict()) for kind, item in store.database.iter_transfer_snapshot() if kind != 'meta']
    kind, data = members.pop()
    assert kind == MEMBER_CORRECTION
    state = next(slot['preimage'] for slot in data['participants'] if slot['role'] == 'winner')
    state.update(linked_memory_ids=[imported], authors=[{'model': imported}], provenance={'producer_history': [imported]})

    def check(decision):
        with MemberValidator().checking(tmp_path) as validator:
            for kind, payload in members:
                validator.observe(kind, payload)
            validator.observe(MEMBER_CORRECTION, decision)

    raw = carried_correction(data, {}, set())
    with pytest.raises(TransferRefusal, match='unconverted agent memory'):
        check(raw)
    missing = carried_correction(data, {imported: 'mem_' + 'f' * 64}, set())
    with pytest.raises(TransferRefusal, match='references memory outside'):
        check(missing)
    for erased, links in ((set(), [linked.id]), ({linked.id}, [])):
        carried = carried_correction(data, {imported: linked.id}, erased)
        saved = next(slot['preimage'] for slot in carried['participants'] if slot['role'] == 'winner')
        assert saved == {**state, 'linked_memory_ids': links}
        assert carried['operation']['attribution'] == {'client': None, 'model': imported, 'session': None}
        check(carried)
    misplaced = {**carried, 'operation': {**carried['operation'], 'position': [None, 1]}}
    with pytest.raises(TransferRefusal, match='out of order with its own entry'):
        check(misplaced)
    unbound = {**carried, 'participants': [{**slot, 'slot_key': 0} for slot in carried['participants']]}
    with pytest.raises(TransferRefusal, match='UNIQUE constraint'):
        check(unbound)


def test_a_carried_undo_accepts_a_reused_winner_and_refuses_a_retained_created_winner(homes, tmp_path):
    homes.seed_source(imported=False, owned=0)
    at = utc_now()
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        target, winner = [store.remember(text, now=at).record for text in ('First policy.', 'Current policy.')]
        correction = supersede_record(store, target.id, CorrectionRequest(
            reason='The policy changed.', now=at, expected_revisions=reviewed_revisions(store, target.id, winner=winner)),
            replacement=Replacement(winner))['correction_id']
        revert_correction(store, correction, now=at, author=MemoryAuthor(model='reviewer', session='local-session'))
        members = [(kind, item.to_dict()) for kind, item in store.database.iter_transfer_snapshot() if kind != 'meta']
    kind, data = members.pop()
    assert kind == MEMBER_CORRECTION and data['operation']['public_id'] == correction
    undo = data['undo']
    assert set(undo) == {'commitment', 'decided_at', 'attribution', 'position'}
    assert undo['attribution']['session'] == 'local-session'
    carried = carried_correction(data, {}, set())
    assert carried['undo'] == {**undo, 'attribution': {'client': None, 'model': 'reviewer', 'session': None}}

    def receive(member):
        with MemberValidator().checking(tmp_path) as validator:
            for kind, payload in members:
                validator.observe(kind, payload)
            validator.observe(MEMBER_CORRECTION, member)

    receive(carried)
    # A reused replacement survives. The same identified slot contradicts an undo claiming it created that winner.
    invalid = {**carried, 'operation': {**carried['operation'], 'disposition': 'created'},
               'participants': [{**slot, 'preimage': None} if slot['role'] == 'winner' else slot
                                for slot in carried['participants']]}
    with pytest.raises(TransferRefusal, match='removes the replacement its correction created'):
        receive(invalid)


def test_export_preserves_the_owned_effects_of_a_reused_winner(homes):
    homes.seed_source(imported=False, owned=0)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        at = utc_now()
        original, winner = [store.remember(body, now=at).record for body in ('The earlier policy.', 'The later policy.')]
        correction = supersede_record(store, original.id, CorrectionRequest(
            reason='The policy changed.', now=at,
            expected_revisions=reviewed_revisions(store, original.id, winner=winner),
        ), replacement=Replacement(winner))
        retired = store.get(original.id)
        assert (retired.superseded_by, retired.closed_by, retired.invalid_at) == (
            winner.id, correction['correction_id'], at)
        assert_retirements_match_decisions(store)
        ordered_ids = [event.event_id for event in store.list_events()]
    homes.prepare_destination()
    exported, outcome = homes.move()
    assert exported is not None and exported.ok and outcome.ok, (exported, outcome.to_dict())
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert [event.event_id for event in destination['event_list']
            if event.event_type is not MemoryEventType.ARRIVED] == ordered_ids
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        received = store.get(original.id)
        assert (received.superseded_by, received.closed_by, received.invalid_at) == (
            winner.id, correction['correction_id'], at)
        assert store.get(winner.id).is_current
        assert_retirements_match_decisions(store)
        revert_correction(store, correction['correction_id'])
        assert store.get(original.id).is_current and store.get(winner.id).is_current


def test_adding_memories_cannot_make_undo_safe_by_dropping_a_later_deliberate_save(homes):
    homes.seed_source(imported=False, owned=0)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        original = store.remember('The original procedure.').record
        replacement = store.remember('The replacement procedure.', _pending_winner_for=original.id).record
        correction = supersede_record(
            store, original.id, CorrectionRequest(
                reason='The original correction.',
                expected_revisions=reviewed_revisions(store, original.id),
            ), replacement=Replacement(replacement, created=True, activate=True),
        )
        store.remember(replacement.content)
        with pytest.raises(CorrectionDependencyError):
            revert_correction(store, correction['correction_id'])
    homes.prepare_destination()
    exported, outcome = homes.move()
    assert exported is not None and exported.ok and outcome.ok, (exported, outcome.to_dict())
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        before = [record.to_dict() for record in store.list_records(include_inactive=True)]
        with pytest.raises(CorrectionDependencyError):
            revert_correction(store, correction['correction_id'])
        assert [record.to_dict() for record in store.list_records(include_inactive=True)] == before


@pytest.mark.parametrize('created', [True, False], ids=['created-winner', 'reused-winner'])
def test_undo_preserves_an_independent_copy_absorbed_while_adding_memories(homes, created):
    from daecore.memory.records.continuity_provenance import CONTINUITY_PROVENANCE_KEY

    seeded = homes.seed_source(imported=True, owned=0)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        original = store.remember('The original local procedure.').record
        replacement = store.remember('The independently supported procedure.', author=MemoryAuthor(workspace_id='ws-original'),
                                     _pending_winner_for=original.id if created else None).record
        correction = supersede_record(
            store, original.id, CorrectionRequest(
                reason='The original correction.', author=MemoryAuthor(workspace_id='ws-correction'),
                expected_revisions=reviewed_revisions(store, original.id, winner=replacement, winner_created=created),
            ), replacement=Replacement(replacement, created=created, activate=created),
        )
    homes.add_native_records([replacement.content], seeded=seeded)
    homes.prepare_destination()
    exported, outcome = homes.move()
    assert exported is not None and exported.ok and outcome.ok, (exported, outcome.to_dict())
    assert outcome.offered_counts['combined_native_duplicates'] == 1
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        before = [record.to_dict() for record in store.list_records(include_inactive=True)]
        if created:
            with pytest.raises(CorrectionDependencyError):
                revert_correction(store, correction['correction_id'])
            assert [record.to_dict() for record in store.list_records(include_inactive=True)] == before
        else:
            continuity = store.get(replacement.id).metadata[CONTINUITY_PROVENANCE_KEY]
            revert_correction(store, correction['correction_id'])
            restored = store.get(replacement.id)
            assert store.get(original.id).is_current and restored.is_current
            assert restored.metadata[CONTINUITY_PROVENANCE_KEY] == continuity
            for key in ('producer_history', 'corroboration_origins'):
                assert restored.metadata.get(key) == replacement.metadata.get(key)
            assert_retirements_match_decisions(store)


def test_assertions_keep_their_authorship_across_moves_without_crediting_local_use(homes, tmp_path):
    homes.seed_source(imported=False, owned=0)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        at = utc_now() + timedelta(hours=2)
        record = store.remember('The operating procedure.', now=at).record
        store.remember(record.content, now=at, author=MemoryAuthor(client='codex-cli', model='test-model', session='local-session', workspace_id='source-workspace'))
        source_event = store.subject_events_for_record(record.id)[-1]
        assert is_qualifying_event(source_event)
    homes.prepare_destination()
    exported, outcome = homes.move()
    assert exported is not None and exported.ok and outcome.ok, (exported, outcome.to_dict())
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        events = store.subject_events_for_record(record.id)
        carried = next(event for event in events if event.event_id == source_event.event_id)
        assert carried.to_dict() == {
            **source_event.to_dict(),
            'metadata': {**source_event.metadata, 'session': None, 'lifecycle_credit': False},
        }
        assert not is_qualifying_event(carried)
        arrival = events[-1]
        assert arrival.event_type is MemoryEventType.ARRIVED
        for now in (arrival.created_at, at + timedelta(hours=1)):
            state = derive_lifecycle(created_at=record.created_at, events=events, undone=store.database.undone_effects_for_record(record.id), now=now)
            assert state.dormancy_basis_event_id == arrival.event_id
            assert state.credited_deliveries == 0
        store.remember(record.content, now=arrival.created_at + timedelta(seconds=1))
        local_event = store.subject_events_for_record(record.id)[-1]
        assert is_qualifying_event(local_event)
        assert store.get(record.id).dormancy_basis_event_id == local_event.event_id

    onward = TransferHomes(tmp_path / 'onward', source_user=DESTINATION_USER)
    onward.source = homes.destination
    onward.source_codex_root = homes.destination_codex_root
    onward.prepare_destination()
    exported, outcome = onward.move()
    assert exported is not None and exported.ok and outcome.ok, (exported, outcome.to_dict())
    with onward.receiving() as config, closing(MemoryStore(config)) as store:
        events = store.subject_events_for_record(record.id)
        assertions = [event for event in events if event.event_type is MemoryEventType.REAFFIRMED]
        assert [event.event_id for event in assertions] == [source_event.event_id, local_event.event_id]
        assert all(event.metadata['lifecycle_credit'] is False for event in assertions)
        assert store.get(record.id).dormancy_basis_event_id == events[-1].event_id
