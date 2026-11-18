"""What correction history records, its own readers read back unchanged."""
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.correction_state import review_retirement
from daecore.memory.records.authorship import ATTRIBUTION_FIELDS, UNATTRIBUTED, author_chain
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import (
    CorrectionHistoryError,
    WinnerDisposition,
)
from daecore.memory.records.correction_history.derivation import (
    AdoptionSlot,
    DerivedState,
    observed,
)
from daecore.memory.records.correction_history.recording import (
    UndoBinding,
    canceled_target_entry,
    correction_entries,
    prepare_correction,
    prepare_readoption,
    readoption_entries,
    record_inverse_effects,
    replacement_undo_entry,
    target_undo_entry,
)
from daecore.memory.records.correction_history.snapshots import (
    retirement_snapshot,
    retirement_state,
    winner_snapshot,
)
from daecore.memory.records.correction_history.validation import validate_canceled_correction
from daecore.memory.records.remember import ReadoptionIntent
from daecore.memory.records.schema import MemoryEvent
from tests._helpers.event_correction_operation import CorrectionHistory
from tests._helpers.event_correction_replay import correction_state_conflicts, decode
from tests._helpers.evidence_ids import corr_ref, evt_ref, mem_ref
from tests._helpers.memory_revisions import reviewed_revisions

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 15, tzinfo=UTC)


def _merge(store):
    targets = [store.remember(f'A retained claim, version {number}.', now=NOW).record for number in (1, 2)]
    winner = store.remember('The merged claim.', now=NOW).record
    entries = prepare_correction(
        correction_id=corr_ref('merge'), mode='merge', reason='Two claims say one thing.', at=NOW,
        attribution=UNATTRIBUTED.attribution, target_ids=[target.id for target in targets],
        snapshots={target.id: retirement_snapshot(target) for target in targets}, winner_id=winner.id,
        winner_incarnation=winner.incarnation_id, disposition=WinnerDisposition.CREATED, winner_before=None,
        incoming_before=None, assertions=[], citation_effects=[],
    ).entries
    # The old decoder only reads the target entries, as the old format had no entry on the replacement.
    return targets, winner, [event for event in entries if event.event_type is MemoryEventType.SUPERSEDED]


def test_a_recorded_correction_reads_back_as_the_same_complete_decision(store):
    targets, winner, entries = _merge(store)
    assessment = CorrectionHistory(corr_ref('merge'), entries).assessment()
    assert (assessment.complete, assessment.canceled, assessment.description) == (True, False, 'kept')
    operation = assessment.operation
    assert (operation.public_id, operation.kind) == (corr_ref('merge'), 'merge')
    assert (operation.reason, operation.at, operation.recorded_on) == ('Two claims say one thing.', NOW, targets[0].id)
    assert [part.known_id for part in operation.targets] == [target.id for target in targets]
    assert [part.preimage for part in operation.targets] == [retirement_snapshot(target) for target in targets]
    assert [part.event_id for part in operation.targets] == [entry.event_id for entry in entries]
    assert (operation.winner_id, operation.winner_incarnation) == (winner.id, winner.incarnation_id)
    assert operation.disposition is WinnerDisposition.CREATED and operation.winner.preimage is None
    assert operation.ownership.anchor_event_id == entries[0].event_id and operation.ownership.owned_event_ids == ()
    # With every target present, the stored description carries no forgotten-target count at all.
    assert operation.forgotten_targets == 0 and 'forgotten_targets' not in entries[0].metadata['operation']


def test_a_correction_never_has_two_replacements(store):
    _targets, _winner, entries = _merge(store)
    operation = CorrectionHistory(corr_ref('merge'), entries).operation()
    another = replace(operation.winner, memory_id=mem_ref('another replacement'))
    with pytest.raises(ValueError, match='at most one replacement'):
        replace(operation, participants=(*operation.participants, another))


def test_a_recorded_undo_reads_back_as_the_undo_of_that_decision(store):
    target = store.remember('A claim retired by accident.', now=NOW).record
    correction = corr_ref('retire')
    entries = prepare_correction(
        correction_id=correction, mode='retire', reason='Retired by accident.', at=NOW,
        attribution=UNATTRIBUTED.attribution, target_ids=[target.id],
        snapshots={target.id: retirement_snapshot(target)}, winner_id=None, winner_incarnation=None,
        disposition=WinnerDisposition.NONE, winner_before=None, incoming_before=None, assertions=[],
        citation_effects=[],
    ).entries
    anchor, commitment = entries[0].event_id, 'c' * 64
    binding = UndoBinding(correction_id=correction, anchor_event_id=anchor, recorded_on=target.id, mode='retire',
                          commitment=commitment, attribution=UNATTRIBUTED.attribution, at=NOW + timedelta(seconds=1))
    undo = [target_undo_entry(binding, target, event_id=evt_ref('undo'), replacement_id=None)]
    record_inverse_effects(undo)
    history = CorrectionHistory(correction, [*entries, *undo])
    assert history.assessment().canceled and history.undone
    assert history.inverse_applied({evt_ref('undo')}, correction_id=correction, anchor_event_id=anchor,
                                   commitment=commitment)
    # Replaying the recorded retirement and its undo leaves the memory exactly as it is now: current.
    assert correction_state_conflicts({target.id: target}, [*entries, *undo]) == set()


def test_an_undo_that_leaves_out_its_replacement_reads_back_as_nothing_not_even_its_facts(store):
    target = store.remember('An earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    correction = corr_ref('replace')
    entries = prepare_correction(
        correction_id=correction, mode='replace', reason='Policy changed.', at=NOW,
        attribution=UNATTRIBUTED.attribution, target_ids=[target.id],
        snapshots={target.id: retirement_snapshot(target)}, winner_id=winner.id,
        winner_incarnation=winner.incarnation_id, disposition=WinnerDisposition.REUSED_CURRENT,
        winner_before=winner_snapshot(winner), incoming_before=None, assertions=[], citation_effects=[],
    ).entries
    binding = UndoBinding(correction_id=correction, anchor_event_id=entries[0].event_id, recorded_on=target.id,
                          mode='replace', commitment='c' * 64, attribution=UNATTRIBUTED.attribution,
                          at=NOW + timedelta(seconds=1))
    undo = [target_undo_entry(binding, target, event_id=evt_ref('undo-target'), replacement_id=winner.id),
            replacement_undo_entry(binding, winner, event_id=evt_ref('undo-winner'),
                                   disposition=WinnerDisposition.REUSED_CURRENT, canceled_assertions=[],
                                   canceled_citations=[])]
    record_inverse_effects(undo)
    entries = [entry for entry in entries if entry.event_type is MemoryEventType.SUPERSEDED]
    assert CorrectionHistory(correction, [*entries, *undo]).assessment().canceled
    # The history keeps everything the undo restores, so the undo must account for the replacement as well. One
    # that does not proves nothing, and even the correction's facts are not read past it.
    partial = CorrectionHistory(correction, [*entries, undo[0]])
    for read in (partial.assessment, partial.operation):
        with pytest.raises(CorrectionHistoryError, match='retained winner'):
            read()


def test_an_undos_record_of_its_created_replacement_is_read_only_when_asked_for(store):
    target = store.remember('A claim retired by accident.', now=NOW).record
    correction = corr_ref('retire')
    entries = prepare_correction(
        correction_id=correction, mode='retire', reason='Retired by accident.', at=NOW,
        attribution=UNATTRIBUTED.attribution, target_ids=[target.id],
        snapshots={target.id: retirement_snapshot(target)}, winner_id=None, winner_incarnation=None,
        disposition=WinnerDisposition.NONE, winner_before=None, incoming_before=None, assertions=[],
        citation_effects=[],
    ).entries
    binding = UndoBinding(correction_id=correction, anchor_event_id=entries[0].event_id, recorded_on=target.id,
                          mode='retire', commitment='c' * 64, attribution=UNATTRIBUTED.attribution,
                          at=NOW + timedelta(seconds=1))
    undo = target_undo_entry(binding, target, event_id=evt_ref('undo'), replacement_id=None)
    record_inverse_effects([undo])
    undo.metadata['winner_after'] = None
    # A dependency check that never needs the recorded state must not fail on it, so reading the view succeeds
    # and only asking it for a value reads the damaged record.
    state = CorrectionHistory(correction, [*entries, undo]).created_replacement_state()
    with pytest.raises(AttributeError):
        _ = state.incarnation_id


def _committed_recordings(store, monkeypatch):
    """Every prepared recording a correction commits, in commit order."""
    committed = []
    commit = store.database.commit_operation

    def record(records, recording, **options):
        committed.append(recording)
        return commit(records, recording, **options)

    monkeypatch.setattr(store.database, 'commit_operation', record)
    return committed


def _correct(store, target, winner=None, *, created=False):
    replacement = (None if winner is None else Replacement(winner, created=True, activate=True) if created
                   else Replacement(store.get(winner.id)))
    return supersede_record(store, target.id, CorrectionRequest(
        reason='The policy changed.', now=NOW,
        expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=created),
    ), replacement=replacement)


@pytest.mark.parametrize('disposition', list(WinnerDisposition))
def test_a_correction_commits_the_facts_it_captured_before_changing_anything(store, monkeypatch, disposition):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = None
    if disposition is WinnerDisposition.CREATED:
        winner = store.remember('The new policy.', _pending_winner_for=target.id, now=NOW).record
    elif disposition is WinnerDisposition.REUSED_CURRENT:
        winner = store.remember('The current policy.', now=NOW).record
    elif disposition is WinnerDisposition.REOPENED_RETIRED:
        # The earlier policy was replaced; correcting its replacement now reopens it.
        winner, target = target, store.remember('The policy that replaced it.', now=NOW).record
        _correct(store, winner, target)
    # Frozen before the correction, independently of the writer's own capture.
    expected_target = retirement_snapshot(store.get(target.id))
    expected_winner = (winner_snapshot(store.get(winner.id))
                       if disposition in {WinnerDisposition.REUSED_CURRENT, WinnerDisposition.REOPENED_RETIRED}
                       else None)
    committed = _committed_recordings(store, monkeypatch)
    _correct(store, target, winner, created=disposition is WinnerDisposition.CREATED)
    (recording,) = committed
    operation = recording.operation
    assert operation.disposition is disposition
    assert [part.preimage for part in operation.targets] == [expected_target]
    assert (operation.winner.preimage if operation.winner is not None else None) == expected_winner
    # What the store kept decodes to exactly the facts the writer committed, and every effect the correction
    # owns on its replacement is bound to it as those facts say.
    history = store.database.correction_history(operation.public_id)
    assert history.operation() == operation
    if winner is not None:
        winner_timeline = store.subject_events_for_record(winner.id)
        marker, = [entry for entry in winner_timeline if entry.event_id == operation.winner.event_id]
        assert marker.event_type is MemoryEventType.CORRECTION_PARTICIPANT and marker.metadata == {} and marker.reason is None
        assert marker.event_id not in operation.ownership.owned_event_ids
        owned = history.owned_effects(winner_timeline)
        assert tuple(event.event_id for event in owned) == operation.ownership.owned_event_ids
    stored = {event.event_id: event.to_dict() for event in store.list_events()}
    assert [stored[entry.event_id] for entry in recording.entries] == [entry.to_dict() for entry in recording.entries]


def test_a_prepared_correction_shares_no_state_with_what_it_was_made_from_or_its_entries(store):
    target = store.remember('The current policy.', now=NOW).record
    # A retired replacement, which the correction reopens and so records what relied on it before.
    winner = store.remember('An older policy.', now=NOW).record
    _correct(store, winner)
    winner = store.get(winner.id)
    correction = corr_ref('replace')
    snapshots, before = {target.id: retirement_snapshot(target)}, winner_snapshot(winner)
    assertion = MemoryEvent(record_id=winner.id, event_type=MemoryEventType.REAFFIRMED, created_at=NOW,
                            metadata={'correction_id': correction, **UNATTRIBUTED.attribution,
                                      'assertion': UNATTRIBUTED.assertion})
    unbound = deepcopy(assertion.metadata)
    incoming = [{'kind': 'memory', 'identity': mem_ref('relies on it'), 'subject': winner.id, 'signature': 'a' * 64}]
    recording = prepare_correction(
        correction_id=correction, mode='replace', reason='The policy changed.', at=NOW,
        attribution=UNATTRIBUTED.attribution, target_ids=[target.id], snapshots=snapshots, winner_id=winner.id,
        winner_incarnation=winner.incarnation_id, disposition=WinnerDisposition.REOPENED_RETIRED,
        winner_before=before, incoming_before=incoming, assertions=[assertion], citation_effects=[],
    )
    # The assertion is bound to the correction's description as a copy; the one passed in is unchanged.
    bound = recording.entries[-1]
    assert (bound.event_id, bound.metadata['operation_head']) == (assertion.event_id, recording.entries[0].event_id)
    assert assertion.metadata == unbound
    # The same facts always render the same entries, and only with the effects they own.
    again = correction_entries(recording.operation, assertions=[assertion], citation_effects=[])
    assert [entry.to_dict() for entry in again] == [entry.to_dict() for entry in recording.entries]
    with pytest.raises(ValueError, match='not the ones the correction owns'):
        correction_entries(recording.operation, assertions=[], citation_effects=[])
    # Changing what the writer captured, or what was rendered, leaves the facts as they were.
    facts = deepcopy(recording.operation)
    snapshots[target.id]['authors'].append({'changed': True})
    before['linked_memory_ids'].append(mem_ref('changed'))
    recording.entries[0].metadata['snapshot']['invalid_at'] = 'changed'
    recording.entries[0].metadata['operation']['winner_before']['provenance'] = {}
    incoming[0]['identity'] = 'changed'
    recording.entries[0].metadata['operation']['incoming_before'].append({'changed': True})
    assert recording.operation == facts
    # The bound copy shares nothing nested with the assertion passed in.
    bound.metadata['assertion']['origin'] = 'changed'
    assert assertion.metadata == unbound


def test_every_entry_an_undo_writes_carries_the_time_the_undo_was_decided(store):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    correction = _correct(store, target, winner)['correction_id']
    undone_at = NOW + timedelta(minutes=5)
    revert_correction(store, correction, now=undone_at)
    undo = [event for event in store.list_events() if event.event_type is MemoryEventType.CORRECTION_REVERTED]
    # The replacement stays, so the undo writes an entry for it as well as for the restored memory.
    assert sorted(event.record_id for event in undo) == sorted([target.id, winner.id])
    assert {event.created_at for event in undo} == {undone_at}


def _retired_chain(store):
    """Three policies, each replaced by the next, the last retired with no replacement."""
    earlier, middle, last = (store.remember(body, now=NOW).record
                             for body in ('The earlier policy.', 'The middle policy.', 'The last policy.'))
    _correct(store, earlier, middle)
    _correct(store, middle, last)
    _correct(store, last)
    return earlier


def test_a_readoption_commits_the_path_it_captured_before_reopening_it(store, monkeypatch):
    earlier = _retired_chain(store)
    review = review_retirement(store.database, earlier.id)
    # Frozen before the readoption: the subject and the terminal both change when the path reopens.
    expected = [(record.id, record.incarnation_id, retirement_state(record))
                for record in (store.get(item.record.id) for item in review.path)]
    committed = _committed_recordings(store, monkeypatch)
    result = store.remember(earlier.content, readopt=ReadoptionIntent(review.token, 'The earlier policy applies.'),
                            now=NOW + timedelta(days=1))
    (recording,) = committed
    operation = recording.operation
    assert (operation.kind, operation.recorded_on, operation.participants) == ('readopt', earlier.id, operation.path)
    assert [(part.memory_id, part.incarnation_id, part.preimage) for part in operation.path] == expected
    # One identity, minted once, names the stored entry, the result and the subject's author entry.
    (entry,) = [entry for entry in recording.entries if entry.event_type is MemoryEventType.READOPTED]
    assert entry.event_id == operation.public_id == result.adoption_event_id
    assert author_chain(store.get(earlier.id))[-1]['adoption_event_id'] == operation.public_id
    # What the store kept reads back as these facts, slot by slot.
    stored = next(event for event in store.list_events() if event.event_id == operation.public_id)
    assert (stored.record_id, stored.created_at, stored.reason) == (operation.recorded_on, operation.at,
                                                                     operation.reason)
    assert {key: stored.metadata[key] for key in ATTRIBUTION_FIELDS} == operation.attribution
    assert stored.metadata['assertion'] == operation.assertion
    (step,) = decode([stored]).steps
    assert step.path() == [
        AdoptionSlot(part.memory_id, observed(part.incarnation_id), DerivedState.from_captured(part.preimage))
        for part in operation.path]


def test_a_prepared_readoption_shares_no_state_with_its_path_or_its_entry(store):
    earlier = _retired_chain(store)
    path = [store.get(item.record.id) for item in review_retirement(store.database, earlier.id).path]
    assertion = dict(UNATTRIBUTED.assertion)
    recording = prepare_readoption(memory_id=earlier.id, path=path, at=NOW, reason='The earlier policy applies.',
                                   attribution=UNATTRIBUTED.attribution, assertion=assertion)
    # The same facts always render the same entry.
    assert [entry.to_dict() for entry in readoption_entries(recording.operation)] == [
        entry.to_dict() for entry in recording.entries]
    # Changing the path records, the assertion passed in or the rendered entry leaves the facts as they were.
    facts = deepcopy(recording.operation)
    path[0].closed_by, path[-1].invalid_at = None, None
    assertion['workspace_id'] = 'changed'
    recording.entries[0].metadata['path'][0]['succession']['state'] = 'changed'
    recording.entries[0].metadata['assertion']['origin'] = 'changed'
    assert recording.operation == facts


def test_a_canceled_target_entry_keeps_its_decision_without_its_reason(store):
    _targets, _winner, entries = _merge(store)
    canceled_at = (NOW + timedelta(seconds=2)).isoformat().replace('+00:00', 'Z')
    kept = canceled_target_entry(entries[1], commitment='d' * 64, canceled_at=canceled_at)
    assert (kept.event_id, kept.record_id, kept.created_at) == (entries[1].event_id, entries[1].record_id, NOW)
    assert kept.event_type is MemoryEventType.CANCELED_CORRECTION and kept.reason is None
    assert kept.metadata == {**entries[1].metadata, 'cancellation_commitment': 'd' * 64, 'canceled_at': canceled_at}
    validate_canceled_correction(kept)
