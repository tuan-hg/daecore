"""What correction history records, its own readers read back unchanged."""
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.records.authorship import UNATTRIBUTED
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.occurrences import (
    CorrectionHistoryError,
    WinnerDisposition,
    retirement_snapshot,
    validate_canceled_correction,
    winner_snapshot,
)
from daecore.memory.records.correction_history.operations import CorrectionHistory
from daecore.memory.records.correction_history.recording import (
    UndoBinding,
    canceled_target_entry,
    correction_entries,
    record_inverse_effects,
    replacement_undo_entry,
    target_undo_entry,
)
from daecore.memory.records.correction_history.replay import correction_state_conflicts
from tests._helpers.evidence_ids import corr_ref, evt_ref

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 15, tzinfo=UTC)


def _merge(store):
    targets = [store.remember(f'A retained claim, version {number}.', now=NOW).record for number in (1, 2)]
    winner = store.remember('The merged claim.', now=NOW).record
    entries = correction_entries(
        correction_id=corr_ref('merge'), mode='merge', reason='Two claims say one thing.', at=NOW,
        attribution=UNATTRIBUTED.attribution, target_ids=[target.id for target in targets],
        snapshots={target.id: retirement_snapshot(target) for target in targets}, winner_id=winner.id,
        winner_incarnation=winner.incarnation_id, disposition=WinnerDisposition.CREATED, winner_before=None,
        incoming_before=None, assertions=[], citation_effects=[],
    )
    return targets, winner, entries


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


def test_a_recorded_undo_reads_back_as_the_undo_of_that_decision(store):
    target = store.remember('A claim retired by accident.', now=NOW).record
    correction = corr_ref('retire')
    entries = correction_entries(
        correction_id=correction, mode='retire', reason='Retired by accident.', at=NOW,
        attribution=UNATTRIBUTED.attribution, target_ids=[target.id],
        snapshots={target.id: retirement_snapshot(target)}, winner_id=None, winner_incarnation=None,
        disposition=WinnerDisposition.NONE, winner_before=None, incoming_before=None, assertions=[],
        citation_effects=[],
    )
    anchor, commitment = entries[0].event_id, 'c' * 64
    binding = UndoBinding(correction_id=correction, anchor_event_id=anchor, recorded_on=target.id, mode='retire',
                          commitment=commitment, attribution=UNATTRIBUTED.attribution)
    undo = [target_undo_entry(binding, target, event_id=evt_ref('undo'), at=NOW + timedelta(seconds=1),
                              replacement_id=None)]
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
    entries = correction_entries(
        correction_id=correction, mode='replace', reason='Policy changed.', at=NOW,
        attribution=UNATTRIBUTED.attribution, target_ids=[target.id],
        snapshots={target.id: retirement_snapshot(target)}, winner_id=winner.id,
        winner_incarnation=winner.incarnation_id, disposition=WinnerDisposition.REUSED_CURRENT,
        winner_before=winner_snapshot(winner), incoming_before=None, assertions=[], citation_effects=[],
    )
    binding = UndoBinding(correction_id=correction, anchor_event_id=entries[0].event_id, recorded_on=target.id,
                          mode='replace', commitment='c' * 64, attribution=UNATTRIBUTED.attribution)
    at = NOW + timedelta(seconds=1)
    undo = [target_undo_entry(binding, target, event_id=evt_ref('undo-target'), at=at, replacement_id=winner.id),
            replacement_undo_entry(binding, winner, event_id=evt_ref('undo-winner'), at=at,
                                   disposition=WinnerDisposition.REUSED_CURRENT, canceled_assertions=[],
                                   canceled_citations=[])]
    record_inverse_effects(undo)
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
    entries = correction_entries(
        correction_id=correction, mode='retire', reason='Retired by accident.', at=NOW,
        attribution=UNATTRIBUTED.attribution, target_ids=[target.id],
        snapshots={target.id: retirement_snapshot(target)}, winner_id=None, winner_incarnation=None,
        disposition=WinnerDisposition.NONE, winner_before=None, incoming_before=None, assertions=[],
        citation_effects=[],
    )
    binding = UndoBinding(correction_id=correction, anchor_event_id=entries[0].event_id, recorded_on=target.id,
                          mode='retire', commitment='c' * 64, attribution=UNATTRIBUTED.attribution)
    undo = target_undo_entry(binding, target, event_id=evt_ref('undo'), at=NOW + timedelta(seconds=1),
                             replacement_id=None)
    record_inverse_effects([undo])
    undo.metadata['winner_after'] = None
    # A dependency check that never needs the recorded state must not fail on it, so reading the view succeeds
    # and only asking it for a value reads the damaged record.
    state = CorrectionHistory(correction, [*entries, undo]).created_replacement_state()
    with pytest.raises(AttributeError):
        _ = state.incarnation_id


def test_a_canceled_target_entry_keeps_its_decision_without_its_reason(store):
    _targets, _winner, entries = _merge(store)
    canceled_at = (NOW + timedelta(seconds=2)).isoformat().replace('+00:00', 'Z')
    kept = canceled_target_entry(entries[1], commitment='d' * 64, canceled_at=canceled_at)
    assert (kept.event_id, kept.record_id, kept.created_at) == (entries[1].event_id, entries[1].record_id, NOW)
    assert kept.event_type is MemoryEventType.CANCELED_CORRECTION and kept.reason is None
    assert kept.metadata == {**entries[1].metadata, 'cancellation_commitment': 'd' * 64, 'canceled_at': canceled_at}
    validate_canceled_correction(kept)
