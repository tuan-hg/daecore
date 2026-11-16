"""The derivation's rules for what a timeline step does to a memory's expected retirement state."""
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.records.authorship import UNATTRIBUTED
from daecore.memory.records.correction_history.derivation import (
    OPEN,
    Derivation,
    DerivedState,
    History,
    RouteObservation,
    compare,
    derive,
)
from daecore.memory.records.correction_history.occurrences import (
    WinnerDisposition,
    retirement_snapshot,
)
from daecore.memory.records.correction_history.operations import UNKNOWN
from daecore.memory.records.correction_history.recording import prepare_correction
from daecore.memory.records.correction_history.replay import decode
from daecore.memory.records.succession import UNAVAILABLE_SUCCESSION, SuccessionEndpoint
from daecore.time_utils import format_time
from tests._helpers.evidence_ids import corr_ref, mem_ref

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 16, tzinfo=UTC)


@dataclass(frozen=True)
class _Administrative:
    """A step no stored history yet records: a route forgetting changed, or a staged replacement abandoned."""

    step: str
    memory_id: str
    fault_ref: str
    closing: tuple = ()
    instance: str | None = None
    new_route: SuccessionEndpoint | None = None
    staged_at: str = ''

    def period(self):
        return self.closing

    def subject_instance(self):
        return self.instance

    def route(self):
        return self.new_route

    def created_at(self):
        return self.staged_at

    def staged_instance(self):
        return self.instance


def _replaced(store):
    """A replacement of one memory, decoded as the derivation's history."""
    target = store.remember('An earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    history = decode(prepare_correction(
        correction_id=corr_ref('replace'), mode='replace', reason='Policy changed.', at=NOW,
        attribution=UNATTRIBUTED.attribution, target_ids=[target.id],
        snapshots={target.id: retirement_snapshot(target)}, winner_id=winner.id,
        winner_incarnation=winner.incarnation_id, disposition=WinnerDisposition.CREATED, winner_before=None,
        incoming_before=None, assertions=[], citation_effects=[],
    ).entries)
    return target, winner, history


def _record(memory_id, state, instance):
    return SimpleNamespace(id=memory_id, incarnation_id=instance, closed_by=state.closed_by, is_current=False,
                           superseded_by=state.superseded_by, succession=state.succession,
                           invalid_at=datetime.fromisoformat(state.invalid_at) if state.invalid_at else None)


def _with(history, *steps, observations=()):
    return History(history.corrections, (*history.steps, *steps), observations, history.faults)


def test_a_continuation_changes_only_the_route_of_the_period_it_names(store):
    target, _winner, history = _replaced(store)
    survivor = SuccessionEndpoint('successor', mem_ref('survivor'), 'f' * 64)
    period = (corr_ref('replace'), format_time(NOW))
    continued = _Administrative('continue', target.id, 'op-continue', period, target.incarnation_id, survivor)
    derivation = derive(_with(history, continued))
    state = derivation.expected[target.id].state
    # The period stays as the correction closed it; only where it leads changes.
    assert state.period == period
    assert (state.superseded_by, state.succession) == (survivor.target_id, survivor)
    assert derivation.faults == set()


def test_a_continuation_outranks_a_route_recorded_for_the_same_period_without_an_order(store):
    target, winner, history = _replaced(store)
    period = (corr_ref('replace'), format_time(NOW))
    older = RouteObservation(target.id, *period, SuccessionEndpoint('successor', mem_ref('older'), 'c' * 64))
    continued = _Administrative('continue', target.id, 'op-continue', period, target.incarnation_id,
                                UNAVAILABLE_SUCCESSION)
    derivation = derive(_with(history, continued, observations=(older,)))
    replacement = {winner.id: _record(winner.id, OPEN, winner.incarnation_id)}
    unavailable = DerivedState(period[1], None, period[0], UNAVAILABLE_SUCCESSION)
    stale = DerivedState(period[1], older.route.target_id, period[0], older.route)
    for state, conflicts in ((unavailable, set()), (stale, {target.id})):
        records = {**replacement, target.id: _record(target.id, state, target.incarnation_id)}
        assert compare(derivation, records).conflicts == conflicts


def test_a_recorded_route_applies_only_to_the_period_it_names():
    memory, correction = mem_ref('retired'), corr_ref('replace')
    closed_at, earlier = NOW, NOW - timedelta(days=1)
    elsewhere = SuccessionEndpoint('successor', mem_ref('elsewhere'), 'c' * 64)
    derivation = Derivation(closings={correction: ((memory, closed_at),)},
                            observations=(RouteObservation(memory, correction, format_time(earlier), elsewhere),))
    current = DerivedState(format_time(closed_at), None, correction, UNAVAILABLE_SUCCESSION)
    derivation.remember(memory, current)
    pointed = DerivedState(current.invalid_at, elsewhere.target_id, correction, elsewhere)
    assert compare(derivation, {memory: _record(memory, current, 'a' * 64)}).conflicts == set()
    assert compare(derivation, {memory: _record(memory, pointed, 'a' * 64)}).conflicts == {memory}


def test_a_continuation_of_an_earlier_period_leaves_the_route_recorded_for_a_later_one():
    memory, correction = mem_ref('retired'), corr_ref('replace')
    at = format_time(NOW)
    elsewhere = SuccessionEndpoint('successor', mem_ref('elsewhere'), 'c' * 64)
    earlier = (corr_ref('earlier'), format_time(NOW - timedelta(days=1)))
    derivation = Derivation(closings={correction: ((memory, NOW),)},
                            observations=(RouteObservation(memory, correction, at, elsewhere),),
                            continued={(memory, earlier)})
    current = DerivedState(at, None, correction, UNAVAILABLE_SUCCESSION)
    derivation.remember(memory, current)
    pointed = DerivedState(at, elsewhere.target_id, correction, elsewhere)
    assert compare(derivation, {memory: _record(memory, pointed, 'a' * 64)}).conflicts == set()
    assert compare(derivation, {memory: _record(memory, current, 'a' * 64)}).conflicts == {memory}


def test_an_undo_of_history_written_before_descriptions_keeps_the_replacement_it_created():
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent

    target, winner, correction = mem_ref('target'), mem_ref('winner'), corr_ref('older')
    captured = {'incarnation_id': 'a' * 64, 'superseded_by': None, 'invalid_at': None, 'closed_by': None,
                'succession': None, 'authors': [], 'first_recorded': {'created_at': format_time(NOW), 'carried': {}}}
    closed = MemoryEvent(record_id=target, event_type=MemoryEventType.SUPERSEDED, created_at=NOW, reason='older',
                         metadata={'correction_id': correction, 'target_id': target, 'winner_id': winner,
                                   'replacement_created': True, 'winner_activated': False, 'snapshot': captured})
    undone_at = NOW + timedelta(seconds=1)
    # An older undo recorded no state it left.
    undone = MemoryEvent(record_id=target, event_type=MemoryEventType.CORRECTION_REVERTED, created_at=undone_at,
                         metadata={'correction_id': correction, 'target_id': target})
    history = decode([closed, undone])
    older = history.corrections[correction]
    assert (older.undo_records_states, older.undo_retains_created_winner) == (False, True)
    derivation = derive(history)
    assert derivation.faults == set()
    assert (derivation.expected[target].state, derivation.expected[target].instance) == (OPEN, 'a' * 64)
    # The replacement it created stays, closed by the undo and pointing back at the restored target.
    assert derivation.expected[winner].state == DerivedState(format_time(undone_at), target, None, None, False)


def test_a_continuation_for_another_period_or_instance_is_a_fault(store):
    target, _winner, history = _replaced(store)
    period = (corr_ref('replace'), format_time(NOW))
    stale = (period[0], format_time(NOW - timedelta(days=1)))
    for closing, instance in ((stale, target.incarnation_id), (period, 'd' * 64)):
        continued = _Administrative('continue', target.id, 'op-continue', closing, instance, UNAVAILABLE_SUCCESSION)
        derivation = derive(_with(history, continued))
        assert derivation.faults == {'op-continue'}
        assert derivation.expected[target.id].state.succession != UNAVAILABLE_SUCCESSION


def test_an_abandoned_staged_replacement_is_closed_at_its_creation_and_never_current():
    staged_at = format_time(NOW)
    abandoned = _Administrative('abandon', mem_ref('staged'), 'op-abandon', staged_at=staged_at, instance='e' * 64)
    derivation = derive(History({}, (abandoned,), (), frozenset()))
    expected = DerivedState(staged_at, None, None, UNAVAILABLE_SUCCESSION)
    assert derivation.expected[mem_ref('staged')].state.period == ('op-abandon', staged_at)
    assert compare(derivation, {mem_ref('staged'): _record(mem_ref('staged'), expected, 'e' * 64)}).conflicts == set()
    reopened = _record(mem_ref('staged'), OPEN, 'e' * 64)
    assert compare(derivation, {mem_ref('staged'): reopened}).conflicts == {mem_ref('staged')}


def test_abandoning_a_replacement_a_correction_already_activated_is_a_fault(store):
    _target, winner, history = _replaced(store)
    abandoned = _Administrative('abandon', winner.id, 'op-abandon', staged_at=format_time(NOW), instance='e' * 64)
    derivation = derive(_with(history, abandoned))
    assert derivation.faults == {'op-abandon'}
    assert derivation.expected[winner.id].state == OPEN
    assert derivation.expected[winner.id].instance == winner.incarnation_id


def test_two_periods_with_the_same_public_fields_stay_distinct_except_against_a_stored_record():
    at = format_time(NOW)
    first = DerivedState(at, None, None, UNAVAILABLE_SUCCESSION, closing='op-first')
    second = DerivedState(at, None, None, UNAVAILABLE_SUCCESSION, closing='op-second')
    assert not first.agrees(second)
    # A stored record names only the public owner, so it cannot tell the two apart.
    assert first.agrees(second, stored=True)


def test_an_instance_recorded_as_unknown_is_compared_strictly_until_the_final_record():
    memory = mem_ref('memory')
    derivation = Derivation()
    derivation.remember(memory, OPEN, instance='a' * 64)
    # A step that recorded no instance at all leaves the known one standing...
    assert derivation.permits(memory, OPEN)
    # ...but one that recorded its instance as unknown does not match a known instance.
    assert not derivation.permits(memory, OPEN, instance=UNKNOWN)
    closed = DerivedState(format_time(NOW), None, None, UNAVAILABLE_SUCCESSION)
    derivation.remember(memory, closed)
    assert derivation.expected[memory].instance == 'a' * 64
    stored = {memory: _record(memory, closed, 'b' * 64)}
    # A known instance must be the stored record's; an unknown one places no constraint on it.
    assert compare(derivation, stored).conflicts == {memory}
    derivation.remember(memory, closed, instance=UNKNOWN)
    comparison = compare(derivation, stored)
    assert (comparison.conflicts, comparison.compared) == (set(), {memory})
