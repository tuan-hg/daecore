"""The derivation's rules for what a timeline step does to a memory's expected retirement state."""
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.canonical.correction_rows import read_history
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.correction_history.derivation import (
    OPEN,
    Derivation,
    DerivedState,
    History,
    RouteObservation,
    compare,
    derive,
)
from daecore.memory.records.correction_history.operations import UNKNOWN
from daecore.memory.records.succession import UNAVAILABLE_SUCCESSION, SuccessionEndpoint
from daecore.time_utils import format_time
from tests._helpers.evidence_ids import corr_ref, mem_ref
from tests._helpers.memory_revisions import reviewed_revisions

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 16, tzinfo=UTC)


@dataclass(frozen=True)
class _Abandoned:
    """A staged replacement left without the target for which it was created."""

    memory_id: str
    fault_ref: str
    instance: str
    staged_at: str
    step = 'abandon'

    def created_at(self):
        return self.staged_at

    def staged_instance(self):
        return self.instance


def _replaced(store):
    """A replacement of one memory by wording created for it, as the derivation reads it from the store."""
    target = store.remember('An earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', _pending_winner_for=target.id, now=NOW).record
    supersede_record(store, target.id, CorrectionRequest(
        reason='Policy changed.', now=NOW,
        expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=True),
    ), replacement=Replacement(winner, created=True, activate=True))
    return target, store.get(winner.id), read_history(store.database._connection())

def _record(memory_id, state, instance):
    return SimpleNamespace(id=memory_id, incarnation_id=instance, closed_by=state.closed_by, is_current=False,
                           superseded_by=state.superseded_by, succession=state.succession,
                           invalid_at=datetime.fromisoformat(state.invalid_at) if state.invalid_at else None)


def _with(history, *steps, observations=()):
    return History(history.corrections, (*history.steps, *steps), observations, history.faults)


@pytest.mark.parametrize('earlier,other_instance', [(True, False), (False, True), (False, False)])
def test_a_saved_route_rebuilds_only_its_own_instance_and_period(earlier, other_instance):
    memory, correction = mem_ref('retired'), corr_ref('replace')
    route = SuccessionEndpoint('successor', mem_ref('elsewhere'), 'c' * 64)
    at = format_time(NOW)
    origin = DerivedState(at, None, correction, UNAVAILABLE_SUCCESSION)
    pointed = DerivedState(at, route.target_id, correction, route)
    derivation = Derivation(closings={correction: ((memory, NOW),)})
    derivation.remember(memory, origin, instance='a' * 64)
    recorded = RouteObservation(memory, correction, format_time(NOW - timedelta(days=1)) if earlier else at,
                                route, ('d' if other_instance else 'a') * 64)
    derivation.resolve_routes([recorded])
    rebuilt = origin if earlier or other_instance else pointed
    assert derivation.expected[memory].state == rebuilt
    assert compare(derivation, {memory: _record(memory, rebuilt, 'a' * 64)}).conflicts == set()
    wrong = pointed if rebuilt == origin else origin
    assert compare(derivation, {memory: _record(memory, wrong, 'a' * 64)}).conflicts == {memory}


def test_an_abandoned_staged_replacement_is_closed_at_its_creation_and_never_current():
    staged_at = format_time(NOW)
    abandoned = _Abandoned(mem_ref('staged'), 'op-abandon', staged_at=staged_at, instance='e' * 64)
    derivation = derive(History({}, (abandoned,), (), frozenset()))
    expected = DerivedState(staged_at, None, None, UNAVAILABLE_SUCCESSION)
    assert derivation.expected[mem_ref('staged')].state.period == ('op-abandon', staged_at)
    assert compare(derivation, {mem_ref('staged'): _record(mem_ref('staged'), expected, 'e' * 64)}).conflicts == set()
    reopened = _record(mem_ref('staged'), OPEN, 'e' * 64)
    assert compare(derivation, {mem_ref('staged'): reopened}).conflicts == {mem_ref('staged')}


def test_abandoning_a_replacement_a_correction_already_activated_is_a_fault(store):
    _target, winner, history = _replaced(store)
    abandoned = _Abandoned(winner.id, 'op-abandon', staged_at=format_time(NOW), instance='e' * 64)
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
