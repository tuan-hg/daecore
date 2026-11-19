"""Erasure preserves a proved surviving successor without inventing history."""
from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.canonical.correction_row_data import RouteEvidence
from daecore.memory.canonical.correction_rows import read_operation
from daecore.memory.correction import CurrentReplacementRequiredError, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.correction_state import resolve_successor
from daecore.memory.forget import FORGET_DELAY, execute_due_forgets, plan_forget, schedule_forget
from daecore.memory.records.correction_history.operations import Absent
from daecore.memory.records.succession import (
    TERMINAL_SUCCESSION,
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
    prepare_surviving_successors,
)
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import assert_retirements_match_decisions
from tests._helpers.records import make_record

pytestmark = pytest.mark.usefixtures('frozen_forget_clock', 'forget_executor_authority')
_NOW = datetime(2026, 8, 29, 12, tzinfo=UTC)


def _replace(store, old, new, minute):
    return supersede_record(store, old.id, CorrectionRequest(
        reason='The configuration changed.', now=_NOW + timedelta(minutes=minute),
        expected_revisions=reviewed_revisions(store, old.id, winner=new),
    ), replacement=Replacement(new))


def test_scheduled_erasure_preserves_a_later_predecessors_current_successor(tmp_path):
    config = SimpleNamespace(repo_root=tmp_path / 'project', memory_root=tmp_path / 'home' / 'memory')
    store = MemoryStore(config)
    try:
        b = store.remember('Use port 3002.', now=_NOW).record
        request = schedule_forget(config, plan_forget(config, reference=b.id), now=_NOW)
        a = store.remember('Use port 3001.', now=_NOW + timedelta(minutes=1)).record
        c = store.remember('Use port 3003.', now=_NOW + timedelta(minutes=1)).record
        unrelated = store.remember('Unrelated policy.', now=_NOW + timedelta(minutes=1)).record
        original = _replace(store, a, b, 2)
        _replace(store, b, c, 3)
        before = store.observe(a.id)

        completed = execute_due_forgets(config, now=_NOW + FORGET_DELAY + timedelta(seconds=1), store=store)
        assert [item.request_id for item in completed] == [request.request_id]
        assert store.get(b.id) is None
        after = store.observe(a.id)
        assert after.record.superseded_by == c.id and not after.record.is_current
        assert after.record.closed_by == original['correction_id']
        assert after.record.invalid_at == before.record.invalid_at
        assert after.record.updated_at == before.record.updated_at
        assert after.memory_revision != before.memory_revision
        assert after.record.succession == SuccessionEndpoint('successor', c.id, c.incarnation_id)
        assert resolve_successor(after.record, store.get).last_available.id == c.id
        decision = read_operation(store.database._connection(), original['correction_id'])
        operation = decision.assessment.operation
        assert operation.winner.memory_id is Absent.ERASED
        target = next(place for place, slot in enumerate(operation.participants) if slot.known_id == a.id)
        assert decision.route_evidence[target] == RouteEvidence('forgotten', after.record.succession)
        assert operation.reason == 'The configuration changed.'
        assert_retirements_match_decisions(store)
        with pytest.raises(CurrentReplacementRequiredError):
            _replace(store, unrelated, after.record, 1500)
        _replace(store, c, after.record, 1501)
        assert store.get(a.id).is_current and store.get(a.id).succession is None
        assert not store.get(c.id).is_current
        assert_retirements_match_decisions(store)
    finally:
        store.close()


@pytest.mark.parametrize('ending', ['survivor', 'terminal', 'missing', 'unproved', 'cycle'])
def test_consecutive_erasure_distinguishes_known_endings_from_gaps(ending):
    b, c, d = [make_record(text, created_at=_NOW, updated_at=_NOW) for text in ('B', 'C', 'D')]
    b.superseded_by, b.invalid_at = c.id, _NOW
    b.succession = SuccessionEndpoint('successor', c.id, c.incarnation_id)
    c.invalid_at = _NOW
    c.succession = (TERMINAL_SUCCESSION if ending == 'terminal' else UNAVAILABLE_SUCCESSION if ending == 'unproved'
                    else SuccessionEndpoint('successor', b.id, b.incarnation_id) if ending == 'cycle'
                    else SuccessionEndpoint('successor', d.id, d.incarnation_id))
    c.superseded_by = c.succession.target_id
    records = {record.id: type(record).from_dict(record.to_dict()) for record in (b, c, d)
               if ending != 'missing' or record.id != d.id}
    endpoints = prepare_surviving_successors({b.id: b.incarnation_id, c.id: c.incarnation_id}, records.get)
    expected = (SuccessionEndpoint('successor', d.id, d.incarnation_id) if ending in {'survivor', 'missing'}
                else TERMINAL_SUCCESSION if ending == 'terminal' else UNAVAILABLE_SUCCESSION)
    assert endpoints == {b.id: expected, c.id: expected}


def test_a_missing_erased_record_does_not_discard_retained_successor_proof():
    b, c = make_record('B'), make_record('C')
    known = SuccessionEndpoint('successor', c.id, c.incarnation_id)
    assert prepare_surviving_successors({b.id: b.incarnation_id}, lambda _identity: None,
                                       retained={b.id: known}) == {b.id: known}


def test_retained_proof_also_skips_other_erased_instances():
    b, c, d = [make_record(text) for text in ('B', 'C', 'D')]
    endpoint = SuccessionEndpoint('successor', d.id, d.incarnation_id)
    known = {b.id: SuccessionEndpoint('successor', c.id, c.incarnation_id), c.id: endpoint}
    actual = prepare_surviving_successors({b.id: b.incarnation_id, c.id: c.incarnation_id},
                                         lambda _identity: None, retained=known)
    assert actual == {b.id: endpoint, c.id: endpoint}


@pytest.mark.parametrize('observed_state', ['terminal', 'successor'])
def test_an_older_copy_cannot_repair_a_route_that_was_unproved_at_erasure(observed_state):
    from daecore.memory.records.succession import reconcile_successions

    b, c = make_record('B'), make_record('C')
    observed = (TERMINAL_SUCCESSION if observed_state == 'terminal'
                else SuccessionEndpoint('successor', c.id, c.incarnation_id))
    assert reconcile_successions({b.id: observed}, {b.id: UNAVAILABLE_SUCCESSION}) == {
        b.id: UNAVAILABLE_SUCCESSION,
    }


def test_an_unavailable_hint_resolves_only_when_its_exact_surviving_instance_returns():
    c = make_record('Temporarily unavailable successor.')
    a = make_record('Predecessor retaining the proof.', successor=c)
    a.succession = SuccessionEndpoint('unavailable', c.id, c.incarnation_id)
    assert resolve_successor(a, lambda _id: None).state == 'unavailable'
    assert resolve_successor(a, {c.id: c}.get).state == 'current'
    replacement = make_record(c.content)
    assert resolve_successor(a, {replacement.id: replacement}.get).state == 'unavailable'
    assert type(a).from_dict(a.to_dict()).succession == a.succession


def test_preparation_does_not_retain_a_population_of_decoded_bodies():
    import weakref

    from daecore.memory.records.contracts import memory_id

    def content(number):
        return f'Record {number}: ' + 'x' * 16384

    identities = {memory_id(content(number)): number for number in range(1, 33)}
    targets = {identity: f'{number:064x}' for identity, number in identities.items()}
    references, peak = [], 0

    def read(identity):
        nonlocal peak
        record = make_record(content(identities[identity]), incarnation_id=targets[identity])
        references.append(weakref.ref(record))
        peak = max(peak, sum(reference() is not None for reference in references))
        return record

    assert set(prepare_surviving_successors(targets, read).values()) == {TERMINAL_SUCCESSION}
    assert peak <= 2, 'the graph cache must not keep the decoded population and its bodies resident'


def test_erasure_keeps_later_reopenings_when_a_prior_correction_subject_is_removed(tmp_path):
    config = SimpleNamespace(repo_root=tmp_path / 'project', memory_root=tmp_path / 'home' / 'memory')
    with closing(MemoryStore(config)) as store:
        b = store.remember('B chosen more than once.', now=_NOW).record
        schedule_forget(config, plan_forget(config, reference=b.id), now=_NOW)
        a = store.remember('A chosen more than once.', now=_NOW).record
        c = store.remember('Final C.', now=_NOW).record
        _replace(store, a, b, 1)
        _replace(store, b, store.get(a.id), 2)
        closing_a = _replace(store, a, store.get(b.id), 3)['correction_id']
        _replace(store, b, c, 4)
        execute_due_forgets(config, now=_NOW + FORGET_DELAY + timedelta(seconds=1), store=store)
        assert store.get(b.id) is None and store.get(a.id).superseded_by == c.id
        # A stays closed by the last correction that retired it, and now leads to what replaced the forgotten B.
        survivor = store.get(a.id)
        assert (survivor.closed_by, survivor.invalid_at) == (closing_a, _NOW + timedelta(minutes=3))
        assert survivor.succession == SuccessionEndpoint('successor', c.id, c.incarnation_id)
        assert store.get(c.id).is_current
        assert_retirements_match_decisions(store)


def test_later_erasure_composes_existing_authority_without_retaining_the_removed_intermediate(tmp_path):
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority, ErasureTarget

    config = SimpleNamespace(repo_root=tmp_path / 'project', memory_root=tmp_path / 'home' / 'memory')
    with closing(MemoryStore(config)) as store:
        b, c = [store.remember(text, now=_NOW).record for text in ('First erased B.', 'Later erased C.')]
        schedule_forget(config, plan_forget(config, reference=b.id), now=_NOW)
        schedule_forget(config, plan_forget(config, reference=c.id), now=_NOW + timedelta(minutes=1))
        a, d = [store.remember(text, now=_NOW).record for text in ('Surviving A.', 'Surviving D.')]
        _replace(store, a, b, 2)
        _replace(store, b, c, 3)
        _replace(store, c, d, 4)
        execute_due_forgets(config, now=_NOW + FORGET_DELAY + timedelta(seconds=1), store=store)
        assert store.get(a.id).superseded_by == c.id
        execute_due_forgets(config, now=_NOW + FORGET_DELAY + timedelta(minutes=2), store=store)
        assert store.get(b.id) is None and store.get(c.id) is None
        assert store.get(a.id).superseded_by == d.id
        endpoint = SuccessionEndpoint('successor', d.id, d.incarnation_id)
        with ErasureAuthority.open(config.memory_root.parent, key_config=config, read_only=True) as authority:
            assert authority.successions_for([ErasureTarget(b.id, b.incarnation_id), ErasureTarget(c.id, c.incarnation_id)]) == {
                b.id: endpoint, c.id: endpoint,
            }
        assert_retirements_match_decisions(store)


def test_interrupted_erasure_keeps_routing_for_restart_convergence(tmp_path, monkeypatch, frozen_forget_clock):
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority, ErasureTarget
    from tests._helpers.sql_faults import fail_after_write

    config = SimpleNamespace(repo_root=tmp_path / 'project', memory_root=tmp_path / 'home' / 'memory')
    store = MemoryStore(config)
    try:
        b = store.remember('B before interruption.', now=_NOW).record
        schedule_forget(config, plan_forget(config, reference=b.id), now=_NOW)
        a = store.remember('A before interruption.', now=_NOW).record
        c = store.remember('C before interruption.', now=_NOW).record
        _replace(store, a, b, 1)
        _replace(store, b, c, 2)
        before = store.observe(a.id)
        with monkeypatch.context() as fault:
            fail_after_write(fault, store.database,
                             matches=lambda sql, _params: sql.startswith('DELETE FROM records '),
                             error=OSError('interrupted after canonical deletion'))
            with pytest.raises(OSError, match='interrupted after canonical deletion'):
                execute_due_forgets(config, now=_NOW + FORGET_DELAY + timedelta(seconds=1), store=store)
        assert store.observe(a.id) == before and store.get(b.id) is not None
        with ErasureAuthority.open(config.memory_root.parent, key_config=config, read_only=True) as authority:
            proof = authority.successions_for([ErasureTarget(b.id, b.incarnation_id)])
        assert proof[b.id] == SuccessionEndpoint('successor', c.id, c.incarnation_id)
    finally:
        store.close()
    frozen_forget_clock(_NOW + FORGET_DELAY + timedelta(seconds=2))
    reopened = MemoryStore(config)
    try:
        assert reopened.get(b.id) is None
        assert reopened.get(a.id).superseded_by == c.id
        assert reopened.observe(a.id).memory_revision != before.memory_revision
    finally:
        reopened.close()
