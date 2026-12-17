"""Routine monitoring adds little permanent history, and none of it weakens the proof.

Unchanged results wait in the heartbeat journal until it fills or six hours pass. A permanent record
leaves the journal open, so replay must apply both in the order they were written.
"""
from __future__ import annotations

import json
import random
from datetime import UTC, datetime, timedelta

import pytest

from daecore.assurance import ledger as ledger_module
from daecore.assurance.events import (
    AssuranceEventType,
    sealed_observations_digest,
    validate_event_payload,
)
from daecore.assurance.ledger import DuplicateEventConflictError, LedgerIntegrityError
from daecore.time_utils import format_time
from tests._helpers.raw_assurance import append_old_seal, append_raw_event, rebase_journal

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

START = datetime(2026, 8, 14, tzinfo=UTC)
RECORDED, TRANSITION = AssuranceEventType.OBSERVATION_RECORDED, AssuranceEventType.MONITOR_TRANSITION
SEALED = AssuranceEventType.OBSERVATION_SEALED


def _at(seconds):
    return format_time(START + timedelta(seconds=seconds))


def _result(check, *, issues=0, at=None):
    payload = {
        'health_id': f'test.health.{check}', 'provider_id': f'test.provider.{check}', 'provider_version': '1',
        'verdict': 'warn' if issues else 'pass', 'evidence_digest': f'{issues:064x}', 'counts': {'issues': issues},
    }
    return payload if at is None else {**payload, 'observed_at': _at(at)}


@pytest.fixture
def store(tmp_path):
    from daecore.storage.meta_store import open_meta_store

    opened = open_meta_store(tmp_path, b'a' * 32)
    yield opened
    opened.close()


@pytest.fixture
def ledger(store):
    return store.assurance_ledger()


def _record(ledger, check, at, *, issues=0, kind=RECORDED):
    return ledger.append(kind, _result(check, issues=issues, at=at), correlation_id=f'{check}-{at}', timestamp=_at(at))


def _repeat(ledger, check, at, *, issues=0):
    return ledger.record_heartbeat(_result(check, issues=issues, at=at), timestamp=_at(at))


def _state(ledger, check):
    row = ledger.monitor_state(f'test.health.{check}')
    return json.loads(row['payload'])['counts']['issues'], row['evaluated_at'], row['source_event_type']


def test_a_permanent_record_leaves_the_journal_open_and_replays_in_its_place(ledger):
    for check in ('one', 'two'):
        _record(ledger, check, 0)
        _repeat(ledger, check, 10)
    _record(ledger, 'one', 20, issues=3)
    _repeat(ledger, 'two', 30)

    assert [event.event_type for event in ledger.events()] == [RECORDED] * 3
    assert ledger.heartbeat_journal_size() == 3
    # The journal's older word on this check must not undo the record that followed it.
    assert _state(ledger, 'one') == (3, _at(20), RECORDED.value)
    live = ledger.verify_projection_consistency()
    assert ledger.rebuild_projections() == live


def test_a_seal_lists_only_checks_with_no_later_permanent_record(ledger, monkeypatch):
    monkeypatch.setattr(ledger_module, 'MAX_HEARTBEAT_JOURNAL_ROWS', 4)
    for check in ('one', 'two'):
        _record(ledger, check, 0)
    _repeat(ledger, 'one', 10)
    _repeat(ledger, 'two', 20)
    _record(ledger, 'one', 30, issues=1, kind=TRANSITION)
    _repeat(ledger, 'two', 40)
    sealed = _repeat(ledger, 'two', 50).anchor_event

    assert sealed.event_type is SEALED and ledger.heartbeat_journal_size() == 0
    assert sealed.payload['evaluation_count'] == 4
    assert sealed.payload['evaluations'] == [['test.health.two', 'global', _at(50), _at(50)]]
    assert _state(ledger, 'one') == (1, _at(30), TRANSITION.value)
    assert _state(ledger, 'two') == (0, _at(50), 'observation.heartbeat')
    assert ledger.rebuild_projections() == ledger.verify_projection_consistency()


def test_a_seal_of_results_all_followed_by_permanent_records_lists_none(ledger, monkeypatch):
    monkeypatch.setattr(ledger_module, 'HEARTBEAT_ANCHOR_INTERVAL', timedelta(seconds=15))
    _record(ledger, 'one', 0)
    _record(ledger, 'two', 0)
    _repeat(ledger, 'one', 10)
    _record(ledger, 'one', 20, issues=1)
    sealed = _repeat(ledger, 'two', 30).anchor_event
    assert sealed.payload['evaluations'] == [['test.health.two', 'global', _at(30), _at(30)]]
    _repeat(ledger, 'one', 40, issues=1)
    _record(ledger, 'one', 41, issues=2)
    _repeat(ledger, 'one', 60, issues=2)
    ledger.verify_projection_consistency()
    assert _state(ledger, 'one') == (2, _at(60), 'observation.heartbeat')


@pytest.mark.parametrize('seed', range(6))
def test_any_mix_of_results_and_records_replays_to_the_live_state(ledger, monkeypatch, seed):
    monkeypatch.setattr(ledger_module, 'MAX_HEARTBEAT_JOURNAL_ROWS', 9)
    choose, issues, step = random.Random(seed), {}, 1000
    for turn in range(160):
        # Now and then the computer's clock is set back.
        step += -50 if choose.random() < 0.05 else 1
        check = choose.choice('abcd')
        if check not in issues or choose.random() < 0.3:
            issues[check] = choose.randrange(4)
            _record(ledger, check, step, issues=issues[check], kind=choose.choice((RECORDED, TRANSITION)))
        else:
            _repeat(ledger, check, step, issues=issues[check])
        if turn % 20 == 0:
            ledger.verify_projection_consistency()
    live = ledger.verify_projection_consistency()
    assert sum(event.event_type is SEALED for event in ledger.events()) >= 5
    assert ledger.rebuild_projections() == live
    assert {check: _state(ledger, check)[0] for check in issues} == issues


@pytest.mark.parametrize('wrong', ['observation', 'time', 'check'])
def test_a_seal_that_does_not_match_the_current_observation_fails_the_proof(store, ledger, wrong):
    """The chain can be whole and the seal still wrong, so replay compares what it vouches for."""
    _record(ledger, 'one', 0, issues=1)
    facts = _result('one', issues=2 if wrong == 'observation' else 1, at=20)
    check = 'test.health.never-recorded' if wrong == 'check' else 'test.health.one'
    append_raw_event(
        store._connection(), SEALED.value,
        {
            'heartbeat_root': 'b' * 64, 'evaluation_count': 1, 'window_started_at': _at(10), 'window_ended_at': _at(20),
            'observations_digest': sealed_observations_digest([('global', _at(20), facts)]),
            'evaluations': [[check, 'global', _at(25 if wrong == 'time' else 20), _at(20)]],
        },
        _at(20), event_id='AH-wrong',
    )
    ledger.verify_integrity()
    with pytest.raises(LedgerIntegrityError, match='assurance seal'):
        ledger.verify_projection_consistency()


@pytest.mark.parametrize('change', [
    {'evaluations': [['test.health.b', 'global', _at(1), None], ['test.health.a', 'global', _at(1), None]]},
    {'evaluations': [['test.health.a', 'global', _at(1), None]] * 2},
    {'evaluations': [['test.health.a', 'global', _at(1)]]},
    {'evaluations': [['C:/Users/operator/private.txt', 'global', _at(1), None]]},
    {'evaluations': [[f'test.health.{n:03d}', 'global', _at(1), None] for n in range(257)], 'evaluation_count': 300},
    {'evaluation_count': 1},
    {'observations_digest': 'not-a-digest'},
    {'observations': []},
])
def test_a_malformed_seal_is_refused(change):
    seal = {
        'heartbeat_root': 'b' * 64, 'evaluation_count': 2, 'window_started_at': _at(0), 'window_ended_at': _at(1),
        'observations_digest': 'c' * 64,
        'evaluations': [['test.health.a', 'global', _at(1), None], ['test.health.b', 'global', _at(1), _at(0)]],
    }
    assert validate_event_payload(SEALED, seal)['evaluations'] == seal['evaluations']
    with pytest.raises(ValueError):
        validate_event_payload(SEALED, {**seal, **change})


@pytest.mark.parametrize('health_ids', [[], ['b', 'a'], ['a', 'a'], ['~/private'], 'a'])
def test_a_resumed_record_names_distinct_checks_in_order(health_ids):
    payload = {'window_started_at': _at(0), 'window_ended_at': _at(1), 'health_ids': ['a', 'b']}
    assert validate_event_payload('monitor.resumed', payload) == payload
    with pytest.raises(ValueError):
        validate_event_payload('monitor.resumed', {**payload, 'health_ids': health_ids})


def test_a_result_after_the_clock_is_set_back_opens_a_new_journal(ledger):
    """A seal's window only runs forwards. Refusing the result would stop checks until the clock caught up."""
    _record(ledger, 'one', 0)
    _repeat(ledger, 'one', 3600)
    sealed = _repeat(ledger, 'one', 60).anchor_event
    assert (sealed.payload['window_started_at'], sealed.payload['window_ended_at']) == (_at(3600), _at(3600))
    assert ledger.heartbeat_journal_size() == 1 and _state(ledger, 'one') == (0, _at(60), 'observation.heartbeat')
    assert ledger.rebuild_projections() == ledger.verify_projection_consistency()


def test_both_kinds_of_seal_are_written_only_by_the_ledger(ledger):
    for kind in (SEALED, AssuranceEventType.OBSERVATION_HEARTBEAT):
        with pytest.raises(ValueError, match='ledger-owned'):
            ledger.append(kind, {}, correlation_id='forged')


def test_old_seals_still_prove_the_state_they_advanced(store, ledger, monkeypatch):
    """History and older checkpoints hold them, and one can be the last word on when a check ran."""
    monkeypatch.setattr(ledger_module, 'MAX_HEARTBEAT_JOURNAL_ROWS', 2)
    _record(ledger, 'one', 0, issues=1)
    _record(ledger, 'two', 0)
    append_old_seal(store, [_result('one', issues=1), _result('two')], started_at=_at(5), ended_at=_at(10))
    assert [_state(ledger, check) for check in ('one', 'two')] == [
        (1, _at(10), 'observation.heartbeat'), (0, _at(10), 'observation.heartbeat')]
    ledger.verify_projection_consistency()

    # New results follow them in the same chain.
    _repeat(ledger, 'one', 20, issues=1)
    assert _repeat(ledger, 'one', 30, issues=1).anchor_event.event_type is SEALED
    _repeat(ledger, 'two', 40)
    assert ledger.rebuild_projections() == ledger.verify_projection_consistency()

    connection = store._connection()
    connection.execute("UPDATE assurance_ledger SET payload=replace(payload, '\"issues\":1', '\"issues\":0') WHERE sequence=3")
    connection.commit()
    with pytest.raises(LedgerIntegrityError):
        ledger.verify_integrity()


def test_journal_rows_must_follow_the_ledgers_order(store, ledger):
    """Replay places a row by the event it followed, so a row moved behind an earlier one is refused."""
    _record(ledger, 'one', 0)
    _repeat(ledger, 'one', 10)
    _record(ledger, 'two', 20)
    _repeat(ledger, 'one', 30)
    rebase_journal(store._connection(), (1, 2))
    ledger.verify_hot_integrity()

    # Every hash is right and only the order is wrong.
    rebase_journal(store._connection(), (2, 1))
    with pytest.raises(LedgerIntegrityError, match='lineage'):
        ledger.verify_hot_integrity()


def _version(store, value=None):
    connection = store._connection()
    key = "key='encrypted_meta_schema_version'"
    if value is not None:
        connection.execute(f'UPDATE daecore_meta SET value=? WHERE {key}', (value,))
        connection.commit()
    return connection.execute(f'SELECT value FROM daecore_meta WHERE {key}').fetchone()[0]


@pytest.mark.parametrize('write', ['seal', 'resumed', 'observation', 'transition'])
def test_a_record_the_previous_release_cannot_replay_makes_it_refuse_the_store(store, ledger, monkeypatch, write):
    """It would report such a ledger as damaged and refuse every read until a restore, so it must not open the file."""
    _record(ledger, 'one', 0)
    _version(store, '5')
    # What that release wrote itself leaves the version alone.
    _record(ledger, 'one', 5, kind=TRANSITION)
    _repeat(ledger, 'one', 10)
    ledger.append('decision.committed', {'decision_kind': 'test', 'outcome': 'accepted'}, correlation_id='test')
    assert _version(store) == '5'

    if write == 'seal':
        monkeypatch.setattr(ledger_module, 'MAX_HEARTBEAT_JOURNAL_ROWS', 2)
        _repeat(ledger, 'one', 20)
    elif write == 'resumed':
        ledger.append(
            AssuranceEventType.MONITOR_RESUMED,
            {'window_started_at': _at(0), 'window_ended_at': _at(20), 'health_ids': ['test.health.one']},
            correlation_id='resumed')
    else:
        # It replays the open journal last, over this record.
        _record(ledger, 'one', 20, issues=1, kind=RECORDED if write == 'observation' else TRANSITION)
    assert _version(store) == '6'
    ledger.verify_projection_consistency()


def test_a_write_that_fails_leaves_the_version_alone(store, ledger):
    _record(ledger, 'one', 0)
    _repeat(ledger, 'one', 10)
    _version(store, '5')
    event = ledger.events()[0]
    with pytest.raises(DuplicateEventConflictError):
        ledger.append(RECORDED, _result('one', issues=1), correlation_id='again', event_id=event.event_id)
    assert _version(store) == '5'
