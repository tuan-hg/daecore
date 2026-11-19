"""The destination's permanent erasure authority outranks transferred history.

Publication applies that authority to the incoming copy and only reads the
destination's forget ledger, so a failed publication always rolls back.
"""
from __future__ import annotations

import pytest

from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.testing.crashpoints import CRASH_EXIT_CODE
from tests.transfer._harness import DESTINATION_USER


def _ledger_state(homes):
    from daecore.config import load_config
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority

    with homes.as_destination(), ErasureAuthority.open(homes.destination, key_config=load_config(),
                                                     read_only=True) as authority:
        return authority.generation(), authority.exclusions().inventory()


@pytest.mark.usefixtures('canonical_store_authority')
def test_records_the_destination_erased_are_withheld_and_their_references_scrubbed(homes) -> None:
    from contextlib import closing

    from daecore.config import load_config
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent
    from daecore.memory.store import MemoryStore

    seeded = homes.seed_source()
    homes.prepare_destination()
    erased = seeded['records'][1]
    survivor = seeded['records'][0]
    # A note links only by mentioning an id; its words are text the writer chose.
    note = f'Evidence from the related record {erased.id}.'
    homes.annotate_source_record(survivor.id, note)
    # A retained state event exercises structural free-text and metadata
    # redaction; source-local usage events deliberately do not travel.
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        event = MemoryEvent(
            record_id=survivor.id, event_type=MemoryEventType.REAFFIRMED,
            reason=f'The retained decision referred to {erased.id}.',
            metadata={'decision_reference': erased.id},
        )
        store.database.commit_record_events([store.get(survivor.id)], [event])
    generation = homes.seal_destination_erasure(erased.id, erased.incarnation_id)
    assert generation >= 1

    outcome, sent = homes.receive()

    assert outcome.ok is True, outcome.to_dict()
    assert outcome.erasure_withheld == 1
    assert sent['erasure_withheld'] == 1
    assert sent['offered_counts']['records'] == len(seeded['record_ids'])
    assert sent['counts']['records'] == len(seeded['record_ids']) - 1
    assert outcome.counts['records'] == len(seeded['record_ids']) - 1

    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert erased.id not in destination['records']
    assert survivor.id in destination['records']
    # Creations, reinforcement and state event, minus erased creation, plus arrivals.
    assert destination['events'] == len(seeded['record_ids']) + 1 + len(destination['records'])
    (kept,) = destination['records'][survivor.id].metadata['annotations']
    assert kept['content'] == note
    decision = next(row for row in destination['event_list'] if row.event_id == event.event_id)
    assert erased.id not in decision.reason and erased.id not in str(decision.metadata)
    assert '[erased-memory-reference]' in decision.reason
    assert 'decision_reference' not in decision.metadata
    (assertion,) = [row for row in destination['event_list'] if row.event_type.value == 'reinforced']
    assert assertion.metadata['lifecycle_credit'] is False
    assert erased.id not in assertion.reason and 'peer' not in assertion.metadata
    assert '[erased-memory-reference]' in assertion.reason
    assert not any(event.record_id == erased.id for event in destination['event_list'])
    assert erased.id not in homes.index_memory_ids(homes.destination, DESTINATION_USER)


@pytest.mark.usefixtures('canonical_store_authority')
def test_withholding_an_intermediate_keeps_the_surviving_chain_and_only_reads_the_ledger(homes):
    from contextlib import closing
    from datetime import timedelta

    from daecore.config import load_config
    from daecore.memory.canonical.correction_row_data import RouteEvidence
    from daecore.memory.canonical.correction_rows import read_operation
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority, ErasureTarget
    from daecore.memory.correction import supersede_record
    from daecore.memory.records.correction_history.operations import Absent
    from daecore.memory.records.succession import (
        TERMINAL_SUCCESSION,
        SuccessionEndpoint,
    )
    from daecore.memory.store import MemoryStore
    from daecore.time_utils import utc_now
    from tests._helpers.memory_revisions import reviewed_revisions

    homes.seed_source()
    homes.prepare_destination()
    at = utc_now() - timedelta(minutes=5)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        a, b, c = [store.remember(text, now=at).record for text in ('Route A.', 'Route B.', 'Route C.')]
        first = supersede_record(store, a.id, CorrectionRequest(
            reason='First change.', now=at + timedelta(minutes=1),
            expected_revisions=reviewed_revisions(store, a.id, winner=b),
        ), replacement=Replacement(b))
        supersede_record(store, b.id, CorrectionRequest(
            reason='Second change.', now=at + timedelta(minutes=2),
            expected_revisions=reviewed_revisions(store, b.id, winner=c),
        ), replacement=Replacement(c))
    homes.seal_destination_erasure(b.id, b.incarnation_id, succession=TERMINAL_SUCCESSION)
    ledger_before = _ledger_state(homes)

    outcome, _sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    received = homes.read_store(homes.destination, DESTINATION_USER)
    assert b.id not in received['records']
    after = received['records'][a.id]
    assert after.superseded_by == c.id and not after.is_current
    assert after.closed_by == first['correction_id']
    assert after.invalid_at == at + timedelta(minutes=1)
    endpoint = SuccessionEndpoint('successor', c.id, c.incarnation_id)
    assert after.succession == endpoint
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        decision = read_operation(store.database._connection(), first['correction_id'])
        operation = decision.assessment.operation
        assert operation.reason == 'First change.' and operation.winner.memory_id is Absent.ERASED
        target_slot = next(i for i, slot in enumerate(operation.participants) if slot.known_id == a.id)
        assert decision.route_evidence[target_slot] == RouteEvidence('forgotten', endpoint)
        assert not store.database.retirement_conflicts(received['records'])
    # The published copy routes A to C, but the ledger is only read: it keeps
    # its own record that B had no successor.
    assert _ledger_state(homes) == ledger_before
    with homes.as_destination(), ErasureAuthority.open(homes.destination, key_config=load_config(),
                                                     read_only=True) as authority:
        assert authority.successions_for([ErasureTarget(b.id, b.incarnation_id)]) == {b.id: TERMINAL_SUCCESSION}


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('erased_here', [None, 'first', 'middle'])
def test_a_received_replacement_keeps_its_first_recorded_date_whatever_the_destination_erased(homes, erased_here):
    from contextlib import closing
    from datetime import timedelta

    from daecore.config import load_config
    from daecore.memory.canonical.correction_rows import carried_date_drift
    from daecore.memory.correction import supersede_record
    from daecore.memory.records.succession import TERMINAL_SUCCESSION
    from daecore.memory.store import MemoryStore
    from daecore.time_utils import format_time, utc_now
    from tests._helpers.memory_revisions import reviewed_revisions

    homes.seed_source()
    homes.prepare_destination()
    at = utc_now() - timedelta(days=3)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        first = store.remember('Route A.', now=at).record
        middle, last = [store.remember(text, now=at + timedelta(days=1)).record for text in ('Route B.', 'Route C.')]
        supersede_record(store, first.id, CorrectionRequest(
            reason='First change.', now=at + timedelta(days=2),
            expected_revisions=reviewed_revisions(store, first.id, winner=middle),
        ), replacement=Replacement(middle))
        second = supersede_record(store, middle.id, CorrectionRequest(
            reason='Second change.', now=at + timedelta(days=2, minutes=1),
            expected_revisions=reviewed_revisions(store, middle.id, winner=last),
        ), replacement=Replacement(last))['correction_id']
        assert store.get(last.id).correction_dates == {second: format_time(at)}
    erased = {'first': first, 'middle': middle}.get(erased_here)
    if erased is not None:
        homes.seal_destination_erasure(erased.id, erased.incarnation_id, succession=TERMINAL_SUCCESSION)

    outcome, _sent = homes.receive()

    assert outcome.ok is True, outcome.to_dict()
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        # The date arrived stored on its correction. Losing an earlier version here leaves it as it was established.
        assert store.get(last.id).correction_dates == {second: format_time(at)}
        assert carried_date_drift(store.database._connection()) == set()


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('historical_only', [False, True])
@pytest.mark.parametrize('new_incarnation_present', [False, True])
def test_receiver_exclusions_clean_absent_hints_without_withholding_a_new_same_content_save(
    homes, historical_only, new_incarnation_present,
):
    from contextlib import closing
    from datetime import timedelta

    from daecore.config import load_config
    from daecore.memory.correction import supersede_record
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.succession import (
        TERMINAL_SUCCESSION,
        UNAVAILABLE_SUCCESSION,
        SuccessionEndpoint,
    )
    from daecore.memory.store import MemoryStore
    from daecore.time_utils import utc_now
    from tests._helpers.memory_revisions import reviewed_revisions
    from tests._helpers.records import make_record

    homes.seed_source()
    homes.prepare_destination()
    at = utc_now() - timedelta(minutes=5)
    old = make_record('Unavailable wording later saved deliberately.', created_at=at, updated_at=at)
    hint = SuccessionEndpoint('unavailable', old.id, old.incarnation_id)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        a = store.remember('The surviving owner of the unavailable hint.', now=at).record
        if historical_only:
            # Generic retained retirement events predate operation snapshots;
            # their historical hints do not establish current-state authority.
            from daecore.memory.canonical.correction_row_data import RouteEvidence
            from daecore.memory.canonical.correction_rows import Position
            from daecore.memory.records.correction_history.operations import (
                UNKNOWN,
                Operation,
                Participant,
            )
            from daecore.memory.records.schema import MemoryEvent
            from tests._helpers.stored_corrections import admit_operation, write_rows

            event = MemoryEvent(record_id=a.id, event_type=MemoryEventType.SUPERSEDED, created_at=at)
            conn = store.database._connection()
            with conn:
                write_rows(conn, [a], [event])
                admit_operation(conn, Operation(
                    public_id=None, kind='unknown', at=at, reason=None, attribution={}, assertion=None,
                    recorded_on=a.id, participants=(Participant('target', a.id, UNKNOWN, None, event.event_id),),
                    disposition=UNKNOWN, ownership=None, forgotten_targets=0, incoming_before=None),
                    description='kept', route_evidence={0: RouteEvidence('historical', hint)},
                    position=Position(conn.execute('SELECT rowid FROM events WHERE event_id=?',
                                                   (event.event_id,)).fetchone()[0]))
            assert not store.database.retirement_conflicts([a.id])
        else:
            b = store.remember('Intermediate absent from the transferred source.', now=at).record
            supersede_record(store, a.id, CorrectionRequest(
                reason='First correction.', now=at + timedelta(minutes=1),
                expected_revisions=reviewed_revisions(store, a.id, winner=b),
            ), replacement=Replacement(b))
            store.database.commit_erasure({b.id: b.incarnation_id}, erasure_generation=0,
                                        retained_successions={b.id: hint.as_proof()})
            assert store.get(a.id).succession == hint
        new = store.remember(old.content, now=at + timedelta(minutes=2)).record if new_incarnation_present else None
    homes.seal_destination_erasure(old.id, old.incarnation_id, succession=TERMINAL_SUCCESSION)

    outcome, sent = homes.receive()
    assert outcome.ok and sent['ok'], outcome.to_dict()
    assert outcome.erasure_withheld == sent['erasure_withheld'] == 0
    received = homes.read_store(homes.destination, DESTINATION_USER)
    if historical_only:
        after = next(item for item in received['event_list'] if item.event_id == event.event_id)
        assert after.metadata == {} and after.event_type is MemoryEventType.SUPERSEDED
        assert received['records'][a.id].is_current
        with homes.as_destination(), closing(MemoryStore(load_config())) as store:
            from daecore.memory.canonical.correction_row_data import RouteEvidence

            (raw,) = store.database._connection().execute(
                'SELECT route_evidence FROM correction_participants WHERE entry_id=?', (event.event_id,),
            ).fetchone()
            assert RouteEvidence.from_json(raw) == RouteEvidence('historical', UNAVAILABLE_SUCCESSION)
            assert not store.database.retirement_conflicts([a.id])
    else:
        assert received['records'][a.id].succession == TERMINAL_SUCCESSION
        assert not received['records'][a.id].is_current
    if new is None:
        assert old.id not in received['records']
    else:
        assert new.incarnation_id != old.incarnation_id
        assert received['records'][new.id].incarnation_id == new.incarnation_id
        assert received['records'][new.id].is_current
    assert homes.destination_memory_faults()['consistency_faults'] == 0


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('crash_at', ['transfer-published-pre-index', 'transfer-verified-pre-seal'])
def test_a_crash_after_withholding_rolls_back_and_the_next_run_finishes(homes, crash_at) -> None:
    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery

    seeded = homes.seed_source()
    homes.prepare_destination()
    erased = seeded['records'][1]
    homes.seal_destination_erasure(erased.id, erased.incarnation_id)
    ledger_before = _ledger_state(homes)

    receiver = homes.start_receiver_process(crash_at=crash_at)
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    stdout, stderr = receiver.communicate(timeout=300)
    homes.finish_sender(sender)
    assert receiver.returncode == CRASH_EXIT_CODE, (stdout + stderr).decode(errors='replace')
    assert homes.maintenance_status().recovery_required

    # The destination's own forget no longer makes recovery finish forward:
    # the half-published memory is rolled back and the ledger is untouched.
    with homes.receiving() as config:
        recovery = attempt_automatic_maintenance_recovery(config_override=config, restart_daemon=False)
    assert recovery.recovered, recovery
    assert not homes.maintenance_status().active
    assert homes.read_store(homes.destination, DESTINATION_USER)['records'] == {}
    assert _ledger_state(homes) == ledger_before

    resumed, _ = homes.receive(start_sender=False)

    assert resumed.ok and resumed.verified and resumed.erasure_withheld == 1, resumed.to_dict()
    assert not homes.maintenance_status().active
    assert _ledger_state(homes) == ledger_before
    records = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert erased.id not in records
    assert homes.pending_requests() == []
