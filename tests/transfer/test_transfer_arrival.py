"""What a continuity transfer may claim about the machine it landed on.

A memory keeps the instant it was written; everything else about it is a fact
about an installation. These are the four places that distinction is load
bearing: what the destination anchors lifecycle on, which events it is allowed
to replay, what attribution survives the move, and what it does with a sender
whose clock is wrong.
"""
from __future__ import annotations

from contextlib import closing
from datetime import timedelta

import pytest

from daecore.time_utils import utc_now
from tests.transfer._harness import DESTINATION_USER, TransferHomes

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def homes(tmp_path) -> TransferHomes:
    return TransferHomes(tmp_path)


def _arrivals(destination) -> list:
    return [
        event for event in destination['event_list']
        if event.event_type.value == 'arrived'
    ]


def _kinds(destination) -> set[str]:
    return {event.event_type.value for event in destination['event_list']}


def test_memory_arrives_active_and_anchored_here_not_on_the_machine_it_left(homes):
    """Dormancy is about this installation; creation is about the old one."""
    seeded = homes.seed_source()
    homes.withdraw_source_native_record(seeded['imported_ids'][0])
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()
    before = utc_now()

    outcome, sent = homes.receive()
    assert sent is not None and sent['ok'] is True, sent
    assert outcome.ok is True, outcome.to_dict()

    destination = homes.read_store(homes.destination, DESTINATION_USER)
    current = [record for record in destination['records'].values() if record.is_current]
    arrivals = _arrivals(destination)
    assert {event.record_id for event in arrivals} == set(destination['records'])
    assert len(arrivals) == len(destination['records']), 'one arrival per record, not one per attempt'
    retired = [record for record in destination['records'].values() if not record.is_current]
    assert len(retired) == 1
    retired_arrival = next(event for event in arrivals if event.record_id == retired[0].id)
    assert retired_arrival.metadata['current'] is False
    assert retired_arrival.metadata['lifecycle_credit'] is False
    landed = arrivals[0].created_at
    assert all(event.created_at == landed for event in arrivals), 'one publication, one instant'
    assert before <= landed <= utc_now()

    from daecore.memory.store import MemoryStore
    with homes.receiving() as config, closing(MemoryStore(config)) as store:
        with store.backend.query_snapshot() as reader:
            with closing(reader.historical_versions_at(retired[0].id, landed)) as versions:
                assert list(versions) == []

    for record in current:
        assert record.dormancy_basis_event_type == 'arrived'
        assert record.dormancy_basis_event_at == landed
        assert record.attention_state(utc_now()).value == 'active'
        # The memory still says when it was written; only its dormancy moved.
        assert record.created_at < before

    source = homes.read_store(homes.source, homes.source_user)['records']
    for record_id in seeded['owned_ids']:
        assert destination['records'][record_id].created_at == source[record_id].created_at


def test_what_the_old_machine_served_does_not_travel_as_usage_here(homes):
    """A delivery is a fact about the installation that made it."""
    seeded = homes.seed_source()
    served = seeded['owned_ids'][0]
    homes.credit_source_deliveries(served, days=3)
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()

    outcome, sent = homes.receive()
    assert sent is not None and sent['ok'] is True, sent
    assert outcome.ok is True, outcome.to_dict()

    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert 'returned' not in _kinds(destination), 'a delivery this machine never made'
    # What the record IS crossed; what was done with it did not.
    assert [event.event_type.value for event in destination['event_list']
            if event.record_id == served] == ['created', 'tier_mode_changed', 'arrived']


def test_earned_long_retention_is_re_earned_here_while_a_pin_survives(homes):
    """The tier a record earned rests on deliveries that stayed behind."""
    seeded = homes.seed_source()
    earned, pinned = seeded['owned_ids'][0], seeded['owned_ids'][1]
    homes.credit_source_deliveries(earned, days=3)

    source = homes.read_store(homes.source, homes.source_user)['records']
    assert source[earned].tier_mode.value == 'auto'
    assert source[earned].auto_long_until is not None, 'the source earned long retention'
    assert source[pinned].tier_mode.value == 'pinned_long'

    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()
    outcome, sent = homes.receive()
    assert sent is not None and sent['ok'] is True, sent
    assert outcome.ok is True, outcome.to_dict()

    destination = homes.read_store(homes.destination, DESTINATION_USER)['records']
    # Earned: the promotion evidence did not cross, so neither did the promotion.
    assert destination[earned].tier_mode.value == 'auto'
    assert destination[earned].auto_long_until is None
    assert destination[earned].effective_tier(utc_now()).value == 'short'
    # Pinned: a decision about the memory, carried by its own state.
    assert destination[pinned].tier_mode.value == 'pinned_long'
    assert destination[pinned].effective_tier(utc_now()).value == 'long'


def test_a_travelling_event_keeps_its_author_and_loses_its_session(homes):
    """Which model wrote a memory is durable; a session handle is local."""
    seeded = homes.seed_source()
    subject = seeded['owned_ids'][0]
    homes.stamp_source_event_attribution(
        subject, client='codex-cli', model='gpt-test', session='sess-local-123',
    )
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()

    outcome, sent = homes.receive()
    assert sent is not None and sent['ok'] is True, sent
    assert outcome.ok is True, outcome.to_dict()

    destination = homes.read_store(homes.destination, DESTINATION_USER)
    carried = [
        event for event in destination['event_list']
        if event.record_id == subject
        and event.event_type.value == 'tier_mode_changed'
    ]
    assert len(carried) == 1
    metadata = carried[0].metadata
    assert (metadata['client'], metadata['model']) == ('codex-cli', 'gpt-test')
    # Emptied, not removed: several event shapes are closed key sets, and a
    # null attribution is already how this store says "not known here".
    assert 'session' in metadata and metadata['session'] is None


def test_a_broken_source_clock_is_refused_rather_than_quietly_corrected(homes, monkeypatch):
    """Past the tolerance the destination stops and explains recovery.

    It cannot correct the dates instead: the source verifies the publication
    against the payload it sent, and rewriting a timestamp reorders the
    population the destination's own fresh-process read-back walks. A refusal
    preserves the original evidence for review.
    """
    from daecore.transfer import publish

    snapshot = publish.snapshot_publication_targets
    snapshots = []

    def observed_snapshot(*args, **kwargs):
        snapshots.append(True)
        return snapshot(*args, **kwargs)

    monkeypatch.setattr(publish, 'snapshot_publication_targets', observed_snapshot)
    homes.seed_source()
    homes.skew_source_clock_forward(ahead=timedelta(days=30))
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()

    outcome, sent = homes.receive()

    assert outcome.ok is False
    assert outcome.refusal_code == 'source_clock_skew', outcome.to_dict()
    assert 'Check both machines' in outcome.detail
    assert 'Saved timestamps are unchanged' in outcome.detail
    assert sent['detail'] == outcome.detail
    assert not snapshots, 'known clock refusals precede rollback snapshots and cutover'
    # Nothing landed: a refused publication leaves the destination empty.
    assert homes.read_store(homes.destination, DESTINATION_USER)['records'] == {}


@pytest.mark.parametrize('future_state', ['record', 'event'])
@pytest.mark.parametrize('owned', [0, 1])
def test_clock_admission_ignores_memory_already_refused_by_destination_erasure(homes, future_state, owned):
    from daecore.config import load_config
    from daecore.memory.records.schema import MemoryEvent, MemoryEventType
    from daecore.memory.store import MemoryStore

    seeded = homes.seed_source(imported=False, owned=owned)
    future = utc_now() + timedelta(days=30)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        refused = store.remember('A memory this destination already forgot.',
                                 now=future if future_state == 'record' else utc_now()).record
        if future_state == 'event':
            store.backend.commit_record_events([refused], [MemoryEvent(
                record_id=refused.id, event_type=MemoryEventType.TIER_MODE_CHANGED,
                created_at=future, metadata={'tier_mode': 'auto'},
            )])
    homes.prepare_destination()
    homes.seal_destination_erasure(refused.id, refused.incarnation_id)

    outcome, sent = homes.receive()

    assert outcome.ok and sent['ok'], outcome.to_dict()
    assert outcome.erasure_withheld == sent['erasure_withheld'] == 1
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert set(destination['records']) == set(seeded['owned_ids'])
    assert all(event.record_id != refused.id for event in destination['event_list'])


@pytest.mark.parametrize('ahead,refused', [(timedelta(hours=2), False), (timedelta(days=30), True)])
def test_transfer_clock_admission_includes_a_retained_retirement_date(homes, ahead, refused):
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore
    from tests._helpers.memory_state import set_exact_record_state

    seeded = homes.seed_source()
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        record = store.get(seeded['owned_ids'][0])
        record.invalid_at = utc_now() + ahead
        set_exact_record_state(store, [record])
    payload = record.to_dict()
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()
    outcome, _sent = homes.receive()
    destination = homes.read_store(homes.destination, DESTINATION_USER)['records']
    if refused:
        assert not outcome.ok and outcome.refusal_code == 'source_clock_skew', outcome.to_dict()
        assert destination == {}
    else:
        assert outcome.ok, outcome.to_dict()
        assert destination[record.id].invalid_at == record.invalid_at
    assert homes.read_store(homes.source, homes.source_user)['records'][record.id].to_dict() == payload


def test_a_clock_inside_the_tolerance_is_taken_at_face_value(homes):
    """Small drift is drift; rewriting it would lose real ordering."""
    homes.seed_source()
    moved = homes.skew_source_clock_forward(ahead=timedelta(hours=2))
    source = homes.read_store(homes.source, homes.source_user)['records']
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()

    outcome, sent = homes.receive()
    assert sent is not None and sent['ok'] is True, sent
    assert outcome.ok is True, outcome.to_dict()

    received = homes.read_store(homes.destination, DESTINATION_USER)
    destination = received['records']
    for record_id in moved:
        assert destination[record_id].created_at == source[record_id].created_at
        from daecore.memory.records.lifecycle import derive_lifecycle

        events = [event for event in received['event_list'] if event.record_id == record_id]
        arrival = next(event for event in events if event.event_type.value == 'arrived')
        # A carried creation timestamp slightly ahead of the destination's
        # clock never resets its timer later or shifts arrival into the future.
        for at in (utc_now(), source[record_id].created_at + timedelta(hours=1)):
            state = derive_lifecycle(created_at=destination[record_id].created_at, events=events, now=at)
            assert state.dormancy_basis_event_at == arrival.created_at
            assert state.dormancy_basis_event_id == arrival.event_id


def test_future_dated_memory_can_be_changed_and_replayed_across_two_transfers(homes, tmp_path):
    from daecore.config import load_config
    from daecore.memory.as_of import resolve_selected_as_of
    from daecore.memory.correction import annotate_record, edit_annotation, supersede_record
    from daecore.memory.evidence_inspection import inspect_evidence
    from daecore.memory.records.annotations import active_annotations
    from daecore.memory.store import MemoryStore

    homes.seed_source()
    authored_at = utc_now() + timedelta(hours=23)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        original = store.remember('A received decision from a faster clock.', now=authored_at).record
        note = annotate_record(store, original.id, content='The source qualification.',
                               now=authored_at + timedelta(seconds=1))
        store.set_tier_mode(original.id, 'pinned_long', now=authored_at + timedelta(seconds=2))
    homes.prepare_destination()
    outcome, sent = homes.receive()
    assert outcome.ok and sent['ok'], outcome.to_dict()

    with homes.receiving() as config, closing(MemoryStore(config)) as store:
        arrival = next(event for event in store.subject_events_for_record(original.id)
                       if event.event_type.value == 'arrived')
        assert store.get(original.id).tier_mode.value == 'pinned_long'
        changed_at = arrival.created_at + timedelta(microseconds=1)
        edited = edit_annotation(store, original.id, annotation_event_id=note['annotation_event_id'],
                                 annotation_revision=note['annotation_revision'], content='The local qualification.',
                                 now=changed_at)
        assert edited['outcome'] == 'edited'
        inspection = inspect_evidence(original.id, store=store)
        assert [event['event_id'] for event in inspection['events']['rows']] == [
            event.event_id for event in store.subject_events_for_record(original.id)
        ]
        assert store.remember(original.content, now=changed_at).record.id == original.id
        winner = store.remember('The corrected local decision.', now=changed_at + timedelta(microseconds=1)).record
        corrected_at = changed_at + timedelta(microseconds=2)
        supersede_record(store, original.id, winner=winner, reason='Updated here.', now=corrected_at)
        retired = store.get(original.id)
        assert retired.created_at == authored_at and retired.invalid_at == corrected_at < authored_at
        with pytest.raises(ValueError, match='clock'):
            annotate_record(store, winner.id, content='A reversing clock.', now=changed_at)

    # The next transfer must retain receipt/edit order, even though source
    # timestamps alone would sort the first note after its local replacement.
    onward = TransferHomes(tmp_path / 'onward', source_user=DESTINATION_USER)
    onward.source = homes.destination
    onward.source_codex_root = homes.destination_codex_root
    onward.prepare_destination()
    outcome, sent = onward.receive()
    assert outcome.ok and sent['ok'], outcome.to_dict()
    with onward.receiving() as config, closing(MemoryStore(config)) as store:
        assert active_annotations(store.get(original.id))[0]['content'] == 'The local qualification.'
        selected = ({'memory_id': winner.id, 'text': winner.content, 'channel': 'generated_memory'},)
        for at, expected_id, expected_note in (
            (arrival.created_at, original.id, 'The source qualification.'),
            (changed_at, original.id, 'The local qualification.'),
            (corrected_at, winner.id, None),
            (authored_at + timedelta(hours=1), winner.id, None),
        ):
            items, gaps = resolve_selected_as_of(selected, at, lambda: store)
            assert not gaps and len(items) == 1
            assert items[0]['memory_id'] == expected_id
            assert [entry['content'] for entry in items[0].get('annotations_summary', [])] == (
                [expected_note] if expected_note else []
            )


def test_a_correction_at_receipt_time_supersedes_the_received_snapshot(homes):
    from daecore.memory.correction import supersede_record
    from daecore.memory.store import MemoryStore

    seeded = homes.seed_source(imported=False)
    homes.prepare_destination()
    outcome, sent = homes.receive()
    assert outcome.ok and sent['ok'], outcome.to_dict()
    with homes.receiving() as config, closing(MemoryStore(config)) as store:
        target = store.get(seeded['owned_ids'][0])
        arrival = next(event for event in store.subject_events_for_record(target.id)
                       if event.event_type.value == 'arrived')
        winner = store.remember('A correction made at the receipt instant.', now=arrival.created_at).record
        supersede_record(store, target.id, winner=winner, reason='Corrected on receipt.', now=arrival.created_at)
        with closing(store.backend.historical_versions_at(winner.id, arrival.created_at)) as versions:
            assert [record.id for record in versions] == [winner.id]


def test_doctor_checks_the_received_note_membership_against_current_notes(homes):
    import json

    from daecore.memory.assurance_provider import inspect_memory_lifecycle_deep
    from daecore.memory.store import MemoryStore

    seeded = homes.seed_source(imported=False)
    subject = seeded['owned_ids'][0]
    homes.annotate_source_record(subject, 'A note present on receipt.')
    homes.prepare_destination()
    outcome, sent = homes.receive()
    assert outcome.ok and sent['ok'], outcome.to_dict()
    assert inspect_memory_lifecycle_deep(homes.destination, homes.destination_master()).correction_faults == 0
    with homes.receiving() as config, closing(MemoryStore(config)) as store:
        arrival = next(event for event in store.subject_events_for_record(subject)
                       if event.event_type.value == 'arrived')
        arrival.metadata['active_annotation_ids'] = []
        connection = store.backend._connection()
        connection.execute('UPDATE events SET payload=? WHERE event_id=?',
                           (json.dumps(arrival.to_dict()), arrival.event_id))
        connection.commit()
    assert inspect_memory_lifecycle_deep(homes.destination, homes.destination_master()).correction_faults == 1


def test_erasing_a_cited_memory_preserves_received_note_order_and_history(homes):
    from daecore.config import load_config
    from daecore.memory.as_of import resolve_selected_as_of
    from daecore.memory.correction import annotate_record
    from daecore.memory.records.citations import CitationInput
    from daecore.memory.store import MemoryStore

    homes.seed_source()
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        evidence = store.remember('Evidence that may later be forgotten.').record
        subject = store.remember('The received claim with an independently useful note.').record
        note = annotate_record(store, subject.id, content='Keep this qualification.',
                               citations=(CitationInput(evidence.id),))
    homes.prepare_destination()
    outcome, sent = homes.receive()
    assert outcome.ok and sent['ok'], outcome.to_dict()
    with homes.receiving() as config, closing(MemoryStore(config)) as store:
        conn = store.backend._connection()
        before = list(conn.execute('SELECT rowid, event_id FROM events WHERE record_id=? ORDER BY rowid',
                                   (subject.id,)))
        arrival = next(event for event in store.subject_events_for_record(subject.id)
                       if event.event_type.value == 'arrived')
        updated_at = store.get(subject.id).updated_at
        with store._locked():
            store.backend.commit_erasure({evidence.id: evidence.incarnation_id})
        assert store.get(subject.id).updated_at == updated_at
        after = list(conn.execute('SELECT rowid, event_id FROM events WHERE record_id=? ORDER BY rowid',
                                  (subject.id,)))
        assert [tuple(row) for row in after] == [tuple(row) for row in before]
        events = store.subject_events_for_record(subject.id)
        rewritten = next(event for event in events if event.event_id == note['annotation_event_id'])
        assert rewritten.metadata['citations'] == []
        assert [event.event_id for event in events].index(rewritten.event_id) < [event.event_id for event in events].index(arrival.event_id)
        selected = ({'memory_id': subject.id, 'text': subject.content, 'channel': 'generated_memory'},)
        items, gaps = resolve_selected_as_of(selected, arrival.created_at, lambda: store)
        assert not gaps and len(items) == 1
        assert [entry['content'] for entry in items[0]['annotations_summary']] == ['Keep this qualification.']
