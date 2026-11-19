"""What the importing device can establish about an arrival.

A memory keeps its authored history; usage belongs to the installation that
observed it. These are the four places that distinction is load
bearing: what the destination anchors lifecycle on, which events it is allowed
to replay, what attribution survives the move, and what it does with an exporting device
whose clock is wrong.
"""
from __future__ import annotations

from contextlib import closing
from datetime import timedelta

import pytest

from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.correction_history.undone_effects import UndoneEffects
from daecore.time_utils import utc_now
from tests._helpers.memory_revisions import reviewed_revisions
from tests.transfer._harness import DESTINATION_USER, SOURCE_USER, TransferHomes

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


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
    homes.retire_on_source(seeded['owned_ids'][0])
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()
    source_revisions = homes.read_store(homes.source, SOURCE_USER)['memory_revisions']
    before = utc_now()

    exported, outcome = homes.move()
    assert exported is not None and exported.ok is True, exported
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

    for record in current:
        assert record.dormancy_basis_event_type == 'arrived'
        assert record.dormancy_basis_event_at == landed
        assert record.attention_state(utc_now()).value == 'active'
        # The memory still says when it was written; only its dormancy moved.
        assert record.created_at < before

    source = homes.read_store(homes.source, homes.source_user)['records']
    for record_id in seeded['owned_ids']:
        assert destination['records'][record_id].created_at == source[record_id].created_at
        assert destination['records'][record_id].incarnation_id == source[record_id].incarnation_id
        assert destination['memory_revisions'][record_id] != source_revisions[record_id]


def test_what_the_old_machine_served_does_not_travel_as_usage_here(homes):
    """A delivery is a fact about the installation that made it."""
    seeded = homes.seed_source()
    served = seeded['owned_ids'][0]
    homes.credit_source_deliveries(served, days=3)
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()

    exported, outcome = homes.move()
    assert exported is not None and exported.ok is True, exported
    assert outcome.ok is True, outcome.to_dict()

    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert 'returned' not in _kinds(destination), 'a delivery this machine never made'
    # Authored history crossed without claiming local use.
    assert [event.event_type.value for event in destination['event_list']
            if event.record_id == served] == ['created', 'reinforced', 'arrived']
    carried = next(event for event in destination['event_list'] if event.event_type.value == 'reinforced')
    assert carried.metadata['lifecycle_credit'] is False


def test_earned_long_retention_is_re_earned_here(homes):
    """The tier a record earned rests on deliveries that stayed behind."""
    seeded = homes.seed_source()
    earned = seeded['owned_ids'][0]
    homes.credit_source_deliveries(earned, days=3)

    source = homes.read_store(homes.source, homes.source_user)['records']
    assert source[earned].auto_long_until is not None, 'the source earned long retention'

    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()
    exported, outcome = homes.move()
    assert exported is not None and exported.ok is True, exported
    assert outcome.ok is True, outcome.to_dict()

    destination = homes.read_store(homes.destination, DESTINATION_USER)['records']
    # The promotion evidence did not cross, so neither did the promotion.
    assert destination[earned].auto_long_until is None
    assert destination[earned].effective_tier(utc_now()).value == 'short'


def test_a_travelling_event_keeps_its_author_and_loses_its_session(homes):
    """Which model wrote a memory is durable; a session handle is local."""
    seeded = homes.seed_source()
    subject = seeded['owned_ids'][0]
    homes.stamp_source_event_attribution(
        subject, client='codex-cli', model='gpt-test', session='sess-local-123',
    )
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()

    exported, outcome = homes.move()
    assert exported is not None and exported.ok is True, exported
    assert outcome.ok is True, outcome.to_dict()

    destination = homes.read_store(homes.destination, DESTINATION_USER)
    carried = [
        event for event in destination['event_list']
        if event.record_id == subject
        and event.event_type.value == 'reaffirmed'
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
    against the payload it exported, and rewriting a timestamp reorders the
    population the destination's own fresh-process read-back walks. A refusal
    preserves the original evidence for review.
    """
    from daecore.transfer import journal

    snapshot = journal.snapshot_publication_targets
    snapshots = []

    def observed_snapshot(*args, **kwargs):
        snapshots.append(True)
        return snapshot(*args, **kwargs)

    monkeypatch.setattr(journal, 'snapshot_publication_targets', observed_snapshot)
    homes.seed_source()
    homes.skew_source_clock_forward(ahead=timedelta(days=30))
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()

    exported, outcome = homes.move()

    assert outcome.ok is False
    assert outcome.refusal_code == 'source_clock_skew', outcome.to_dict()
    assert 'Check both devices' in outcome.detail
    assert 'Saved timestamps are unchanged' in outcome.detail
    assert exported.path.is_file()
    assert not snapshots, 'known clock refusals precede rollback snapshots and cutover'
    # Nothing landed: a refused publication leaves the destination empty.
    assert homes.read_store(homes.destination, DESTINATION_USER)['records'] == {}


@pytest.mark.parametrize('future_state', ['record', 'event'])
@pytest.mark.parametrize('owned', [0, 1])
def test_clock_admission_ignores_memory_already_refused_by_destination_erasure(homes, future_state, owned):
    from daecore.config import load_config
    from daecore.memory.annotation_writes import annotate_record
    from daecore.memory.store import MemoryStore

    seeded = homes.seed_source(imported=False, owned=owned)
    future = utc_now() + timedelta(days=30)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        refused = store.remember('A memory this destination already forgot.',
                                 now=future if future_state == 'record' else utc_now()).record
        if future_state == 'event':
            annotate_record(store, refused.id, content='A note from a faster clock.', now=future,
                expected_revisions=reviewed_revisions(store, refused.id),
            )
    homes.prepare_destination()
    homes.seal_destination_erasure(refused.id, refused.incarnation_id)

    exported, outcome = homes.move()

    assert outcome.ok and exported.ok, outcome.to_dict()
    assert outcome.erasure_withheld == 1
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert set(destination['records']) == set(seeded['owned_ids'])
    assert all(event.record_id != refused.id for event in destination['event_list'])


@pytest.mark.parametrize('ahead,refused', [(timedelta(hours=2), False), (timedelta(days=30), True)])
def test_destination_clock_admission_includes_a_retained_retirement_date(homes, ahead, refused):
    from daecore.config import load_config
    from daecore.memory.correction import supersede_record
    from daecore.memory.store import MemoryStore

    seeded = homes.seed_source()
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        identity = seeded['owned_ids'][0]
        supersede_record(store, identity, CorrectionRequest(
            reason='The guidance expired.', now=utc_now() + ahead,
            expected_revisions=reviewed_revisions(store, identity)))
        record = store.get(identity)
    payload = record.to_dict()
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()
    _exported, outcome = homes.move()
    destination = homes.read_store(homes.destination, DESTINATION_USER)['records']
    if refused:
        assert not outcome.ok and outcome.refusal_code == 'source_clock_skew', outcome.to_dict()
        assert destination == {}
    else:
        assert outcome.ok, outcome.to_dict()
        assert destination[record.id].invalid_at == record.invalid_at
    assert homes.read_store(homes.source, homes.source_user)['records'][record.id].to_dict() == payload


def test_record_clock_admission_counts_retirement_independently_of_updates_and_events():
    from daecore.transfer.members import MemberValidator
    from tests._helpers.records import make_record

    created = utc_now()
    retired = created + timedelta(days=30)
    record = make_record('Retired on the sending device.', created_at=created, updated_at=created, invalid_at=retired)
    validator = MemberValidator()
    validator.observe('record', record.to_dict())
    assert validator.record_latest_at[record.id] == retired


def test_a_clock_inside_the_tolerance_is_taken_at_face_value(homes):
    """Small drift is drift; rewriting it would lose real ordering."""
    homes.seed_source()
    moved = homes.skew_source_clock_forward(ahead=timedelta(hours=2))
    source = homes.read_store(homes.source, homes.source_user)['records']
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()

    exported, outcome = homes.move()
    assert exported is not None and exported.ok is True, exported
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
            state = derive_lifecycle(created_at=destination[record_id].created_at, events=events, undone=UndoneEffects(), now=at)
            assert state.dormancy_basis_event_at == arrival.created_at
            assert state.dormancy_basis_event_id == arrival.event_id


def test_future_dated_memory_can_be_changed_and_replayed_on_two_devices(homes, tmp_path):
    from daecore.config import load_config
    from daecore.memory.annotation_writes import annotate_record, edit_annotation
    from daecore.memory.correction import supersede_record
    from daecore.memory.evidence_inspection import inspect_evidence
    from daecore.memory.records.annotations import active_annotations
    from daecore.memory.store import MemoryStore

    homes.seed_source()
    authored_at = utc_now() + timedelta(hours=23)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        original = store.remember('A received decision from a faster clock.', now=authored_at).record
        note = annotate_record(store, original.id, content='The source qualification.',
                               now=authored_at + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, original.id),
        )
    homes.prepare_destination()
    exported, outcome = homes.move()
    assert outcome.ok and exported.ok, outcome.to_dict()

    with homes.receiving() as config, closing(MemoryStore(config)) as store:
        arrival = next(event for event in store.subject_events_for_record(original.id)
                       if event.event_type.value == 'arrived')
        changed_at = arrival.created_at + timedelta(microseconds=1)
        edited = edit_annotation(store, original.id, note_id=note['note_id'],
                                 content='The local qualification.',
                                 now=changed_at,
            expected_revisions=reviewed_revisions(store, original.id),
        )
        assert edited['outcome'] == 'edited'
        inspection = inspect_evidence(original.id, store=store)
        assert [event['event_id'] for event in inspection['events']['rows']] == [
            event.event_id for event in store.subject_events_for_record(original.id)
        ]
        assert store.remember(original.content, now=changed_at).record.id == original.id
        winner = store.remember('The corrected local decision.', now=changed_at + timedelta(microseconds=1)).record
        corrected_at = changed_at + timedelta(microseconds=2)
        supersede_record(store, original.id, CorrectionRequest(
            reason='Updated here.', now=corrected_at,
            expected_revisions=reviewed_revisions(store, original.id, winner=winner),
        ), replacement=Replacement(winner),
        )
        retired = store.get(original.id)
        assert retired.created_at == authored_at and retired.invalid_at == corrected_at < authored_at
        with pytest.raises(ValueError, match='clock'):
            annotate_record(store, winner.id, content='A reversing clock.', now=changed_at,
                expected_revisions=reviewed_revisions(store, winner.id),
            )

    # The next transfer must retain receipt/edit order, even though source
    # timestamps alone would sort the first note after its local replacement.
    onward = TransferHomes(tmp_path / 'onward', source_user=DESTINATION_USER)
    onward.source = homes.destination
    onward.source_codex_root = homes.destination_codex_root
    onward.prepare_destination()
    exported, outcome = onward.move()
    assert outcome.ok and exported.ok, outcome.to_dict()
    with onward.receiving() as config, closing(MemoryStore(config)) as store:
        assert active_annotations(store.get(original.id))[0]['content'] == 'The local qualification.'
        assert store.get(winner.id).is_current and not store.get(original.id).is_current


def test_a_correction_at_arrival_time_supersedes_the_snapshot_from_the_export(homes):
    from daecore.memory.correction import supersede_record
    from daecore.memory.store import MemoryStore

    seeded = homes.seed_source(imported=False)
    homes.prepare_destination()
    exported, outcome = homes.move()
    assert outcome.ok and exported.ok, outcome.to_dict()
    with homes.receiving() as config, closing(MemoryStore(config)) as store:
        target = store.get(seeded['owned_ids'][0])
        arrival = next(event for event in store.subject_events_for_record(target.id)
                       if event.event_type.value == 'arrived')
        winner = store.remember('A correction made at the receipt instant.', now=arrival.created_at).record
        supersede_record(store, target.id, CorrectionRequest(
            reason='Corrected on receipt.', now=arrival.created_at,
            expected_revisions=reviewed_revisions(store, target.id, winner=winner),
        ), replacement=Replacement(winner),
        )
        assert store.get(winner.id).is_current and not store.get(target.id).is_current


def test_erasing_a_cited_memory_preserves_arrival_history_order(homes):
    from daecore.config import load_config
    from daecore.memory.records.citations import CitationInput
    from daecore.memory.store import MemoryStore

    homes.seed_source()
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        evidence = store.remember('Evidence that may later be forgotten.').record
        subject = store.remember('The received claim with independently useful support.',
                                 citations=(CitationInput(evidence.id),)).record
    homes.prepare_destination()
    exported, outcome = homes.move()
    assert outcome.ok and exported.ok, outcome.to_dict()
    with homes.receiving() as config, closing(MemoryStore(config)) as store:
        conn = store.database._connection()
        before = list(conn.execute('SELECT rowid, event_id FROM events WHERE record_id=? ORDER BY rowid',
                                   (subject.id,)))
        arrival = next(event for event in store.subject_events_for_record(subject.id)
                       if event.event_type.value == 'arrived')
        with store._locked():
            store.database.commit_erasure({evidence.id: evidence.incarnation_id})
        after = list(conn.execute('SELECT rowid, event_id FROM events WHERE record_id=? ORDER BY rowid',
                                  (subject.id,)))
        assert [tuple(row) for row in after] == [tuple(row) for row in before]
        events = store.subject_events_for_record(subject.id)
        cited = next(event for event in events if event.event_type.value == 'citations_changed')
        assert cited.metadata['added'] == [] and store.get(subject.id).citations == []
        order = [event.event_id for event in events]
        assert order.index(cited.event_id) < order.index(arrival.event_id)
