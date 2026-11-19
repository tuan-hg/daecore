"""Converted memory is ordinary owned memory on the new device.

A ``mem_`` spelling proves nothing on its own. These tests drive a converted
record through the real correction, lifecycle, retrieval, inspection, custody,
and erasure paths on the destination, so "it became owned memory" means the
owning authorities actually accept and operate on it.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.authorship import MemoryAuthor
from tests._helpers.memory_revisions import reviewed_revisions
from tests.transfer._harness import (
    DESTINATION_USER,
    SOURCE_USER,
    canonical_mutation,
    cli_operation,
)

NATIVE_A = 'Cold index rebuilds must be verified with a read, never an exit code.'
NATIVE_B = 'The offline fence journals every file it may replace before cutover.'


@pytest.fixture
def added_memories(homes) -> dict:
    """One completed transfer whose payload includes two converted memories."""
    from daecore.memory.records.contracts import memory_id

    seeded = homes.seed_source()
    native_ids = homes.add_native_records([NATIVE_A, NATIVE_B], seeded=seeded)
    homes.prepare_destination()
    exported, outcome = homes.move()
    assert outcome.ok is True, outcome.to_dict()
    assert exported.ok is True
    return {
        'seeded': seeded,
        'outcome': outcome,
        'native_ids': native_ids,
        'a': memory_id(NATIVE_A),
        'b': memory_id(NATIVE_B),
    }


def _open_store():
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore

    return MemoryStore(load_config())


# ---------------------------------------------------------------------------
# Retrieval, inspection, and reports
# ---------------------------------------------------------------------------


def test_converted_memory_is_searchable_and_inspectable(homes, added_memories) -> None:
    from daecore.memory.evidence_inspection import InspectionOptions, inspect_evidence
    from daecore.memory.records.continuity_provenance import (
        CONTINUITY_PROVENANCE_KEY,
        describe_continuity_provenance,
    )
    from daecore.memory.search import search_memory

    target = added_memories['a']
    assert target in homes.index_memory_ids(homes.destination, DESTINATION_USER)
    with homes.receiving():
        store = _open_store()
        try:
            hits = search_memory(store, 'cold index rebuilds verified read')
            assert target in {hit.record.id for hit in hits}
            payload = inspect_evidence(target, store=store, options=InspectionOptions(include_bodies=True))
        finally:
            store.close()

    assert payload['lane'] == 'owned_memory'
    assert payload['record']['governance'] == 'owned'
    assert payload['record']['origin'] == 'authored'
    assert payload['record']['origin_subtype'] == 'continuity-transfer'
    assert payload['lifecycle'] is not None

    # The provenance renders as one plain sentence saying the record is owned
    # memory converted from another device, and nothing stronger.
    record = homes.read_store(homes.destination, DESTINATION_USER)['records'][target]
    sentence = describe_continuity_provenance(
        record.metadata[CONTINUITY_PROVENANCE_KEY], converted=True,
    )
    assert 'converted from native memory on a previous device' in sentence
    assert 'annotated, superseded, merged, tiered, and forgotten' in sentence


def test_converted_memory_is_counted_by_status(homes, added_memories, capsys) -> None:
    from daecore import exit_codes
    from daecore.cli.commands.status import cmd_status

    with homes.as_destination(), cli_operation('status'):
        rc = cmd_status(SimpleNamespace(json=True, verbose=False, watch=False, project_root=None))
    captured = capsys.readouterr()
    assert rc == exit_codes.OK, captured.err
    payload = json.loads(captured.out)
    owned = payload['inventory']['memory']['data']['saved']
    assert owned['current'] == len(
        homes.read_store(homes.destination, DESTINATION_USER)['records']
    )
    assert 'transferred' not in captured.out


# ---------------------------------------------------------------------------
# The full owned-memory correction and lifecycle surface
# ---------------------------------------------------------------------------


def test_converted_memory_takes_every_owned_correction_and_lifecycle_action(
    homes, added_memories,
) -> None:
    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        PreparedMemoryAction,
        prepare_memory_action,
    )
    from daecore.memory.annotation_writes import annotate_record
    from daecore.memory.correction import merge_records, supersede_record
    from daecore.memory.records.contracts import ANNOTATIONS_KEY, memory_id
    from daecore.memory.records.lifecycle import Attention
    from daecore.memory.writes import MemoryWriter

    first, second = added_memories['a'], added_memories['b']

    with homes.receiving():
        store = _open_store()
        try:
            with canonical_mutation():
                # 1. annotate
                annotate_record(
                    store, first,
                    content='Confirmed again on the new device.',
                    author=MemoryAuthor(client='test-runtime'),
                    expected_revisions=reviewed_revisions(store, first),
                )
                annotated = store.get(first)
                assert [
                    item['content'] for item in annotated.metadata[ANNOTATIONS_KEY]
                ] == ['Confirmed again on the new device.']

                # 2. reaffirmation through the ordinary write path
                writer = MemoryWriter(store)
                reaffirmed = writer.remember(NATIVE_A, author=MemoryAuthor(producer_id='agent')).record
                assert reaffirmed.id == first
                assert reaffirmed.attention_state() is Attention.ACTIVE
                assert any(
                    event.event_type.value == 'reaffirmed'
                    for event in store.list_events()
                    if event.record_id == first
                )

                # 3. the owned-mutation admission accepts it, and supersession
                #    creates ordinary owned lineage. This gate is exactly what
                #    refuses an imported reference, so passing it is the proof.
                replacement = 'Verify a cold rebuild by reading one record back.'
                prepared = prepare_memory_action(
                    MemoryActionIntent.SUPERSEDE,
                    store=store,
                    target_memory_ids=[second],
                    content=replacement,
                    correction_reason='sharpened on the new device',
                )
                assert isinstance(prepared, PreparedMemoryAction), prepared
                winner = store.remember(replacement).record
                result = supersede_record(
                    store, second,
                    CorrectionRequest(
                        reason='sharpened on the new device', author=MemoryAuthor(client='test-runtime'),
                        expected_revisions=reviewed_revisions(store, second, winner=winner, winner_created=True),
                    ), replacement=Replacement(winner, created=True, activate=True),
                )
                assert store.get(second).superseded_by == winner.id
                assert store.get(winner.id).is_current
                assert result['correction_id']

                # 4. merge folds two owned memories together
                extra = store.remember(
                    'A second observation about cold rebuild verification.'
                ).record
                winner_body = 'Cold rebuilds are verified by reading a record back.'
                prepared_merge = prepare_memory_action(
                    MemoryActionIntent.MERGE,
                    store=store,
                    target_memory_ids=[first, extra.id],
                    content=winner_body,
                    correction_reason='consolidated after the move',
                )
                assert isinstance(prepared_merge, PreparedMemoryAction), prepared_merge
                merge_winner = store.remember(winner_body).record
                merged = merge_records(
                    store,
                    [first, extra.id],
                    CorrectionRequest(
                        reason='consolidated after the move', author=MemoryAuthor(client='test-runtime'),
                        expected_revisions=reviewed_revisions(store, [first, extra.id], winner=merge_winner, winner_created=True),
                    ), replacement=Replacement(merge_winner, created=True, activate=True),
                )
                assert merged['winner_id'] == memory_id(winner_body)
                assert store.get(first).superseded_by == merged['winner_id']
        finally:
            store.close()


def test_a_converted_memory_goes_dormant_through_the_ordinary_calculation(
    homes, added_memories,
) -> None:
    from daecore.memory.records.lifecycle import SHORT_DORMANCY, Attention

    record = homes.read_store(homes.destination, DESTINATION_USER)['records'][added_memories['a']]
    # Creation remains historical; attention starts at this transfer's arrival.
    assert record.dormancy_basis_event_type == 'arrived'
    arrived_at = record.dormancy_basis_event_at
    assert record.dormant_at == arrived_at + SHORT_DORMANCY
    assert record.attention_state(arrived_at) is Attention.ACTIVE
    assert record.attention_state(
        arrived_at + SHORT_DORMANCY + timedelta(seconds=1)
    ) is Attention.DORMANT


def test_a_converted_memory_survives_backup_and_restore_then_final_forget(
    homes, added_memories, tmp_path,
) -> None:
    from daecore.config import load_config
    from daecore.memory.forget import (
        FORGET_DELAY,
        execute_due_forgets,
        plan_forget,
        schedule_forget,
    )
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    target = added_memories['a']
    checkpoint = homes.backup_destination(tmp_path / 'checkpoint')
    registry_path = homes.destination / 'workspaces.toml'
    authority_path = homes.destination / 'daecore.toml'
    registry_before, authority_before = registry_path.read_bytes(), authority_path.read_bytes()
    homes.restore_destination(checkpoint)
    assert registry_path.read_bytes() == registry_before
    assert authority_path.read_bytes() == authority_before
    restored = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert target in restored
    assert restored[target].origin_subtype == 'continuity-transfer'

    with homes.receiving():
        config = load_config()
        with operation_scope('daecore.cli.forget.schedule', initiator=Initiator.CLI):
            plan = plan_forget(config, reference=target)
            assert plan.record_ids == (target,)
            request = schedule_forget(config, plan)
        with operation_scope(
            'daecore.background.due_forget_sweep', initiator=Initiator.SCHEDULER,
        ):
            executed = execute_due_forgets(
                config, now=datetime.now(tz=UTC) + FORGET_DELAY + timedelta(minutes=1),
            )
    assert [item.request_id for item in executed] == [request.request_id]
    after = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert target not in after


def test_destination_erasure_withholds_a_converted_memory(homes) -> None:
    """Erasure authority keys on the converted identity, not the old one."""
    from daecore.memory.records.contracts import memory_id

    seeded = homes.seed_source()
    native_ids = homes.add_native_records([NATIVE_A, NATIVE_B], seeded=seeded)
    homes.prepare_destination()
    target = memory_id(NATIVE_A)
    incarnation = homes.read_store(
        homes.source, SOURCE_USER,
    )['records'][native_ids[0]].incarnation_id
    generation = homes.seal_destination_erasure(target, incarnation)
    assert generation >= 1

    exported, outcome = homes.move()

    assert outcome.ok is True, outcome.to_dict()
    assert outcome.erasure_withheld == 1
    assert outcome.erasure_withheld == 1
    records = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert target not in records
    assert memory_id(NATIVE_B) in records
    assert target not in homes.index_memory_ids(homes.destination, DESTINATION_USER)
    assert target not in json.dumps(
        [record.to_dict() for record in records.values()]
    )
