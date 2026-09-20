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

from tests.transfer._harness import (
    DESTINATION_USER,
    SOURCE_USER,
    TransferHomes,
    canonical_mutation,
    cli_operation,
)

NATIVE_A = 'Cold index rebuilds must be verified with a read, never an exit code.'
NATIVE_B = 'The offline fence journals every file it may replace before cutover.'


@pytest.fixture
def homes(tmp_path) -> TransferHomes:
    return TransferHomes(tmp_path)


@pytest.fixture
def transferred(homes) -> dict:
    """One completed transfer whose payload includes two converted memories."""
    from daecore.memory.schema import memory_id

    seeded = homes.seed_source()
    native_ids = homes.add_native_records([NATIVE_A, NATIVE_B], seeded=seeded)
    homes.prepare_destination()
    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True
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


def test_converted_memory_is_searchable_and_inspectable(homes, transferred) -> None:
    from daecore.memory.continuity_provenance import (
        CONTINUITY_PROVENANCE_KEY,
        describe_continuity_provenance,
    )
    from daecore.memory.evidence_inspection import inspect_evidence
    from daecore.memory.search import search_memory

    target = transferred['a']
    assert target in homes.index_memory_ids(homes.destination, DESTINATION_USER)
    with homes.receiving():
        store = _open_store()
        try:
            hits = search_memory(store, 'cold index rebuilds verified read')
            assert target in {hit.record.id for hit in hits}
            payload = inspect_evidence(target, store=store, include_bodies=True)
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


def test_converted_memory_is_counted_by_the_memory_report(homes, transferred, capsys) -> None:
    from daecore.cli import exit_codes
    from daecore.cli.report_commands.observations import cmd_memory

    with homes.as_destination(), cli_operation('reports memory'):
        rc = cmd_memory(SimpleNamespace(json=True, config=None))
    captured = capsys.readouterr()
    assert rc == exit_codes.OK, captured.err
    payload = json.loads(captured.out)
    owned = payload['owned']
    assert owned['current'] == len(
        homes.read_store(homes.destination, DESTINATION_USER)['records']
    )
    assert 'transferred' not in captured.out


# ---------------------------------------------------------------------------
# The full owned-memory correction and lifecycle surface
# ---------------------------------------------------------------------------


def test_converted_memory_takes_every_owned_correction_and_lifecycle_action(
    homes, transferred,
) -> None:
    from daecore.cli import exit_codes
    from daecore.cli.memory_commands.verbs import cmd_memory_tier
    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        PreparedMemoryAction,
        prepare_memory_action,
    )
    from daecore.memory.correction import (
        annotate_record,
        merge_records,
        supersede_record,
    )
    from daecore.memory.engine import Engine
    from daecore.memory.lifecycle import Attention, TierMode
    from daecore.memory.schema import ANNOTATIONS_KEY, memory_id

    first, second = transferred['a'], transferred['b']

    # 1. an explicit tier action through the operator verb
    with homes.as_destination(), cli_operation('memory tier'):
        rc = cmd_memory_tier(SimpleNamespace(
            id=first, mode='long', json=True, config=None, yes=True, dry_run=False,
        ))
    assert rc == exit_codes.OK

    with homes.receiving():
        store = _open_store()
        try:
            assert store.get(first).tier_mode is TierMode.PINNED_LONG
            with canonical_mutation():
                # 2. annotate
                annotate_record(
                    store, first,
                    content='Confirmed again on the new device.',
                    runtime='test-runtime',
                )
                annotated = store.get(first)
                assert [
                    item['content'] for item in annotated.metadata[ANNOTATIONS_KEY]
                ] == ['Confirmed again on the new device.']

                # 3. reaffirmation through the ordinary write path
                engine = Engine(store)
                reaffirmed = engine.remember(NATIVE_A, producer_id='agent').record
                assert reaffirmed.id == first
                assert reaffirmed.attention_state() is Attention.ACTIVE
                assert any(
                    event.event_type.value == 'reaffirmed'
                    for event in store.list_events()
                    if event.record_id == first
                )

                # 4. the owned-mutation admission accepts it, and supersession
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
                    reason='sharpened on the new device',
                    winner=winner,
                    winner_created=True,
                    activate_winner=True,
                    runtime='test-runtime',
                )
                assert store.get(second).superseded_by == winner.id
                assert store.get(winner.id).is_current
                assert result['correction_id']

                # 5. merge folds two owned memories together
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
                    reason='consolidated after the move',
                    winner=merge_winner,
                    winner_created=True,
                    activate_winner=True,
                    runtime='test-runtime',
                )
                assert merged['winner_id'] == memory_id(winner_body)
                assert store.get(first).superseded_by == merged['winner_id']
        finally:
            store.close()


def test_a_converted_memory_goes_dormant_through_the_ordinary_calculation(
    homes, transferred,
) -> None:
    from daecore.memory.lifecycle import SHORT_DORMANCY, Attention

    record = homes.read_store(homes.destination, DESTINATION_USER)['records'][transferred['a']]
    # Its dormancy deadline is the ordinary short deadline measured from the
    # instant the old device first saw it. A memory that was already old
    # therefore arrives dormant instead of looking freshly written.
    assert record.dormant_at == record.created_at + SHORT_DORMANCY
    assert record.attention_state(record.created_at) is Attention.ACTIVE
    assert record.attention_state(
        record.created_at + SHORT_DORMANCY + timedelta(seconds=1)
    ) is Attention.DORMANT


def test_a_converted_memory_survives_backup_and_restore_then_final_forget(
    homes, transferred, tmp_path,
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

    target = transferred['a']
    checkpoint = homes.backup_destination(tmp_path / 'checkpoint')
    registry_path = homes.destination / 'config.toml'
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
    from daecore.memory.schema import memory_id

    seeded = homes.seed_source()
    native_ids = homes.add_native_records([NATIVE_A, NATIVE_B], seeded=seeded)
    homes.prepare_destination()
    target = memory_id(NATIVE_A)
    incarnation = homes.read_store(
        homes.source, SOURCE_USER,
    )['records'][native_ids[0]].incarnation_id
    generation = homes.seal_destination_erasure(target, incarnation)
    assert generation >= 1

    outcome, sent = homes.receive()

    assert outcome.ok is True, outcome.to_dict()
    assert outcome.erasure_withheld == 1
    assert sent['erasure_withheld'] == 1
    records = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert target not in records
    assert memory_id(NATIVE_B) in records
    assert target not in homes.index_memory_ids(homes.destination, DESTINATION_USER)
    assert target not in json.dumps(
        [record.to_dict() for record in records.values()]
    )
