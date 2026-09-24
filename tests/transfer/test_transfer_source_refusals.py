"""A source that cannot be read completely refuses the whole transfer."""
from __future__ import annotations

from datetime import timedelta

import pytest

from tests.transfer._harness import DESTINATION_USER, SOURCE_USER, TransferHomes


@pytest.fixture
def homes(tmp_path) -> TransferHomes:
    return TransferHomes(tmp_path)


@pytest.fixture(autouse=True)
def _short_lifetime(monkeypatch):
    monkeypatch.setattr('daecore.transfer.request.REQUEST_LIFETIME', timedelta(seconds=12))


def test_a_held_record_refuses_the_transfer_and_names_the_repair(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    homes.hold_source_record(seeded['records'][0].id)
    before = homes.store_sha256(homes.source)

    outcome, sent = homes.receive()

    assert sent['refusal_code'] == 'source_state_inconsistent'
    assert sent['recovery_command'] == 'daecore doctor --verbose'
    assert 'held' in sent['detail']
    assert homes.source_staging_paths() == []
    assert homes.store_sha256(homes.source) == before
    assert outcome.refusal_code == 'request_expired'
    assert homes.read_store(homes.destination, DESTINATION_USER)['provisioned'] is False


def test_a_malformed_record_refuses_the_transfer_and_names_the_repair(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    homes.corrupt_source_record(seeded['records'][1].id)
    before = homes.store_sha256(homes.source)

    outcome, sent = homes.receive()

    assert sent['ok'] is False
    assert sent['refusal_code'] == 'source_state_inconsistent'
    assert sent['recovery_command'] == 'daecore doctor --verbose'
    assert 'malformed' in sent['detail']
    assert homes.source_staging_paths() == []
    assert homes.store_sha256(homes.source) == before
    assert outcome.refusal_code == 'request_expired'
    assert homes.read_store(homes.destination, DESTINATION_USER)['provisioned'] is False


def test_an_owned_lifecycle_event_on_a_native_record_refuses_the_transfer(homes) -> None:
    """A mirror cannot earn reaffirmation, so its history cannot be converted."""
    seeded = homes.seed_source()
    homes.prepare_destination()
    (record_id,) = homes.add_native_records(
        ['A native note carrying an event a mirror cannot earn.'], seeded=seeded,
    )
    homes.append_source_lifecycle_event(record_id, event_type='reaffirmed')
    before = homes.store_sha256(homes.source)

    outcome, sent = homes.receive()

    assert sent['ok'] is False
    assert sent['refusal_code'] == 'source_state_inconsistent'
    assert 'reaffirmed' in sent['detail']
    assert sent['recovery_command'] == 'daecore doctor --verbose'
    assert homes.source_staging_paths() == []
    assert homes.store_sha256(homes.source) == before
    assert outcome.refusal_code == 'request_expired'
    assert homes.read_store(homes.destination, DESTINATION_USER)['provisioned'] is False


def test_an_imported_family_mid_disconnect_refuses_the_transfer(homes) -> None:
    homes.seed_source()
    homes.prepare_destination()
    homes.set_source_family_lifecycle('disconnecting')

    outcome, sent = homes.receive()

    assert sent['refusal_code'] == 'source_state_inconsistent'
    assert sent['recovery_command'] == 'daecore sync disconnect codex'
    assert homes.source_staging_paths() == []
    assert outcome.refusal_code == 'request_expired'


def test_native_record_with_another_sources_identity_refuses_transfer(homes) -> None:
    from contextlib import closing

    from daecore.config import load_config
    from daecore.memory.store import MemoryStore
    from daecore.transfer.contracts import Endpoint, TransferRefusal
    from daecore.transfer.request import new_receive_request
    from tests._helpers.records import make_created_event
    from tests.transfer._harness import canonical_mutation, free_port

    seeded = homes.seed_source()
    with homes.as_source():
        with closing(MemoryStore(load_config())) as store, canonical_mutation():
            record = store.get(seeded['imported_ids'][0])
            record.metadata['_daecore_source_id'] = 'src_' + '0' * 32
            store.backend.commit_record_events([record], [make_created_event(record.id, at=record.updated_at)])
    before = homes.store_sha256(homes.source)
    request, _key = new_receive_request(endpoint=Endpoint('127.0.0.1', free_port()))
    with pytest.raises(TransferRefusal) as refused:
        homes.capture_snapshot(request)
    assert refused.value.code == 'source_state_inconsistent'
    assert 'source identity' in str(refused.value)
    assert homes.store_sha256(homes.source) == before


def test_a_scheduled_erasure_refuses_the_transfer_until_it_runs(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    doomed = seeded['records'][0].id
    homes.schedule_source_forget(doomed)
    before = homes.store_sha256(homes.source)

    outcome, sent = homes.receive()

    assert sent['refusal_code'] == 'source_erasure_pending'
    assert sent['recovery_command'] == 'daecore forget status'
    assert homes.source_staging_paths() == []
    assert homes.store_sha256(homes.source) == before
    assert outcome.refusal_code == 'request_expired'
    assert homes.read_store(homes.destination, DESTINATION_USER)['provisioned'] is False

    assert len(homes.sweep_source_forgets()) == 1

    outcome, sent = homes.receive()

    assert sent['ok'] is True, sent
    assert outcome.ok is True, outcome.to_dict()
    destination = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert doomed not in destination
    assert set(destination) == set(
        homes.destination_record_ids(seeded, excluded_owned={doomed})
    )


def test_unapplied_erasure_markers_refuse_the_transfer_until_the_store_converges(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    doomed = seeded['records'][0]
    homes.seal_source_erasure(doomed.id, doomed.incarnation_id)
    before = homes.store_sha256(homes.source)

    outcome, sent = homes.receive()

    assert sent['refusal_code'] == 'source_erasure_pending'
    assert 'not been applied' in sent['detail']
    assert sent['recovery_command'] == 'daecore forget status'
    assert homes.source_staging_paths() == []
    assert homes.store_sha256(homes.source) == before
    assert outcome.refusal_code == 'request_expired'

    homes.converge_source_erasure()
    assert doomed.id not in homes.read_store(homes.source, SOURCE_USER)['records']

    outcome, sent = homes.receive()

    assert sent['ok'] is True, sent
    assert outcome.ok is True, outcome.to_dict()
    destination = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert doomed.id not in destination
    assert set(destination) == set(
        homes.destination_record_ids(seeded, excluded_owned={doomed.id})
    )


def test_erasure_ordered_during_approval_prevents_the_staged_snapshot_from_sending(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    doomed = seeded['records'][0].id

    outcome, sent = homes.receive(
        on_approval=lambda _presentation: homes.schedule_source_forget(doomed),
    )

    assert sent['refusal_code'] == 'source_erasure_pending'
    assert sent['recovery_command'] == 'daecore forget status'
    assert outcome.refusal_code == 'source_erasure_pending'
    assert homes.pending_requests() == []
    assert homes.read_store(homes.destination, DESTINATION_USER)['provisioned'] is False
