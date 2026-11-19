"""A source that cannot be read completely refuses the whole transfer."""
from __future__ import annotations

import pytest

from tests.transfer._harness import DESTINATION_USER, SOURCE_USER


def test_a_held_record_refuses_export_and_names_the_repair(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    homes.hold_source_record(seeded['records'][0].id)
    before = homes.store_sha256(homes.source)

    exported, outcome = homes.move()

    assert exported.refusal_code == 'source_state_inconsistent'
    assert exported.recovery_command == 'daecore doctor -v'
    assert 'held' in exported.detail
    assert homes.source_staging_paths() == []
    assert homes.store_sha256(homes.source) == before
    assert outcome is None and not list(homes.exchange.glob('*.daecore'))
    assert homes.read_store(homes.destination, DESTINATION_USER)['provisioned'] is False


def test_a_malformed_record_refuses_export_and_names_the_repair(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    homes.corrupt_source_record(seeded['records'][1].id)
    before = homes.store_sha256(homes.source)

    exported, outcome = homes.move()

    assert exported.ok is False
    assert exported.refusal_code == 'source_state_inconsistent'
    assert exported.recovery_command == 'daecore doctor -v'
    assert 'malformed' in exported.detail
    assert homes.source_staging_paths() == []
    assert homes.store_sha256(homes.source) == before
    assert outcome is None and not list(homes.exchange.glob('*.daecore'))
    assert homes.read_store(homes.destination, DESTINATION_USER)['provisioned'] is False


def test_an_owned_lifecycle_event_on_a_native_record_refuses_export(homes) -> None:
    """A mirror cannot earn reaffirmation, so its history cannot be converted."""
    seeded = homes.seed_source()
    homes.prepare_destination()
    (record_id,) = homes.add_native_records(
        ['A native note carrying an event a mirror cannot earn.'], seeded=seeded,
    )
    homes.append_source_lifecycle_event(record_id, event_type='reaffirmed')
    before = homes.store_sha256(homes.source)

    exported, outcome = homes.move()

    assert exported.ok is False
    assert exported.refusal_code == 'source_state_inconsistent'
    assert 'reaffirmed' in exported.detail
    assert exported.recovery_command == 'daecore doctor -v'
    assert homes.source_staging_paths() == []
    assert homes.store_sha256(homes.source) == before
    assert outcome is None and not list(homes.exchange.glob('*.daecore'))
    assert homes.read_store(homes.destination, DESTINATION_USER)['provisioned'] is False


def test_an_agent_memory_source_mid_disconnect_refuses_export(homes) -> None:
    homes.seed_source()
    homes.prepare_destination()
    homes.set_source_family_lifecycle('disconnecting')

    exported, outcome = homes.move()

    assert exported.refusal_code == 'source_state_inconsistent'
    assert exported.recovery_command == 'daecore sync disconnect codex'
    assert homes.source_staging_paths() == []
    assert outcome is None and not list(homes.exchange.glob('*.daecore'))


def test_disconnect_at_the_first_store_read_refuses_the_snapshot(homes, monkeypatch, tmp_path):
    from daecore.config import load_config
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.security.key_material import derive_transfer_key, resolve_master
    from daecore.time_utils import utc_now
    from daecore.transfer.contracts import TransferRefusal
    from daecore.transfer.snapshot import capture_source_snapshot

    homes.seed_source()
    snapshot = CanonicalDatabase.iter_transfer_snapshot

    def disconnect_at_meta(database, **options):
        for kind, item in snapshot(database, **options):
            if kind == 'meta':
                homes.set_source_family_lifecycle('disconnecting')
            yield kind, item

    monkeypatch.setattr(CanonicalDatabase, 'iter_transfer_snapshot', disconnect_at_meta)
    with homes.as_source():
        config = load_config()
        master = bytes(resolve_master(config=config, home=homes.source).key)
        with pytest.raises(TransferRefusal) as refused:
            capture_source_snapshot(config, export_id='a' * 32, created_at=utc_now(),
                                    staging_path=tmp_path / 'source.enc',
                                    transfer_key=derive_transfer_key(master), master_key=master)
    assert refused.value.code == 'source_state_inconsistent'
    assert refused.value.repair == 'daecore sync disconnect codex'


@pytest.mark.parametrize('opening', ['missing', 'repeated'])
def test_snapshot_requires_one_opening_metadata_row(homes, monkeypatch, tmp_path, opening):
    from daecore.config import load_config
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.security.key_material import derive_transfer_key, resolve_master
    from daecore.time_utils import utc_now
    from daecore.transfer.contracts import TransferRefusal
    from daecore.transfer.snapshot import capture_source_snapshot

    homes.seed_source()
    snapshot = CanonicalDatabase.iter_transfer_snapshot

    def malformed(database, **options):
        for kind, item in snapshot(database, **options):
            if kind == 'meta':
                if opening == 'repeated':
                    yield kind, item
                    yield kind, item
            else:
                yield kind, item

    monkeypatch.setattr(CanonicalDatabase, 'iter_transfer_snapshot', malformed)
    with homes.as_source():
        config = load_config()
        master = bytes(resolve_master(config=config, home=homes.source).key)
        with pytest.raises(TransferRefusal) as refused:
            capture_source_snapshot(config, export_id='a' * 32, created_at=utc_now(),
                                    staging_path=tmp_path / 'source.enc',
                                    transfer_key=derive_transfer_key(master), master_key=master)
    assert refused.value.code == 'source_state_inconsistent'
    assert 'opening metadata' in str(refused.value)


def test_native_record_with_another_sources_identity_refuses_export(homes) -> None:
    from contextlib import closing

    from daecore.config import load_config
    from daecore.memory.store import MemoryStore
    from daecore.time_utils import utc_now
    from daecore.transfer.contracts import TransferRefusal
    from tests._helpers.records import make_created_event
    from tests.transfer._harness import canonical_mutation

    seeded = homes.seed_source()
    with homes.as_source():
        with closing(MemoryStore(load_config())) as store, canonical_mutation():
            record = store.get(seeded['imported_ids'][0])
            record.metadata['_daecore_source_id'] = 'src_' + '0' * 32
            store.database.commit_record_events([record], [make_created_event(record.id, at=record.updated_at)])
    before = homes.store_sha256(homes.source)
    with pytest.raises(TransferRefusal) as refused:
        homes.capture_snapshot('a' * 32, utc_now())
    assert refused.value.code == 'source_state_inconsistent'
    assert f'agent memory {record.id} does not belong to its connected source on this device' in str(refused.value)
    assert homes.store_sha256(homes.source) == before


def test_a_scheduled_erasure_refuses_export_until_it_runs(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    doomed = seeded['records'][0].id
    homes.schedule_source_forget(doomed)
    before = homes.store_sha256(homes.source)

    exported, outcome = homes.move()

    assert exported.refusal_code == 'source_erasure_pending'
    assert exported.recovery_command == 'daecore forget status'
    assert homes.source_staging_paths() == []
    assert homes.store_sha256(homes.source) == before
    assert outcome is None and not list(homes.exchange.glob('*.daecore'))
    assert homes.read_store(homes.destination, DESTINATION_USER)['provisioned'] is False

    assert len(homes.sweep_source_forgets()) == 1

    exported, outcome = homes.move()

    assert exported.ok is True, exported
    assert outcome.ok is True, outcome.to_dict()
    destination = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert doomed not in destination
    assert set(destination) == set(
        homes.destination_record_ids(seeded, excluded_owned={doomed})
    )


def test_unapplied_erasure_markers_refuse_export_until_the_store_converges(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    doomed = seeded['records'][0]
    homes.seal_source_erasure(doomed.id, doomed.incarnation_id)
    before = homes.store_sha256(homes.source)

    exported, outcome = homes.move()

    assert exported.refusal_code == 'source_erasure_pending'
    assert 'not been applied' in exported.detail
    assert exported.recovery_command == 'daecore forget status'
    assert homes.source_staging_paths() == []
    assert homes.store_sha256(homes.source) == before
    assert outcome is None and not list(homes.exchange.glob('*.daecore'))

    homes.converge_source_erasure()
    assert doomed.id not in homes.read_store(homes.source, SOURCE_USER)['records']

    exported, outcome = homes.move()

    assert exported.ok is True, exported
    assert outcome.ok is True, outcome.to_dict()
    destination = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert doomed.id not in destination
    assert set(destination) == set(
        homes.destination_record_ids(seeded, excluded_owned={doomed.id})
    )
