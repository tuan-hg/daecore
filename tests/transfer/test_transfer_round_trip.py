"""Verify the file move against independent source, destination and index observations."""
from __future__ import annotations

import json
from datetime import timedelta

from tests.transfer._harness import (
    DESTINATION_USER,
    NATIVE_CONTENT,
    OWNED_CONTENTS,
    SOURCE_USER,
)


def test_staged_lifecycle_reads_decode_only_one_indexed_records_relevant_events(tmp_path, monkeypatch):
    from contextlib import closing

    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent
    from daecore.storage import database
    from daecore.transfer import snapshot
    from daecore.transfer.members import MEMBER_EVENT, encode_member
    from tests._helpers.evidence_ids import mem_ref

    connections = []
    open_db = database.open_encrypted_db

    def capture_connection(*args, **kwargs):
        connection = open_db(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(database, 'open_encrypted_db', capture_connection)
    first, second = mem_ref('first'), mem_ref('second')
    events = [
        MemoryEvent(record_id=second, event_type=MemoryEventType.CREATED),
        MemoryEvent(record_id=first, event_type=MemoryEventType.REINFORCED, reason='context ' * 512),
        MemoryEvent(record_id=first, event_type=MemoryEventType.CREATED),
        MemoryEvent(record_id=first, event_type=MemoryEventType.REAFFIRMED),
    ]
    with closing(snapshot.ExportStaging(tmp_path / 'staging.enc', b's' * 32)) as staging:
        for index, event in enumerate(events):
            staging.append_member(MEMBER_EVENT, target_id=event.record_id,
                                  source_key=event.event_id, key=f'{index:020d}',
                                  line=encode_member(MEMBER_EVENT, event.to_dict()))
        staging.commit()
        decoded = []
        decode = snapshot.decode_member

        def observed_decode(line):
            result = decode(line)
            decoded.append(result[1]['event_id'])
            return result

        monkeypatch.setattr(snapshot, 'decode_member', observed_decode)
        statements = []
        connections[0].set_trace_callback(statements.append)
        rows = list(staging.iter_events(frozenset({'created', 'reaffirmed'}), target_id=first))
        assert [row['event_id'] for row in rows] == decoded == [event.event_id for event in events[2:]]
        query = next(sql for sql in statements if sql.startswith('SELECT line FROM members'))
        plan = connections[0].execute('EXPLAIN QUERY PLAN ' + query).fetchall()
        assert any('members_by_group (kind=? AND target_id=?)' in row[3] for row in plan)


def test_fractional_creation_times_keep_publication_order_verifiable(homes) -> None:
    seeded = homes.seed_source(imported=False, clock_step=timedelta(microseconds=1))
    homes.prepare_destination()
    exported, outcome = homes.move()
    assert outcome.ok is True, outcome.to_dict()
    assert exported.ok is True, exported
    destination = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert {record.id: record.created_at for record in seeded['records']} == {
        record_id: record.created_at for record_id, record in destination.items()
    }


def test_round_trip_publishes_every_record_and_leaves_the_source_untouched(homes) -> None:
    import copy

    from daecore.memory.consent import CONSENT_FILENAME
    from daecore.memory.records.continuity_provenance import (
        CONTINUITY_PROVENANCE_KEY,
        CONTINUITY_TRANSFER_SUBTYPE,
    )
    from daecore.transfer._verify import verify
    from daecore.transfer.completion import result_path

    seeded = homes.seed_source()
    homes.credit_source_deliveries(seeded['owned_ids'][0], days=3)
    homes.stamp_source_event_attribution(
        seeded['owned_ids'][1], client='codex-cli', model='test-model', session='source-session',
    )
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()
    source_before = homes.store_sha256(homes.source)
    assert len(seeded['imported_ids']) == 1
    ledger_path = homes.destination / CONSENT_FILENAME
    ledger_before = ledger_path.read_bytes()
    registry_path = homes.destination / 'workspaces.toml'
    registry_before = registry_path.read_bytes()
    authority_path = homes.destination / 'daecore.toml'
    authority_before = authority_path.read_bytes()

    exported, outcome = homes.move()

    assert exported.ok is True, exported
    assert outcome.ok is True, outcome.to_dict()
    assert registry_path.read_bytes() == registry_before
    assert authority_path.read_bytes() == authority_before
    # What crosses is the source's history minus what only this machine did
    # with it; what lands adds one arrival per record now living here.
    # One creation per identity, the authored reinforcement and attributed
    # reaffirmation travel. The three delivery events belong to the source only.
    offered_events = len(seeded['record_ids']) + 2
    assert outcome.counts == {
        'records': len(seeded['record_ids']),
        'converted_records': 1, 'corrections': 0,
        'events': offered_events + len(seeded['record_ids']),
    }
    assert outcome.offered_counts == {
        'records': len(seeded['record_ids']),
        'preserved_records': len(seeded['owned_ids']),
        'converted_native_records': 1,
        'combined_native_duplicates': 0, 'corrections': 0,
        'events': offered_events,
    }
    assert outcome.verified is True
    assert outcome.cleanup_incomplete == ()
    assert outcome.export_id == exported.export_id
    assert outcome.offered_counts == exported.offered_counts
    assert exported.path.is_file()
    assert exported.path.stat().st_size == exported.total_bytes

    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert sorted(destination['records']) == homes.destination_record_ids(seeded)
    assert destination['events'] == offered_events + len(seeded['record_ids'])

    native_body = seeded['native_contents'][0]
    converted = destination['records'][homes.converted_id(native_body)]
    assert converted.id.startswith('mem_')
    assert converted.id not in seeded['imported_ids']
    assert converted.is_owned is True
    assert converted.origin_subtype == CONTINUITY_TRANSFER_SUBTYPE
    source_native = homes.read_store(
        homes.source,
        SOURCE_USER,
    )['records'][seeded['imported_ids'][0]]
    assert converted.incarnation_id == source_native.incarnation_id
    assert converted.content == native_body
    assert NATIVE_CONTENT in converted.content
    assert converted.workspace_id is None
    assert converted.evidence == {}
    assert set(converted.metadata) == {CONTINUITY_PROVENANCE_KEY}
    provenance = converted.metadata[CONTINUITY_PROVENANCE_KEY]
    assert provenance['kinds'] == ['codex']
    assert provenance['combined'] == 1
    assert provenance['first_seen_at'] and provenance['last_seen_at']
    # Transfer is not a lifecycle boost, but it is not a lifecycle penalty
    # either: the converted memory keeps the creation instant the old device
    # first saw it at, while its dormancy runs from the day it arrived here.
    assert converted.tier_mode.value == 'auto'
    assert converted.lifecycle_policy_id == 'owned-lifecycle'
    assert converted.dormancy_basis_event_type == 'arrived'
    assert converted.dormancy_basis_event_at > converted.created_at

    # Transfer never writes the destination's native-source consent.
    assert ledger_path.read_bytes() == ledger_before

    current_ids = {record_id for record_id, record in destination['records'].items() if record.is_current}
    assert homes.index_memory_ids(homes.destination, DESTINATION_USER) == current_ids

    assert homes.store_sha256(homes.source) == source_before
    assert outcome.path == result_path(homes.destination, exported.export_id)
    receipt = json.loads(outcome.path.read_bytes())
    assert receipt['manifest_digest'] == outcome.manifest_digest
    assert receipt['verified'] and receipt['publication_identity']['counts'] == outcome.counts
    wrong_origin_counts = copy.deepcopy(receipt['publication_identity'])
    wrong_origin_counts['counts']['converted_records'] += 1
    with homes.as_destination():
        rejected = verify(homes.destination, wrong_origin_counts)
    assert rejected == {
        'ok': False,
        'detail': 'converted_records: expected 2, store holds 1',
    }
    assert homes.source_staging_paths() == []
    assert homes.pending_imports() == []
    assert homes.maintenance_status().active is False

    # Nothing under either home, the exchange directory, or the workspace
    # holds a transferred body in the clear: every staging surface was
    # encrypted and every temporary file is gone. The native Codex file is
    # the one legitimate plaintext copy.
    for content in (*OWNED_CONTENTS, NATIVE_CONTENT):
        leaks = [
            path for path in homes.files_containing(content.encode('utf-8'))
            if homes.source_codex_root not in path.parents
        ]
        assert leaks == [], leaks
    assert homes.files_containing(b'BEGIN PRIVATE KEY') == []


def test_no_source_owned_reference_survives_on_the_destination(homes) -> None:
    """Every ``imp_`` identity is gone from the destination's own state."""
    seeded = homes.seed_source()
    homes.prepare_destination()

    exported, outcome = homes.move()
    assert outcome.ok is True and exported.ok is True

    destination = homes.read_store(homes.destination, DESTINATION_USER)
    for record in destination['records'].values():
        payload = record.to_dict()
        payload.pop('content')
        assert 'imp_' not in json.dumps(payload), record.id
        assert record.id.startswith('mem_')
    for event in destination['event_list']:
        assert 'imp_' not in json.dumps(event.to_dict()), event.event_id
    projected = homes.index_memory_ids(homes.destination, DESTINATION_USER)
    assert projected and projected <= destination['records'].keys()
    for source_id in seeded['imported_ids']:
        assert source_id not in projected
        assert source_id not in destination['records']
        # Binary payloads can contain any four-byte prefix. Check the complete identity.
        assert homes.files_containing(source_id.encode(), under=homes.destination) == []


def test_source_user_and_destination_user_hold_different_masters(homes) -> None:
    from daecore.config import load_config
    from daecore.security.key_material import bootstrap_master

    with homes.as_source():
        source_key = bootstrap_master(config=load_config(), home=homes.source).key
    with homes.as_destination():
        destination_key = bootstrap_master(config=load_config(), home=homes.destination).key
    assert source_key != destination_key
