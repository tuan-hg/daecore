"""One complete continuity transfer between two installations.

The destination runs in the test process; the source runs in its own
interpreter with its own machine-derived master. The proof is read back
through the destination's canonical store and its served index, the
destination's native-source ledger is shown byte-identical, and the source is
shown byte-identical afterwards.
"""
from __future__ import annotations

import json
from datetime import timedelta

import pytest

from tests.transfer._harness import (
    DESTINATION_USER,
    NATIVE_CONTENT,
    OWNED_CONTENTS,
    SOURCE_USER,
    TransferHomes,
)


@pytest.fixture
def homes(tmp_path) -> TransferHomes:
    return TransferHomes(tmp_path)


def test_staged_lifecycle_reads_decode_only_one_indexed_records_relevant_events(tmp_path, monkeypatch):
    from contextlib import closing

    from daecore.memory.records.schema import MemoryEvent, MemoryEventType
    from daecore.storage import encrypted
    from daecore.transfer import snapshot
    from daecore.transfer.members import MEMBER_EVENT, encode_member
    from tests._helpers.evidence_ids import mem_ref

    connections = []
    open_db = encrypted.open_encrypted_db

    def capture_connection(*args, **kwargs):
        connection = open_db(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(encrypted, 'open_encrypted_db', capture_connection)
    first, second = mem_ref('first'), mem_ref('second')
    events = [
        MemoryEvent(record_id=second, event_type=MemoryEventType.CREATED),
        MemoryEvent(record_id=first, event_type=MemoryEventType.SOURCE_WITHDRAWN, reason='context ' * 512),
        MemoryEvent(record_id=first, event_type=MemoryEventType.CREATED),
        MemoryEvent(record_id=first, event_type=MemoryEventType.TIER_MODE_CHANGED, metadata={'tier_mode': 'auto'}),
    ]
    with closing(snapshot.SenderStaging(tmp_path / 'staging.enc', b's' * 32)) as staging:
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
        rows = list(staging.iter_events(frozenset({'created', 'tier_mode_changed'}), target_id=first))
        assert [row['event_id'] for row in rows] == decoded == [event.event_id for event in events[2:]]
        query = next(sql for sql in statements if sql.startswith('SELECT line FROM members'))
        plan = connections[0].execute('EXPLAIN QUERY PLAN ' + query).fetchall()
        assert any('members_by_group (kind=? AND target_id=?)' in row[3] for row in plan)


def test_fractional_creation_times_keep_publication_order_verifiable(homes) -> None:
    seeded = homes.seed_source(imported=False, clock_step=timedelta(microseconds=1))
    homes.prepare_destination()
    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True, sent
    destination = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert {record.id: record.created_at for record in seeded['records']} == {
        record_id: record.created_at for record_id, record in destination.items()
    }


def test_round_trip_publishes_every_record_and_leaves_the_source_untouched(homes) -> None:
    import copy

    from daecore.memory.native_import import CONSENT_FILENAME
    from daecore.memory.records.continuity_provenance import (
        CONTINUITY_PROVENANCE_KEY,
        CONTINUITY_TRANSFER_SUBTYPE,
    )
    from daecore.transfer._verify import verify
    from daecore.transfer.request import receipt_path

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
    registry_path = homes.destination / 'config.toml'
    registry_before = registry_path.read_bytes()
    authority_path = homes.destination / 'daecore.toml'
    authority_before = authority_path.read_bytes()

    outcome, sent = homes.receive()

    assert sent is not None and sent['ok'] is True, sent
    assert outcome.ok is True, outcome.to_dict()
    assert registry_path.read_bytes() == registry_before
    assert authority_path.read_bytes() == authority_before
    # What crosses is the source's history minus what only this machine did
    # with it; what lands adds one arrival per record now living here.
    # One creation per identity and the two explicit tier decisions. The
    # reaffirmation and three delivery events belong to the source only.
    offered_events = len(seeded['record_ids']) + 2
    assert outcome.counts == {
        'records': len(seeded['record_ids']),
        'converted_records': 1,
        'events': offered_events + len(seeded['record_ids']),
    }
    assert outcome.offered_counts == {
        'records': len(seeded['record_ids']),
        'preserved_records': len(seeded['owned_ids']),
        'converted_native_records': 1,
        'combined_native_duplicates': 0,
        'events': offered_events,
    }
    assert outcome.verified is True
    assert outcome.request_consumed is True
    assert outcome.cleanup_incomplete == ()
    assert outcome.transfer_fingerprint == sent['transfer_fingerprint']
    assert outcome.manifest_digest == sent['manifest_digest']
    assert sent['counts'] == outcome.counts
    assert sent['verified'] is True and sent['request_consumed'] is True
    assert sent['recipient_fingerprint'] == outcome.recipient_fingerprint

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
    assert not homes.receive_file.exists()
    assert not (homes.destination / 'transfer' / outcome.request_id).exists()
    assert (homes.destination / 'transfer' / 'receipts' / f'{outcome.request_id}.json').is_file()

    receipt = json.loads(
        receipt_path(homes.destination, outcome.request_id).read_text(encoding='utf-8')
    )
    wrong_origin_counts = copy.deepcopy(receipt['publication_identity'])
    wrong_origin_counts['counts']['converted_records'] += 1
    with homes.as_destination():
        rejected = verify(homes.destination, wrong_origin_counts)
    assert rejected == {
        'ok': False,
        'detail': 'converted_records: expected 2, store holds 1',
    }
    assert homes.source_staging_paths() == []
    for kind in ('transfer-receive', 'transfer-tls', 'transfer-discard'):
        assert not list((homes.destination / 'work').glob(f'{kind}-*'))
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


def test_no_structural_imported_reference_survives_on_the_destination(homes) -> None:
    """Every ``imp_`` identity is gone from the destination's own state."""
    seeded = homes.seed_source()
    homes.prepare_destination()

    outcome, sent = homes.receive()
    assert outcome.ok is True and sent['ok'] is True

    destination = homes.read_store(homes.destination, DESTINATION_USER)
    for record in destination['records'].values():
        payload = record.to_dict()
        payload.pop('content')
        assert 'imp_' not in json.dumps(payload), record.id
        assert record.id.startswith('mem_')
    for event in destination['event_list']:
        assert 'imp_' not in json.dumps(event.to_dict()), event.event_id
    for source_id in seeded['imported_ids']:
        assert source_id not in destination['records']
    # The destination home never held an imported identity at all.
    assert homes.files_containing(b'imp_', under=homes.destination) == []
