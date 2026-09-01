"""One complete continuity transfer between two installations.

The destination runs in the test process; the source runs in its own
interpreter with its own machine-derived master. The proof is read back
through the destination's canonical store, its native-source ledger, and its
served index, and the source is shown byte-identical afterwards.
"""
from __future__ import annotations

import pytest

from tests.transfer._harness import (
    DESTINATION_USER,
    IMPORTED_CONTENT,
    OWNED_CONTENTS,
    TransferHomes,
)


@pytest.fixture
def homes(tmp_path) -> TransferHomes:
    return TransferHomes(tmp_path)


def test_round_trip_publishes_every_record_and_leaves_the_source_untouched(homes) -> None:
    import copy
    import json

    from daecore.transfer._verify import verify
    from daecore.transfer.request import receipt_path

    seeded = homes.seed_source()
    homes.prepare_destination()
    source_before = homes.store_sha256(homes.source)
    assert len(seeded['imported_ids']) == 1

    outcome, sent = homes.receive()

    assert sent is not None and sent['ok'] is True, sent
    assert outcome.ok is True, outcome.to_dict()
    assert outcome.counts == {
        'records': len(seeded['record_ids']),
        'owned_records': len(seeded['owned_ids']),
        'imported_records': 1,
        'events': seeded['events'],
        'edges': seeded['edges'],
        'source_families': 1,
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
    assert destination['events'] == seeded['events']
    assert destination['edges'] == seeded['edges']
    imported = next(
        record for record in destination['records'].values()
        if record.id.startswith('imp_')
    )
    assert imported.id.startswith('imp_')
    assert imported.id not in seeded['imported_ids']
    assert '_daecore_source_path' not in imported.metadata
    assert '_daecore_parser_source_path' not in imported.metadata
    assert 'source_path' not in (imported.evidence or {})
    history_key = imported.metadata['_daecore_source_consent_key']
    assert history_key.startswith('transferred:codex:')
    assert imported.metadata['_daecore_source_uid'].startswith('transfer:')
    assert IMPORTED_CONTENT in imported.content

    ledger = homes.read_ledger(homes.destination)
    family = ledger[history_key]
    assert family['lifecycle'] == 'transferred'
    assert family['enabled'] is False
    assert family['source_paths'] == []
    assert family['source_segments'] == {}
    assert family['workspace_id'] is None
    assert family['transferred_at']
    assert family['source_ref'].startswith('codex-history@')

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
    wrong_origin_counts['counts']['owned_records'] -= 1
    wrong_origin_counts['counts']['imported_records'] += 1
    with homes.as_destination():
        rejected = verify(homes.destination, wrong_origin_counts)
    assert rejected == {
        'ok': False,
        'detail': (
            f'owned_records: expected {len(seeded["owned_ids"]) - 1}, '
            f'store holds {len(seeded["owned_ids"])}'
        ),
    }
    source_transfer_dir = homes.source / 'transfer'
    assert not source_transfer_dir.exists() or {
        path.name for path in source_transfer_dir.iterdir()
    } <= {'source-send.lock'}
    assert homes.maintenance_status().active is False

    # Nothing under either home, the exchange directory, or the workspace
    # holds a transferred body in the clear: every staging surface was
    # encrypted and every temporary file is gone. The native Codex file is
    # the one legitimate plaintext copy.
    for content in (*OWNED_CONTENTS, IMPORTED_CONTENT):
        leaks = [
            path for path in homes.files_containing(content.encode('utf-8'))
            if homes.source_codex_root not in path.parents
        ]
        assert leaks == [], leaks
    assert homes.files_containing(b'BEGIN PRIVATE KEY') == []
