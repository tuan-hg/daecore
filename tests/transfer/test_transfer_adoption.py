"""Transferred native memory remains history; local sources stay independent."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests.transfer._harness import (
    CODEX_CONSENT_KEY,
    DESTINATION_USER,
    TransferHomes,
    _codex_source,
)


@pytest.fixture
def homes(tmp_path) -> TransferHomes:
    return TransferHomes(tmp_path)


def _sync_status_json(homes: TransferHomes, capsys, *, expected: set[int] | None = None) -> dict:
    from daecore.cli import exit_codes
    from daecore.cli.sync_commands import cmd_sync

    with homes.as_destination():
        rc = cmd_sync(SimpleNamespace(
            sync_mode='manual', sync_action='status', source_ref=None,
            json=True, dry_run=False, yes=False,
        ))
    captured = capsys.readouterr()
    assert rc in (expected or {exit_codes.OK}), captured.err
    return json.loads(captured.out)


def _history_entry(ledger: dict[str, dict], kind: str) -> tuple[str, dict]:
    matches = [
        (key, entry)
        for key, entry in ledger.items()
        if key.startswith(f'transferred:{kind}:')
    ]
    assert len(matches) == 1, matches
    return matches[0]


def test_transferred_codex_history_and_destination_codex_are_separate(homes, capsys) -> None:
    from daecore.cli import exit_codes
    from daecore.memory.native_import import consent_state
    from daecore.sync.consent import SourceConsentError, plan_connect
    from daecore.sync.discovery import persist_native_discovery

    seeded = homes.seed_source()
    homes.prepare_destination()
    outcome, sent = homes.receive()
    assert outcome.ok and sent['ok']

    ledger = homes.read_ledger(homes.destination)
    history_key, history = _history_entry(ledger, 'codex')
    assert history['source_ref'].startswith('codex-history@')
    assert history['lifecycle'] == 'transferred'
    assert history['enabled'] is False
    assert history['source_paths'] == []
    assert history['workspace_id'] is None

    status = _sync_status_json(homes, capsys)
    historical = [row for row in status['sources'] if row['source_ref'] == history['source_ref']]
    assert len(historical) == 1
    assert historical[0]['lifecycle'] == 'transferred'
    assert historical[0]['consent'] == 'transferred'
    assert historical[0]['repair'] is None

    local_root = homes.destination_codex_root / 'memories'
    local_root.mkdir(parents=True)
    (local_root / 'memory_summary.md').write_text(
        'A different Codex memory that exists only on the destination.\n',
        encoding='utf-8',
    )
    with homes.as_destination():
        persist_native_discovery(
            [_codex_source(local_root)],
            complete_scan=True,
            existing_consent=consent_state(),
        )
        with pytest.raises(SourceConsentError, match='cannot reconnect'):
            plan_connect(history['source_ref'])

    status = _sync_status_json(homes, capsys, expected={exit_codes.OK, exit_codes.DRIFT})
    refs = {row['source_ref']: row for row in status['sources']}
    assert refs[history['source_ref']]['repair'] is None
    assert refs['codex']['repair'] == 'daecore sync connect codex'

    before = homes.read_store(homes.destination, DESTINATION_USER)['records']
    history_ids = {
        record.id for record in before.values()
        if (record.metadata or {}).get('_daecore_source_consent_key') == history_key
    }
    assert len(history_ids) == len(seeded['imported_ids'])
    assert history_ids.isdisjoint(seeded['imported_ids'])

    connected = homes.connect_local_codex_on_destination()
    assert connected.reconciled is True, connected
    assert connected.lifecycle == 'current'

    ledger = homes.read_ledger(homes.destination)
    assert ledger[history_key]['lifecycle'] == 'transferred'
    assert ledger[CODEX_CONSENT_KEY]['lifecycle'] == 'current'
    assert ledger[CODEX_CONSENT_KEY]['enabled'] is True
    assert ledger[CODEX_CONSENT_KEY]['source_paths'] == [str(local_root)]
    assert ledger[history_key]['source_id'] != ledger[CODEX_CONSENT_KEY]['source_id']

    after = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert history_ids.issubset(after)
    local_ids = {
        record.id for record in after.values()
        if (record.metadata or {}).get('_daecore_source_consent_key') == CODEX_CONSENT_KEY
    }
    assert len(local_ids) == 1
    assert history_ids.isdisjoint(local_ids)
    for record_id in history_ids:
        assert after[record_id].incarnation_id == before[record_id].incarnation_id


def test_disconnected_local_consent_is_not_replaced_by_transferred_history(homes) -> None:
    from daecore.memory.native_import import CONSENT_FILENAME, CONSENT_SCHEMA_VERSION
    from daecore.sync.identity import native_source_id

    homes.seed_source()
    homes.prepare_destination()
    homes.destination.mkdir(parents=True, exist_ok=True)
    stamp = '2026-07-01T00:00:00Z'
    local_path = str(homes.destination_codex_root / 'memories')
    (homes.destination / CONSENT_FILENAME).write_text(json.dumps({
        'schema_version': CONSENT_SCHEMA_VERSION,
        'sources': [{
            'consent_key': CODEX_CONSENT_KEY,
            'kind': 'codex',
            'source_id': native_source_id(CODEX_CONSENT_KEY),
            'source_ref': 'codex',
            'lifecycle': 'disconnected',
            'enabled': False,
            'workspace_id': None,
            'source_paths': [local_path],
            'source_segments': {local_path: ''},
            'consented_at': stamp,
            'updated_at': stamp,
            'disconnected_at': stamp,
            'last_indexed_at': stamp,
            'imported_count': 0,
        }],
    }, indent=2), encoding='utf-8')

    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True
    ledger = homes.read_ledger(homes.destination)
    assert ledger[CODEX_CONSENT_KEY]['lifecycle'] == 'disconnected'
    _key, history = _history_entry(ledger, 'codex')
    assert history['lifecycle'] == 'transferred'


@pytest.mark.parametrize('discovered', [False, True])
def test_transferred_history_disconnects_without_touching_a_local_source(homes, discovered) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    outcome, sent = homes.receive()
    assert outcome.ok is True and sent['ok'] is True
    before = homes.read_store(homes.destination, DESTINATION_USER)['records']
    history_key, history = _history_entry(homes.read_ledger(homes.destination), 'codex')
    history_ids = {
        record.id for record in before.values()
        if (record.metadata or {}).get('_daecore_source_consent_key') == history_key
    }
    assert history_ids

    result = homes.disconnect_history_on_destination(discovered=discovered)

    assert result.reconciled is True, result.detail
    assert result.lifecycle == 'disconnected'
    entry = homes.read_ledger(homes.destination)[history_key]
    assert entry['lifecycle'] == 'disconnected'
    assert entry['transferred_at'] == history['transferred_at']
    assert entry['source_paths'] == []
    remaining = set(homes.read_store(homes.destination, DESTINATION_USER)['records'])
    assert not remaining & history_ids
    assert remaining == set(seeded['owned_ids'])


def test_claude_history_never_rebinds_to_the_new_devices_workspace(homes, capsys) -> None:
    from daecore.sync.consent import SourceConsentError, plan_connect

    homes.seed_source()
    claude = homes.add_claude_family()
    assert claude['imported_ids']
    homes.prepare_destination()

    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True, sent
    ledger = homes.read_ledger(homes.destination)
    history_key, history = _history_entry(ledger, 'claude-code')
    assert history['lifecycle'] == 'transferred'
    assert history['workspace_id'] is None
    assert history['source_paths'] == []
    assert history['source_ref'].startswith('claude-history@')

    before = homes.read_store(homes.destination, DESTINATION_USER)['records']
    history_ids = {
        record.id for record in before.values()
        if (record.metadata or {}).get('_daecore_source_consent_key') == history_key
    }
    assert len(history_ids) == len(claude['imported_ids'])
    with homes.as_destination(), pytest.raises(SourceConsentError, match='cannot reconnect'):
        plan_connect(history['source_ref'])

    status = _sync_status_json(homes, capsys)
    listed = [row for row in status['sources'] if row['source_ref'] == history['source_ref']]
    assert len(listed) == 1 and listed[0]['repair'] is None

    connected = homes.connect_local_claude_on_destination()
    assert connected.reconciled is True, connected
    assert connected.lifecycle == 'current'
    ledger = homes.read_ledger(homes.destination)
    local_key = 'imported:claude-code:C--destination-workspace'
    local = ledger[local_key]
    assert ledger[history_key]['lifecycle'] == 'transferred'
    assert local['lifecycle'] == 'current'
    assert local['workspace_id'] == 'ws-destination'
    assert local['source_paths'] == [str(homes.destination_claude_root / 'memory')]
    assert local['source_id'] != history['source_id']

    after = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert history_ids.issubset(after)
    local_ids = {
        record.id for record in after.values()
        if (record.metadata or {}).get('_daecore_source_consent_key') == local_key
    }
    assert len(local_ids) == 1
    assert history_ids.isdisjoint(local_ids)
    for record_id in history_ids:
        record = after[record_id]
        assert record.workspace_id is None
        assert str(homes.source_claude_root) not in json.dumps(record.to_dict())


def test_a_later_move_preserves_existing_historical_record_identity(homes) -> None:
    from daecore.transfer.members import rekey_imported_record

    homes.seed_source()
    homes.prepare_destination()
    outcome, sent = homes.receive()
    assert outcome.ok is True and sent['ok'] is True
    history_key, history = _history_entry(homes.read_ledger(homes.destination), 'codex')
    record = next(
        item
        for item in homes.read_store(homes.destination, DESTINATION_USER)['records'].values()
        if (item.metadata or {}).get('_daecore_source_consent_key') == history_key
    )

    rewritten, old_id, new_id = rekey_imported_record(
        record.to_dict(),
        source_id=history['source_id'],
        transferred_consent_key=history_key,
    )

    assert old_id == new_id == record.id
    assert rewritten == record.to_dict()
