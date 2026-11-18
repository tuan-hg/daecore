"""Complete consent inventories include retained and damaged imported records."""
from __future__ import annotations

import json
import tracemalloc

import pytest

from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.canonical.record_holds import PayloadFailure, create_hold
from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
    native_mirror_record_ids,
    remove_native_mirror,
)
from daecore.memory.records.origin_rights import IMPORTED_SOURCE_UID_KEY
from daecore.memory.records.schema import utc_now
from daecore.memory.store import MemoryStore
from daecore.sync.consent import SourceConsentError, plan_disconnect
from tests._helpers.native_import import (
    _config,
    _copy_mirror_rows,
    _grant_consent,
    _import_native_file,
    _revoke_consent,
)
from tests._helpers.records import make_record

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    _, records = _import_native_file(tmp_path, monkeypatch, 'A consented native memory.')
    config = _config(tmp_path)
    monkeypatch.setattr('daecore.config.load_config', lambda: config)
    store = MemoryStore(config)
    try:
        yield config, store, records[0]
    finally:
        store.close()


def _hold(store, record_id, payload):
    raw = json.dumps(payload)
    connection = store.database._connection()
    connection.execute('UPDATE records SET payload=? WHERE id=?', (raw, record_id))
    create_hold(connection, record_id=record_id, raw_payload=raw,
                failure=PayloadFailure('payload_schema_invalid', -1),
                current_runtime_identity='inventory-test')
    connection.commit()
    return raw


@pytest.mark.parametrize('damage', ['array', 'empty', 'no_origin', 'wrong_origin', 'wrong_origin_with_owner'])
@pytest.mark.parametrize('disconnected', [False, True])
def test_disconnect_refuses_unclassifiable_imported_rows(mirror, damage, disconnected):
    config, store, record = mirror
    source = discover_native_memory_sources()[0]
    if disconnected:
        _revoke_consent(source)
    payload = record.to_dict()
    if damage == 'array':
        payload = []
    elif damage == 'empty':
        payload = {}
    elif damage == 'no_origin':
        payload.pop('origin')
    else:
        payload['origin'] = 'generated'
        if damage == 'wrong_origin':
            payload.pop('metadata')
    raw = _hold(store, record.id, payload)

    with pytest.raises(MemoryStoreIntegrityError, match=record.id):
        native_mirror_record_ids(config, source.consent_key)
    with pytest.raises(SourceConsentError, match=record.id):
        plan_disconnect('codex')
    if disconnected:
        with pytest.raises(MemoryStoreIntegrityError, match=record.id):
            remove_native_mirror(config, source.consent_key, ())
    assert store.database._connection().execute(
        'SELECT payload FROM records WHERE id=?', (record.id,),
    ).fetchone()[0] == raw


def test_imported_payload_cannot_claim_an_owned_identity(mirror):
    config, store, imported = mirror
    owned = store.remember('An independently authored memory.').record
    payload = imported.to_dict()
    payload['id'] = owned.id
    _hold(store, owned.id, payload)
    with pytest.raises(MemoryStoreIntegrityError, match=owned.id):
        native_mirror_record_ids(config, 'imported:codex')


@pytest.mark.parametrize('damaged', [False, True])
def test_inventory_closes_its_cursor_on_success_and_refusal(mirror, monkeypatch, damaged):
    from daecore_core import sqlcipher

    _config, store, record = mirror
    connection = store.database._connection()
    if damaged:
        _hold(store, record.id, {**record.to_dict(), 'metadata': {}})
    opened = []

    class Connection:
        def execute(self, *args):
            cursor = connection.execute(*args)
            opened.append(cursor)
            return cursor

    monkeypatch.setattr(store.database, '_connection', Connection)
    if damaged:
        with pytest.raises(MemoryStoreIntegrityError):
            store.database.read_native_mirror_record_ids('imported:codex')
    else:
        store.database.read_native_mirror_record_ids('imported:codex')
    cursor, = opened
    with pytest.raises(sqlcipher.ProgrammingError, match='closed cursor'):
        cursor.fetchone()


def test_inventory_keeps_retained_and_classifiable_held_rows(mirror):
    config, store, record = mirror
    retained = make_record('Retained imported revision.', origin='imported', origin_subtype=record.origin_subtype,
                           created_at=record.created_at, invalid_at=utc_now(),
                           metadata={key: value for key, value in record.metadata.items()
                                     if key != IMPORTED_SOURCE_UID_KEY})
    store.database.commit_correction([retained], [], enqueue_projection=False)
    assert store.get(retained.id).invalid_at == retained.invalid_at
    assert not store.database.retirement_conflicts({retained.id})

    from daecore.memory.canonical.correction_transfer import correction_proof, verify_corrections
    from daecore.memory.records.succession import SuccessionNode

    nodes = {retained.id: SuccessionNode.from_record(retained)}
    verify_corrections(None, {}, nodes)
    with correction_proof(store.database.store_path.parent, {}) as receiver:
        verify_corrections(receiver, {}, nodes)
    _hold(store, record.id, {**record.to_dict(), 'schema_version': -1})
    owned = store.remember('Unrelated owned memory.').record
    _hold(store, owned.id, [])
    assert native_mirror_record_ids(config, 'imported:codex') == tuple(sorted((record.id, retained.id)))
    assert native_mirror_record_ids(config, 'imported:missing') == ()


@pytest.mark.perf
def test_inventory_does_not_buffer_unrelated_payloads(mirror, tmp_path):
    config, store, record = mirror
    other_root = tmp_path / 'home' / '.claude' / 'projects' / '-other' / 'memory'
    other_root.mkdir(parents=True)
    (other_root / 'feedback_rules.md').write_text('Another source.', encoding='utf-8')
    other_source = next(source for source in discover_native_memory_sources() if source.kind == 'claude-code')
    _grant_consent(other_source)
    import_native_memory_sources(config, [other_source])
    other_id, = native_mirror_record_ids(config, other_source.consent_key)
    connection = store.database._connection()
    connection.execute("UPDATE records SET payload=json_set(payload, '$.metadata.padding', ?) WHERE id=?",
                       ('x' * 65536, other_id))
    connection.commit()
    peaks = []
    for count in (16, 256):
        connection.execute('DELETE FROM records WHERE id NOT IN (?, ?)', (record.id, other_id))
        _copy_mirror_rows(connection, other_id, count)
        connection.commit()
        # Warm the connection and schema before measuring only the inventory.
        store.database.read_native_mirror_record_ids('imported:codex')
        tracemalloc.start()
        try:
            native_ids = native_mirror_record_ids(config, 'imported:codex')
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
        assert native_ids == (record.id,)
    print(f'inventory peak bytes, 1 MiB versus 16 MiB unrelated payloads: {peaks}')
    assert peaks[1] < peaks[0] + 2 * 1024 * 1024
