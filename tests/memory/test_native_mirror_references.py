"""Disconnect finds imported structural links without treating bodies as links."""
from __future__ import annotations

import json

import pytest

from daecore.memory.canonical.record_holds import PayloadFailure, create_hold
from daecore.memory.canonical.reference_cleanup import (
    durable_event_references,
    owned_event_references,
    owned_record_references,
    scrub_event_fields,
)
from daecore.memory.canonical.reference_index import DURABLE_REFERENCE_INDEX_REVISION
from daecore.memory.native_import import (
    discover_native_memory_sources,
    native_mirror_record_ids,
    remove_native_mirror,
)
from daecore.memory.records.schema import MemoryEvent, MemoryEventType
from daecore.memory.store import MemoryStore
from tests._helpers.native_import import _config, _import_native_file, _revoke_consent

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.mark.parametrize('held', [False, True])
@pytest.mark.parametrize('older_index', [False, True])
def test_disconnect_scrubs_imported_links_in_current_and_rebuilt_indexes(tmp_path, monkeypatch, held, older_index):
    _, imported = _import_native_file(tmp_path, monkeypatch, 'A mirror with structural dependants.')
    target = imported[0]
    config = _config(tmp_path)
    store = MemoryStore(config)
    try:
        unrelated = store.remember('An unrelated owned reference.').record
        body = f'The literal identity {target.id} is part of this body.'
        survivor = store.remember(body, linked_memory_ids=[target.id, unrelated.id],
                                  evidence={'native_id': target.id}).record
        assert owned_record_references(survivor.to_dict()) == {unrelated.id}
        connection = store.database._connection()
        if held:
            payload = {**survivor.to_dict(), 'schema_version': -1}
            raw = json.dumps(payload)
            connection.execute('UPDATE records SET payload=? WHERE id=?', (raw, survivor.id))
            create_hold(connection, record_id=survivor.id, raw_payload=raw,
                        failure=PayloadFailure('payload_schema_invalid', -1),
                        current_runtime_identity='reference-test')
        if older_index:
            # Revision six did not collect exact imported structural references.
            connection.execute('DELETE FROM durable_reference_index WHERE target_id=?', (target.id,))
            connection.execute("UPDATE runtime_state SET value='6' WHERE key='durable_reference_index_revision'")
        connection.commit()
    finally:
        store.close()

    ids = native_mirror_record_ids(config, 'imported:codex')
    _revoke_consent(discover_native_memory_sources()[0])
    assert remove_native_mirror(config, 'imported:codex', ids) == 1
    store = MemoryStore(config)
    try:
        connection = store.database._connection()
        payload = json.loads(connection.execute('SELECT payload FROM records WHERE id=?', (survivor.id,)).fetchone()[0])
        assert payload['linked_memory_ids'] == [unrelated.id]
        assert payload['evidence'] == {}
        assert payload['content'] == body
        assert connection.execute('SELECT COUNT(*) FROM record_holds WHERE record_id=?',
                                  (survivor.id,)).fetchone()[0] == int(held)
        assert connection.execute("SELECT value FROM runtime_state WHERE key='durable_reference_index_revision'").fetchone()[0] == str(DURABLE_REFERENCE_INDEX_REVISION)
        assert connection.execute('SELECT COUNT(*) FROM durable_reference_index WHERE target_id=?', (target.id,)).fetchone()[0] == 0
    finally:
        store.close()


def test_imported_event_structure_keeps_author_text_and_owned_transfer_closure():
    target = 'imp_' + 'a' * 64
    event = MemoryEvent(record_id='mem_' + 'b' * 64, event_type=MemoryEventType.CREATED,
                        reason=target, metadata={'native_id': target, 'model': target})
    assert durable_event_references(event.to_dict()) == {target}
    assert owned_event_references(event.to_dict()) == set()
    assert scrub_event_fields(event, {target})
    assert event.reason is None
    assert event.metadata == {'model': target}
