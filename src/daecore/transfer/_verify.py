"""Fresh-process verification of a published continuity transfer.

Runs as ``python -m daecore.transfer._verify`` with a JSON document on stdin
naming the installation home and the identities publication expects. The
process resolves keys from the home like any other Daecore process would,
reads the canonical store, the native-source ledger, and the served index,
and prints one JSON verdict. Nothing secret crosses the pipe in either
direction.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def verify(home: Path, expected: dict[str, Any]) -> dict[str, Any]:
    import hashlib

    from daecore.config import load_config
    from daecore.memory.coordinates import Origin
    from daecore.memory.location import resolve_memory_store_location
    from daecore.memory.native_import import consent_state
    from daecore.memory.store import MemoryStore
    from daecore.security.key_material import derive_index_key, resolve_master
    from daecore.storage.connections import open_db_readonly
    from daecore.storage.index_generations import resolve_index_path
    from daecore.transfer.receipt import (
        identity_sha256,
        json_rows_sha256,
        update_json_digest,
        validate_publication_identity,
    )

    expected = validate_publication_identity(expected)

    config = load_config()
    location = resolve_memory_store_location(config)
    if location.home.resolve(strict=False) != Path(home).resolve(strict=False):
        return {'ok': False, 'detail': 'the verifier resolved a different installation home'}

    store = MemoryStore(config, create=False, recovery_ro=True)
    record_ids: list[str] = []
    current_ids: list[str] = []
    owned_count = 0
    imported_count = 0
    meta: dict[str, Any] = {}
    record_digest = hashlib.sha256()
    event_digest = hashlib.sha256()
    edge_digest = hashlib.sha256()
    try:
        for kind, item in store.backend.iter_transfer_snapshot():
            if kind == 'meta':
                meta = item
            elif kind == 'record':
                record_ids.append(item.id)
                if item.origin is Origin.IMPORTED:
                    imported_count += 1
                else:
                    owned_count += 1
                if item.is_current:
                    current_ids.append(item.id)
                update_json_digest(record_digest, item.to_dict())
            elif kind == 'event':
                update_json_digest(event_digest, item.to_dict())
            elif kind == 'edge':
                update_json_digest(edge_digest, item.to_dict())
    finally:
        store.close()
    counts = expected['counts']
    observed = {
        'records': len(record_ids),
        'owned_records': owned_count,
        'imported_records': imported_count,
        'events': int(meta.get('event_count', -1)),
        'edges': int(meta.get('edge_count', -1)),
        'source_families': len(expected['families']),
    }
    for key, value in observed.items():
        if value != int(counts[key]):
            return {'ok': False, 'detail': f'{key}: expected {counts[key]}, store holds {value}'}
    if identity_sha256(record_ids) != expected['record_ids_sha256']:
        return {'ok': False, 'detail': 'record identities differ from what was published'}
    if identity_sha256(current_ids) != expected['current_ids_sha256']:
        return {'ok': False, 'detail': 'current record identities differ from what was published'}
    for label, observed_digest, expected_field in (
        ('record payloads', record_digest.hexdigest(), 'record_payloads_sha256'),
        ('event payloads', event_digest.hexdigest(), 'event_payloads_sha256'),
        ('edge payloads', edge_digest.hexdigest(), 'edge_payloads_sha256'),
    ):
        if observed_digest != expected[expected_field]:
            return {'ok': False, 'detail': f'{label} differ from what was published'}

    ledger = consent_state()
    family_rows: list[dict[str, Any]] = []
    for consent_key, source_id in sorted(expected['families'].items()):
        entry = ledger.get(consent_key)
        if entry is None or entry.get('lifecycle') != 'transferred' or entry.get('source_id') != source_id:
            return {'ok': False, 'detail': 'a transferred source family is not recorded as transferred'}
        family_rows.append(entry)
    if json_rows_sha256(family_rows) != expected['families_sha256']:
        return {'ok': False, 'detail': 'transferred source-family state differs from publication'}

    master = resolve_master(config=config, home=location.home)
    index_path = resolve_index_path(Path(config.index_path))
    conn = open_db_readonly(index_path, encryption_key=derive_index_key(bytes(master.key)), allow_wal=True)
    try:
        index_digest = hashlib.sha256()
        projected_count = 0
        for row in conn.execute(
            'SELECT memory_id FROM chunks WHERE memory_id IS NOT NULL ORDER BY memory_id'
        ):
            index_digest.update(str(row[0]).encode('utf-8'))
            index_digest.update(b'\n')
            projected_count += 1
    finally:
        conn.close()
    if (
        projected_count != expected['index_memory_count']
        or index_digest.hexdigest() != expected['index_memory_ids_sha256']
    ):
        return {
            'ok': False,
            'detail': (
                f'the served index projects {projected_count} memory row(s); '
                f'{expected["current_count"]} current record(s) were published'
            ),
        }
    return {
        'ok': True,
        'record_count': len(record_ids),
        'current_count': len(current_ids),
        'index_memory_count': projected_count,
    }


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        result = verify(Path(payload['home']), payload['expected'])
    except Exception as exc:  # noqa: BLE001 - the verdict is the whole output
        result = {'ok': False, 'detail': f'{type(exc).__name__}: {exc}'}
    sys.stdout.write(json.dumps(result, sort_keys=True) + '\n')
    sys.stdout.flush()
    return 0 if result.get('ok') else 1


if __name__ == '__main__':
    raise SystemExit(main())
