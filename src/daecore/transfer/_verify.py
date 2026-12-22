"""Fresh-process verification of memories added from an export file.

Runs as ``python -m daecore.transfer._verify`` with a JSON document on stdin
naming the installation home and the identities publication expects. The
process resolves keys from the home like any other Daecore process would,
reads the canonical store and the served index, and prints one JSON verdict.
Nothing secret crosses the pipe in either direction.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def verify(home: Path, expected: dict[str, Any], *, projects=(), scopes=()) -> dict[str, Any]:
    import hashlib
    from contextlib import ExitStack, closing
    from itertools import batched

    from daecore.config import load_config
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.memory.citation_upkeep import workspace_roots
    from daecore.memory.projection_readback import (
        project_linked_citations,
        require_projection_profile,
        verify_selected_projection,
    )
    from daecore.memory.records.continuity_provenance import CONTINUITY_TRANSFER_SUBTYPE
    from daecore.memory.store import MemoryStore
    from daecore.security.key_material import derive_index_key, derive_memory_key, resolve_master
    from daecore.storage.index.connections import open_db_readonly
    from daecore.storage.index.model_policy import infer_embed_dim
    from daecore.storage.index.pointer import resolve_index_path
    from daecore.transfer.receipt import (
        identity_sha256,
        projects_sha256,
        update_json_digest,
        validate_publication_identity,
    )

    expected = validate_publication_identity(expected)

    config = load_config()
    location = resolve_memory_store_location(config)
    if location.home.resolve(strict=False) != Path(home).resolve(strict=False):
        return {'ok': False, 'detail': 'the verifier resolved a different installation home'}

    record_ids: list[str] = []
    current_ids: list[str] = []
    converted_count = 0
    meta: dict[str, Any] = {}
    record_digest = hashlib.sha256()
    event_digest = hashlib.sha256()
    correction_digest = hashlib.sha256()
    batch = []
    dimensions = infer_embed_dim(config.embedder_model)
    master = resolve_master(config=config, home=location.home)
    with ExitStack() as resources:
        store = resources.enter_context(closing(MemoryStore(
            config, create=False, recovery_ro=True, encryption_key=derive_memory_key(bytes(master.key)))))
        roots = workspace_roots(store=store)
        index_path = resolve_index_path(Path(config.index_path))
        if identity_sha256((index_path.name,)) != expected['index_generation_sha256']:
            return {'ok': False, 'detail': 'a different index generation is serving'}
        conn = resources.enter_context(closing(open_db_readonly(
            index_path, encryption_key=derive_index_key(bytes(master.key)), allow_wal=True)))
        require_projection_profile(conn, config, dimensions)
        if identity_sha256(scopes) != expected['project_scopes_sha256']:
            return {'ok': False, 'detail': 'the confirmed project scopes changed'}
        judgements = hashlib.sha256()
        holder_ids = []
        if scopes:
            selected = frozenset(scopes)
            with closing(store.database.kept_project_citations(scopes, expected['store_before']['records'])) as holders:
                for kept in batched(holders, 64):
                    holder_ids.extend(record.id for record in kept)
                    project_linked_citations(conn, kept, selected, roots, judgements, verify=True)
        if judgements.hexdigest() != expected['project_judgements_sha256']:
            return {'ok': False, 'detail': 'the saved project citation judgements changed'}
        rows = roots.projects.descriptors
        if (any(key not in rows for key in projects)
                or projects_sha256((rows[key] for key in projects), holder_ids) != expected['projects_sha256']):
            return {'ok': False, 'detail': 'the saved project links or their citation holders changed'}
        erasure_floor = store.database.erasure_generation_floor()
        members = resources.enter_context(closing(store.database.verified_import_members(expected['store_before'])))
        for kind, item in members:
            if kind == 'meta':
                meta = item
            elif kind == 'record':
                record_ids.append(item.id)
                if item.origin_subtype == CONTINUITY_TRANSFER_SUBTYPE:
                    converted_count += 1
                if item.is_current:
                    current_ids.append(item.id)
                update_json_digest(record_digest, item.to_dict())
                batch.append(item)
                if len(batch) == 64:
                    verify_selected_projection(conn, batch, dimensions=dimensions, citation_roots=roots)
                    batch.clear()
            elif kind == 'event':
                update_json_digest(event_digest, item.to_dict())
            elif kind == 'correction':
                update_json_digest(correction_digest, item.to_dict())
        if batch:
            verify_selected_projection(conn, batch, dimensions=dimensions, citation_roots=roots)
    counts = expected['counts']
    observed = {
        'records': len(record_ids),
        'converted_records': converted_count,
        'events': int(meta.get('event_count', -1)),
        'corrections': int(meta.get('correction_count', -1)),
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
        ('correction payloads', correction_digest.hexdigest(), 'correction_payloads_sha256'),
    ):
        if observed_digest != expected[expected_field]:
            return {'ok': False, 'detail': f'{label} differ from what was published'}

    from daecore.memory.canonical.erasure_ledger import erasure_admission
    from daecore.memory.publication import exclusion_generation

    try:
        # The same gate that decides whether this store's memory may be served.
        exclusion_generation(location.home, erasure_floor, master_key=bytes(master.key))
    except RuntimeError as exc:
        return {'ok': False, 'detail': f'the published store cannot be served: {exc}'}
    erasure = erasure_admission(location.home, generation_floor=erasure_floor, master_key=bytes(master.key))
    if erasure.exclusions.inventory() != expected['exclusion_authority']:
        return {'ok': False, 'detail': 'the forget ledger changed during publication'}
    return {
        'ok': True,
        'record_count': len(record_ids),
        'current_count': len(current_ids),
        'index_memory_count': len(current_ids),
    }


def main() -> int:
    from daecore.relay_support.environment import capture_handoffs

    capture_handoffs()
    from daecore.daemon import operation_hooks

    operation_hooks.install()
    try:
        payload = json.load(sys.stdin)
        result = verify(Path(payload['home']), payload['expected'], projects=payload['projects'], scopes=payload['scopes'])
    except Exception as exc:  # noqa: BLE001 - the verdict is the whole output
        from daecore.term import reason

        result = {'ok': False, 'detail': reason(exc)}
    sys.stdout.write(json.dumps(result, sort_keys=True) + '\n')
    sys.stdout.flush()
    return 0 if result.get('ok') else 1


if __name__ == '__main__':
    raise SystemExit(main())
