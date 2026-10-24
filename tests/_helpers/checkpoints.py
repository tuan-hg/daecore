"""Exact aged checkpoint fixtures for retention and interrupted-prune tests."""
import hashlib
import json
import os

from daecore.backup.checkpoint.contracts import (
    CHECKPOINT_SCHEMA_VERSION,
    canonical_json_bytes,
    manifest_authentication,
)
from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

MASTER_KEY = b'c' * 32


def seed_governed_state(home, *, master_key=MASTER_KEY):
    """One accepted installation decision makes canonical backup applicable."""
    from daecore.assurance.events import AssuranceEventType
    from daecore.storage.meta_store import open_meta_store

    store = open_meta_store(home, master_key)
    try:
        store.assurance_ledger().append(
            AssuranceEventType.DECISION_COMMITTED,
            {'decision_kind': 'fixture', 'outcome': 'accepted'},
            correlation_id='checkpoint-fixture',
        )
    finally:
        store.close()


def aged_managed_checkpoint(home, created_at):
    """Retain a real producer snapshot as historical managed-ring input.

    Only the trigger is rewritten. Building through the current scheduler
    would prune the historical population before the test can interrupt it.
    """
    from daecore.security.key_material import resolve_master

    key = bytes(resolve_master(home=home).key)
    engine = CanonicalCheckpointEngine(home, key, clock=lambda: created_at)
    target = home / f'fixture-{created_at.date()}'
    result = engine.create_explicit(target)
    path = target / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    manifest['trigger'] = 'managed'
    manifest['authentication'] = manifest_authentication(manifest, key)
    body = canonical_json_bytes(manifest)
    path.write_bytes(body)
    (target / 'manifest.sha256').write_text(hashlib.sha256(body).hexdigest() + '\n', encoding='ascii')
    engine.managed_root.mkdir(parents=True, exist_ok=True)
    destination = engine.managed_root / result.checkpoint_id
    os.replace(target, destination)
    return destination


def write_empty_managed_checkpoint(path, checkpoint_id, created_at, source_digest, *, master_key=MASTER_KEY):
    path.mkdir(parents=True)
    manifest = {
        "kind": "daecore_canonical_checkpoint",
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "checkpoint_id": checkpoint_id,
        "created_at": created_at.isoformat().replace("+00:00", "Z"),
        "trigger": "managed",
        "expires_at": None,
        "source_digest": source_digest,
        "canonical": {"meta": {"included": False}, "projects": []},
        "key_envelopes": [],
        "identity": {"included": False},
    }
    manifest['authentication'] = manifest_authentication(manifest, master_key)
    body = canonical_json_bytes(manifest)
    (path / "manifest.json").write_bytes(body)
    (path / "manifest.sha256").write_text(
        hashlib.sha256(body).hexdigest() + "\n",
        encoding="ascii",
    )
