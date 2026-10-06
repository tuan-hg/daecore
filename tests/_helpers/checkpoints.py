"""Exact aged checkpoint fixtures for retention and interrupted-prune tests."""
import hashlib
import json
import os

from daecore.backup.checkpoint.contracts import canonical_json_bytes
from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine


def aged_managed_checkpoint(home, created_at):
    """Retain a real producer snapshot as historical managed-ring input.

    Only the trigger is rewritten. Building through the current scheduler
    would prune the historical population before the test can interrupt it.
    """
    engine = CanonicalCheckpointEngine(home, None, clock=lambda: created_at)
    target = home / f'fixture-{created_at.date()}'
    result = engine.create_explicit(target)
    path = target / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    manifest['trigger'] = 'managed'
    body = canonical_json_bytes(manifest)
    path.write_bytes(body)
    (target / 'manifest.sha256').write_text(hashlib.sha256(body).hexdigest() + '\n', encoding='ascii')
    engine.managed_root.mkdir(parents=True, exist_ok=True)
    destination = engine.managed_root / result.checkpoint_id
    os.replace(target, destination)
    return destination


def write_empty_managed_checkpoint(path, checkpoint_id, created_at, source_digest):
    path.mkdir(parents=True)
    manifest = {
        "kind": "daecore_canonical_checkpoint",
        "schema_version": 1,
        "checkpoint_id": checkpoint_id,
        "created_at": created_at.isoformat().replace("+00:00", "Z"),
        "trigger": "managed",
        "expires_at": None,
        "source_digest": source_digest,
        "canonical": {"meta": {"included": False}, "projects": []},
        "key_envelopes": [],
        "identity": {"included": False},
    }
    body = canonical_json_bytes(manifest)
    (path / "manifest.json").write_bytes(body)
    (path / "manifest.sha256").write_text(
        hashlib.sha256(body).hexdigest() + "\n",
        encoding="ascii",
    )
