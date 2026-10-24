"""Checkpoint metadata disclosure does not authorize recovery or selection."""
import hashlib
import json
from datetime import UTC, datetime

import pytest

from daecore.backup.checkpoint.contracts import (
    CheckpointError,
    canonical_json_bytes,
    manifest_authentication,
)
from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.backup.checkpoint.inventory import read_managed
from tests._helpers.checkpoints import MASTER_KEY, write_empty_managed_checkpoint


def test_unsupported_and_malformed_neighbors_remain_visible(tmp_path):
    engine = CanonicalCheckpointEngine(tmp_path, MASTER_KEY)
    root = engine.managed_root
    for name in ('cp-good', 'cp-future', 'cp-bad'):
        write_empty_managed_checkpoint(root / name, name, datetime.now(UTC), 'a' * 64)
    manifest = json.loads((root / 'cp-future' / 'manifest.json').read_bytes())
    manifest['schema_version'] = 999
    body = canonical_json_bytes(manifest)
    (root / 'cp-future' / 'manifest.json').write_bytes(body)
    (root / 'cp-future' / 'manifest.sha256').write_text(hashlib.sha256(body).hexdigest())
    (root / 'cp-bad' / 'manifest.json').write_bytes(b'not json')
    (root / 'cp-missing').mkdir()
    census = engine.artifact_census()
    assert [entry.checkpoint_id for entry in census.entries] == ['cp-good']
    observed = {item.path.rsplit('cp-', 1)[-1]: item for item in census.artifacts}
    assert observed['future'].compatibility == 'unsupported'
    assert observed['bad'].compatibility == observed['missing'].compatibility == 'unknown'
    assert observed['good'].verification.state == 'metadata'
    assert observed['future'].cleanup == observed['bad'].cleanup == 'protected'


def test_unauthenticated_declarations_never_enter_authoritative_inventory(tmp_path):
    root = tmp_path / 'recovery' / 'checkpoints'
    checkpoint = root / 'cp-test'
    write_empty_managed_checkpoint(checkpoint, checkpoint.name, datetime.now(UTC), 'a' * 64)
    manifest = json.loads((checkpoint / 'manifest.json').read_bytes())
    manifest['authentication'] = manifest_authentication(manifest, b'd' * 32)
    body = canonical_json_bytes(manifest)
    (checkpoint / 'manifest.json').write_bytes(body)
    (checkpoint / 'manifest.sha256').write_text(hashlib.sha256(body).hexdigest())
    observed = read_managed(root, None, home=tmp_path, authenticate=False)
    assert observed.entries == ()
    assert len(observed.artifacts) == 1
    assert 'authenticity' in observed.artifacts[0].verification.scope
    verified = read_managed(root, MASTER_KEY, home=tmp_path)
    assert verified.entries == () and verified.artifacts[0].compatibility == 'unknown'


def test_missing_key_blocks_authority_without_hiding_readable_declarations(tmp_path):
    root = tmp_path / 'recovery' / 'checkpoints'
    path = root / 'cp-kept'
    write_empty_managed_checkpoint(path, path.name, datetime.now(UTC), 'a' * 64)
    before = (path / 'manifest.json').read_bytes()

    census = read_managed(root, None, home=tmp_path)

    assert census.entries == ()
    item, = census.artifacts
    assert item.path == str(path) and item.compatibility == 'supported'
    assert item.verification.state == 'metadata' and 'authenticity' in item.verification.scope
    with pytest.raises(CheckpointError, match='initialized key custody'):
        census.require_complete_scope()
    assert (path / 'manifest.json').read_bytes() == before
