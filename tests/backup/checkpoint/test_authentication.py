"""Restore authenticates the complete checkpoint and the exact preview."""
import hashlib
import json
import shutil

import pytest

from daecore.backup.checkpoint import restore, verify
from daecore.backup.checkpoint.contracts import CheckpointError, canonical_json_bytes
from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from tests.backup.checkpoint._restore_fixtures import (
    MASTER_KEY,
    _config,
    _seed_governed_state,
    _seed_project,
)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_keyless_checkpoint_creation_refuses_without_creating_state(tmp_path):
    home, checkpoint = tmp_path / 'home', tmp_path / 'checkpoint'
    with pytest.raises(CheckpointError, match='initialized key custody'):
        CanonicalCheckpointEngine(home, None).create_explicit(checkpoint)
    assert not home.exists() and not checkpoint.exists()


def test_older_format_is_preserved_and_requires_explicit_conversion(tmp_path):
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    original = b'{"kind":"daecore_canonical_checkpoint","schema_version":1}'
    (checkpoint / 'manifest.json').write_bytes(original)
    with pytest.raises(CheckpointError, match='offline recovery or conversion'):
        verify.load_manifest(checkpoint)
    assert (checkpoint / 'manifest.json').read_bytes() == original


def _rewrite(checkpoint, manifest):
    body = canonical_json_bytes(manifest)
    (checkpoint / 'manifest.json').write_bytes(body)
    (checkpoint / 'manifest.sha256').write_text(hashlib.sha256(body).hexdigest() + '\n')


@pytest.mark.parametrize('mutation', ['date', 'omit-meta', 'omit-projects', 'home-id'])
def test_recomputed_checksum_does_not_authenticate_a_changed_checkpoint(tmp_path, mutation):
    home, checkpoint = tmp_path / 'home', tmp_path / 'checkpoint'
    _seed_governed_state(home)
    _seed_project(home, 'unused', 'remembered state')
    CanonicalCheckpointEngine(home, MASTER_KEY).create_explicit(checkpoint)
    assert verify.verify_checkpoint(checkpoint, master_key=MASTER_KEY).record_count == 1
    manifest = json.loads((checkpoint / 'manifest.json').read_text())
    if mutation == 'date':
        manifest['created_at'] = '2030-01-01T00:00:00Z'
    elif mutation == 'omit-meta':
        (checkpoint / manifest['canonical']['meta']['path']).unlink()
        manifest['canonical']['meta'] = {'included': False}
    elif mutation == 'omit-projects':
        for project in manifest['canonical']['projects']:
            (checkpoint / project['path']).unlink()
        manifest['canonical']['projects'] = []
    else:
        entry = manifest['identity']
        entry['home_id'] = 'a' * 32
        body = canonical_json_bytes({'version': 1, 'home_id': entry['home_id']})
        (checkpoint / entry['path']).write_bytes(body)
        entry.update(ciphertext_sha256=hashlib.sha256(body).hexdigest(), size_bytes=len(body))
    _rewrite(checkpoint, manifest)
    with pytest.raises(CheckpointError, match='authentication'):
        verify.verify_checkpoint(checkpoint, master_key=MASTER_KEY)


def test_preview_cannot_mix_empty_manifest_with_populated_verification(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    owner = CanonicalCheckpointEngine(home, MASTER_KEY)
    empty, populated, selected = (tmp_path / name for name in ('empty', 'populated', 'selected'))
    owner.create_explicit(empty)
    _seed_project(home, 'unused', 'retained record')
    owner.create_explicit(populated)
    shutil.copytree(empty, selected)
    real_load = restore.load_manifest

    def swap(checkpoint):
        # Model an external artifact writer; the domain's reader lease is cooperative.
        result = real_load(checkpoint)
        shutil.rmtree(selected)
        shutil.copytree(populated, selected)
        return result

    monkeypatch.setattr(restore, 'load_manifest', swap)
    with pytest.raises(CheckpointError, match='changed'):
        owner.plan_explicit_restore(_config(home), selected)
