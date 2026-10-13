"""Checkpoint preview rejects unbounded metadata before parsing or unsealing."""
import json

import pytest

from daecore.backup.checkpoint import verify
from daecore.backup.checkpoint.contracts import (
    MAX_ENVELOPE_BYTES,
    MAX_MANIFEST_BYTES,
    CheckpointError,
)
from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.security.key_material import _dpapi
from tests.backup.checkpoint.test_authentication import _rewrite


@pytest.mark.parametrize('kind', ['manifest', 'digest', 'nesting', 'envelope'])
def test_metadata_rejected_before_payload_verification(tmp_path, kind):
    checkpoint = tmp_path / 'checkpoint'
    CanonicalCheckpointEngine(tmp_path / 'home', b'k' * 32).create_explicit(checkpoint)
    if kind == 'manifest':
        with (checkpoint / 'manifest.json').open('wb') as stream:
            stream.truncate(MAX_MANIFEST_BYTES + 1)
    elif kind == 'digest':
        with (checkpoint / 'manifest.sha256').open('ab') as stream:
            stream.write(b' ' * 100)
    elif kind == 'nesting':
        (checkpoint / 'manifest.json').write_text('[' * 2000 + '0' + ']' * 2000)
    else:
        manifest = json.loads((checkpoint / 'manifest.json').read_text())
        manifest['key_envelopes'] = [{'name': 'windows-dpapi.sealed',
                                      'path': 'key-envelopes/windows-dpapi.sealed',
                                      'size_bytes': MAX_ENVELOPE_BYTES + 1,
                                      'ciphertext_sha256': 'a' * 64}]
        _rewrite(checkpoint, manifest)
    with pytest.raises(CheckpointError):
        verify.load_manifest(checkpoint)


def test_recovery_envelope_limit_precedes_native_unseal(tmp_path, monkeypatch):
    path = tmp_path / 'windows-dpapi.sealed'
    with path.open('wb') as stream:
        stream.truncate(MAX_ENVELOPE_BYTES + 1)
    monkeypatch.setattr(_dpapi, 'unseal', lambda _: pytest.fail('oversized input reached native unseal'))
    assert _dpapi.read_sealed_file(path) is None
