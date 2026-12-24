"""Adversarial edge contracts for managed model identity and verification."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from daecore.inference.model import assets, bundle_state, staging

_REV = 'a' * 40


def _artifact(content: bytes = b'graph') -> assets.ArtifactFile:
    return assets.ArtifactFile(
        'model.onnx', 'model.onnx', hashlib.sha256(content).hexdigest(), len(content),
    )


def _bundle(name: str = 'demo') -> assets.ManagedBundle:
    return assets.ManagedBundle(name, 'example/repo', _REV, (_artifact(),))


@pytest.fixture
def model_home(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('DAECORE_MODELS_HOME', raising=False)
    return tmp_path / 'home'


@pytest.mark.parametrize(
    'name', ['', '.', '..', ' demo', 'demo ', 'a/b', 'a\\b', 'C:bundle', 'a\x00b'],
)
def test_managed_bundle_rejects_unsafe_directory_names(name) -> None:
    with pytest.raises(ValueError, match='bare directory name'):
        assets.ManagedBundle(name, 'example/repo', _REV, (_artifact(),))


@pytest.mark.parametrize(
    ('repo', 'revision'),
    [('', _REV), ('example/repo', 'not-a-commit'), ('example/repo', 'g' * 40)],
)
def test_managed_bundle_rejects_unpinned_source_identity(repo, revision) -> None:
    with pytest.raises(ValueError):
        assets.ManagedBundle('demo', repo, revision, (_artifact(),))


def test_status_never_verifies_identity_that_changes_mid_hash(
    model_home, monkeypatch,
) -> None:
    bundle = _bundle()

    def download(_repo, filename, *, local_dir, **_kwargs):
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'graph')
        return str(target)

    monkeypatch.setattr('huggingface_hub.hf_hub_download', download)
    staging.stage_managed_bundle(bundle, quiet=True)
    artifact = bundle.dir() / "model.onnx"
    stat = artifact.stat()
    os.utime(artifact, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))
    real_verify = assets.artifact_verified

    def replace_after_verification(root, item):
        verified = real_verify(root, item)
        path = assets.artifact_path(root, item.local_path)
        replacement = path.with_suffix(".changed")
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
        return verified

    monkeypatch.setattr(assets, "artifact_verified", replace_after_verification)
    assert bundle_state.managed_bundle_status(bundle).state == 'unstable'
