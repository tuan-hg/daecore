"""Adversarial edge contracts for managed model identity and verification."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from daecore.inference.model import assets as ma

_REV = 'a' * 40


def _artifact(content: bytes = b'graph') -> ma.ArtifactFile:
    return ma.ArtifactFile(
        'model.onnx', 'model.onnx', hashlib.sha256(content).hexdigest(), len(content),
    )


def _bundle(name: str = 'demo') -> ma.ManagedBundle:
    return ma.ManagedBundle(name, 'example/repo', _REV, (_artifact(),))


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
        ma.ManagedBundle(name, 'example/repo', _REV, (_artifact(),))


@pytest.mark.parametrize(
    ('repo', 'revision'),
    [('', _REV), ('example/repo', 'not-a-commit'), ('example/repo', 'g' * 40)],
)
def test_managed_bundle_rejects_unpinned_source_identity(repo, revision) -> None:
    with pytest.raises(ValueError):
        ma.ManagedBundle('demo', repo, revision, (_artifact(),))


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
    ma.stage_managed_bundle(bundle, quiet=True)
    ma._VERIFIED_MEMO.clear()
    before = ma._bundle_stamp(bundle)
    assert before is not None
    stamps = iter((before, (*before, ('changed-during-hash',))))
    monkeypatch.setattr(ma, '_bundle_stamp', lambda _bundle: next(stamps))
    assert ma.managed_bundle_status(bundle).state == 'unstable'


def _cache_candidates(monkeypatch, tmp_path, **env):
    from daecore.inference.model.status import model_cache_candidates

    for name in ('HF_HOME', 'HF_HUB_CACHE', 'XDG_CACHE_HOME'):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, str(value))
    return model_cache_candidates('BAAI/bge-base-en-v1.5')


def test_native_cache_candidates_cover_huggingface_and_fastembed(
    monkeypatch, tmp_path,
) -> None:
    hf = tmp_path / 'hf'
    fe = tmp_path / 'fe'
    candidates = _cache_candidates(
        monkeypatch, tmp_path, HF_HOME=hf, FASTEMBED_CACHE_PATH=fe,
    )
    assert hf / 'hub' / 'models--BAAI--bge-base-en-v1.5' in candidates
    assert fe / 'fast-bge-base-en-v1.5' in candidates


def test_hub_cache_override_is_already_the_hub_directory(monkeypatch, tmp_path) -> None:
    direct = tmp_path / 'custom-hub'
    candidates = _cache_candidates(
        monkeypatch, tmp_path, HF_HOME=tmp_path / 'ignored', HF_HUB_CACHE=direct,
    )
    assert direct / 'models--BAAI--bge-base-en-v1.5' in candidates
    assert direct / 'hub' / 'models--BAAI--bge-base-en-v1.5' not in candidates


def test_xdg_cache_home_is_honored_without_huggingface_overrides(
    monkeypatch, tmp_path,
) -> None:
    xdg = tmp_path / 'xdg'
    candidates = _cache_candidates(monkeypatch, tmp_path, XDG_CACHE_HOME=xdg)
    assert (
        xdg / 'huggingface' / 'hub' / 'models--BAAI--bge-base-en-v1.5'
    ) in candidates
