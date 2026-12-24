"""Unknown modification times never authorize model-bundle collection."""
import errno
import hashlib
import json
import os
from pathlib import Path

import pytest

from daecore.daemon.runtime import lease_runtime_targets
from daecore.inference.model.assets import ArtifactFile, ManagedBundle
from daecore.inference.model.cache import (
    collect_model_cache,
    inspect_model_cache,
    record_runtime_lease,
)
from daecore.inference.model.staging import stage_managed_bundle
from tests._helpers.model_cache import protect_runtimes


def test_bundle_observation_discloses_leases_without_verifying_payloads(models_home, tmp_path, monkeypatch):
    from daecore.artifact_observation import ObservationBudget
    from daecore.inference.model.assets import BUNDLE_SENTINEL
    from daecore.inference.model.cache import observe_model_artifacts

    body = b'model bytes'
    bundle = ManagedBundle(bundle='role', hf_repo='example/repo', revision='a' * 40,
                           artifacts=(ArtifactFile('model.onnx', 'model.onnx', hashlib.sha256(body).hexdigest(), len(body)),))

    def download(_repo, filename, *, local_dir=None, **_kwargs):
        target = Path(local_dir) / filename
        target.write_bytes(body)
        return str(target)

    monkeypatch.setattr('huggingface_hub.hf_hub_download', download)
    stage_managed_bundle(bundle, quiet=True)
    runtime = tmp_path / 'runtime'
    runtime.mkdir()
    record_runtime_lease((bundle,), runtime_path=runtime)
    damaged = bundle.dir().parent / ('b' * 40)
    damaged.mkdir()
    (damaged / BUNDLE_SENTINEL).write_bytes(b'invalid metadata')
    # An unchanged sentinel cannot certify serving bytes. Observation must name
    # metadata-only scope even if a payload was replaced after preparation.
    (bundle.dir() / 'model.onnx').write_bytes(b'changed')
    # A lock left by the preparation of a bundle that no longer exists.
    (bundle.dir().parent / (('d' * 40) + '.stage.lock')).write_bytes(b'lock')
    before = {str(path): path.read_bytes() for path in models_home.rglob('*') if path.is_file()}
    items = {item.path: item for item in observe_model_artifacts(ObservationBudget())}
    assert not [path for path in items if path.endswith('.stage.lock')], 'preparation locks are not bundles'
    selected = items[str(bundle.dir())]
    assert selected.role == 'leased_model' and selected.cleanup == 'protected'
    assert selected.verification.state == 'metadata'
    assert str(runtime) in selected.retention_reason
    assert items[str(damaged)].compatibility == 'unknown'
    assert {str(path): path.read_bytes() for path in models_home.rglob('*') if path.is_file()} == before


@pytest.mark.parametrize('field', ['manifest', 'artifact'])
def test_a_bundle_that_misspells_a_digest_is_not_recognized(models_home, monkeypatch, field):
    from daecore.artifact_observation import ObservationBudget
    from daecore.inference.model.assets import BUNDLE_SENTINEL
    from daecore.inference.model.cache import observe_model_artifacts

    body = b'model bytes'
    bundle = ManagedBundle(bundle='role', hf_repo='example/repo', revision='a' * 40,
                           artifacts=(ArtifactFile('model.onnx', 'model.onnx', hashlib.sha256(body).hexdigest(), len(body)),))

    def download(_repo, filename, *, local_dir=None, **_kwargs):
        target = Path(local_dir) / filename
        target.write_bytes(body)
        return str(target)

    monkeypatch.setattr('huggingface_hub.hf_hub_download', download)
    stage_managed_bundle(bundle, quiet=True)
    sentinel_path = bundle.dir() / BUNDLE_SENTINEL
    sentinel = json.loads(sentinel_path.read_text(encoding='utf-8'))
    if field == 'manifest':
        sentinel['manifest_sha256'] = sentinel['manifest_sha256'].upper()
    else:
        sentinel['artifacts'][0]['sha256'] = sentinel['artifacts'][0]['sha256'].upper()
    sentinel_path.write_text(json.dumps(sentinel), encoding='utf-8')
    items = {item.path: item for item in observe_model_artifacts(ObservationBudget())}
    assert items[str(bundle.dir())].compatibility == 'unknown'


@pytest.mark.parametrize('fault_kind', ['scan', 'stat'])
def test_unreadable_model_age_keeps_an_otherwise_collectible_bundle(models_home, tmp_path, monkeypatch, fault_kind):
    body = b'model bytes'
    bundle = ManagedBundle(bundle='role', hf_repo='example/repo', revision='a' * 40,
                           artifacts=(ArtifactFile('model.onnx', 'model.onnx', hashlib.sha256(body).hexdigest(), len(body)),))

    def download(_repo, filename, *, local_dir=None, **_kwargs):
        target = Path(local_dir) / filename
        target.write_bytes(body)
        return str(target)

    monkeypatch.setattr('huggingface_hub.hf_hub_download', download)
    stage_managed_bundle(bundle, quiet=True)
    runtime = tmp_path / 'runtime'
    runtime.mkdir()
    record_runtime_lease((), runtime_path=runtime)
    protect_runtimes(monkeypatch, runtime)
    for root, directories, files in os.walk(bundle.dir()):
        for name in (*directories, *files):
            os.utime(Path(root) / name, (1000, 1000))
    os.utime(bundle.dir(), (1000, 1000))
    before = inspect_model_cache(runtime_targets=lease_runtime_targets, now=10000, grace_seconds=1)
    assert before.eligible_bundle_bytes == len(body)
    original_scan, original_stat = os.scandir, os.stat
    denied = bundle.dir() if fault_kind == 'scan' else bundle.dir() / 'model.onnx'

    def scan(path):
        if Path(path) == denied:
            raise PermissionError(errno.EACCES, 'model inventory inaccessible', str(denied))
        return original_scan(path)

    def inspect(path, *args, **kwargs):
        if not isinstance(path, int) and Path(path) == denied:
            raise PermissionError(errno.EACCES, 'model age inaccessible', str(denied))
        return original_stat(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(os, 'scandir' if fault_kind == 'scan' else 'stat', scan if fault_kind == 'scan' else inspect)
        report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10000, grace_seconds=1)
    assert report.deleted_bundles == 0
    assert (bundle.dir() / 'model.onnx').read_bytes() == body
