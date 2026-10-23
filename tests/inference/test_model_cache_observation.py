"""Unknown modification times never authorize model-bundle collection."""
import errno
import hashlib
import os
from pathlib import Path

import pytest

from daecore.daemon.runtime import lease_runtime_targets
from daecore.inference.model.assets import ArtifactFile, ManagedBundle, stage_managed_bundle
from daecore.inference.model.cache import (
    collect_model_cache,
    inspect_model_cache,
    record_runtime_lease,
)
from tests._helpers.model_cache import protect_runtimes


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
