"""Serving copies outlive optional downloads; retirement releases exact owners."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from daecore.daemon.runtime import lease_runtime_targets
from daecore.inference.model.assets import (
    BUNDLE_SENTINEL,
    ArtifactFile,
    ManagedBundle,
)
from daecore.inference.model.bundle_state import bundle_ready
from daecore.inference.model.cache import collect_model_cache, record_runtime_lease
from daecore.inference.model.staging import stage_managed_bundle
from tests._helpers.model_cache import protect_runtimes


def pooled_path(models_home, digest):
    matches = [path for path in models_home.rglob(digest) if path.is_file()]
    assert len(matches) == 1, 'fixture must have exactly one named pool copy'
    return matches[0]


def prepared_bundle(monkeypatch, content=b'private serving bytes', *, model_id='example/model'):
    bundle = ManagedBundle('role', model_id, 'a' * 40,
                           (ArtifactFile('model.onnx', 'model.onnx', hashlib.sha256(content).hexdigest(), len(content)),))

    def download(_repo, name, *, local_dir, **_kwargs):
        path = Path(local_dir) / name
        path.write_bytes(content)
        return str(path)

    monkeypatch.setattr('huggingface_hub.hf_hub_download', download)
    stage_managed_bundle(bundle, quiet=True)
    return bundle


def lease_current(monkeypatch, tmp_path, bundles):
    runtime = tmp_path / 'current'
    runtime.mkdir()
    record_runtime_lease(bundles, runtime_path=runtime)
    protect_runtimes(monkeypatch, runtime)
    return runtime


@pytest.mark.parametrize('renewed', [False, True])
def test_unmanaged_environment_lease_lapses_unless_a_load_renews_it(models_home, tmp_path, monkeypatch, renewed):
    import time
    from types import SimpleNamespace

    from daecore.inference.model import cache

    current = prepared_bundle(monkeypatch)
    superseded = prepared_bundle(monkeypatch, b'superseded serving bytes', model_id='example/superseded')
    lease_current(monkeypatch, tmp_path, (current,))
    development = tmp_path / 'development-environment'
    development.mkdir()
    record_runtime_lease((current, superseded), runtime_path=development)
    later = time.time() + cache.MODEL_CACHE_GRACE_SECONDS + 60
    if renewed:
        # The development environment loads models again shortly before collection.
        clock = SimpleNamespace(**{name: getattr(time, name) for name in dir(time) if not name.startswith('_')})
        clock.time = lambda: later - 60
        with monkeypatch.context() as patched:
            patched.setattr(cache, 'time', clock)
            record_runtime_lease((current, superseded), runtime_path=development)

    report = cache.collect_model_cache(runtime_targets=lease_runtime_targets, now=later)

    assert report.deleted_leases == (0 if renewed else 1)
    assert superseded.dir().exists() is renewed
    assert bundle_ready(current), 'the selected runtime keeps its bundle'


def test_verified_serving_bundle_does_not_retain_its_optional_pool_copy(models_home, tmp_path, monkeypatch):
    bundle = prepared_bundle(monkeypatch)
    lease_current(monkeypatch, tmp_path, (bundle,))
    serving = bundle.dir() / 'model.onnx'
    before = serving.read_bytes(), serving.stat().st_ino
    pooled = pooled_path(models_home, bundle.artifacts[0].local_sha256)
    assert pooled.exists() and pooled.stat().st_ino != serving.stat().st_ino

    report = collect_model_cache(runtime_targets=lease_runtime_targets)

    assert report.deleted_blobs == 1 and not pooled.exists()
    assert report.deleted_bundles == 0
    assert (serving.read_bytes(), serving.stat().st_ino) == before
    assert bundle_ready(bundle)


@pytest.mark.usefixtures('artifact_prune_authority')
def test_model_capacity_reclaims_a_pool_copy_then_prepares_the_new_bundle(models_home, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from daecore import disk_capacity
    from daecore.artifact_cleanup import prepare_model_capacity
    from daecore.inference import model_status

    current = prepared_bundle(monkeypatch)
    lease_current(monkeypatch, tmp_path, (current,))
    pooled = pooled_path(models_home, current.artifacts[0].local_sha256)
    serving = (current.dir() / 'model.onnx').read_bytes()
    incoming = b'new selected model bytes'
    monkeypatch.setattr(model_status, 'model_role_statuses', lambda config, **kwargs: [SimpleNamespace(
        state='missing', role='embedder', model_id='example/new', realization='cpu', missing=('model.onnx',),
        corrupt=(), missing_download_bytes=len(incoming), missing_installed_bytes=len(incoming),
    )])
    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage',
                        lambda path: SimpleNamespace(free=0 if pooled.exists() else 16 * 1024 * 1024))
    result = prepare_model_capacity(SimpleNamespace(index_path=models_home.parent / 'index.db'))
    assert result.before.disk_sufficient is False and result.allowed
    assert result.cleanup['bytes_removed'] >= len(serving) and not pooled.exists()
    prepared = prepared_bundle(monkeypatch, incoming, model_id='example/new')
    assert bundle_ready(prepared) and (prepared.dir() / 'model.onnx').read_bytes() == incoming
    assert bundle_ready(current) and (current.dir() / 'model.onnx').read_bytes() == serving


@pytest.mark.usefixtures('artifact_prune_authority')
@pytest.mark.parametrize('external_link', [False, True])
def test_shared_cleanup_collects_model_pool_once_and_reports_logical_bytes(
    models_home, tmp_path, monkeypatch, external_link,
):
    from daecore.artifact_cleanup import reclaim_space

    bundle = prepared_bundle(monkeypatch)
    lease_current(monkeypatch, tmp_path, (bundle,))
    serving = bundle.dir() / 'model.onnx'
    before = serving.read_bytes(), serving.stat().st_ino
    pooled = pooled_path(models_home, bundle.artifacts[0].local_sha256)
    if external_link:
        external = tmp_path / 'another-owner'
        os.link(pooled, external)
        identity = external.stat().st_ino
    result = reclaim_space(models_home.parent)
    assert not pooled.exists(), result
    assert (serving.read_bytes(), serving.stat().st_ino) == before and bundle_ready(bundle)
    assert result['bytes_removed'] >= len(before[0]) and 'bytes_reclaimed' not in result
    rows = [json.loads(line) for line in (models_home.parent / 'prune_audit.jsonl').read_text().splitlines()]
    removals = [row for row in rows if row['path'] == str(pooled)]
    assert len(removals) == 1 and removals[0]['bytes'] == len(before[0]), removals
    if external_link:
        assert (external.stat().st_ino, external.read_bytes()) == (identity, before[0])


def test_busy_cache_defers_without_waiting_for_its_writer(models_home, tmp_path, monkeypatch):
    from daecore._exclusive_lock import acquire_exclusive
    from daecore.inference.model.cache import cache_lock_path

    bundle = prepared_bundle(monkeypatch)
    lease_current(monkeypatch, tmp_path, (bundle,))
    pooled = pooled_path(models_home, bundle.artifacts[0].local_sha256)
    with acquire_exclusive(cache_lock_path()):
        started = time.monotonic()
        result = collect_model_cache(runtime_targets=lease_runtime_targets)
        assert time.monotonic() - started < 1.0
    assert result.blockers and not result.deleted and pooled.exists()
    assert collect_model_cache(runtime_targets=lease_runtime_targets).deleted_blobs == 1
    assert not pooled.exists() and bundle_ready(bundle)


def test_pool_eviction_preserves_real_inference_and_a_fresh_session(models_home, tmp_path, monkeypatch):
    import numpy as np
    import onnxruntime as ort
    from onnx import TensorProto, helper

    graph = helper.make_graph([helper.make_node('Identity', ['x'], ['y'])], 'pool-lifecycle',
                              [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1])],
                              [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
    bundle = prepared_bundle(monkeypatch, model.SerializeToString())
    lease_current(monkeypatch, tmp_path, (bundle,))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(bundle.dir() / 'model.onnx'), options, providers=['CPUExecutionProvider'])
    inputs = {'x': np.array([3.25], dtype=np.float32)}
    before = session.run(None, inputs)[0]

    assert collect_model_cache(runtime_targets=lease_runtime_targets).deleted_blobs == 1

    np.testing.assert_array_equal(session.run(None, inputs)[0], before)
    fresh = ort.InferenceSession(str(bundle.dir() / 'model.onnx'), options, providers=['CPUExecutionProvider'])
    np.testing.assert_array_equal(fresh.run(None, inputs)[0], before)


@pytest.mark.parametrize('fault', ['source', 'corrupt', 'shared'])
def test_unproven_independent_repair_source_keeps_pool_copy(models_home, tmp_path, monkeypatch, fault):
    bundle = prepared_bundle(monkeypatch)
    lease_current(monkeypatch, tmp_path, (bundle,))
    pooled = pooled_path(models_home, bundle.artifacts[0].local_sha256)
    serving = bundle.dir() / 'model.onnx'
    if fault == 'source':
        sentinel = bundle.dir() / BUNDLE_SENTINEL
        data = json.loads(sentinel.read_bytes())
        del data['hf_repo']
        sentinel.write_text(json.dumps(data), encoding='utf-8')
    elif fault == 'corrupt':
        serving.write_bytes(b'changed serving bytes')
    else:
        serving.unlink()
        os.link(pooled, serving)

    result = collect_model_cache(runtime_targets=lease_runtime_targets)

    assert result.deleted_blobs == 0 and pooled.exists()
    assert result.blockers
    assert any({'source': 'download source', 'corrupt': 'failed verification', 'shared': 'independent storage'}[fault]
               in reason for reason in result.blockers)


def test_removing_a_pool_hardlink_does_not_claim_freed_allocation(models_home, tmp_path, monkeypatch):
    bundle = prepared_bundle(monkeypatch)
    lease_current(monkeypatch, tmp_path, (bundle,))
    pooled = pooled_path(models_home, bundle.artifacts[0].local_sha256)
    external = tmp_path / 'another-owner'
    os.link(pooled, external)
    identity, size = external.stat().st_ino, external.stat().st_size

    report = collect_model_cache(runtime_targets=lease_runtime_targets)

    assert report.deleted_blobs == 1 and not pooled.exists()
    assert (external.stat().st_ino, external.stat().st_size) == (identity, size)
    assert report.blob_bytes_removed == size  # Addressed bytes; the allocation still exists.
    assert 'bytes_reclaimed' not in report.as_dict()


@pytest.mark.parametrize('fault', ['none', 'source', 'corrupt'])
def test_all_sharing_bundles_must_release_their_repair_dependency(models_home, tmp_path, monkeypatch, fault):
    first = prepared_bundle(monkeypatch)
    other = ManagedBundle('other', 'example/other-model', 'b' * 40, first.artifacts)
    stage_managed_bundle(other, quiet=True)
    lease_current(monkeypatch, tmp_path, (first, other))
    pooled = pooled_path(models_home, first.artifacts[0].local_sha256)
    if fault == 'source':
        sentinel = other.dir() / BUNDLE_SENTINEL
        payload = json.loads(sentinel.read_bytes())
        del payload['hf_repo']
        sentinel.write_text(json.dumps(payload), encoding='utf-8')
    elif fault == 'corrupt':
        (other.dir() / 'model.onnx').write_bytes(b'corrupted')

    result = collect_model_cache(runtime_targets=lease_runtime_targets)

    if fault == 'none':
        assert result.deleted_blobs == 1 and not pooled.exists()
    else:
        assert result.deleted_blobs == 0 and pooled.exists()
        assert result.blockers
        stage_managed_bundle(other, quiet=True)
        assert collect_model_cache(runtime_targets=lease_runtime_targets).deleted_blobs == 1
        assert not pooled.exists()
    assert bundle_ready(first) and bundle_ready(other)


def test_evicted_cache_repairs_by_download_and_reports_an_unavailable_source(models_home, tmp_path, monkeypatch):
    bundle = prepared_bundle(monkeypatch)
    lease_current(monkeypatch, tmp_path, (bundle,))
    assert collect_model_cache(runtime_targets=lease_runtime_targets).deleted_blobs == 1
    serving = bundle.dir() / 'model.onnx'
    original_download = __import__('huggingface_hub').hf_hub_download
    serving.write_bytes(b'corrupted')

    def unavailable(*_args, **_kwargs):
        raise ConnectionError('pinned model source is unavailable')

    monkeypatch.setattr('huggingface_hub.hf_hub_download', unavailable)
    with pytest.raises(ConnectionError, match='pinned model source is unavailable'):
        stage_managed_bundle(bundle, quiet=True)
    assert not bundle_ready(bundle)
    calls = []

    def download(*args, **kwargs):
        calls.append((args, kwargs))
        return original_download(*args, **kwargs)

    monkeypatch.setattr('huggingface_hub.hf_hub_download', download)
    stage_managed_bundle(bundle, quiet=True)
    assert len(calls) == 1 and calls[0][1]['revision'] == bundle.revision
    assert serving.read_bytes() == b'private serving bytes' and bundle_ready(bundle)


def test_failed_preparation_retains_retry_input_until_publication(models_home, tmp_path, monkeypatch):
    bodies = {'first.onnx': b'first', 'second.onnx': b'second'}
    bundle = ManagedBundle('role', 'example/model', 'a' * 40, tuple(
        ArtifactFile(name, name, hashlib.sha256(body).hexdigest(), len(body)) for name, body in bodies.items()
    ))
    runtime = lease_current(monkeypatch, tmp_path, ())

    def download(_repo, name, *, local_dir, **_kwargs):
        target = Path(local_dir) / name
        target.write_bytes(bodies[name])
        return str(target)

    def interrupted(*args, **kwargs):
        if args[1] == 'second.onnx':
            raise ConnectionError('download interrupted')
        return download(*args, **kwargs)

    monkeypatch.setattr('huggingface_hub.hf_hub_download', interrupted)
    with pytest.raises(ConnectionError, match='download interrupted'):
        stage_managed_bundle(bundle, quiet=True)
    first = pooled_path(models_home, bundle.artifacts[0].local_sha256)
    assert first.exists()
    result = collect_model_cache(runtime_targets=lease_runtime_targets)
    assert result.deleted_blobs == 0 and first.exists()
    assert any('unfinished model preparation' in reason for reason in result.blockers)

    monkeypatch.setattr('huggingface_hub.hf_hub_download', download)
    stage_managed_bundle(bundle, quiet=True)
    record_runtime_lease((bundle,), runtime_path=runtime)
    assert collect_model_cache(runtime_targets=lease_runtime_targets).deleted_blobs == 2
    assert bundle_ready(bundle)


def test_native_stage_lease_blocks_pool_eviction_before_destination_exists(models_home, tmp_path, monkeypatch):
    bundle = prepared_bundle(monkeypatch)
    lease_current(monkeypatch, tmp_path, (bundle,))
    pooled = pooled_path(models_home, bundle.artifacts[0].local_sha256)
    ready = tmp_path / 'ready'
    destination = models_home / 'managed' / 'another' / 'not-created'
    child = subprocess.Popen([sys.executable, '-c', '''
import sys
from pathlib import Path
from daecore.inference.model.stage_lock import model_stage_lock
with model_stage_lock(Path(sys.argv[1])):
    Path(sys.argv[2]).write_text('ready')
    sys.stdin.readline()
''', str(destination), str(ready)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=dict(os.environ), creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        deadline = time.monotonic() + 15
        while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert ready.exists(), 'child did not acquire its real stage lease'
        assert not destination.exists()
        result = collect_model_cache(runtime_targets=lease_runtime_targets)
        assert result.deleted_blobs == 0 and pooled.exists()
        assert any('preparation is using' in reason for reason in result.blockers)
    finally:
        _out, error = child.communicate('\n', timeout=10)
    assert child.returncode == 0, error
    assert collect_model_cache(runtime_targets=lease_runtime_targets).deleted_blobs == 1
