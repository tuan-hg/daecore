"""Integrity and concurrency boundaries for shared managed-model bytes."""
from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

from daecore.daemon.runtime import lease_runtime_targets
from daecore.inference.model import blob_store
from daecore.inference.model._file_identity import file_stamp
from daecore.inference.model.blob_store import blob_path
from daecore.inference.model.cache import collect_model_cache, record_runtime_lease
from tests._helpers.model_cache import protect_runtimes


def test_pool_adoption_requires_the_callers_verified_file_identity(
    models_home, tmp_path,
) -> None:
    good = b"verified-payload"
    source = tmp_path / "model.onnx"
    source.write_bytes(good)
    proof = file_stamp(source)
    assert proof is not None
    replacement = tmp_path / "replacement.onnx"
    replacement.write_bytes(b"changed--payload")
    os.replace(replacement, source)

    accepted = blob_store.remember_verified_artifact(
        source, hashlib.sha256(good).hexdigest(), len(good), proof,
    )

    assert accepted is False
    assert not blob_path(hashlib.sha256(good).hexdigest()).exists()


def test_verified_blob_remains_usable_with_an_untrusted_legacy_receipt(
    models_home, monkeypatch, tmp_path,
) -> None:
    content = b"verified-without-receipt"
    digest = hashlib.sha256(content).hexdigest()
    pooled = blob_path(digest)
    pooled.parent.mkdir(parents=True)
    pooled.write_bytes(content)
    blob_store.blob_receipt_path(digest).write_text('untrusted metadata')
    destination = tmp_path / "materialized.onnx"
    assert blob_store.materialize_verified_blob(digest, len(content), destination) is True
    assert destination.read_bytes() == content


def test_cache_mutation_after_publication_cannot_change_the_verified_copy(
    models_home, monkeypatch, tmp_path,
) -> None:
    content = b"stable-payload"
    digest = hashlib.sha256(content).hexdigest()
    pooled = blob_path(digest)
    pooled.parent.mkdir(parents=True)
    pooled.write_bytes(content)
    destination = tmp_path / "bundle" / "model.onnx"
    real_replace = blob_store.replace_file

    def replace_then_change_source(staged: Path, target: Path) -> None:
        real_replace(staged, target)
        pooled.write_bytes(b"changed-bytes!")
        stamp = pooled.stat()
        os.utime(
            pooled,
            ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 10_000_000),
        )

    monkeypatch.setattr(blob_store, "replace_file", replace_then_change_source)

    assert blob_store.materialize_verified_blob(
        digest, len(content), destination,
    ) is True
    assert destination.read_bytes() == content


def test_forged_stat_receipt_cannot_replace_registered_digest_verification(models_home, tmp_path):
    good, bad = b'good-model', b'evil-model'
    digest = hashlib.sha256(good).hexdigest()
    pooled = blob_path(digest)
    pooled.parent.mkdir(parents=True)
    pooled.write_bytes(bad)
    blob_store.blob_receipt_path(digest).write_text(json.dumps({
        'schema': 'daecore.model-blob-verified.v2', 'sha256': digest,
        'bytes': len(bad), 'stamp': list(file_stamp(pooled)),
    }, sort_keys=True, separators=(',', ':')))
    target = tmp_path / 'model.onnx'
    assert not blob_store.materialize_verified_blob(digest, len(good), target)
    assert not target.exists()


def test_collection_acquires_one_lock_per_blob_stripe(
    models_home, monkeypatch, tmp_path,
) -> None:
    first = "aa" + "0" * 62
    second = "aa" + "0" * 61 + "1"
    for digest in (first, second):
        path = blob_path(digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(digest.encode("ascii"))
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    record_runtime_lease((), runtime_path=runtime)
    protect_runtimes(monkeypatch, runtime.resolve())

    calls = []
    real_guard = blob_store.blob_guard

    @contextmanager
    def observe_guard(digest):
        calls.append(digest)
        with real_guard(digest):
            yield

    monkeypatch.setattr(blob_store, "blob_guard", observe_guard)
    report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=0)

    assert calls == [first]
    assert report.deleted_blobs == 2
    assert not blob_path(first).exists()
    assert not blob_path(second).exists()


def test_cache_publication_refuses_redirected_parent_before_copy(models_home, tmp_path, monkeypatch):
    from tests.core.test_rooted_file_read import _alias

    content = b'verified model bytes'
    source = tmp_path / 'source'
    source.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    target = blob_path(digest)
    target.parent.parent.mkdir(parents=True)
    outside = tmp_path / 'outside'
    outside.mkdir()
    _alias(target.parent, outside)
    copied = []
    original = blob_store.copy_bounded_regular

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        copied.extend(path.read_bytes() for path in outside.iterdir())
        return result

    monkeypatch.setattr(blob_store, 'copy_bounded_regular', observe)
    assert not blob_store.remember_verified_artifact(source, digest, len(content), file_stamp(source))
    assert copied == [], 'publication wrote bytes outside the cache before refusing the directory'
    assert list(outside.iterdir()) == []
