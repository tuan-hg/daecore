"""Integrity and concurrency boundaries for shared managed-model bytes."""
from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path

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


def test_verified_blob_remains_usable_when_receipt_refresh_fails(
    models_home, monkeypatch, tmp_path,
) -> None:
    content = b"verified-without-receipt"
    digest = hashlib.sha256(content).hexdigest()
    pooled = blob_path(digest)
    pooled.parent.mkdir(parents=True)
    pooled.write_bytes(content)
    monkeypatch.setattr(blob_store, "atomic_write_bytes", lambda *_args: False)
    destination = tmp_path / "materialized.onnx"
    assert blob_store.materialize_verified_blob(digest, len(content), destination) is True
    assert destination.read_bytes() == content


def test_materialization_never_reports_success_after_its_target_is_removed(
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
    ) is False
    assert not destination.exists()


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
    report = collect_model_cache(now=10_000.0, grace_seconds=0)

    assert calls == [first]
    assert report.deleted_blobs == 2
    assert not blob_path(first).exists()
    assert not blob_path(second).exists()
