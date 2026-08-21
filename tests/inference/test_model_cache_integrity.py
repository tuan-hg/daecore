"""Integrity and concurrency boundaries for shared managed-model bytes."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from daecore.inference.model import blob_store
from daecore.inference.model import cache as cache_mod
from daecore.inference.model._file_identity import file_stamp
from daecore.inference.model.blob_store import blob_guard, blob_path
from daecore.inference.model.cache import collect_model_cache, record_runtime_lease


@pytest.fixture
def model_home(monkeypatch, tmp_path):
    root = tmp_path / "home"
    monkeypatch.setenv("DAECORE_HOME", str(root))
    monkeypatch.delenv("DAECORE_MODELS_HOME", raising=False)
    monkeypatch.delenv("DAECORE_MODELS_READ_ONLY", raising=False)
    return root / "models"


def test_pool_adoption_requires_the_callers_verified_file_identity(
    model_home, tmp_path,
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
    model_home, monkeypatch,
) -> None:
    content = b"verified-without-receipt"
    digest = hashlib.sha256(content).hexdigest()
    pooled = blob_path(digest)
    pooled.parent.mkdir(parents=True)
    pooled.write_bytes(content)
    monkeypatch.setattr(blob_store, "_write_receipt", lambda *_args: False)

    with blob_guard(digest):
        assert blob_store._verified_under_guard(digest, len(content)) is True


def test_materialization_never_reports_success_after_its_target_is_removed(
    model_home, monkeypatch, tmp_path,
) -> None:
    content = b"stable-payload"
    digest = hashlib.sha256(content).hexdigest()
    pooled = blob_path(digest)
    pooled.parent.mkdir(parents=True)
    pooled.write_bytes(content)
    destination = tmp_path / "bundle" / "model.onnx"
    real_replace = blob_store._replace_with_retry

    def replace_then_change_source(staged: Path, target: Path) -> None:
        real_replace(staged, target)
        pooled.write_bytes(b"changed-bytes!")
        stamp = pooled.stat()
        os.utime(
            pooled,
            ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 10_000_000),
        )

    monkeypatch.setattr(blob_store, "_replace_with_retry", replace_then_change_source)

    assert blob_store.materialize_verified_blob(
        digest, len(content), destination,
    ) is False
    assert not destination.exists()


def test_collection_acquires_one_lock_per_blob_stripe(
    model_home, monkeypatch, tmp_path,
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
    monkeypatch.setattr(
        cache_mod, "_protected_runtime_paths", lambda: (runtime.resolve(),),
    )

    report = collect_model_cache(now=10_000.0, grace_seconds=0)

    assert report.deleted_blobs == 2
    assert not blob_path(first).exists()
    assert not blob_path(second).exists()
