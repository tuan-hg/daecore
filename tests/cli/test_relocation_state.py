from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from daecore.daemon.relocation_state import (
    RelocationStateError,
    classify_relocation_residual,
    payload_tree_sha256,
    publish_final_receipt,
    publish_relocation_marker,
    read_final_receipt,
    read_relocation_marker,
    relocation_staging_path,
    remove_relocation_residual,
)
from daecore.operations.rollback_snapshot import tree_snapshot_sha256

_JOURNAL_ID = "a1b2c3d4e5f60718293a4b5c6d7e8f90"


def _payload(root: Path) -> None:
    root.mkdir(parents=True)
    (root / "empty").mkdir()
    (root / "memory").mkdir()
    (root / "memory" / "records.jsonl").write_text('{"id":"m1"}\n', encoding="utf-8")


def test_tree_snapshot_binds_content_kind_empty_directories_and_symlinks(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tree"
    _payload(root)
    baseline = tree_snapshot_sha256(root, label="test tree")

    records = root / "memory" / "records.jsonl"
    records.write_text('{"id":"m2"}\n', encoding="utf-8")
    assert tree_snapshot_sha256(root, label="test tree") != baseline
    records.write_text('{"id":"m1"}\n', encoding="utf-8")

    (root / "empty").rmdir()
    assert tree_snapshot_sha256(root, label="test tree") != baseline
    (root / "empty").mkdir()

    link = root / "current"
    try:
        os.symlink("memory", link, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("symlinks are unavailable on this host")
    first_link = tree_snapshot_sha256(root, label="test tree")
    link.unlink()
    os.symlink("empty", link, target_is_directory=True)
    assert tree_snapshot_sha256(root, label="test tree") != first_link


def test_tree_snapshot_excludes_only_exact_root_control_files(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    _payload(root)
    (root / "relocation.json").write_text("first", encoding="utf-8")
    (root / "memory" / "relocation.json").write_text("nested", encoding="utf-8")

    baseline = tree_snapshot_sha256(
        root,
        label="test tree",
        excluded_relative_paths={"relocation.json"},
    )
    (root / "relocation.json").write_text("second", encoding="utf-8")
    assert (
        tree_snapshot_sha256(
            root,
            label="test tree",
            excluded_relative_paths={"relocation.json"},
        )
        == baseline
    )

    (root / "memory" / "relocation.json").write_text("changed", encoding="utf-8")
    assert (
        tree_snapshot_sha256(
            root,
            label="test tree",
            excluded_relative_paths={"relocation.json"},
        )
        != baseline
    )


def test_tree_snapshot_refuses_a_symlinked_root(tmp_path: Path) -> None:
    real = tmp_path / "real"
    _payload(real)
    link = tmp_path / "link"
    try:
        os.symlink(real, link, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("symlinks are unavailable on this host")

    with pytest.raises(RuntimeError, match="real directory"):
        tree_snapshot_sha256(link, label="test tree")


def test_marker_and_receipt_are_strictly_sealed(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    _payload(source)
    target.mkdir()
    payload_sha256 = payload_tree_sha256(source)

    marker = publish_relocation_marker(
        target,
        source=source,
        target=target,
        journal_id=_JOURNAL_ID,
        state="verified",
        payload_sha256=payload_sha256,
    )
    assert read_relocation_marker(target) == marker

    marker_path = target / "daecore.retired.json"
    changed = json.loads(marker_path.read_text(encoding="utf-8"))
    changed["target"] = str(tmp_path / "other")
    marker_path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(RelocationStateError, match="hash mismatch"):
        read_relocation_marker(target)

    publish_relocation_marker(
        target,
        source=source,
        target=target,
        journal_id=_JOURNAL_ID,
        state="verified",
        payload_sha256=payload_sha256,
    )
    receipt = publish_final_receipt(
        target,
        source=source,
        target=target,
        journal_id=_JOURNAL_ID,
        payload_sha256=payload_sha256,
        set_env=False,
    )
    assert read_final_receipt(target) == receipt

    receipt_path = target / "relocation.json"
    extra = json.loads(receipt_path.read_text(encoding="utf-8"))
    extra["unexpected"] = True
    receipt_path.write_text(json.dumps(extra), encoding="utf-8")
    with pytest.raises(RelocationStateError, match="fields"):
        read_final_receipt(target)


def test_classification_accepts_one_exact_sealed_residual(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    staging = relocation_staging_path(target)
    _payload(source)
    staging.mkdir(parents=True)
    marker = publish_relocation_marker(
        staging,
        source=source,
        target=target,
        journal_id=_JOURNAL_ID,
        state="copying",
        payload_sha256=None,
    )

    residual = classify_relocation_residual(source, target, journal_id=_JOURNAL_ID)
    assert residual is not None
    assert residual.location == "staging"
    assert residual.path == staging
    assert residual.marker == marker


def test_classification_adopts_empty_markerless_staging_for_exact_cleanup(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    staging = relocation_staging_path(target)
    _payload(source)
    staging.mkdir(parents=True)

    residual = classify_relocation_residual(source, target, journal_id=_JOURNAL_ID)

    assert residual is not None
    assert residual.location == "staging"
    assert residual.path == staging
    assert residual.marker is None
    remove_relocation_residual(residual, source=source, target=target, journal_id=_JOURNAL_ID)
    assert not staging.exists()


@pytest.mark.parametrize("kind", ["random", "mismatch", "corrupt"])
def test_classification_refuses_unowned_or_invalid_target(
    tmp_path: Path,
    kind: str,
) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    _payload(source)
    target.mkdir()
    if kind == "random":
        (target / "operator.txt").write_text("keep", encoding="utf-8")
    elif kind == "mismatch":
        publish_relocation_marker(
            target,
            source=tmp_path / "another-source",
            target=target,
            journal_id=_JOURNAL_ID,
            state="copying",
            payload_sha256=None,
        )
    else:
        (target / "daecore.retired.json").write_text("{", encoding="utf-8")

    with pytest.raises(RelocationStateError):
        classify_relocation_residual(source, target, journal_id=_JOURNAL_ID)


def test_classification_refuses_staging_and_target_together(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    staging = relocation_staging_path(target)
    _payload(source)
    for root in (target, staging):
        root.mkdir(parents=True)
        publish_relocation_marker(
            root,
            source=source,
            target=target,
            journal_id=_JOURNAL_ID,
            state="copying",
            payload_sha256=None,
        )

    with pytest.raises(RelocationStateError, match="multiple"):
        classify_relocation_residual(source, target, journal_id=_JOURNAL_ID)


def test_recursive_cleanup_revalidates_marker_before_delete(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    _payload(source)
    target.mkdir()
    publish_relocation_marker(
        target,
        source=source,
        target=target,
        journal_id=_JOURNAL_ID,
        state="copying",
        payload_sha256=None,
    )
    (target / "partial.bin").write_bytes(b"partial")
    residual = classify_relocation_residual(source, target, journal_id=_JOURNAL_ID)
    assert residual is not None

    marker_path = target / "daecore.retired.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["journal_id"] = "f" * 32
    marker_path.write_text(json.dumps(marker), encoding="utf-8")

    with pytest.raises(RelocationStateError):
        remove_relocation_residual(residual, source=source, target=target, journal_id=_JOURNAL_ID)
    assert target.is_dir()
    assert (target / "partial.bin").is_file()


def test_recursive_cleanup_revalidates_payload_before_delete(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    _payload(source)
    target.mkdir()
    publish_relocation_marker(
        target,
        source=source,
        target=target,
        journal_id=_JOURNAL_ID,
        state="copying",
        payload_sha256=None,
    )
    partial = target / "partial.bin"
    partial.write_bytes(b"first")
    residual = classify_relocation_residual(source, target, journal_id=_JOURNAL_ID)
    assert residual is not None

    partial.write_bytes(b"changed after planning")
    with pytest.raises(RelocationStateError, match="payload changed"):
        remove_relocation_residual(residual, source=source, target=target, journal_id=_JOURNAL_ID)
    assert partial.read_bytes() == b"changed after planning"
