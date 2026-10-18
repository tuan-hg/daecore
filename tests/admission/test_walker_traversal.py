"""Filesystem traversal boundaries shared by admission and declared sources."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from daecore.admission.discovery import discover_candidates_with_report


def test_discovers_documents_beyond_six_directory_levels(tmp_path):
    directory = tmp_path
    parts = []
    for index in range(10):
        part = f"level-{index}"
        parts.append(part)
        directory = directory / part
    directory.mkdir(parents=True)
    (directory / "note.md").write_text("# Deep knowledge", encoding="utf-8")

    candidates, excluded, _report = discover_candidates_with_report(tmp_path)

    assert [candidate.rel_path for candidate in candidates] == [
        "/".join([*parts, "note.md"])
    ]
    assert not any("depth" in item.reason for item in excluded)


def test_long_path_is_discovered_with_a_logical_relative_identity(tmp_path):
    long_directory = tmp_path / "docs" / ("long-segment-" + "x" * 180)
    logical_path = long_directory / "knowledge.md"
    reachable_path = (
        Path(f"\\\\?\\{logical_path}")
        if os.name == "nt"
        else logical_path
    )
    try:
        reachable_path.parent.mkdir(parents=True)
        reachable_path.write_text("# Long-path knowledge", encoding="utf-8")

        candidates, _excluded, _report = discover_candidates_with_report(tmp_path)

        assert [candidate.rel_path for candidate in candidates] == [
            f"docs/{long_directory.name}/knowledge.md"
        ]
        assert "\\\\?\\" not in candidates[0].rel_path
    finally:
        if os.name == "nt":
            shutil.rmtree(Path(f"\\\\?\\{tmp_path}"), ignore_errors=True)


def _directory_symlink_or_skip(target: Path, link: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")


def test_directory_alias_cycle_is_deduplicated(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.md").write_text("# One document", encoding="utf-8")
    _directory_symlink_or_skip(tmp_path, docs / "cycle")

    candidates, _excluded, _report = discover_candidates_with_report(tmp_path)

    assert [candidate.rel_path for candidate in candidates] == ["docs/note.md"]


def test_directory_alias_outside_workspace_is_reported_logically(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "inside.md").write_text("# Inside", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "outside.md").write_text("# Outside", encoding="utf-8")
    _directory_symlink_or_skip(outside, workspace / "external")

    candidates, excluded, _report = discover_candidates_with_report(workspace)

    assert [candidate.rel_path for candidate in candidates] == ["inside.md"]
    outside_receipt = next(
        item for item in excluded if "outside traversal boundary" in item.reason
    )
    assert outside_receipt.rel_path == "external"
    assert "\\\\?\\" not in outside_receipt.rel_path


@pytest.mark.skipif(os.name != "nt", reason="Windows filesystems ignore case")
def test_noise_exclusion_is_case_sensitive_ignore_policy(tmp_path):
    # Noise directories are excluded by ignore PATTERNS now, and ignore
    # evaluation is deliberately case-sensitive on every platform
    # (`fnmatchcase` — gitignore semantics, one rule engine for the whole
    # policy). Tooling creates these directories lowercase; a hand-renamed
    # uppercase variant is discoverable and needs its own pattern.
    lowercase = tmp_path / "node_modules" / "package"
    lowercase.mkdir(parents=True)
    (lowercase / "README.md").write_text("# Third-party package", encoding="utf-8")
    uppercase = tmp_path / "NODE_MODULES_COPY" / "package"
    uppercase.mkdir(parents=True)
    (uppercase / "README.md").write_text("# Renamed copy", encoding="utf-8")
    (tmp_path / "knowledge.md").write_text("# Workspace knowledge", encoding="utf-8")

    candidates, excluded, _report = discover_candidates_with_report(tmp_path)

    rels = {candidate.rel_path for candidate in candidates}
    assert "knowledge.md" in rels
    assert not any(rel.startswith("node_modules/") for rel in rels)
    assert "NODE_MODULES_COPY/package/README.md" in rels
    assert any(item.rel_path == "node_modules" for item in excluded)
