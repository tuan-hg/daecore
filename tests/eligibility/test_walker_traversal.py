"""Filesystem traversal boundaries shared by discovery and declared sources."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from daecore.config import packaged_default_ignore_patterns
from daecore.eligibility.listings import walk_discovered
from daecore.ignore_policy import WorkspaceIgnore


def test_discovers_documents_beyond_six_directory_levels(tmp_path):
    directory = tmp_path
    parts = []
    for index in range(10):
        part = f"level-{index}"
        parts.append(part)
        directory = directory / part
    directory.mkdir(parents=True)
    (directory / "note.md").write_text("# Deep knowledge", encoding="utf-8")

    candidates, excluded, _report = walk_discovered(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path, packaged_default_ignore_patterns()))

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

        candidates, _excluded, _report = walk_discovered(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path, packaged_default_ignore_patterns()))

        assert [candidate.rel_path for candidate in candidates] == [
            f"docs/{long_directory.name}/knowledge.md"
        ]
        assert "\\\\?\\" not in candidates[0].rel_path
    finally:
        if os.name == "nt":
            shutil.rmtree(Path(f"\\\\?\\{tmp_path}"), ignore_errors=True)


def _directory_symlink_or_skip(target: Path, link: Path) -> None:
    """A directory alias: a junction on Windows, which needs no privilege."""
    if os.name == "nt":
        from tests.core.test_rooted_file_read import _alias

        _alias(link, target)
        return
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")


def test_directory_alias_cycle_is_deduplicated(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.md").write_text("# One document", encoding="utf-8")
    _directory_symlink_or_skip(tmp_path, docs / "cycle")

    candidates, _excluded, _report = walk_discovered(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path, packaged_default_ignore_patterns()))

    assert [candidate.rel_path for candidate in candidates] == ["docs/note.md"]


def test_directory_alias_outside_workspace_is_reported_logically(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "inside.md").write_text("# Inside", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "outside.md").write_text("# Outside", encoding="utf-8")
    _directory_symlink_or_skip(outside, workspace / "external")

    candidates, excluded, _report = walk_discovered(workspace, ignore_rules=WorkspaceIgnore(workspace, packaged_default_ignore_patterns()))

    assert [candidate.rel_path for candidate in candidates] == ["inside.md"]
    exclusion = next(
        item for item in excluded if "outside traversal boundary" in item.reason
    )
    assert exclusion.rel_path == "external"
    assert "\\\\?\\" not in exclusion.rel_path


@pytest.mark.skipif(os.name != "nt", reason="Windows filesystems ignore case")
def test_noise_exclusion_outside_a_repository_ignores_case_on_windows(tmp_path):
    # Outside a repository, ignore patterns follow git's default for the
    # platform: case-insensitive on Windows. A pattern still matches whole
    # names, so a longer name stays discoverable.
    uppercase = tmp_path / "NODE_MODULES" / "package"
    uppercase.mkdir(parents=True)
    (uppercase / "README.md").write_text("# Third-party package", encoding="utf-8")
    copy = tmp_path / "NODE_MODULES_COPY" / "package"
    copy.mkdir(parents=True)
    (copy / "README.md").write_text("# Renamed copy", encoding="utf-8")
    (tmp_path / "knowledge.md").write_text("# Workspace knowledge", encoding="utf-8")

    candidates, excluded, _report = walk_discovered(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path, packaged_default_ignore_patterns()))

    rels = {candidate.rel_path for candidate in candidates}
    assert "knowledge.md" in rels
    assert not any(rel.startswith("NODE_MODULES/") for rel in rels)
    assert "NODE_MODULES_COPY/package/README.md" in rels
    assert any(item.rel_path == "NODE_MODULES" for item in excluded)
