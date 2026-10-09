"""Declared-source glob semantics over shared filesystem traversal."""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from daecore import filesystem_walk, parsers
from daecore.filesystem_walk import (
    TraversalIssue,
    TraversalReport,
    TraversalResult,
)


class ExpandPathTraversalTests(unittest.TestCase):
    def test_declared_walk_surfaces_an_outside_boundary_issue(self):
        report = TraversalReport(
            complete=True,
            directories_seen=2,
            files_seen=0,
            files_returned=0,
            issues=(TraversalIssue(
                rel_path="docs/external",
                reason="resolves outside traversal boundary: ../outside",
                affects_completeness=False,
            ),),
        )
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "docs").mkdir()
            with mock.patch.object(
                parsers,
                "walk_files",
                return_value=TraversalResult(files=(), report=report),
            ), self.assertRaisesRegex(ValueError, "outside"):
                list(parsers.expand_paths("docs", None, None, True, repo))

    def test_declared_directory_alias_outside_repo_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            docs = repo / "docs"
            outside = base / "outside"
            docs.mkdir(parents=True)
            outside.mkdir()
            (outside / "external.md").write_text("outside", encoding="utf-8")
            try:
                (docs / "external").symlink_to(outside, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f"directory symlinks are unavailable: {exc}")

            with self.assertRaisesRegex(ValueError, "outside"):
                list(parsers.expand_paths(
                    "docs",
                    None,
                    "*.md",
                    True,
                    repo,
                ))

    def test_path_glob_prunes_directories_that_cannot_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "projects" / "app" / "docs"
            unrelated = root / "projects" / "app" / "vendor"
            docs.mkdir(parents=True)
            unrelated.mkdir()
            (docs / "guide.md").write_text("guide", encoding="utf-8")
            (unrelated / "package.md").write_text("vendor", encoding="utf-8")
            real_scandir = filesystem_walk.os.scandir

            def guarded_scandir(path):
                if filesystem_walk.resolved_logical_path(path) == unrelated.resolve():
                    raise AssertionError("unmatchable vendor directory was enumerated")
                return real_scandir(path)

            with mock.patch.object(filesystem_walk.os, "scandir", guarded_scandir):
                paths = list(parsers.expand_paths(
                    None,
                    "projects/*/docs/*.md",
                    None,
                    False,
                    root,
                ))

        self.assertEqual([path.name for path in paths], ["guide.md"])

    def test_path_glob_double_star_includes_anchor_and_descendants(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a" / "sub").mkdir(parents=True)
            (root / "a" / "top.md").write_text("a", encoding="utf-8")
            (root / "a" / "sub" / "nested.md").write_text("a", encoding="utf-8")
            (root / "outside.md").write_text("a", encoding="utf-8")

            paths = list(parsers.expand_paths(None, "a/**/*.md", None, False, root))

        self.assertEqual(sorted(path.name for path in paths), ["nested.md", "top.md"])

    def test_recursive_glob_with_subpath_matches_at_any_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs" / "nested" / "target").mkdir(parents=True)
            (root / "docs" / "nested" / "target" / "note.md").write_text(
                "a",
                encoding="utf-8",
            )

            paths = list(parsers.expand_paths(
                "docs",
                None,
                "target/*.md",
                True,
                root,
            ))

        self.assertEqual([path.name for path in paths], ["note.md"])

    def test_nonrecursive_glob_preserves_explicit_subpath(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs" / "sub").mkdir(parents=True)
            (root / "docs" / "sub" / "note.md").write_text("a", encoding="utf-8")

            paths = list(parsers.expand_paths(
                "docs",
                None,
                "sub/*.md",
                False,
                root,
            ))

        self.assertEqual([path.name for path in paths], ["note.md"])

    def test_recursive_glob_reaches_long_windows_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            long_dir = root / "docs" / ("long-segment-" + "x" * 180)
            logical_path = long_dir / "knowledge.md"
            reachable_path = (
                Path(f"\\\\?\\{logical_path}")
                if os.name == "nt"
                else logical_path
            )
            try:
                reachable_path.parent.mkdir(parents=True)
                reachable_path.write_text("knowledge", encoding="utf-8")

                paths = list(parsers.expand_paths(
                    "docs",
                    None,
                    "*.md",
                    True,
                    root,
                ))
            finally:
                if os.name == "nt":
                    shutil.rmtree(Path(f"\\\\?\\{root}"), ignore_errors=True)

        self.assertEqual([path.name for path in paths], ["knowledge.md"])
        self.assertNotIn("\\\\?\\", parsers.relpath(paths[0], root))
