"""Declared-source `files` semantics over shared filesystem traversal."""
from __future__ import annotations

import dataclasses
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

from daecore import filesystem_walk
from daecore.eligibility import survey_walk
from daecore.filesystem_walk import (
    TraversalIssue,
    TraversalReport,
    TraversalResult,
    WalkOutcome,
)
from tests._helpers.lanes import declared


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
                survey_walk,
                "walk_shared",
                return_value=(WalkOutcome(TraversalResult(files=(), report=report)),),
            ), self.assertRaisesRegex(ValueError, "outside"):
                declared(repo, "docs", "*")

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
                declared(repo, "docs", "*.md")

    def test_anchored_files_lines_prune_folders_that_cannot_match(self):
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
                paths = declared(root, ".", "/projects/*/docs/*.md")

        self.assertEqual(paths, ["projects/app/docs/guide.md"])

    def test_a_double_star_line_matches_zero_or_more_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a" / "sub").mkdir(parents=True)
            (root / "a" / "top.md").write_text("a", encoding="utf-8")
            (root / "a" / "sub" / "nested.md").write_text("a", encoding="utf-8")
            (root / "outside.md").write_text("a", encoding="utf-8")

            paths = declared(root, ".", "/a/**/*.md")

        self.assertEqual(paths, ["a/sub/nested.md", "a/top.md"])

    def test_a_line_with_a_slash_is_anchored_to_the_source_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs" / "sub").mkdir(parents=True)
            (root / "docs" / "nested" / "sub").mkdir(parents=True)
            (root / "docs" / "sub" / "note.md").write_text("a", encoding="utf-8")
            (root / "docs" / "nested" / "sub" / "deep.md").write_text("a", encoding="utf-8")

            anchored = declared(root, "docs", "sub/*.md")
            anywhere = declared(root, "docs", "**/sub/*.md")

        self.assertEqual(anchored, ["docs/sub/note.md"])
        self.assertEqual(anywhere, ["docs/nested/sub/deep.md", "docs/sub/note.md"])

    def test_files_lines_reach_long_windows_paths(self):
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

                paths = declared(root, "docs", "*.md")
            finally:
                if os.name == "nt":
                    shutil.rmtree(Path(f"\\\\?\\{root}"), ignore_errors=True)

        self.assertEqual(paths, [f"docs/{long_dir.name}/knowledge.md"])


def _write(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('# Note\n', encoding='utf-8')
    return path


def test_a_folder_source_takes_what_its_files_lines_match(tmp_path):
    for rel in ('a.md', 'b.txt', 'drafts/c.md', 'deep/d.md', 'deep/drafts/e.md'):
        _write(tmp_path / 'docs' / rel)
    # `drafts/**` holds a slash, so it is anchored to the source folder.
    assert declared(tmp_path, 'docs', '*.md', '!drafts/**') == [
        'docs/a.md', 'docs/deep/d.md', 'docs/deep/drafts/e.md',
    ]


def test_a_matched_folder_takes_everything_inside_it(tmp_path):
    for rel in ('notes/keep.md', 'notes/drafts/x.md', 'notes/y.md'):
        _write(tmp_path / 'docs' / rel)
    # As in git, a `!` line cannot drop a path inside a folder that is taken...
    assert declared(tmp_path, 'docs', 'notes/', '!notes/keep.md') == [
        'docs/notes/drafts/x.md', 'docs/notes/keep.md', 'docs/notes/y.md',
    ]
    # ...so take the folder's contents and drop the exceptions.
    assert declared(tmp_path, 'docs', 'notes/*', '!notes/drafts/', '!notes/keep.md') == [
        'docs/notes/y.md',
    ]


def test_a_folder_needs_files_and_a_file_takes_none(tmp_path):
    _write(tmp_path / 'docs' / 'a.md')
    with pytest.raises(ValueError, match='is a folder; list the files'):
        declared(tmp_path, 'docs')
    with pytest.raises(ValueError, match='is a file'):
        declared(tmp_path, 'docs/a.md', '*')
    assert declared(tmp_path, 'docs/a.md') == ['docs/a.md']


def test_an_anchored_source_never_enters_folders_it_cannot_reach(tmp_path, monkeypatch):
    _write(tmp_path / 'docs' / 'top.md')
    _write(tmp_path / 'docs' / 'sub' / 'deeper' / 'x.md')
    _write(tmp_path / 'docs' / 'page.md' / 'inside.txt')
    asked: dict[str, bool] = {}
    walk = survey_walk.walk_shared

    def recording_walk(root, rules, **options):
        rules = [dataclasses.replace(item, should_descend=lambda folder, descend=item.should_descend: asked.setdefault(
            folder, descend(folder))) for item in rules]
        return walk(root, rules, **options)

    monkeypatch.setattr(survey_walk, 'walk_shared', recording_walk)
    # A folder the line matches is entered and taken whole, as in git.
    assert declared(tmp_path, 'docs', '/*.md') == ['docs/page.md/inside.txt', 'docs/top.md']
    assert asked == {'page.md': True, 'sub': False}


@pytest.mark.parametrize('ignore_case', [True, False])
def test_files_lines_follow_the_workspace_case_rule(tmp_path, ignore_case):
    root = tmp_path / ('folds' if ignore_case else 'keeps')
    (root / '.git').mkdir(parents=True)
    (root / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    flag = 'true' if ignore_case else 'false'
    (root / '.git' / 'config').write_text(f'[core]\n\tignorecase = {flag}\n', encoding='utf-8')
    _write(root / 'docs' / 'UPPER.MD')
    assert declared(root, 'docs', '*.md') == (['docs/UPPER.MD'] if ignore_case else [])
