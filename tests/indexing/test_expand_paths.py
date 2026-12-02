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

from daecore import eligibility, filesystem_walk
from daecore.filesystem_walk import (
    TraversalIssue,
    TraversalReport,
    TraversalResult,
    WalkOutcome,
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
                eligibility,
                "walk_shared",
                return_value=(WalkOutcome(TraversalResult(files=(), report=report)),),
            ), self.assertRaisesRegex(ValueError, "outside"):
                list(eligibility.expand_paths("docs", ("*",), repo))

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
                list(eligibility.expand_paths("docs", ("*.md",), repo))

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
                paths = list(eligibility.expand_paths(".", ("/projects/*/docs/*.md",), root))

        self.assertEqual([path.name for path in paths], ["guide.md"])

    def test_a_double_star_line_matches_zero_or_more_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a" / "sub").mkdir(parents=True)
            (root / "a" / "top.md").write_text("a", encoding="utf-8")
            (root / "a" / "sub" / "nested.md").write_text("a", encoding="utf-8")
            (root / "outside.md").write_text("a", encoding="utf-8")

            paths = list(eligibility.expand_paths(".", ("/a/**/*.md",), root))

        self.assertEqual(sorted(path.name for path in paths), ["nested.md", "top.md"])

    def test_a_line_with_a_slash_is_anchored_to_the_source_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs" / "sub").mkdir(parents=True)
            (root / "docs" / "nested" / "sub").mkdir(parents=True)
            (root / "docs" / "sub" / "note.md").write_text("a", encoding="utf-8")
            (root / "docs" / "nested" / "sub" / "deep.md").write_text("a", encoding="utf-8")

            anchored = eligibility.expand_paths("docs", ("sub/*.md",), root)
            anywhere = eligibility.expand_paths("docs", ("**/sub/*.md",), root)

        self.assertEqual([path.name for path in anchored], ["note.md"])
        self.assertEqual(sorted(path.name for path in anywhere), ["deep.md", "note.md"])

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

                paths = list(eligibility.expand_paths("docs", ("*.md",), root))
            finally:
                if os.name == "nt":
                    shutil.rmtree(Path(f"\\\\?\\{root}"), ignore_errors=True)

        self.assertEqual([path.name for path in paths], ["knowledge.md"])
        from daecore.retrieval.build.source import normalize_source_path

        self.assertNotIn("\\\\?\\", normalize_source_path(paths[0], root))


def _write(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('# Note\n', encoding='utf-8')
    return path


def _taken(root: Path, path: str, *files: str) -> list[str]:
    return [p.relative_to(root).as_posix() for p in eligibility.expand_paths(path, files, root)]


def test_a_folder_source_takes_what_its_files_lines_match(tmp_path):
    for rel in ('a.md', 'b.txt', 'drafts/c.md', 'deep/d.md', 'deep/drafts/e.md'):
        _write(tmp_path / 'docs' / rel)
    # `drafts/**` holds a slash, so it is anchored to the source folder.
    assert _taken(tmp_path, 'docs', '*.md', '!drafts/**') == [
        'docs/a.md', 'docs/deep/d.md', 'docs/deep/drafts/e.md',
    ]


def test_a_matched_folder_takes_everything_inside_it(tmp_path):
    for rel in ('notes/keep.md', 'notes/drafts/x.md', 'notes/y.md'):
        _write(tmp_path / 'docs' / rel)
    # As in git, a `!` line cannot drop a path inside a folder that is taken...
    assert _taken(tmp_path, 'docs', 'notes/', '!notes/keep.md') == [
        'docs/notes/drafts/x.md', 'docs/notes/keep.md', 'docs/notes/y.md',
    ]
    # ...so take the folder's contents and drop the exceptions.
    assert _taken(tmp_path, 'docs', 'notes/*', '!notes/drafts/', '!notes/keep.md') == [
        'docs/notes/y.md',
    ]


def test_a_folder_needs_files_and_a_file_takes_none(tmp_path):
    note = _write(tmp_path / 'docs' / 'a.md')
    with pytest.raises(ValueError, match='is a folder; list the files'):
        eligibility.expand_paths('docs', (), tmp_path)
    with pytest.raises(ValueError, match='is a file'):
        eligibility.expand_paths('docs/a.md', ('*',), tmp_path)
    assert eligibility.expand_paths('docs/a.md', (), tmp_path) == [note]


def test_an_anchored_source_never_enters_folders_it_cannot_reach(tmp_path, monkeypatch):
    _write(tmp_path / 'docs' / 'top.md')
    _write(tmp_path / 'docs' / 'sub' / 'deeper' / 'x.md')
    _write(tmp_path / 'docs' / 'page.md' / 'inside.txt')
    asked: dict[str, bool] = {}
    walk = eligibility.walk_shared

    def recording_walk(root, rules, **options):
        rules = [dataclasses.replace(item, should_descend=lambda folder, descend=item.should_descend: asked.setdefault(
            folder, descend(folder))) for item in rules]
        return walk(root, rules, **options)

    monkeypatch.setattr(eligibility, 'walk_shared', recording_walk)
    # A folder the line matches is entered and taken whole, as in git.
    assert _taken(tmp_path, 'docs', '/*.md') == ['docs/page.md/inside.txt', 'docs/top.md']
    assert asked == {'page.md': True, 'sub': False}


@pytest.mark.parametrize('ignore_case', [True, False])
def test_files_lines_follow_the_workspace_case_rule(tmp_path, ignore_case):
    root = tmp_path / ('folds' if ignore_case else 'keeps')
    (root / '.git').mkdir(parents=True)
    (root / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    flag = 'true' if ignore_case else 'false'
    (root / '.git' / 'config').write_text(f'[core]\n\tignorecase = {flag}\n', encoding='utf-8')
    _write(root / 'docs' / 'UPPER.MD')
    assert _taken(root, 'docs', '*.md') == (['docs/UPPER.MD'] if ignore_case else [])
