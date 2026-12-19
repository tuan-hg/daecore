from __future__ import annotations

import subprocess
from unittest import mock

from daecore.config import packaged_default_ignore_patterns
from daecore.eligibility.discovery import DiscoveredFile, ExcludedPath, consider_discovered
from daecore.ignore_policy import WorkspaceIgnore


def _write(path, text="useful prose"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_single_file_policy_matches_supported_and_skipped_paths(tmp_path):
    document = tmp_path / "docs" / "guide.md"
    private = tmp_path / "eval" / "private" / "labels.md"
    dependency = tmp_path / "node_modules" / "pkg" / "readme.md"
    _write(tmp_path / ".git" / "HEAD", "ref: refs/heads/main\n")
    _write(tmp_path / ".gitignore", "eval/private/\n")
    _write(document)
    _write(private)
    _write(dependency)

    rules = WorkspaceIgnore(tmp_path, packaged_default_ignore_patterns())
    candidate = consider_discovered(tmp_path, document, ignore_rules=rules)
    assert isinstance(candidate, DiscoveredFile) and candidate.rel_path == "docs/guide.md"

    exclusion = consider_discovered(tmp_path, private, ignore_rules=rules)
    assert isinstance(exclusion, ExcludedPath)
    assert "ignore policy excludes directory 'eval/private'" in exclusion.reason

    exclusion = consider_discovered(tmp_path, dependency, ignore_rules=rules)
    assert isinstance(exclusion, ExcludedPath)
    assert "ignore policy" in exclusion.reason


def test_a_file_event_inside_a_linked_worktree_is_excluded(tmp_path):
    def git(*args):
        subprocess.run(['git', '-c', 'user.name=probe', '-c', 'user.email=probe@example.invalid', *args],
                       cwd=tmp_path, check=True, capture_output=True)

    _write(tmp_path / "docs" / "guide.md")
    git('init', '-q', '-b', 'main')
    git('add', '-A')
    git('commit', '-q', '-m', 'init')
    git('worktree', 'add', '-q', '-b', 'side', '.claude/worktrees/side')

    rules = WorkspaceIgnore(tmp_path, packaged_default_ignore_patterns())
    exclusion = consider_discovered(tmp_path, tmp_path / ".claude/worktrees/side/docs/guide.md", ignore_rules=rules)
    assert isinstance(exclusion, ExcludedPath)
    assert "ignore policy excludes directory '.claude/worktrees/side'" in exclusion.reason
    assert isinstance(consider_discovered(tmp_path, tmp_path / "docs" / "guide.md", ignore_rules=rules), DiscoveredFile)


def test_single_file_discovery_takes_the_same_formats_in_every_folder(tmp_path):
    root = tmp_path / "benchmarks"
    report = root / "results" / "finding.md"
    log = root / "results" / "finding.log"
    structured = root / "results" / "metrics.jsonl"
    for path in (report, log, structured):
        _write(path)

    rules = WorkspaceIgnore(root, packaged_default_ignore_patterns())
    assert isinstance(consider_discovered(root, report, ignore_rules=rules), DiscoveredFile)
    for path in (log, structured):
        exclusion = consider_discovered(root, path, ignore_rules=rules)
        assert isinstance(exclusion, ExcludedPath)
        assert "unsupported discovery suffix" in exclusion.reason


def test_checking_one_file_does_not_list_the_workspace(tmp_path):
    document = tmp_path / 'docs' / 'guide.md'
    _write(document)
    rules = WorkspaceIgnore(tmp_path)
    with mock.patch('os.scandir', side_effect=AssertionError('one file listed the workspace')):
        verdict = consider_discovered(tmp_path, document, ignore_rules=rules)
    assert isinstance(verdict, DiscoveredFile) and verdict.rel_path == 'docs/guide.md'
