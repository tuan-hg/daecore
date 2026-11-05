"""Walker discovery tests: skip rules, depth/size guards, multi-extension.

The walker is the model-free filesystem substrate the corpus-admission cascade
consumes (`daecore.admission`). These tests pin its contract directly -- skip
dirs, repository ignore files, oversize-CHANGELOG / empty-file guards,
root-level files, and the supported prose/data extension allow-list. The legacy
parser-shape inference / naming / emitter tests were removed with that deleted
code; this file preserves the still-live walker contract.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from daecore.admission.discovery import (
    DEFAULT_NOISE_IGNORE_PATTERNS,
    INTRINSIC_SKIP_DIRS,
    LARGE_CHANGELOG_BYTES,
    discover_candidates_with_report,
)
from daecore.ignore_policy import WorkspaceIgnore


def _seed(root: Path, layout: dict[str, str]) -> None:
    for rel, body in layout.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")


def test_finds_md_files_under_docs(tmp_path):
    _seed(tmp_path, {
        "docs/a.md": "# A",
        "docs/b.md": "# B",
        "docs/sub/c.md": "# C",
    })
    cands, _, _report = discover_candidates_with_report(tmp_path)
    assert {c.rel_path for c in cands} == {"docs/a.md", "docs/b.md", "docs/sub/c.md"}


def test_skips_node_modules(tmp_path):
    _seed(tmp_path, {
        "docs/x.md": "# x",
        "node_modules/lodash/README.md": "# lodash",
    })
    cands, excluded, _report = discover_candidates_with_report(tmp_path)
    paths = {c.rel_path for c in cands}
    assert "docs/x.md" in paths
    assert "node_modules/lodash/README.md" not in paths
    assert any(
        e.rel_path == "node_modules" and "ignore policy" in e.reason
        for e in excluded
    )


def test_skips_dot_git(tmp_path):
    _seed(tmp_path, {
        "docs/y.md": "# y",
        ".git/HOOKS.md": "should not appear",
    })
    cands, _, _report = discover_candidates_with_report(tmp_path)
    assert ".git/HOOKS.md" not in {c.rel_path for c in cands}
    assert ".git" in INTRINSIC_SKIP_DIRS


def test_evaluation_folders_are_discovered_like_any_other_folder(tmp_path):
    # A folder name carries no meaning: documents under evaluation folders are
    # found unless an ignore file or pattern excludes them. Plain text, logs and
    # raw records stay outside automatic discovery by format, and test fixtures
    # by the shipped defaults.
    _seed(tmp_path, {
        "docs/real.md": "# real",
        "docs/private/guide.md": "# private deployment guide",
        "logs/runtime.log": "ordinary runtime noise",
        "eval/results/run/report.md": "# measured verdict",
        "eval/results/run/analysis.rst": "Analysis\n========\n\nMeasured result.",
        "eval/results/run/notes.mdx": "# Notes\n\nMeasured result.",
        "eval/results/run/timing.log": "benchmark completed in 2.4 seconds",
        "eval/research/notes.txt": "candidate mechanism and observations",
        "eval/results/run/raw.jsonl": '{"private": "record"}\n',
        "eval/_Private_Runs/labels.md": "# private labels",
        "eval/corpus/source.md": "# copied source",
        "eval/fixtures/lessons.md": "# fake lessons",
        "tests/data/decisions.md": "# fake decisions",
        "test/notes.md": "# fake notes",
    })
    cands, _excluded, traversal = discover_candidates_with_report(tmp_path)
    paths = {c.rel_path for c in cands}
    assert {
        "docs/real.md",
        "docs/private/guide.md",
        "eval/results/run/report.md",
        "eval/results/run/analysis.rst",
        "eval/results/run/notes.mdx",
        "eval/_Private_Runs/labels.md",
        "eval/corpus/source.md",
    } <= paths
    assert {
        "eval/results/run/raw.jsonl",
        "eval/results/run/timing.log",
        "eval/research/notes.txt",
        "logs/runtime.log",
        "eval/fixtures/lessons.md",
        "tests/data/decisions.md",
        "test/notes.md",
    }.isdisjoint(paths)
    assert traversal.complete is True


def test_a_repository_gitignore_keeps_its_folders_out_of_discovery(tmp_path):
    _seed(tmp_path, {
        ".git/HEAD": "ref: refs/heads/main\n",
        ".gitignore": "eval/private/\n",
        "eval/private/labels.md": "# private labels",
        "eval/results/report.md": "# measured verdict",
    })
    cands, excluded, _traversal = discover_candidates_with_report(tmp_path)
    assert {c.rel_path for c in cands} == {"eval/results/report.md"}
    assert any(
        e.rel_path == "eval/private" and "ignore policy" in e.reason
        for e in excluded
    )


def test_the_shipped_defaults_leave_evaluation_folders_alone():
    assert "eval" not in INTRINSIC_SKIP_DIRS
    assert "eval/" not in DEFAULT_NOISE_IGNORE_PATTERNS
    for d in ("tests", "test", "fixtures", "templates"):
        assert f"{d}/" in DEFAULT_NOISE_IGNORE_PATTERNS
    # `archive` is intentionally NOT skipped: archived knowledge (compacted-out
    # logs, historical docs) is recallable temporal memory, gated per-content by
    # the admission cascade rather than dropped by a blunt dir-name skip.
    assert "archive/" not in DEFAULT_NOISE_IGNORE_PATTERNS
    assert "_archive/" not in DEFAULT_NOISE_IGNORE_PATTERNS


def test_generic_content_directory_names_are_not_globally_pruned(tmp_path):
    """A build-tool convention is not proof that every same-named tree is output."""
    ambiguous = ("coverage", "_build", "Pods", "lcov-report")
    _seed(
        tmp_path,
        {
            f"docs/{name}/knowledge.md": f"# Human-authored {name} guidance"
            for name in ambiguous
        },
    )

    paths = {candidate.rel_path for candidate in discover_candidates_with_report(tmp_path)[0]}

    assert paths == {
        f"docs/{name}/knowledge.md"
        for name in ambiguous
    }
    assert not (set(ambiguous) & INTRINSIC_SKIP_DIRS)
    assert not ({f"{name}/" for name in ambiguous} & set(DEFAULT_NOISE_IGNORE_PATTERNS))


def test_excludes_oversize_changelog(tmp_path):
    _seed(tmp_path, {
        "CHANGELOG.md": "x" * (LARGE_CHANGELOG_BYTES + 1),
        "docs/notes.md": "# notes",
    })
    cands, excluded, _report = discover_candidates_with_report(tmp_path)
    assert "CHANGELOG.md" not in {c.rel_path for c in cands}
    assert any("CHANGELOG" in e.reason for e in excluded)


def test_excludes_empty_files(tmp_path):
    _seed(tmp_path, {
        "docs/empty.md": "",
        "docs/full.md": "# content",
    })
    cands, _, _report = discover_candidates_with_report(tmp_path)
    assert {c.rel_path for c in cands} == {"docs/full.md"}


def test_keeps_root_level_md(tmp_path):
    _seed(tmp_path, {
        "README.md": "# r",
        "CONTRIBUTING.md": "# c",
    })
    paths = {c.rel_path for c in discover_candidates_with_report(tmp_path)[0]}
    assert "README.md" in paths
    assert "CONTRIBUTING.md" in paths


def test_discovers_convention_safe_extensions_only(tmp_path):
    # Plain text and structured records are valid for declared sources, but
    # automatic convention discovery stays narrow so bulk text, config files
    # and datasets are not swept into ordinary workspaces merely because the
    # parser can read them.
    _seed(tmp_path, {
        "docs/a.md": "# md",
        "docs/b.txt": "plain text note",
        "docs/h.rst": "Guide\n=====\n\nA reStructuredText guide.",
        "docs/c.jsonl": '{"q": "a question"}\n',
        "docs/d.csv": "id,summary\n1,a useful record\n",
        "docs/e.json": '{"summary": "a useful record"}\n',
        "docs/f.ndjson": '{"q": "declared-only stream"}\n',
        "docs/g.py": "print('not indexable')",
    })
    paths = {c.rel_path for c in discover_candidates_with_report(tmp_path)[0]}
    assert {"docs/a.md", "docs/h.rst"} == paths
    assert {
        "docs/b.txt",
        "docs/c.jsonl",
        "docs/d.csv",
        "docs/e.json",
        "docs/f.ndjson",
        "docs/g.py",
    }.isdisjoint(paths)


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ['git', '-c', 'user.name=probe', '-c', 'user.email=probe@example.invalid',
         '-c', 'protocol.file.allow=always', *args],
        cwd=cwd, check=True, capture_output=True,
    )


def _repository(root: Path) -> Path:
    _seed(root, {'docs/decision.md': '# Decision'})
    _git(root, 'init', '-q', '-b', 'main')
    _git(root, 'add', '-A')
    _git(root, 'commit', '-q', '-m', 'init')
    return root


def _discovered(root: Path, patterns: tuple[str, ...] = ()) -> set[str]:
    candidates, _, _report = discover_candidates_with_report(root, ignore_rules=WorkspaceIgnore(root, patterns))
    return {candidate.rel_path for candidate in candidates}


def test_a_linked_worktree_inside_the_workspace_is_not_discovered(tmp_path):
    root = _repository(tmp_path / 'repo')
    (root / '.claude' / 'worktrees').mkdir(parents=True)
    _git(root, 'worktree', 'add', '-q', '-b', 'side', '.claude/worktrees/side')

    assert _discovered(root) == {'docs/decision.md'}
    # A separate source boundary, like `.git`: no rule brings it back.
    assert _discovered(root, ('!.claude/worktrees/side/',)) == {'docs/decision.md'}


def test_a_linked_worktree_is_skipped_without_reading_its_commondir(tmp_path):
    root = _repository(tmp_path / 'repo')
    _git(root, 'worktree', 'add', '-q', '-b', 'side', 'side')
    (root / '.git' / 'worktrees' / 'side' / 'commondir').write_bytes(b'\xff\xfe')

    assert _discovered(root) == {'docs/decision.md'}


def test_a_submodule_and_a_nested_repository_are_still_discovered(tmp_path):
    library = _repository(tmp_path / 'library')
    root = _repository(tmp_path / 'repo')
    _git(root, 'submodule', 'add', '-q', str(library), 'vendor/library')
    _repository(root / 'nested')

    assert _discovered(root) == {
        'docs/decision.md', 'vendor/library/docs/decision.md', 'nested/docs/decision.md',
    }


def test_a_malformed_git_file_does_not_stop_discovery(tmp_path):
    root = _repository(tmp_path / 'repo')
    _seed(root, {'odd/guide.md': '# Guide'})
    (root / 'odd' / '.git').write_bytes(b'gitdir: \xff\n')

    assert _discovered(root) == {'docs/decision.md', 'odd/guide.md'}


def test_a_workspace_that_is_itself_a_linked_worktree_is_discovered(tmp_path):
    root = _repository(tmp_path / 'repo')
    worktree = tmp_path / 'side'
    _git(root, 'worktree', 'add', '-q', '-b', 'side', str(worktree))

    assert _discovered(worktree) == {'docs/decision.md'}
