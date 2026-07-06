"""Walker discovery tests: skip rules, depth/size guards, multi-extension.

The walker is the model-free filesystem substrate the corpus-admission cascade
consumes (`daecore.admission`). These tests pin its contract directly -- skip
dirs (including the new eval/ tests/ path-reject of knowledge-shaped fixtures),
oversize-CHANGELOG / empty-file guards, root-level files, and the .md/.txt/.jsonl
extension allow-list. The legacy parser-shape inference / naming / emitter tests
were removed with that deleted code; this file preserves the still-live walker
contract.
"""
from __future__ import annotations

from pathlib import Path

from daecore.auto_init.walker import (
    DEFAULT_SKIP_DIRS,
    INDEXABLE_SUFFIXES,
    LARGE_CHANGELOG_BYTES,
    discover_candidates,
)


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
    cands, _ = discover_candidates(tmp_path)
    assert {c.rel_path for c in cands} == {"docs/a.md", "docs/b.md", "docs/sub/c.md"}


def test_skips_node_modules(tmp_path):
    _seed(tmp_path, {
        "docs/x.md": "# x",
        "node_modules/lodash/README.md": "# lodash",
    })
    cands, excluded = discover_candidates(tmp_path)
    paths = {c.rel_path for c in cands}
    assert "docs/x.md" in paths
    assert "node_modules/lodash/README.md" not in paths
    assert any("node_modules" in e.reason for e in excluded)


def test_skips_dot_git(tmp_path):
    _seed(tmp_path, {
        "docs/y.md": "# y",
        ".git/HOOKS.md": "should not appear",
    })
    cands, _ = discover_candidates(tmp_path)
    assert ".git/HOOKS.md" not in {c.rel_path for c in cands}
    assert ".git" in DEFAULT_SKIP_DIRS


def test_skips_eval_and_tests_dirs(tmp_path):
    # Knowledge-shaped fixtures under eval/ tests/ test/ are path-rejected at the
    # walker (the separation-probe blind-spot closure) -- they never reach the
    # admission embedding gate.
    _seed(tmp_path, {
        "docs/real.md": "# real",
        "eval/fixtures/lessons.md": "# fake lessons",
        "tests/data/decisions.md": "# fake decisions",
        "test/notes.md": "# fake notes",
    })
    cands, _ = discover_candidates(tmp_path)
    paths = {c.rel_path for c in cands}
    assert "docs/real.md" in paths
    assert not any(p.startswith(("eval/", "tests/", "test/")) for p in paths)
    for d in ("eval", "tests", "test", "fixtures", "templates"):
        assert d in DEFAULT_SKIP_DIRS
    # `archive` is intentionally NOT skipped: archived knowledge (compacted-out
    # logs, historical docs) is recallable temporal memory, gated per-content by
    # the admission cascade rather than dropped by a blunt dir-name skip.
    assert "archive" not in DEFAULT_SKIP_DIRS
    assert "_archive" not in DEFAULT_SKIP_DIRS


def test_excludes_oversize_changelog(tmp_path):
    _seed(tmp_path, {
        "CHANGELOG.md": "x" * (LARGE_CHANGELOG_BYTES + 1),
        "docs/notes.md": "# notes",
    })
    cands, excluded = discover_candidates(tmp_path)
    assert "CHANGELOG.md" not in {c.rel_path for c in cands}
    assert any("CHANGELOG" in e.reason for e in excluded)


def test_excludes_empty_files(tmp_path):
    _seed(tmp_path, {
        "docs/empty.md": "",
        "docs/full.md": "# content",
    })
    cands, _ = discover_candidates(tmp_path)
    assert {c.rel_path for c in cands} == {"docs/full.md"}


def test_keeps_root_level_md(tmp_path):
    _seed(tmp_path, {
        "README.md": "# r",
        "CONTRIBUTING.md": "# c",
    })
    paths = {c.rel_path for c in discover_candidates(tmp_path)[0]}
    assert "README.md" in paths
    assert "CONTRIBUTING.md" in paths


def test_discovers_txt_and_jsonl_extensions(tmp_path):
    # The walker is shape-agnostic: .md/.txt/.jsonl are all discoverable (the
    # admission data-dump sniff, not the walker, rejects a junk .jsonl).
    _seed(tmp_path, {
        "docs/a.md": "# md",
        "docs/b.txt": "plain text note",
        "docs/c.jsonl": '{"q": "a question"}\n',
        "docs/d.py": "print('not indexable')",
    })
    paths = {c.rel_path for c in discover_candidates(tmp_path)[0]}
    assert {"docs/a.md", "docs/b.txt", "docs/c.jsonl"} <= paths
    assert "docs/d.py" not in paths
    assert INDEXABLE_SUFFIXES == frozenset({".md", ".txt", ".jsonl"})
