"""Walker discovery tests: skip rules, depth/size guards, multi-extension.

The walker is the model-free filesystem substrate the corpus-admission cascade
consumes (`daecore.admission`). These tests pin its contract directly -- skip
dirs (including the new eval/ tests/ path-reject of knowledge-shaped fixtures),
oversize-CHANGELOG / empty-file guards, root-level files, and supported prose/data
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
    WALK_DEPTH_CAP,
    _iter_dir,
    _walk_root,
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

    paths = {candidate.rel_path for candidate in discover_candidates(tmp_path)[0]}

    assert paths == {
        f"docs/{name}/knowledge.md"
        for name in ambiguous
    }
    assert not (set(ambiguous) & DEFAULT_SKIP_DIRS)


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


def test_discovers_convention_safe_extensions_only(tmp_path):
    # Structured CSV/JSON are valid for declared sources, but automatic
    # convention discovery stays narrow so config files and datasets are not
    # swept into ordinary workspaces merely because the parser can read them.
    _seed(tmp_path, {
        "docs/a.md": "# md",
        "docs/b.txt": "plain text note",
        "docs/c.jsonl": '{"q": "a question"}\n',
        "docs/d.csv": "id,summary\n1,a useful record\n",
        "docs/e.json": '{"summary": "a useful record"}\n',
        "docs/f.ndjson": '{"q": "declared-only stream"}\n',
        "docs/g.py": "print('not indexable')",
    })
    paths = {c.rel_path for c in discover_candidates(tmp_path)[0]}
    assert {"docs/a.md", "docs/b.txt", "docs/c.jsonl"} <= paths
    assert {
        "docs/d.csv",
        "docs/e.json",
        "docs/f.ndjson",
        "docs/g.py",
    }.isdisjoint(paths)
    assert INDEXABLE_SUFFIXES == frozenset({".md", ".txt", ".jsonl"})


def test_walk_deduplicates_aliases_that_resolve_to_the_same_file(tmp_path, monkeypatch):
    """Directory junctions must not yield the same canonical candidate twice."""
    _seed(tmp_path, {"docs/note.md": "# one canonical document"})
    (tmp_path / "alias").mkdir()
    canonical = tmp_path / "docs" / "note.md"
    aliased = tmp_path / "alias" / ".." / "docs" / "note.md"

    def _aliased_walk(*_args, **_kwargs):
        yield canonical, 1
        yield aliased, 1

    monkeypatch.setattr("daecore.auto_init.walker._iter_dir", _aliased_walk)
    candidates = []
    _walk_root(
        root=tmp_path,
        repo_root=tmp_path,
        skip_dirs=DEFAULT_SKIP_DIRS,
        candidates=candidates,
        excluded=[],
        seen=set(),
    )

    assert [candidate.rel_path for candidate in candidates] == ["docs/note.md"]


def test_deep_alias_does_not_consume_shallow_directory_identity(tmp_path, monkeypatch):
    """A depth-rejected alias must not hide an in-cap canonical directory."""
    shallow = tmp_path / "docs"
    shallow.mkdir()
    (shallow / "note.md").write_text("# canonical", encoding="utf-8")
    deep = tmp_path
    for index in range(WALK_DEPTH_CAP + 1):
        deep = deep / f"deep-{index}"
        deep.mkdir()
    (deep / "note.md").write_text("# alias", encoding="utf-8")

    from daecore.auto_init import walker

    original_identity = walker._path_identity

    def _alias_identity(path: Path) -> str:
        if path in {shallow, deep}:
            return "shared-directory-identity"
        return original_identity(path)

    monkeypatch.setattr(walker, "_path_identity", _alias_identity)
    original_iterdir = Path.iterdir

    def _ordered_root_entries(path: Path):
        if path == tmp_path:
            return iter((shallow, tmp_path / "deep-0"))
        return original_iterdir(path)

    monkeypatch.setattr(Path, "iterdir", _ordered_root_entries)
    excluded = []
    walked = list(_iter_dir(tmp_path, tmp_path, frozenset(), excluded))

    assert shallow / "note.md" in {path for path, _depth in walked}
    assert any("exceeds cap" in item.reason for item in excluded)
