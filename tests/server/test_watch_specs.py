"""Unit tests for the shared watch-spec derivation.

``daecore.retrieval.watch_specs.derive_watch_specs`` is the single source of
truth both the daemon file-watcher and the index build derive watch targets
from, so the two can never disagree about which directories back a source.

These tests pin the pure derivation directly (file / dir / path_glob rules,
prefix extraction, ``**``/recursive semantics, recursive-wins fold, and
multi-workspace spanning) and prove the daemon watcher's ``_resolve_watch_specs``
agrees with a direct ``derive_watch_specs`` call on a mixed fixture -- i.e. the
impure shell composes the pure core without re-deriving a divergent copy.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.retrieval.watch_specs import derive_watch_specs


def _src(*, path=None, path_glob=None, recursive=False):
    return SimpleNamespace(path=path, path_glob=path_glob, recursive=recursive)


def _cfg(repo_root, sources):
    return SimpleNamespace(repo_root=Path(repo_root), sources=tuple(sources))


# ---------------------------------------------------------------------------
# path_glob derivation: prefix extraction + recursion
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "glob, src_recursive, rel_base, recursive",
    [
        # Empty literal prefix (glob starts with a wildcard) -> repo root base.
        ("*.md", False, "", False),
        ("**/*.md", False, "", True),
        # Wildcard-set membership: '?' and '[' truncate the prefix, not only '*'.
        ("notes?.md", False, "notes", False),
        ("data[0-9].md", False, "data", False),
        # Single-star glob is non-recursive UNLESS the source declares recursive.
        ("logs/*.md", True, "logs", True),
    ],
)
def test_derive_path_glob_prefix_and_recursion(
    tmp_path, glob, src_recursive, rel_base, recursive
):
    cfg = _cfg(tmp_path, [_src(path_glob=glob, recursive=src_recursive)])
    specs = derive_watch_specs([cfg])
    expected_base = (tmp_path / rel_base).resolve() if rel_base else tmp_path.resolve()
    assert specs == [(expected_base, recursive)]


def test_derive_file_source_watches_parent_non_recursive(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "x.md").write_text("x", encoding="utf-8")
    cfg = _cfg(tmp_path, [_src(path="docs/x.md")])
    assert derive_watch_specs([cfg]) == [(docs.resolve(), False)]


def test_derive_dir_source_honors_recursive_flag_and_folds_duplicates(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    # Two sources targeting the same dir: recursive wins over non-recursive,
    # and the directory is emitted exactly once.
    cfg = _cfg(
        tmp_path,
        [_src(path="docs", recursive=False), _src(path="docs", recursive=True)],
    )
    assert derive_watch_specs([cfg]) == [(docs.resolve(), True)]


def test_derive_spans_every_config_repo_root(tmp_path):
    (tmp_path / "a" / "docs").mkdir(parents=True)
    (tmp_path / "b" / "docs").mkdir(parents=True)
    cfg_a = _cfg(tmp_path / "a", [_src(path="docs", recursive=True)])
    cfg_b = _cfg(tmp_path / "b", [_src(path="docs", recursive=True)])
    specs = derive_watch_specs([cfg_a, cfg_b])
    assert sorted(specs) == sorted(
        [
            ((tmp_path / "a" / "docs").resolve(), True),
            ((tmp_path / "b" / "docs").resolve(), True),
        ]
    )


def test_derive_does_not_filter_absent_path_glob_base(tmp_path):
    # A path_glob base that does not exist on disk is still returned -- the
    # existence filter is the watcher's job, not the pure derivation's.
    cfg = _cfg(tmp_path, [_src(path_glob="ghost/*.md")])
    assert derive_watch_specs([cfg]) == [((tmp_path / "ghost").resolve(), False)]


def test_derive_emits_both_path_and_path_glob_for_one_source(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (tmp_path / "logs").mkdir()
    # path and path_glob are independent arms; a source declaring both yields
    # both specs, each with its own recursion (dir non-recursive here; the glob
    # recursive via its own ``**``).
    cfg = _cfg(tmp_path, [_src(path="docs", recursive=False, path_glob="logs/**/*.md")])
    assert sorted(derive_watch_specs([cfg])) == sorted(
        [(docs.resolve(), False), ((tmp_path / "logs").resolve(), True)]
    )


# ---------------------------------------------------------------------------
# Agreement: the daemon watcher composes the shared derivation
# ---------------------------------------------------------------------------

def test_watcher_resolve_agrees_with_direct_derivation(tmp_path, monkeypatch):
    """``_resolve_watch_specs`` == existence-filtered ``derive_watch_specs``.

    With no registered workspaces and no consented native-memory sources, the
    daemon watcher's impure shell must produce exactly the derivation's output
    after dropping paths that do not exist. A revert of ``_resolve_watch_specs``
    to an inlined copy that diverges (e.g. loses the path_glob arm or the
    repo-root base) breaks this differential check.
    """
    import daecore.server.watcher as watcher

    # Neutralise the impure inputs: no registry, no native-memory sources, and
    # never touch the real home directory.
    monkeypatch.setattr(watcher, "_workspace_config_map", lambda: {})
    monkeypatch.setattr(watcher, "_consented_native_memory_sources", lambda _cfg: [])

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "lessons.md").write_text("# lessons", encoding="utf-8")
    (tmp_path / "notes").mkdir()

    cfg = SimpleNamespace(
        repo_root=tmp_path,
        sources=(
            _src(path="docs/lessons.md"),            # file -> parent, non-recursive
            _src(path="docs", recursive=True),       # dir  -> recursive
            _src(path_glob="notes/**/*.md"),         # glob -> notes, recursive
            _src(path_glob="ghost/*.md"),            # glob base absent -> filtered out
        ),
        live_reindex=SimpleNamespace(enabled=True),
    )

    resolved = watcher._resolve_watch_specs(cfg)
    expected = [(d, r) for d, r in derive_watch_specs([cfg]) if d.exists()]

    assert sorted(resolved) == sorted(expected)
    # The absent path_glob base must not survive the existence filter, and the
    # existing docs dir must (recursive, folded with the file-source parent).
    resolved_dirs = {d for d, _r in resolved}
    assert (tmp_path / "ghost").resolve() not in resolved_dirs
    assert docs.resolve() in resolved_dirs
