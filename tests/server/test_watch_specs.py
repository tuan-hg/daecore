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

from contextlib import nullcontext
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
    monkeypatch.setattr(watcher, "_consented_native_memory_routes", lambda _cfg: [])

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


def test_native_event_matching_uses_ledger_routes_not_full_discovery(
    tmp_path,
    monkeypatch,
):
    import daecore.server.watcher as watcher

    source = SimpleNamespace(path=tmp_path / 'native', kind='codex')
    source.path.mkdir()
    monkeypatch.setattr(
        watcher,
        '_consented_native_memory_routes',
        lambda _config: [source],
    )
    monkeypatch.setattr(
        watcher,
        '_consented_native_memory_sources',
        lambda _config: pytest.fail(
            'hot event routing must not run recursive source discovery',
        ),
    )

    matched = watcher._matching_native_memory_source(
        SimpleNamespace(),
        source.path / 'raw_memories.md',
    )

    assert matched is source


def test_debounced_native_event_refreshes_only_the_matched_route(
    tmp_path,
    monkeypatch,
):
    import daecore.server.watcher as watcher
    from daecore.memory import native_import

    path = tmp_path / 'native' / 'raw_memories.md'
    path.parent.mkdir()
    path.write_text('new memory', encoding='utf-8')
    route = SimpleNamespace(path=path.parent, kind='codex', files=())
    refreshed = SimpleNamespace(path=path.parent, kind='codex', files=(path,))
    applied = []

    monkeypatch.setattr(
        'daecore.daemon.maintenance.quiescence.background_mutation_unit',
        lambda *_args, **_kwargs: nullcontext(True),
    )
    monkeypatch.setattr(watcher, '_get_config', lambda: SimpleNamespace())
    monkeypatch.setattr(
        watcher,
        '_matching_native_memory_source',
        lambda _config, _path: route,
    )
    monkeypatch.setattr(
        native_import,
        'refresh_native_memory_source',
        lambda source: refreshed if source is route else pytest.fail('wrong route'),
    )
    monkeypatch.setattr(
        watcher,
        '_apply_native_memory_event',
        lambda event_path, source: applied.append((event_path, source)),
    )
    monkeypatch.setattr(
        watcher,
        '_apply_delta_event',
        lambda _path: pytest.fail('native event must not enter corpus routing'),
    )

    watcher._apply_watched_event(path)

    assert applied == [(path, refreshed)]


def test_startup_mtime_sweep_covers_every_watched_workspace(
    tmp_path, monkeypatch,
):
    """The boot-race replay must span the same configs as the watcher."""
    import daecore.server.watcher as watcher
    from daecore.retrieval import indexer

    shared = tmp_path / "shared.md"
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    cfg_a = SimpleNamespace(repo_root=tmp_path / "a")
    cfg_b = SimpleNamespace(repo_root=tmp_path / "b")
    daemon_cfg = SimpleNamespace(repo_root=tmp_path / "daemon")
    seen = []

    monkeypatch.setattr(
        watcher,
        "_workspace_config_map",
        lambda: {"ws-a": cfg_a, "ws-b": cfg_b},
    )

    def _modified(config):
        seen.append(config)
        if config is cfg_a:
            return [first, shared]
        if config is cfg_b:
            return [second, shared]
        raise AssertionError("the daemon config is not a workspace source config")

    monkeypatch.setattr(indexer, "files_modified_since_indexed", _modified)

    assert watcher._startup_modified_files(daemon_cfg) == [
        first.resolve(),
        second.resolve(),
        shared.resolve(),
    ]
    assert seen == [cfg_a, cfg_b]
