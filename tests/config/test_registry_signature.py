"""`registry_signature` must fold each workspace's full `index_signature()`.

`registry.signature()` hashes only membership
(workspace_id::root::git_remote::sources_origin). If the global-mode staleness
check folds only that + embedder + SCHEMA_VERSION, then editing a
registered workspace's `[[sources]]`/`parser`/`[induce]` no longer invalidates
the shared index -> silent stale-serve. These tests pin that an N=1 (and N=2)
workspace's resolved indexing config flows into `registry_signature`.

No index is built here: only `load_config` is called and `.registry_signature`
is compared, so the suite is ONNX-free and never touches a live index.db.
"""
from __future__ import annotations

from pathlib import Path

from daecore.config import load_config
from daecore.workspace.registry import WorkspaceEntry, register_workspace

_WS_DOC = "# Heading\n\nLesson body text for the workspace corpus.\n"


def _write_workspace(root: Path, *, sources_toml: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "daecore.toml").write_text(
        "schema_version = 1\n\n" + sources_toml,
        encoding="utf-8",
    )
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "lessons.md").write_text(_WS_DOC, encoding="utf-8")


def _register(wsid: str, root: Path) -> None:
    register_workspace(
        WorkspaceEntry(
            workspace_id=wsid,
            display_name=wsid,
            root_path=str(root),
            sources_origin="toml",
            added_at="2026-06-20T00:00:00Z",
        )
    )


_SOURCES_BASE = (
    '[[sources]]\nname = "docs"\npath = "docs"\nrecursive = true\nglob = "*.md"\n'
)


def _sig(home: Path) -> str:
    """Resolve a global-mode config and return its registry_signature.

    A standalone repo dir (no daecore.toml of its own) drives load_config; the
    presence of the registry under DAECORE_HOME flips is_global on.
    """
    cfg = load_config(repo_root=home / "_caller_repo")
    assert cfg.is_global is True, "registry under DAECORE_HOME must flip is_global"
    assert cfg.registry_signature is not None
    return cfg.registry_signature


def test_editing_workspace_sources_changes_signature(_isolate_config_env):
    home = _isolate_config_env
    ws = home / "ws_a"
    _write_workspace(ws, sources_toml=_SOURCES_BASE)
    _register("ws_a", ws)
    before = _sig(home)

    # Edit the workspace's [[sources]] (add a second source) -> the resolved
    # index_signature() payload changes, so registry_signature MUST change.
    _write_workspace(
        ws,
        sources_toml=_SOURCES_BASE
        + '\n[[sources]]\nname = "notes"\npath = "docs"\nrecursive = true\nglob = "*.txt"\n',
    )
    after = _sig(home)
    assert before != after, "editing [[sources]] must invalidate registry_signature"


def test_editing_workspace_overrides_changes_signature(_isolate_config_env):
    # `parser` is internal/fixed (always "auto"), so it can't drive the
    # signature. `[[overrides]]` IS hashed by index_signature() but is NOT part
    # of registry membership -> a clean prove of the resolved-config fold.
    home = _isolate_config_env
    ws = home / "ws_a"
    _write_workspace(ws, sources_toml=_SOURCES_BASE)
    _register("ws_a", ws)
    before = _sig(home)

    _write_workspace(
        ws,
        sources_toml=_SOURCES_BASE
        + '\n[[overrides]]\npath_glob = "docs/*.md"\nauthority = "canonical"\n',
    )
    after = _sig(home)
    assert before != after, "changing [[overrides]] must invalidate registry_signature"


def test_editing_workspace_induce_changes_signature(_isolate_config_env):
    home = _isolate_config_env
    ws = home / "ws_a"
    _write_workspace(ws, sources_toml=_SOURCES_BASE)
    _register("ws_a", ws)
    before = _sig(home)

    _write_workspace(
        ws,
        sources_toml=_SOURCES_BASE + '\n[induce]\nenabled = true\nconfidence_threshold = 0.9\n',
    )
    after = _sig(home)
    assert before != after, "changing [induce] must invalidate registry_signature"


def test_membership_only_change_changes_signature(_isolate_config_env):
    home = _isolate_config_env
    ws_a = home / "ws_a"
    _write_workspace(ws_a, sources_toml=_SOURCES_BASE)
    _register("ws_a", ws_a)
    before = _sig(home)

    ws_b = home / "ws_b"
    _write_workspace(ws_b, sources_toml=_SOURCES_BASE)
    _register("ws_b", ws_b)
    after = _sig(home)
    assert before != after, "adding a workspace must invalidate registry_signature"


def test_per_workspace_fold_not_just_membership(_isolate_config_env):
    home = _isolate_config_env
    ws_a = home / "ws_a"
    ws_b = home / "ws_b"
    _write_workspace(ws_a, sources_toml=_SOURCES_BASE)
    _write_workspace(ws_b, sources_toml=_SOURCES_BASE)
    _register("ws_a", ws_a)
    _register("ws_b", ws_b)
    before = _sig(home)

    # Membership is UNCHANGED (same two workspace_ids/roots). Edit ONE
    # workspace's sources only -> proves the signature folds each workspace's
    # resolved config, not merely registry membership.
    _write_workspace(
        ws_b,
        sources_toml=_SOURCES_BASE
        + '\n[[sources]]\nname = "extra"\npath = "docs"\nrecursive = true\nglob = "*.rst"\n',
    )
    after = _sig(home)
    assert before != after, (
        "editing one workspace's toml (membership unchanged) must change the "
        "signature -> per-workspace index_signature() folding is required"
    )


def test_signature_deterministic_across_calls(_isolate_config_env):
    home = _isolate_config_env
    ws = home / "ws_a"
    _write_workspace(ws, sources_toml=_SOURCES_BASE)
    _register("ws_a", ws)
    assert _sig(home) == _sig(home), "registry_signature must be deterministic"


def _write_workspace_no_toml(root: Path) -> None:
    """A registered workspace whose root exists but has NO daecore.toml -- the
    deleted-toml / convention-mode state that the signature fold must treat as a
    cheap sentinel rather than autodetecting."""
    docs = root / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "lessons.md").write_text(_WS_DOC, encoding="utf-8")


def test_missing_toml_workspace_does_not_autodetect_in_signature(
    _isolate_config_env, monkeypatch
):
    """REGRESSION (daemon crash-loop / `/mcp` timeout incident): a registered
    workspace whose `daecore.toml` was deleted MUST contribute a cheap sentinel
    to registry_signature -- never the admission embedding gate. Resolving a
    toml-less workspace autodetects (loads a fresh embedder + embeds the repo's
    head-samples through onnxruntime); this fold runs on the `load_config` hot
    path, so a single deleted toml would hang every CLI call and the daemon
    startup. The fold must stay model-free."""
    home = _isolate_config_env
    ws = home / "ws_notoml"
    _write_workspace_no_toml(ws)
    _register("ws_notoml", ws)

    import daecore.retrieval.indexer as _indexer

    calls: list = []

    def _must_not_autodetect(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("autodetect/embed must not run in the signature fold")

    # Patched at the indexer module so the signature fold's late import sees it.
    monkeypatch.setattr(_indexer, "_autodetect_workspace_config", _must_not_autodetect)

    sig = _sig(home)  # must neither raise nor embed
    assert calls == [], (
        "a toml-less registered workspace must not trigger autodetect in the "
        "registry_signature fold (the load_config hot-path embed that caused the "
        "daemon crash-loop)"
    )
    assert sig, "signature must still compute for a toml-less workspace"


def test_missing_toml_signature_flips_when_toml_appears(_isolate_config_env):
    """The cheap toml-less sentinel must still FLIP when a `daecore.toml`
    (re)appears, so staleness is detected and the workspace re-resolves on the
    next build -- without embedding to compute the fingerprint."""
    home = _isolate_config_env
    ws = home / "ws_notoml"
    _write_workspace_no_toml(ws)
    _register("ws_notoml", ws)
    before = _sig(home)  # toml-less sentinel

    (ws / "daecore.toml").write_text(
        "schema_version = 1\n\n" + _SOURCES_BASE, encoding="utf-8"
    )
    after = _sig(home)
    assert before != after, "a daecore.toml (re)appearing must flip the signature"
