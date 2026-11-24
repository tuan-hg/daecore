"""Two-lane hybrid discovery tests.

Covers `resolve_workspace_config`'s HYBRID behavior when a workspace's
authority stanza declares `[[sources]]`: those sources stay SOVEREIGN
(discovery never judges them), but a second discovery lane sweeps the repo
remainder the way a source-less stanza is swept, gated by the stanza's
`[discovery] cascade` (default True).

  - the `[discovery]` parse / `DiscoveryConfig` -- loader + schema plumbing.
  - Both lanes admit when `cascade` is on (default); declared-lane-only when
    `cascade = false`.
  - Ignore-policy precedence: ignore governs the DISCOVERY lane only; a
    declared source is an authoritative allowlist that indexes through it,
    with a `!` line in its `files` as the per-source carve-out.
  - Merge semantics: declared wins identity (no double-indexed files);
    cross-lane source-name collisions are resolved, not silently shadowed.
  - Repository-local `daecore.toml` / `.daecoreignore` files are inert.
"""
from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

import daecore.admission.receipt as admission
from daecore.config import (
    Config,
    ConfigError,
    DiscoveryConfig,
)
from tests._authority_fixtures import write_authority
from tests._config_factory import config_section
from tests._helpers.embedders import FakeEmbedder

# Run every test in this module under the registered store+index write capability; index builds and
# store seeding reach guarded writers that refuse without an admitted operation.
pytestmark = pytest.mark.usefixtures('index_and_store_write_authority')


_INDEX_KEY = b"h" * 32


def _write(root: Path, rel: str, body: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body, encoding="utf-8")
    return p


def _entry(wsid: str, root: Path, name: str):
    from daecore.workspace.registry import WorkspaceEntry
    return WorkspaceEntry(
        workspace_id=wsid,
        display_name=name,
        root_path=str(root),
        added_at="2026-06-20T00:00:00Z",
    )


def _docs_source(wsid: str, *exceptions: str) -> str:
    patterns = ', '.join(f'"{pattern}"' for pattern in ('/*.md', *exceptions))
    return (
        f'[[workspace."{wsid}".sources]]\n'
        f'name = "docs"\npath = "docs"\nfiles = [{patterns}]'
    )


def _stanza_workspace(
    monkeypatch, tmp_path, *,
    wsid: str = "ws-a",
    sources: str = "",
    ignore: tuple[str, ...] = (),
    cascade: bool | None = None,
    global_ignore: tuple[str, ...] = (),
) -> Path:
    """Isolated home + registered workspace + its authority stanza.

    Returns the workspace root. Resolution reads only the authority file;
    tests author repo documents separately.
    """
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DAECORE_HOME", str(home))
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)

    from daecore.workspace.registry import register_workspace
    register_workspace(_entry(wsid, repo, repo.name))

    body_parts: list[str] = []
    if ignore:
        pats = ", ".join(f'"{p}"' for p in ignore)
        body_parts.append(
            f'[workspace."{wsid}".ignore]\npatterns = [{pats}]'
        )
    if cascade is not None:
        body_parts.append(
            f'[workspace."{wsid}".discovery]\ncascade = {str(cascade).lower()}'
        )
    if sources:
        body_parts.append(sources)
    write_authority(
        home,
        workspace_ids=(wsid,),
        global_ignore=global_ignore,
        stanza_bodies={wsid: "\n".join(body_parts)},
    )
    return repo


_PROSE_A = (
    "# Doc A\n\nA genuine knowledge document with several sentences of real\n"
    "explanatory content spread across multiple lines of varying length.\n"
)
_PROSE_B = (
    "# Doc B\n\nAnother real documentation body: a genuine second knowledge\n"
    "document rather than a duplicate fixture.\n"
)
_STRAY_PROSE = (
    "# Stray note\n\nRoot-level prose outside any declared source, which only\n"
    "the discovery lane can take.\n"
)


# ---------------------------------------------------------------------------
# Loader-level: DiscoveryConfig / the [discovery] parse
# ---------------------------------------------------------------------------


def test_discovery_config_default_cascade_true():
    # Full-equality assertion against the bare default also pins
    # cascade_explicit=False for the absent-`[discovery]`-table case.
    assert config_section('discovery', {}) == DiscoveryConfig(cascade=True)


def test_discovery_config_parses_false():
    # An explicit `cascade = false` resolves cascade=False AND records that
    # the operator made the choice (cascade_explicit=True) -- either value
    # of an explicitly-set key counts as "the operator decided".
    assert config_section('discovery', {"cascade": False}) == DiscoveryConfig(
        cascade=False, cascade_explicit=True,
    )


def test_discovery_config_rejects_non_bool_string():
    with pytest.raises(ConfigError, match="discovery.cascade must be a boolean"):
        config_section('discovery', {"cascade": "false"})


def test_discovery_config_cascade_explicit_true_for_explicit_true():
    # The one case where the explicit value coincides with the class
    # default: `cascade_explicit` must still read True here, since it is
    # driven by KEY PRESENCE (`'cascade' in d`), not by "value differs from
    # default" -- an operator who explicitly opted back IN to cascade must
    # still be recognized as having chosen, so the doctor notice self-silences.
    c = config_section('discovery', {"cascade": True})
    assert c.cascade is True
    assert c.cascade_explicit is True


def test_discovery_config_cascade_explicit_false_when_key_absent_but_table_present():
    # A `[discovery]` table that carries some OTHER (future) knob but no
    # `cascade` key: `d` is non-empty (skips the `if not d` early return),
    # yet `cascade` is still standing on its class default, not an operator
    # choice -- cascade_explicit must read False.
    c = config_section('discovery', {"some_future_knob": 1})
    assert c.cascade is True
    assert c.cascade_explicit is False


def test_config_discovery_field_has_safe_default_for_bare_construction():
    """A `Config(...)` built without `discovery=` (existing callers, hand-built
    sub-configs, tests) must keep working -- the field is defaulted."""
    cfg = Config(
        repo_root=Path("."),
        config_path=None,
        index_path=Path("./index.db"),
        embedder_model="daecore/embeddinggemma-300m-memory-ft-v2",
        reranker_model="y",
        sources=(),
    )
    assert cfg.discovery == DiscoveryConfig()
    assert cfg.discovery.cascade is True


# ---------------------------------------------------------------------------
# Hybrid merge: both lanes admit (default cascade = true)
# ---------------------------------------------------------------------------

def test_hybrid_default_cascade_admits_both_lanes(tmp_path, monkeypatch):
    from daecore.retrieval import workspace_resolution
    from daecore.retrieval.build.discovery import collect_source_files

    repo = _stanza_workspace(
        monkeypatch, tmp_path, sources=_docs_source("ws-a"),
    )
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)  # not covered by the stanza source

    cfg = workspace_resolution.resolve_workspace_config(_entry("ws-a", repo, "repo"), embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")
    assert cfg is not None
    files = {p for p in collect_source_files(cfg)}
    assert (repo / "docs" / "a.md").resolve() in files, "declared source must still resolve"
    assert (repo / "STRAY.md").resolve() in files, "discovery lane must admit the remainder"


def test_hybrid_no_discovery_table_still_defaults_cascade_on(tmp_path, monkeypatch):
    """A stanza with no `[discovery]` table at all still gets the
    install-everything default (cascade = true), not an implicit off."""
    from daecore.retrieval import workspace_resolution
    from daecore.retrieval.build.discovery import collect_source_files

    repo = _stanza_workspace(
        monkeypatch, tmp_path, sources=_docs_source("ws-a"),
    )
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)

    cfg = workspace_resolution.resolve_workspace_config(_entry("ws-a", repo, "repo"), embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")
    assert cfg is not None
    assert cfg.discovery.cascade is True
    files = {p for p in collect_source_files(cfg)}
    assert (repo / "STRAY.md").resolve() in files


# ---------------------------------------------------------------------------
# cascade = false: declared-lane only, discovery never invoked
# ---------------------------------------------------------------------------

def test_cascade_false_declared_lane_only_and_never_invokes_cascade(tmp_path, monkeypatch):
    from daecore.retrieval import workspace_resolution
    from daecore.retrieval.build.discovery import collect_source_files

    repo = _stanza_workspace(
        monkeypatch, tmp_path, sources=_docs_source("ws-a"), cascade=False,
    )
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)

    calls = {"n": 0}
    real = admission.receipt_for_workspace

    def _spy(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    with mock.patch.object(admission, "receipt_for_workspace", side_effect=_spy):
        cfg = workspace_resolution.resolve_workspace_config(_entry("ws-a", repo, "repo"), embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")

    assert cfg is not None
    assert cfg.discovery.cascade is False
    assert calls["n"] == 0, "cascade=false must never invoke the discovery cascade"
    files = {p for p in collect_source_files(cfg)}
    assert (repo / "docs" / "a.md").resolve() in files
    assert (repo / "STRAY.md").resolve() not in files, "declared-only: remainder must not appear"


# ---------------------------------------------------------------------------
# No stanza sources: 100% discovery
# ---------------------------------------------------------------------------

def test_sourceless_stanza_is_discovery_only(tmp_path, monkeypatch):
    """A stanza that declares no sources resolves through convention
    discovery alone (`_merge_discovery_lane` is only reachable from the
    declared branch)."""
    from daecore.retrieval import workspace_resolution
    from daecore.retrieval.build.discovery import collect_source_files

    repo = _stanza_workspace(monkeypatch, tmp_path)
    _write(repo, "docs/a.md", _PROSE_A)

    cfg = workspace_resolution.resolve_workspace_config(_entry("ws-a", repo, "repo"), embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")
    assert cfg is not None
    files = {p for p in collect_source_files(cfg)}
    assert (repo / "docs" / "a.md").resolve() in files


def test_repo_local_config_files_are_inert(tmp_path, monkeypatch):
    """Repository-local `daecore.toml` / `.daecoreignore` never participate:
    resolution follows the stanza; a repo ignore file that would exclude
    `docs/` has no effect, and a repo toml declaring different sources is
    silently ignored (the migration imports such files exactly once)."""
    from daecore.retrieval import workspace_resolution
    from daecore.retrieval.build.discovery import collect_source_files

    repo = _stanza_workspace(monkeypatch, tmp_path)
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, ".daecoreignore", "docs/\n")
    _write(
        repo, "daecore.toml",
        'schema_version = 1\n\n[[sources]]\nname = "other"\npath = "elsewhere"\n',
    )

    cfg = workspace_resolution.resolve_workspace_config(_entry("ws-a", repo, "repo"), embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")
    assert cfg is not None
    files = {p for p in collect_source_files(cfg)}
    assert (repo / "docs" / "a.md").resolve() in files, (
        "a repo .daecoreignore must not exclude discovery candidates"
    )
    assert not any(s.name == "other" for s in cfg.sources), (
        "a repo daecore.toml must not contribute sources"
    )


# ---------------------------------------------------------------------------
# Source-wins precedence: a declared source is an authoritative allowlist
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cascade", [True, False])
def test_declared_source_indexes_through_ignore_policy(tmp_path, monkeypatch, cascade):
    # Ignore patterns govern the DISCOVERY lane only. A file both declared in
    # stanza sources and matched by ignore policy still indexes: removal from
    # a declared source is expressed with a `!` line in its `files` (or by
    # editing the source), never by ignore.
    from daecore.retrieval import workspace_resolution
    from daecore.retrieval.build.discovery import collect_source_files

    repo = _stanza_workspace(
        monkeypatch, tmp_path,
        sources=_docs_source("ws-a"),
        ignore=("docs/scratch.md",),
        cascade=cascade,
    )
    _write(repo, "docs/keep.md", _PROSE_A)
    _write(repo, "docs/scratch.md", _PROSE_B)

    cfg = workspace_resolution.resolve_workspace_config(_entry("ws-a", repo, "repo"), embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")
    assert cfg is not None
    files = {p for p in collect_source_files(cfg)}
    assert (repo / "docs" / "keep.md").resolve() in files
    assert (repo / "docs" / "scratch.md").resolve() in files, (
        "a declared source is an authoritative allowlist; ignore policy "
        "must not suppress its files"
    )


def test_global_ignore_layer_governs_discovery_lane(tmp_path, monkeypatch):
    # The installation [ignore] layer composes with the stanza layer for
    # the discovery remainder: a stray file matched by the GLOBAL layer is
    # not admitted, while the declared lane is untouched.
    from daecore.retrieval import workspace_resolution
    from daecore.retrieval.build.discovery import collect_source_files

    repo = _stanza_workspace(
        monkeypatch, tmp_path,
        sources=_docs_source("ws-a"),
        global_ignore=("STRAY.md",),
    )
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)

    cfg = workspace_resolution.resolve_workspace_config(_entry("ws-a", repo, "repo"), embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")
    assert cfg is not None
    files = {p for p in collect_source_files(cfg)}
    assert (repo / "docs" / "a.md").resolve() in files
    assert (repo / "STRAY.md").resolve() not in files, (
        "the installation ignore layer must exclude the discovery remainder"
    )


def test_a_files_exception_carves_out_declared_source_files(tmp_path, monkeypatch):
    from daecore.retrieval import workspace_resolution
    from daecore.retrieval.build.discovery import collect_source_files

    repo = _stanza_workspace(
        monkeypatch, tmp_path,
        sources=_docs_source("ws-a", "!/scratch.md"),
        cascade=False,
    )
    _write(repo, "docs/keep.md", _PROSE_A)
    _write(repo, "docs/scratch.md", _PROSE_B)

    cfg = workspace_resolution.resolve_workspace_config(_entry("ws-a", repo, "repo"), embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")
    assert cfg is not None
    files = {p for p in collect_source_files(cfg)}
    assert (repo / "docs" / "keep.md").resolve() in files
    assert (repo / "docs" / "scratch.md").resolve() not in files


def test_empty_ignore_policy_does_not_touch_declared_sources(tmp_path, monkeypatch):
    from daecore.retrieval import workspace_resolution
    from daecore.retrieval.build.discovery import collect_source_files

    repo = _stanza_workspace(
        monkeypatch, tmp_path, sources=_docs_source("ws-a"),
    )
    _write(repo, "docs/a.md", _PROSE_A)

    cfg = workspace_resolution.resolve_workspace_config(_entry("ws-a", repo, "repo"), embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")
    assert cfg is not None
    files = {p for p in collect_source_files(cfg)}
    assert (repo / "docs" / "a.md").resolve() in files


# ---------------------------------------------------------------------------
# Cross-lane source-name collision (advisor-flagged gap)
# ---------------------------------------------------------------------------

def test_cross_lane_source_name_collision_resolved(tmp_path, monkeypatch):
    """A declared source named "docs" (path="docs", files=["/*.md"]) and a
    discovery-admitted `docs/notes.rst` (a DIFFERENT ext, so not covered by
    the declared glob) both synthesize to a source named "docs"
    (`_source_name_for_dir` returns the bare dir name) -- the merge must
    re-suffix the discovery one rather than silently colliding (which would
    break the minted `recall_docs` MCP tool registration downstream)."""
    from daecore.retrieval import workspace_resolution
    from daecore.retrieval.build.discovery import collect_source_files

    repo = _stanza_workspace(
        monkeypatch, tmp_path, sources=_docs_source("ws-a"),
    )
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "docs/notes.rst", _PROSE_B)

    cfg = workspace_resolution.resolve_workspace_config(_entry("ws-a", repo, "repo"), embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")
    assert cfg is not None

    names = [s.name for s in cfg.sources]
    assert len(names) == len(set(names)), f"source names must be unique, got {names}"
    assert "docs" in names, "the declared source keeps its clean name"

    files = {p for p in collect_source_files(cfg)}
    assert (repo / "docs" / "a.md").resolve() in files
    assert (repo / "docs" / "notes.rst").resolve() in files, (
        "the colliding discovery source must be re-suffixed, not dropped"
    )


# ---------------------------------------------------------------------------
# skip_discovery_lane + the registry-signature hot-path guard
# ---------------------------------------------------------------------------

def test_skip_discovery_lane_flag_bypasses_merge_directly(tmp_path, monkeypatch):
    from daecore.retrieval import workspace_resolution
    from daecore.retrieval.build.discovery import collect_source_files

    repo = _stanza_workspace(
        monkeypatch, tmp_path, sources=_docs_source("ws-a"),
    )
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)

    calls = {"n": 0}
    real = admission.receipt_for_workspace

    def _spy(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    with mock.patch.object(admission, "receipt_for_workspace", side_effect=_spy):
        cfg = workspace_resolution.resolve_workspace_config(
            _entry("ws-a", repo, "repo"), embedder_model="daecore/embeddinggemma-300m-memory-ft-v2", skip_discovery_lane=True,
        )

    assert cfg is not None
    assert calls["n"] == 0, "skip_discovery_lane=True must bypass the merge entirely"
    files = {p for p in collect_source_files(cfg)}
    assert (repo / "STRAY.md").resolve() not in files


def test_registry_signature_fold_never_invokes_discovery_lane(tmp_path, monkeypatch):
    """The `registry_signature` fold (runs on every `load_config`
    call / daemon startup) hashes stanza policy directly and must never
    trigger the discovery lane's full-repo walk — it never resolves a
    workspace at all."""
    from daecore.config import load_config

    repo = _stanza_workspace(
        monkeypatch, tmp_path, sources=_docs_source("ws-a"),
    )
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)

    calls = {"n": 0}
    real = admission.receipt_for_workspace

    def _spy(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    with mock.patch.object(admission, "receipt_for_workspace", side_effect=_spy):
        cfg = load_config(repo_root=repo)  # triggers registry_signature's fold

    assert cfg.is_global is True
    assert calls["n"] == 0, (
        "the registry-signature fold must never invoke the discovery-lane cascade "
        "(hot-path cost guard)"
    )


# ---------------------------------------------------------------------------
# Resolving the hybrid lane builds no model
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('freeze_inputs', [False, True])
def test_hybrid_resolution_builds_no_model(tmp_path, monkeypatch, freeze_inputs):
    from daecore.retrieval import embedders, workspace_resolution
    from daecore.retrieval.build.discovery import collect_source_files

    repo = _stanza_workspace(monkeypatch, tmp_path, sources=_docs_source("ws-a"))
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)

    with mock.patch.object(embedders, "make_embedder", side_effect=AssertionError("no model may be built")):
        cfg = workspace_resolution.resolve_workspace_config(
            _entry("ws-a", repo, "repo"), embedder_model="daecore/embeddinggemma-300m-memory-ft-v2",
            freeze_inputs=freeze_inputs,
        )
    try:
        assert (repo / "STRAY.md").resolve() in set(collect_source_files(cfg))
    finally:
        if cfg.discovery_content_snapshot_store is not None:
            cfg.discovery_content_snapshot_store.close()


# ---------------------------------------------------------------------------
# End-to-end: a discovery-remainder file actually becomes an indexed chunk
# ---------------------------------------------------------------------------

def test_hybrid_discovery_remainder_indexes_to_real_chunks(tmp_path, monkeypatch, controlled_embedder_assets):
    """The Config-level checks above prove `collect_source_files` resolves
    the remainder file; this proves the FULL `build_global_index` pipeline
    actually chunks and stores it for a declared workspace -- not just
    that the path is theoretically reachable.

    Uses the shared 768-dim fake embedder (not the module-level `_FakeEmbedder`
    / `_DIM=8` used by the embed-gating tests above, which never touch real
    storage): `build_global_index` sizes the vector table from
    `model_policy.infer_embed_dim(cfg.embedder_model)` -- the DEFAULT model here,
    daecore/embeddinggemma-300m-memory-ft-v2 -- regardless of what the mock actually
    returns, so an 8-dim vector would raise a dimension mismatch on insert.
    """
    import os

    from daecore.config import load_config
    from daecore.retrieval import embedders
    from daecore.retrieval.build import global_build
    from daecore.workspace.registry import load_registry

    repo = _stanza_workspace(
        monkeypatch, tmp_path, wsid="ws-e2e", sources=_docs_source("ws-e2e"),
    )
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)

    cfg = load_config(repo_root=repo)
    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, "make_embedder", return_value=FakeEmbedder(dim=768, value=1.0)
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        global_build.build_global_index(
            cfg,
            load_registry(),
            target_encryption_key=_INDEX_KEY,
        )

    # The build installs an encrypted generation; use the posture-aware reader.
    from daecore.storage.index import connections
    conn = connections.open_db_readonly(cfg.index_path, encryption_key=_INDEX_KEY)
    try:
        paths = {
            r[0] for r in conn.execute(
                "SELECT DISTINCT source_path FROM chunks WHERE workspace_id='ws-e2e'"
            )
        }
    finally:
        conn.close()
    joined = " ".join(paths)
    assert "a.md" in joined, "declared source must still index to real chunk rows"
    assert "STRAY.md" in joined, (
        "the discovery-lane remainder must ALSO become real chunk rows, not "
        "just resolve at the Config level"
    )


# ---------------------------------------------------------------------------
# Watcher/hot-path oscillation guard: a declared cascade workspace
# resolved with a build-pinned manifest (the watcher's manifest_index_path)
# must NOT re-run the fail-open discovery cascade (which admits a SUPERSET of
# the build's source set and oscillates the live index).
# ---------------------------------------------------------------------------

def test_watcher_resolve_uses_pinned_manifest_not_failopen_superset(tmp_path, monkeypatch, controlled_embedder_assets):
    """After a build writes the source manifest for a declared cascade
    workspace, a hot-path resolve that passes `manifest_index_path` (the
    watcher) must reuse the build-pinned source set instead of re-running
    `classify_workspace` fail-open. Proven two ways: the pinned resolve invokes
    `classify_workspace` ZERO times AND still carries the discovery-admitted
    remainder source; a control resolve WITHOUT the manifest path does invoke
    it (the old fail-open path)."""
    import os

    from daecore.config import load_config
    from daecore.retrieval import embedders, workspace_resolution
    from daecore.retrieval.build import global_build
    from daecore.retrieval.build.discovery import collect_source_files
    from daecore.workspace.registry import load_registry

    repo = _stanza_workspace(
        monkeypatch, tmp_path, wsid="ws-m2", sources=_docs_source("ws-m2"),
    )
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)

    cfg = load_config(repo_root=repo)
    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, "make_embedder", return_value=FakeEmbedder(dim=768, value=1.0)
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        global_build.build_global_index(
            cfg,
            load_registry(),
            target_encryption_key=_INDEX_KEY,
        )

    # Sanity: the build actually wrote a manifest for this cascade workspace.
    from daecore.storage.index import connections, metadata
    conn = connections.open_db(str(cfg.index_path), encryption_key=_INDEX_KEY)
    try:
        manifest = metadata.get_meta(conn, "workspace_source_manifest:ws-m2")
    finally:
        conn.close()
    assert manifest, "build must persist a manifest for the cascade workspace (oscillation-guard write)"

    calls = {"n": 0}
    real = admission.receipt_for_workspace

    def _spy(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    # Watcher-style resolve: manifest_index_path set, embed_for_admission False.
    with mock.patch.object(
        admission, "receipt_for_workspace", side_effect=_spy
    ), mock.patch(
        "daecore.storage.index.key.resolve_index_key",
        return_value=_INDEX_KEY,
    ):
        pinned = workspace_resolution.resolve_workspace_config(
            _entry("ws-m2", repo, "repo"), embedder_model=cfg.embedder_model,
            manifest_index_path=cfg.index_path,
        )
    assert pinned is not None
    assert pinned.admission_report is not None, (
        "the cold watcher config must restore build-time admission evidence"
    )
    assert pinned.discovery_inventory is pinned.admission_report.discovery_inventory
    assert calls["n"] == 0, (
        "the manifest-pinned watcher resolve must NOT re-run the discovery "
        f"cascade (classify_workspace), got {calls['n']} call(s) — that is the "
        "fail-open superset path the oscillation guard exists to bypass"
    )
    pinned_files = {p for p in collect_source_files(pinned)}
    assert (repo / "STRAY.md").resolve() in pinned_files, (
        "the pinned source set must still carry the discovery-admitted remainder"
    )

    # Control: WITHOUT the manifest path, the same workspace DOES re-run the
    # cascade (the pre-guard fail-open path) — proves the manifest is what pins it.
    calls["n"] = 0
    with mock.patch.object(admission, "receipt_for_workspace", side_effect=_spy):
        workspace_resolution.resolve_workspace_config(
            _entry("ws-m2", repo, "repo"), embedder_model=cfg.embedder_model,
        )
    assert calls["n"] >= 1, (
        "without a pinned manifest, the resolve must fall back to the live "
        "discovery cascade (proves the pin above is manifest-driven)"
    )
