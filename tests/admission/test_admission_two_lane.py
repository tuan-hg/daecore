"""Two-lane hybrid discovery admission tests.

Covers `_resolve_workspace_config`'s HYBRID behavior when a `daecore.toml`
declares `[[sources]]`: those sources stay SOVEREIGN (bypass the admission
cascade), but a second discovery lane sweeps the repo remainder through the
SAME cascade a toml-less workspace uses, gated by `[discovery] cascade`
(default True).

  - `_parse_discovery` / `DiscoveryConfig` -- loader + schema plumbing.
  - Both lanes admit when `cascade` is on (default); declared-lane-only when
    `cascade = false`.
  - `.daecoreignore` precedence: checked FIRST for BOTH lanes; on conflict
    (a file both declared AND ignored) `.daecoreignore` WINS, suppressing the
    declared file, with a loud (never silent) warning.
  - Merge semantics: declared wins identity (no double-indexed files);
    cross-lane source-name collisions are resolved, not silently shadowed.
  - The `_compute_registry_signature` hot-path guard (`skip_discovery_lane`):
    the per-workspace fold that runs on every `load_config` call must never
    trigger the discovery lane's full-repo walk.
  - The toml-less path (100% discovery, unchanged) and a malformed-toml
    fallback are unaffected by any of the above.

Uses `embed_fn=None` (fail-open, no model) for most scenarios -- Stage-1/
Stage-2 mechanics are already covered by `test_admission_cascade.py`; this
file's job is the two-lane PLUMBING, not the cascade's internal decisions.
"""
from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import daecore.admission as admission
from daecore.config.loader import ConfigError, _parse_discovery
from daecore.config.schema import Config, DiscoveryConfig, FusionConfig, GraphConfig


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
        sources_origin="autodetect",
        added_at="2026-06-20T00:00:00Z",
    )


_PROSE_A = (
    "# Doc A\n\nA genuine knowledge document with several sentences of real\n"
    "explanatory content spread across multiple lines of varying length so\n"
    "the Stage-1 data-dump sniff reads it as prose, not a machine dump.\n"
)
_PROSE_B = (
    "# Doc B\n\nAnother real documentation body with enough varied-length\n"
    "sentences for the sniff to pass cleanly and for this to look like a\n"
    "genuine second knowledge document rather than a duplicate fixture.\n"
)
_STRAY_PROSE = (
    "# Stray note\n\nRoot-level prose outside any declared source and outside\n"
    "any knowledge-root path segment, so Stage-1 leaves it UNSURE and the\n"
    "no-embedder fail-open path admits it via cold-start.\n"
)


# ---------------------------------------------------------------------------
# Loader-level: DiscoveryConfig / _parse_discovery
# ---------------------------------------------------------------------------

def test_discovery_config_default_cascade_true():
    # Full-equality assertion against the bare default also pins
    # cascade_explicit=False for the absent-`[discovery]`-table case.
    assert _parse_discovery({}) == DiscoveryConfig(cascade=True)


def test_discovery_config_parses_false():
    # An explicit `cascade = false` resolves cascade=False AND records that
    # the operator made the choice (cascade_explicit=True) -- either value
    # of an explicitly-set key counts as "the operator decided".
    assert _parse_discovery({"cascade": False}) == DiscoveryConfig(
        cascade=False, cascade_explicit=True,
    )


def test_discovery_config_rejects_non_bool_string():
    with pytest.raises(ConfigError, match="discovery.cascade must be a boolean"):
        _parse_discovery({"cascade": "false"})


def test_discovery_config_cascade_explicit_true_for_explicit_true():
    # The one case where the explicit value coincides with the class
    # default: `cascade_explicit` must still read True here, since it is
    # driven by KEY PRESENCE (`'cascade' in d`), not by "value differs from
    # default" -- an operator who explicitly opted back IN to cascade must
    # still be recognized as having chosen, so the doctor notice self-silences.
    c = _parse_discovery({"cascade": True})
    assert c.cascade is True
    assert c.cascade_explicit is True


def test_discovery_config_cascade_explicit_false_when_key_absent_but_table_present():
    # A `[discovery]` table that carries some OTHER (future) knob but no
    # `cascade` key: `d` is non-empty (skips the `if not d` early return),
    # yet `cascade` is still standing on its class default, not an operator
    # choice -- cascade_explicit must read False.
    c = _parse_discovery({"some_future_knob": 1})
    assert c.cascade is True
    assert c.cascade_explicit is False


def test_config_discovery_field_has_safe_default_for_bare_construction():
    """A `Config(...)` built without `discovery=` (existing callers, hand-built
    sub-configs, tests) must keep working -- the field is defaulted."""
    cfg = Config(
        repo_root=Path("."),
        config_path=None,
        index_path=Path("./index.db"),
        embedder_model="x",
        reranker_model="y",
        fusion=FusionConfig(),
        sources=(),
        graph=GraphConfig(),
    )
    assert cfg.discovery == DiscoveryConfig()
    assert cfg.discovery.cascade is True


# ---------------------------------------------------------------------------
# Hybrid merge: both lanes admit (default cascade = true)
# ---------------------------------------------------------------------------

def test_hybrid_default_cascade_admits_both_lanes(tmp_path):
    from daecore.retrieval import indexer
    from daecore.retrieval.indexer import _collect_source_files

    repo = tmp_path / "repo"
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)  # not covered by [[sources]] below
    _write(
        repo, "daecore.toml",
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
        'glob = "*.md"\n',
    )

    cfg = indexer._resolve_workspace_config(_entry("ws", repo, "repo"), embedder_model="x")
    assert cfg is not None
    files = {p for p in _collect_source_files(cfg)}
    assert (repo / "docs" / "a.md").resolve() in files, "declared source must still resolve"
    assert (repo / "STRAY.md").resolve() in files, "discovery lane must admit the remainder"


def test_hybrid_no_discovery_table_still_defaults_cascade_on(tmp_path):
    """A daecore.toml with no `[discovery]` table at all still gets the
    install-everything default (cascade = true), not an implicit off."""
    from daecore.retrieval import indexer
    from daecore.retrieval.indexer import _collect_source_files

    repo = tmp_path / "repo"
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)
    _write(
        repo, "daecore.toml",
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\nglob = "*.md"\n',
    )
    cfg = indexer._resolve_workspace_config(_entry("ws", repo, "repo"), embedder_model="x")
    assert cfg is not None
    assert cfg.discovery.cascade is True
    files = {p for p in _collect_source_files(cfg)}
    assert (repo / "STRAY.md").resolve() in files


# ---------------------------------------------------------------------------
# cascade = false: declared-lane only, discovery never invoked
# ---------------------------------------------------------------------------

def test_cascade_false_declared_lane_only_and_never_invokes_cascade(tmp_path):
    from daecore.retrieval import indexer
    from daecore.retrieval.indexer import _collect_source_files

    repo = tmp_path / "repo"
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)
    _write(
        repo, "daecore.toml",
        'schema_version = 1\n\n[discovery]\ncascade = false\n\n'
        '[[sources]]\nname = "docs"\npath = "docs"\nglob = "*.md"\n',
    )

    calls = {"n": 0}
    real = admission.classify_workspace

    def _spy(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    with mock.patch.object(admission, "classify_workspace", side_effect=_spy):
        cfg = indexer._resolve_workspace_config(_entry("ws", repo, "repo"), embedder_model="x")

    assert cfg is not None
    assert cfg.discovery.cascade is False
    assert calls["n"] == 0, "cascade=false must never invoke the discovery cascade"
    files = {p for p in _collect_source_files(cfg)}
    assert (repo / "docs" / "a.md").resolve() in files
    assert (repo / "STRAY.md").resolve() not in files, "declared-only: remainder must not appear"


# ---------------------------------------------------------------------------
# No toml: 100% discovery, unchanged from today
# ---------------------------------------------------------------------------

def test_no_toml_discovery_only_unchanged(tmp_path):
    """Regression pin: a toml-less workspace's resolution must be untouched
    by the hybrid plumbing -- it never reaches `_merge_discovery_lane` at all
    (that function is only called from the toml-present success branch)."""
    from daecore.retrieval import indexer
    from daecore.retrieval.indexer import _collect_source_files

    repo = tmp_path / "repo"
    _write(repo, "docs/a.md", _PROSE_A)
    assert not (repo / "daecore.toml").exists()

    cfg = indexer._resolve_workspace_config(_entry("ws", repo, "repo"), embedder_model="x")
    assert cfg is not None
    files = {p for p in _collect_source_files(cfg)}
    assert (repo / "docs" / "a.md").resolve() in files


def test_bad_toml_falls_back_to_discovery_unaffected(tmp_path, capsys):
    """A malformed daecore.toml must still fall back to the toml-less
    autodetect path exactly as before -- `_merge_discovery_lane` must not run
    on this branch (it only wraps the SUCCESSFUL load_config() path)."""
    from daecore.retrieval import indexer
    from daecore.retrieval.indexer import _collect_source_files

    repo = tmp_path / "repo"
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "daecore.toml", "not valid toml [[[\n")

    calls = {"n": 0}
    real = admission.classify_workspace

    def _spy(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    with mock.patch.object(admission, "classify_workspace", side_effect=_spy):
        cfg = indexer._resolve_workspace_config(_entry("ws", repo, "repo"), embedder_model="x")

    assert cfg is not None
    files = {p for p in _collect_source_files(cfg)}
    assert (repo / "docs" / "a.md").resolve() in files
    # Exactly one cascade pass (the toml-less fallback's own autodetect) --
    # not two (which would mean the hybrid merge also ran on this branch).
    assert calls["n"] == 1


# ---------------------------------------------------------------------------
# .daecoreignore precedence: wins over a declared source, loudly
# ---------------------------------------------------------------------------

def test_daecoreignore_suppresses_declared_source_file_with_warning(tmp_path, capsys):
    from daecore.retrieval import indexer
    from daecore.retrieval.indexer import _collect_source_files

    repo = tmp_path / "repo"
    _write(repo, "docs/keep.md", _PROSE_A)
    _write(repo, "docs/scratch.md", _PROSE_B)
    _write(repo, ".daecoreignore", "docs/scratch.md\n")
    _write(
        repo, "daecore.toml",
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\nglob = "*.md"\n',
    )

    cfg = indexer._resolve_workspace_config(_entry("ws", repo, "repo"), embedder_model="x")
    assert cfg is not None
    files = {p for p in _collect_source_files(cfg)}
    assert (repo / "docs" / "keep.md").resolve() in files
    assert (repo / "docs" / "scratch.md").resolve() not in files, (
        ".daecoreignore must suppress a declared file even though [[sources]] covers it"
    )

    err = capsys.readouterr().err
    assert "daecoreignore" in err
    assert "docs/scratch.md" in err
    assert "docs" in err  # names the conflicting declared source


def test_absent_daecoreignore_does_not_touch_declared_sources(tmp_path):
    from daecore.retrieval import indexer
    from daecore.retrieval.indexer import _collect_source_files

    repo = tmp_path / "repo"
    _write(repo, "docs/a.md", _PROSE_A)
    _write(
        repo, "daecore.toml",
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\nglob = "*.md"\n',
    )
    assert not (repo / ".daecoreignore").exists()

    cfg = indexer._resolve_workspace_config(_entry("ws", repo, "repo"), embedder_model="x")
    assert cfg is not None
    files = {p for p in _collect_source_files(cfg)}
    assert (repo / "docs" / "a.md").resolve() in files


# ---------------------------------------------------------------------------
# Merge de-dup: declared wins identity, no double-indexed file
# ---------------------------------------------------------------------------

def test_merge_dedups_declared_and_discovery_overlap(tmp_path):
    """Two `.md` files sit in the SAME dir: `docs/covered.md` is declared via
    a NARROW `path_glob` (an exact single-file match), `docs/remainder.md` is
    not declared at all but is discovery-admitted (same knowledge-root dir).
    Both land in the SAME `build_config_data` (dir, ext) group, which is
    exactly the sibling-exclusion interaction `_merge_discovery_lane`'s
    re-bucketing exists to get right: the synthesized discovery source for
    `docs/*.md` must pin `docs/covered.md` into ITS OWN `exclude_globs` (the
    declared source already owns it), so the merged config never resolves
    `covered.md` twice while still picking up the genuine remainder."""
    from daecore.retrieval import indexer
    from daecore.retrieval.indexer import _collect_source_files

    repo = tmp_path / "repo"
    _write(repo, "docs/covered.md", _PROSE_A)
    _write(repo, "docs/remainder.md", _PROSE_B)
    _write(
        repo, "daecore.toml",
        'schema_version = 1\n\n[[sources]]\nname = "covered"\n'
        'path_glob = "docs/covered.md"\n',
    )

    cfg = indexer._resolve_workspace_config(_entry("ws", repo, "repo"), embedder_model="x")
    assert cfg is not None
    files = _collect_source_files(cfg)
    covered_abs = (repo / "docs" / "covered.md").resolve()
    remainder_abs = (repo / "docs" / "remainder.md").resolve()
    assert files.count(covered_abs) == 1, (
        f"declared-covered file must resolve exactly once, got {files.count(covered_abs)} "
        f"(declared wins identity -- the discovery-synthesized sibling source must "
        f"exclude it via its own exclude_globs)"
    )
    assert files.count(remainder_abs) == 1, "the genuine remainder must still be admitted"


# ---------------------------------------------------------------------------
# Cross-lane source-name collision (advisor-flagged gap)
# ---------------------------------------------------------------------------

def test_cross_lane_source_name_collision_resolved(tmp_path):
    """A declared source named "docs" (path="docs", glob="*.md") and a
    discovery-admitted `docs/notes.txt` (a DIFFERENT ext, so not covered by
    the declared glob) both synthesize to a source named "docs"
    (`_source_name_for_dir` returns the bare dir name) -- the merge must
    re-suffix the discovery one rather than silently colliding (which would
    break the minted `recall_docs` MCP tool registration downstream)."""
    from daecore.retrieval import indexer
    from daecore.retrieval.indexer import _collect_source_files

    repo = tmp_path / "repo"
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "docs/notes.txt", _PROSE_B)
    _write(
        repo, "daecore.toml",
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\nglob = "*.md"\n',
    )

    cfg = indexer._resolve_workspace_config(_entry("ws", repo, "repo"), embedder_model="x")
    assert cfg is not None

    names = [s.name for s in cfg.sources]
    assert len(names) == len(set(names)), f"source names must be unique, got {names}"
    assert "docs" in names, "the declared source keeps its clean name"

    files = {p for p in _collect_source_files(cfg)}
    assert (repo / "docs" / "a.md").resolve() in files
    assert (repo / "docs" / "notes.txt").resolve() in files, (
        "the colliding discovery source must be re-suffixed, not dropped"
    )


# ---------------------------------------------------------------------------
# skip_discovery_lane + the registry-signature hot-path guard
# ---------------------------------------------------------------------------

def test_skip_discovery_lane_flag_bypasses_merge_directly(tmp_path):
    from daecore.retrieval import indexer
    from daecore.retrieval.indexer import _collect_source_files

    repo = tmp_path / "repo"
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)
    _write(
        repo, "daecore.toml",
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\nglob = "*.md"\n',
    )

    calls = {"n": 0}
    real = admission.classify_workspace

    def _spy(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    with mock.patch.object(admission, "classify_workspace", side_effect=_spy):
        cfg = indexer._resolve_workspace_config(
            _entry("ws", repo, "repo"), embedder_model="x", skip_discovery_lane=True,
        )

    assert cfg is not None
    assert calls["n"] == 0, "skip_discovery_lane=True must bypass the merge entirely"
    files = {p for p in _collect_source_files(cfg)}
    assert (repo / "STRAY.md").resolve() not in files


def test_registry_signature_fold_never_invokes_discovery_lane(tmp_path):
    """The `_compute_registry_signature` per-workspace fold (runs on every
    `load_config` call / daemon startup) must never trigger the discovery
    lane's full-repo walk for a toml-present workspace -- mirrors the
    existing toml-less "NOTOML" sentinel's exact rationale."""
    from daecore.config import load_config
    from daecore.workspace.registry import register_workspace

    repo = tmp_path / "repo-sig"
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)
    _write(
        repo, "daecore.toml",
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\nglob = "*.md"\n',
    )
    register_workspace(_entry("ws-sig", repo, "repo-sig"))

    calls = {"n": 0}
    real = admission.classify_workspace

    def _spy(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    with mock.patch.object(admission, "classify_workspace", side_effect=_spy):
        cfg = load_config(repo_root=repo)  # triggers _compute_registry_signature's fold

    assert cfg.is_global is True
    assert calls["n"] == 0, (
        "the registry-signature fold must never invoke the discovery-lane cascade "
        "for a toml-present workspace (hot-path cost guard)"
    )


# ---------------------------------------------------------------------------
# embed_for_admission gating on the hybrid lane (hot-path model-load safety)
# ---------------------------------------------------------------------------

_DIM = 8


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(_DIM, dtype=np.float32) for _ in texts]


def _write_repo_with_trusted_centroid_and_stray(repo: Path) -> None:
    """>= CENTROID_MIN_ADMIT_DOCS (3) knowledge-root docs (Stage-1 ADMIT, so
    Stage-2's centroid is trusted, not cold-start) plus a root-level stray
    file (Stage-1 UNSURE) that only Stage-2 can resolve -- forces the
    discovery lane's embed_fn to actually be reachable when embedding is
    requested (mirrors `test_autodetect_loads_embedder_once_for_stage2`'s
    exact fixture shape in test_admission_cascade.py)."""
    for i in range(3):
        _write(
            repo, f"docs/k{i}.md",
            f"# Knowledge {i}\n\nReal documentation body number {i} with several\n"
            "sentences of varying length so the dump sniff reads it as prose.\n",
        )
    _write(repo, "STRAY.md", _STRAY_PROSE)
    _write(
        repo, "daecore.toml",
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\nglob = "*.md"\n',
    )


def test_hybrid_default_does_not_load_embedder(tmp_path):
    """Hot-path callers (embed_for_admission=False, the default) must never
    load the Stage-2 embedder even when the discovery lane leaves an UNSURE
    remainder file -- same contract `_autodetect_workspace_config` already
    gives the toml-less path (daemon crash-loop regression class)."""
    from daecore.retrieval import indexer

    repo = tmp_path / "repo"
    _write_repo_with_trusted_centroid_and_stray(repo)

    calls = {"n": 0}

    def _factory(*args, **kwargs):
        calls["n"] += 1
        return _FakeEmbedder()

    with mock.patch.object(indexer, "make_embedder", side_effect=_factory):
        cfg = indexer._resolve_workspace_config(_entry("ws", repo, "repo"), embedder_model="x")

    assert cfg is not None
    assert calls["n"] == 0, "default (no embed_for_admission) must never load a model"


def test_hybrid_build_path_loads_embedder_once(tmp_path):
    """The real index-BUILD path (embed_for_admission=True) DOES load the
    Stage-2 embedder for the discovery lane (a trusted, non-cold-start
    centroid resolves the stray file), memoized to exactly one instance."""
    from daecore.retrieval import indexer
    from daecore.retrieval.indexer import _collect_source_files

    repo = tmp_path / "repo"
    _write_repo_with_trusted_centroid_and_stray(repo)

    calls = {"n": 0}

    def _factory(*args, **kwargs):
        calls["n"] += 1
        return _FakeEmbedder()

    with mock.patch.object(indexer, "make_embedder", side_effect=_factory):
        cfg = indexer._resolve_workspace_config(
            _entry("ws", repo, "repo"), embedder_model="x", embed_for_admission=True,
        )

    assert cfg is not None
    assert calls["n"] == 1, f"embedder built {calls['n']} times; must be memoized to exactly 1"
    # Sanity: the trusted centroid (all-ones fake vectors, cosine=1.0 to
    # everything) genuinely resolved STRAY.md as a discovery-lane remainder.
    files = {p for p in _collect_source_files(cfg)}
    assert (repo / "STRAY.md").resolve() in files


# ---------------------------------------------------------------------------
# End-to-end: a discovery-remainder file actually becomes an indexed chunk
# ---------------------------------------------------------------------------

def test_hybrid_discovery_remainder_indexes_to_real_chunks(tmp_path, monkeypatch):
    """The Config-level checks above prove `_collect_source_files` resolves
    the remainder file; this proves the FULL `build_global_index` pipeline
    actually chunks and stores it for a toml-PRESENT workspace -- not just
    that the path is theoretically reachable. Mirrors
    `test_tomlless_workspace_indexes_nonzero_chunks`'s end-to-end shape in
    test_admission_cascade.py, applied to the hybrid (toml-present) path.

    Uses a LOCAL 768-dim fake embedder (not the module-level `_FakeEmbedder`
    / `_DIM=8` used by the embed-gating tests above, which never touch real
    storage): `build_global_index` sizes the vec0 table from
    `storage.infer_embed_dim(cfg.embedder_model)` -- the DEFAULT model here,
    Alibaba-NLP/gte-modernbert-base -- regardless of what the mock actually
    returns, so an 8-dim vector would raise a dimension mismatch on insert.
    """
    import os

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))

    from daecore.config import load_config
    from daecore.retrieval import indexer
    from daecore.workspace.registry import load_registry, register_workspace

    repo = tmp_path / "repo"
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)
    _write(
        repo, "daecore.toml",
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\nglob = "*.md"\n',
    )
    register_workspace(_entry("ws-e2e", repo, "repo"))

    class _FakeEmbedder768:
        def embed(self, texts, batch_size=None, parallel=None):
            return [np.ones(768, dtype=np.float32) for _ in texts]

    cfg = load_config(repo_root=repo)
    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, "make_embedder", return_value=_FakeEmbedder768()
    ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        indexer.build_global_index(cfg, load_registry())

    # The build installs an encrypted generation; use the posture-aware reader.
    from daecore import storage
    conn = storage.open_db_readonly(cfg.index_path)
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
# Admission-time authority stamping (indexer follow-up):
# `_merge_discovery_lane` / `_discovery_lane_report` now thread this
# workspace's own `cfg.roots` / `cfg.overrides` (+ embedder fingerprint) into
# `classify_workspace`, which previously always received the defaults.
# ---------------------------------------------------------------------------

def test_discovery_lane_authority_populated_from_declared_roots(tmp_path):
    """Before this wire-in, `_discovery_lane_report` called `classify_workspace`
    with no `roots`/`overrides` at all, so EVERY admitted file -- including
    ones squarely under a declared `[[roots]]` path -- stamped
    authority='unknown' (`admission.classify_workspace`'s own docstring called
    this out: "Threading config.roots / config.overrides from the indexer is
    a follow-up"). `_merge_discovery_lane` now passes `cfg.roots` /
    `cfg.overrides` through, so a remainder file under a declared root gets
    its real authority.

    Captures the actual `AdmissionReport` `classify_workspace` returns (via a
    spy) rather than asserting on a later chunk facet: the chunk-level facet
    pass (`resolve_deterministic_facets` at parse time) already threads the
    final merged `Config.roots`/`overrides` independently of this fix, so it
    would not distinguish before/after. The admission report's own authority
    field is the one surface this fix actually changes.
    """
    from daecore.retrieval import indexer

    repo = tmp_path / "repo"
    _write(repo, "docs/a.md", _PROSE_A)  # declared source; "docs" is not a [[roots]] path
    _write(repo, "canon/STRAY.md", _STRAY_PROSE)  # undeclared remainder, under [[roots]]
    _write(
        repo, "daecore.toml",
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
        'glob = "*.md"\n\n[[roots]]\npath = "canon"\nauthority = "canonical"\n',
    )

    captured: dict = {}
    real = admission.classify_workspace

    def _spy(*args, **kwargs):
        report = real(*args, **kwargs)
        captured["report"] = report
        return report

    with mock.patch.object(admission, "classify_workspace", side_effect=_spy):
        cfg = indexer._resolve_workspace_config(_entry("ws", repo, "repo"), embedder_model="x")

    assert cfg is not None
    report = captured.get("report")
    assert report is not None, "the discovery lane must invoke classify_workspace"

    stray = next(v for v in report.admitted if v.rel_path == "canon/STRAY.md")
    assert stray.authority == "canonical", (
        f"a discovery-admitted file under a declared [[roots]] path must be "
        f"authority-stamped from that root, got {stray.authority!r} -- "
        f"classify_workspace must be receiving this workspace's roots/overrides"
    )

    # Control: a file with NO matching [[roots]] entry legitimately stays
    # 'unknown' -- proves the assertion above is roots-derived, not a blanket
    # default flip that would mask roots/overrides never actually arriving.
    declared_doc = next(v for v in report.admitted if v.rel_path == "docs/a.md")
    assert declared_doc.authority == "unknown"


# ---------------------------------------------------------------------------
# Watcher/hot-path oscillation guard: a toml-PRESENT cascade workspace
# resolved with a build-pinned manifest (the watcher's manifest_index_path)
# must NOT re-run the fail-open discovery cascade (which admits a SUPERSET of
# the build's source set and oscillates the live index).
# ---------------------------------------------------------------------------

def test_watcher_resolve_uses_pinned_manifest_not_failopen_superset(tmp_path, monkeypatch):
    """After a build writes the source manifest for a toml-present cascade
    workspace, a hot-path resolve that passes `manifest_index_path` (the
    watcher) must reuse the build-pinned source set instead of re-running
    `classify_workspace` fail-open. Proven two ways: the pinned resolve invokes
    `classify_workspace` ZERO times AND still carries the discovery-admitted
    remainder source; a control resolve WITHOUT the manifest path does invoke
    it (the old fail-open path)."""
    import os

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))

    from daecore.config import load_config
    from daecore.retrieval import indexer
    from daecore.retrieval.indexer import _collect_source_files
    from daecore.workspace.registry import load_registry, register_workspace

    repo = tmp_path / "repo"
    _write(repo, "docs/a.md", _PROSE_A)
    _write(repo, "STRAY.md", _STRAY_PROSE)
    _write(
        repo, "daecore.toml",
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\nglob = "*.md"\n',
    )
    register_workspace(_entry("ws-m2", repo, "repo"))

    class _FakeEmbedder768:
        def embed(self, texts, batch_size=None, parallel=None):
            return [np.ones(768, dtype=np.float32) for _ in texts]

    cfg = load_config(repo_root=repo)
    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, "make_embedder", return_value=_FakeEmbedder768()
    ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        indexer.build_global_index(cfg, load_registry())

    # Sanity: the build actually wrote a manifest for this cascade workspace.
    from daecore import storage
    conn = storage.open_db(str(cfg.index_path))
    try:
        manifest = storage.get_meta(conn, "workspace_source_manifest:ws-m2")
    finally:
        conn.close()
    assert manifest, "build must persist a manifest for the cascade workspace (oscillation-guard write)"

    calls = {"n": 0}
    real = admission.classify_workspace

    def _spy(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    # Watcher-style resolve: manifest_index_path set, embed_for_admission False.
    with mock.patch.object(admission, "classify_workspace", side_effect=_spy):
        pinned = indexer._resolve_workspace_config(
            _entry("ws-m2", repo, "repo"), embedder_model=cfg.embedder_model,
            manifest_index_path=cfg.index_path,
        )
    assert pinned is not None
    assert calls["n"] == 0, (
        "the manifest-pinned watcher resolve must NOT re-run the discovery "
        f"cascade (classify_workspace), got {calls['n']} call(s) — that is the "
        "fail-open superset path the oscillation guard exists to bypass"
    )
    pinned_files = {p for p in _collect_source_files(pinned)}
    assert (repo / "STRAY.md").resolve() in pinned_files, (
        "the pinned source set must still carry the discovery-admitted remainder"
    )

    # Control: WITHOUT the manifest path, the same workspace DOES re-run the
    # cascade (the pre-guard fail-open path) — proves the manifest is what pins it.
    calls["n"] = 0
    with mock.patch.object(admission, "classify_workspace", side_effect=_spy):
        indexer._resolve_workspace_config(
            _entry("ws-m2", repo, "repo"), embedder_model=cfg.embedder_model,
        )
    assert calls["n"] >= 1, (
        "without a pinned manifest, the resolve must fall back to the live "
        "discovery cascade (proves the pin above is manifest-driven)"
    )


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """Run every test in this module under the registered store+index
    write capability; index builds and store seeding reach guarded
    writers that refuse without an admitted operation."""
    yield
