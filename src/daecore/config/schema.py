"""Config dataclasses and schema-level constants for daecore."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Bump when the daecore.toml schema breaks back-compat. Mismatches surface
# as a hard error from `load_config`; users see the conflict immediately.
CONFIG_SCHEMA_VERSION = 1

# The default index lives *inside the repo* at `<repo_root>/.daecore/index.db`
# so two repos can never share an index by default. A global path (e.g.
# `~/.claude/daecore/index.db`) is still supported via `[index].path` in
# `daecore.toml` or `DAECORE_INDEX=...` for users who explicitly want one
# index across multiple checkouts of the same repo.
DEFAULT_EMBED_MODEL = "Alibaba-NLP/gte-modernbert-base"
DEFAULT_RERANKER_MODEL = "daecore/gte-reranker-modernbert"
DEFAULT_FUSION_MODE = "rrf"
DEFAULT_FUSION_ALPHA = 0.6
DEFAULT_RRF_K = 60

VALID_FUSION_MODES = {"rrf", "tm2c2"}
VALID_GRAPH_REF_TYPES = {"code", "path", "slug"}
VALID_SCOPE_MODES = {"strict", "relaxed", "all"}


class ConfigError(ValueError):
    """Raised when daecore.toml is invalid or schema_version mismatches."""


@dataclass(frozen=True)
class SourceConfig:
    name: str
    path: str | None = None
    path_glob: str | None = None
    glob: str | None = None              # within `path` directory
    recursive: bool = False
    parser: str = "auto"
    reconstitute: bool = False
    parser_options: dict = field(default_factory=dict)
    # POSIX-style globs (relative to repo root) whose matches are
    # filtered OUT before parsing. Use to carve a "catch-all" source
    # (e.g. path = "docs", glob = "**/*.md", recursive = true) without
    # double-indexing files already covered by narrower sources, or
    # to exclude trees that shouldn't appear in retrieval at all
    # (drafts, ephemera). Exclusion happens AFTER `_ensure_within_repo`,
    # so it's a coverage filter not a security boundary.
    exclude_globs: tuple[str, ...] = ()
    # Agent-facing description of what intent this source answers.
    # Surfaces in the per-tool docstring, MCP `instructions`, and the
    # zero-result routing nudge so an agent picks the right
    # `recall_<source>` for the question it actually has. Excluded from
    # `index_signature` — purely query-time metadata.
    purpose: str = ""
    examples: tuple[str, ...] = ()
    # Whether this source's chunks are eligible for COMPREHENSION-CLASSIFIER
    # stamping of the content_types facet set. Default ON: the promoted
    # classifier is the portable, content-based facet authority. The
    # DETERMINISTIC tiers (frontmatter `type:` / `[[overrides]]`) still win
    # when present and are UNGATED; this flag only governs the learned
    # generalization. Set False to opt a source OUT (e.g. synthetic/generated
    # data whose inferred facets would be noise). With no model bundle the
    # pass falls back to deterministic/NULL, so default-ON costs a model-less
    # workspace only a cheap availability check. Part of index_signature
    # (a change re-stamps facets).
    embedding_eligible: bool = True
    # Whether this source may mint a per-source `recall_<name>` MCP tool.
    # Default True, but server.recall_surface also suppresses facet-covered
    # intents (lessons/errors -> recall_learnings; decisions/rules/design ->
    # fixed facet tools) even when custom configs leave this enabled. The source
    # still parses + indexes; only the public source-routed tool is skipped.
    # Query-time only; not part of index_signature.
    recall_tool: bool = True


@dataclass(frozen=True)
class OverrideConfig:
    """Deterministic facet pin for sections whose source path matches `path_glob`.

    The determinism hatch (RFC §4): an operator pins `content_type` / `authority`
    / `lifecycle` on a critical path so its facets never depend on the embedding
    classifier. A pinned facet wins over frontmatter and the classifier; any
    facet left unset falls through to the next resolution tier. Values are
    validated against the real enums at load time (`_parse_override`).
    """
    path_glob: str
    content_type: str | None = None
    authority: str | None = None
    lifecycle: str | None = None


@dataclass(frozen=True)
class RootConfig:
    """An ingestion root's authority label (RFC §5/§7). Stamps `authority` on
    every chunk whose source path falls under `path` (longest match wins);
    bridges to epistemic_class at fire/rank time. Parallel to `[[sources]]`
    during cutover — `[[sources]]` still drives file discovery until P5 folds
    the two. `authority ∈ {canonical, local, imported}`, validated at load.
    """
    path: str
    authority: str = "canonical"


@dataclass(frozen=True)
class GraphPattern:
    type: str
    regex: str


@dataclass(frozen=True)
class GraphConfig:
    enabled: bool = False
    patterns: tuple[GraphPattern, ...] = ()


@dataclass(frozen=True)
class FusionConfig:
    mode: str = DEFAULT_FUSION_MODE
    alpha: float = DEFAULT_FUSION_ALPHA
    rrf_k: int = DEFAULT_RRF_K


@dataclass(frozen=True)
class SpatialBiasConfig:
    """`[retrieval.spatial_bias]` — OCI coordinate-ranking coefficients.

    Conservative canon baseline. The search layer already produces the base
    relevance (alpha*cosine + beta*bm25); the coordinate-bias scorer normalizes
    that base to [0,1] and adds the spatial/anchor/temporal/causal terms on top.
    alpha/beta are retained for provenance/documentation only — the scorer
    consumes gamma/delta/epsilon/zeta.
    """
    alpha: float = 1.0
    beta: float = 0.5
    gamma: float = 0.2
    delta: float = 0.2
    epsilon: float = 0.1
    zeta: float = 0.1


@dataclass(frozen=True)
class LiveReindexConfig:
    """`[live_reindex]` table — file-watcher-driven incremental updates.

    Watcher monitors source globs; on FS events it re-parses the touched
    file and applies a chunk-level diff (insert new, delete missing,
    leave unchanged). Default ON so edits propagate without a manual
    `refresh_archive`.

    `enabled` and `debounce_ms` apply at daecore-mcp startup; mid-session
    changes require a server restart.
    """
    enabled: bool = True
    debounce_ms: int = 500


@dataclass(frozen=True)
class DaemonConfig:
    """`[daemon]` table — runtime daemon behaviour.

    `idle_timeout_sec = None` means "unset in daecore.toml"; the CLI
    argparse default (28800) then applies. A toml value overrides the
    argparse default but is itself overridden by the
    `DAECORE_IDLE_TIMEOUT_SEC` env var (highest precedence).
    Set to 0 (env or toml) to disable idle shutdown entirely.
    """
    idle_timeout_sec: int | None = None


@dataclass(frozen=True)
class UpdateConfig:
    """`[update]` table — daemon auto-update policy.

    `auto = None` means unset in daecore.toml. The daemon then follows
    the default opt-in policy: no network poll or install unless either
    this value or `DAECORE_AUTO_UPDATE` is explicitly truthy.
    """
    auto: bool | None = None


@dataclass(frozen=True)
class McpConfig:
    """`[mcp]` table — MCP server behavior."""
    rate_limit_per_min: int = 60
    tool_timeout_sec: float = 25.0


@dataclass(frozen=True)
class SecurityConfig:
    """`[security]` table — security-sensitive opt-ins."""
    encrypt_at_rest: bool | None = None


@dataclass(frozen=True)
class InduceClassifierConfig:
    """`[induce.classifier]` table — LoRA span-classifier opt-in.

    OFF by default. When enabled and a trained bundle exists at
    `bundle_path`, the universal parser runs the classifier over chunks
    where regex induction didn't extract a field, emitting prose spans
    (cause / fix / rationale / decision / outcome / code_ref / data_metric)
    into `chunk['metadata']['induced_spans']`.

      enabled          Master switch (default False).
      bundle_path      Path to the LoRA bundle directory. Relative paths
                       resolve from repo_root. Default `.daecore/lora-p5a/`.
      score_threshold  Baseline mean-token-prob floor for `code_ref`.
                       `span_classifier.apply()` promotes this scalar to
                       a per-label dict (saturating labels stricter,
                       rare labels more permissive). Default 0.30 is
                       the eval-validated baseline that hit 85% precision
                       / 89% coverage on synthetic-dirty-corpus-v1.
                       Pass higher (e.g. 0.40) for stricter precision.
    """
    enabled: bool = False
    bundle_path: str = '.daecore/lora-p5a'
    score_threshold: float = 0.30


@dataclass(frozen=True)
class InduceConfig:
    """`[induce]` table — controls the auto-induction pass.

    Auto-induction exposes four user-facing knobs here. Per-chunk provenance is
    structural and runs unconditionally on every chunk.

      enabled               Master switch. False → no induction pass ever runs;
                            sidecar (if present) is still applied at read time.
      confidence_threshold  Min `evidence_count / evidence_total` for a
                            candidate to promote. Default 0.20 (lowered
                            from 0.70 after dirty-corpus measurement).
      min_corpus_size       Min chunks-per-shape before any rule is mined.
                            Below the floor, the shape is skipped entirely.
      reinduce_on_index     When True, every index pass re-checks the corpus
                            signature and re-induces on drift. When False,
                            induction is `daecore reindex --induce` only.
      classifier            LoRA span classifier opt-in; see
                            InduceClassifierConfig.
    """
    enabled: bool = False
    # 0.20 default (lowered from 0.70 after dirty-corpus-v1 measurement
    # 2026-05-13): heterogeneous corpora with mixed record schemas only
    # have ~30-40% per-field frequency. 0.70 calibration assumed all-one-
    # schema corpora and dropped coverage to 0% on realistic team archives.
    # 0.20 trades some false-positive risk for usable out-of-box behavior;
    # parser_trace records every rule firing for audit.
    confidence_threshold: float = 0.20
    min_corpus_size: int = 10
    reinduce_on_index: bool = False
    classifier: InduceClassifierConfig = field(default_factory=InduceClassifierConfig)


@dataclass(frozen=True)
class ScopeConfig:
    """`[scope]` table — recall scope filter behaviour.

    Three modes:
      ``strict``   current workspace only (scope == current workspace scope)
      ``relaxed``  current workspace + records with no scope set
      ``all``      every opted-in workspace (no scope filtering)

    ``mode`` is the active mode.  ``_auto_detected`` records whether the
    mode was set by the toml override (False) or by auto-detect logic
    (True).  Auto-detect fires at install time and on
    ``daecore install --check``.

    Auto-detect rule:
      * Empty store or one distinct scope → ``relaxed``
      * ≥2 distinct scopes → ``strict``
    Explicit ``[scope] mode = ...`` in ``daecore.toml`` always wins.
    """
    mode: str = "relaxed"
    _auto_detected: bool = True


@dataclass(frozen=True)
class SalienceConfig:
    """`[salience]` table — efferent firing-engine knobs.

    The operator surface for the firing pipeline. ``relevance_threshold`` /
    ``advisory_token_budget`` / ``fire_unverified`` map onto the pure
    ``GateConfig`` the attention gate consumes; ``enabled`` is the kill switch
    read at the daemon ``/salience/evaluate`` route and the host relay. Per-rule
    cooldown / fire-cap live on each rule's ``trigger_condition`` (not here), and
    the budget is a single per-session global (no per-zone cap in v1).

    ``fire_unverified`` is the sole loosening of the fail-closed pedigree floor;
    leaving it on raises a persistent doctor signal (see doctor checks).
    """
    enabled: bool = True
    fire_unverified: bool = False
    relevance_threshold: float = 0.30
    advisory_token_budget: int = 1500


VALID_CROSS_WORKSPACE_DEFAULTS = ("all", "active")


@dataclass(frozen=True)
class CrossWorkspaceConfig:
    """`[recall.cross_workspace]` — default recall scope across absorbed workspaces.

    Only meaningful in global (multi-workspace) mode. ``default``:
      ``active``  (shipped default) a bare recall narrows the CORPUS to the
                  active workspace (set via ``daecore use`` /
                  ``set_active_workspace``), falling back to all-merged when no
                  active workspace is set — so a bare recall never errors.
      ``all``     a bare recall spans EVERY registered workspace — the
                  intentionally-merged posture (your own repos, all at once).

    A per-call ``workspaces=`` argument on a recall tool always overrides this
    default. Memory recall is unaffected by this switch in the current release —
    cross-workspace memory stays visible; per-workspace memory isolation is a
    future multi-client posture. Query-time only — deliberately NOT part of
    ``index_signature`` (changing it must never trigger an index rebuild).
    """
    default: str = "active"


@dataclass(frozen=True)
class Config:
    repo_root: Path
    config_path: Path | None
    index_path: Path
    embedder_model: str
    reranker_model: str
    fusion: FusionConfig
    sources: tuple[SourceConfig, ...]
    graph: GraphConfig
    live_reindex: LiveReindexConfig = field(default_factory=LiveReindexConfig)
    induce: InduceConfig = field(default_factory=InduceConfig)
    daemon: DaemonConfig = field(default_factory=DaemonConfig)
    update: UpdateConfig = field(default_factory=UpdateConfig)
    mcp: McpConfig = field(default_factory=McpConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    scope: ScopeConfig = field(default_factory=ScopeConfig)
    spatial_bias: SpatialBiasConfig = field(default_factory=SpatialBiasConfig)
    salience: SalienceConfig = field(default_factory=SalienceConfig)
    cross_workspace: CrossWorkspaceConfig = field(default_factory=CrossWorkspaceConfig)
    # Deterministic facet pins (RFC §4 hatch). Parsed from `[[overrides]]`;
    # consumed by the ingest-time facet resolver. Hashed into
    # `index_signature` because a pin change re-stamps chunk facets.
    overrides: tuple[OverrideConfig, ...] = ()
    # Ingestion-root authority labels (RFC §5). Parsed from `[[roots]]`; stamp
    # the `authority` facet by longest-path match. Hashed into `index_signature`
    # (an authority change re-stamps + re-bridges epistemic_class).
    roots: tuple[RootConfig, ...] = ()
    # Per ADR `2026-05-08-daecore-memory-write-policy.md` Decision 6 the
    # generated-memory store moves from `<repo_root>/.daecore/memory/` to a
    # user-home location so memories are portable across workspaces. None
    # falls back to the per-repo path inside `MemoryStore` (preserves
    # back-compat for tests / scripts that construct stores without a
    # full Config).
    memory_root: Path | None = None
    # Multi-workspace fields (global-index mode). `is_global` is True when a
    # `~/.daecore/config.toml` registry exists — the index lives at
    # `~/.daecore/index.db` and every chunk is tagged with `workspace_id`.
    # `workspace_id` is the active workspace's id (set by the global build /
    # absorb per-workspace pass; None in single-repo mode). `registry_signature`
    # is the global index's `config_hash` (registry membership + embedder),
    # used instead of `index_signature()` for stale detection in global mode.
    is_global: bool = False
    workspace_id: str | None = None
    registry_signature: str | None = None

    def index_signature(self) -> str:
        """Stable hash of the config fields that affect the index *contents*.

        Mtime-only stale checks miss config changes — swapping the
        embedder, adding a source, or changing a `parser_options` dict
        leaves the index "fresh" by mtime even though every chunk is
        now wrong. The indexer writes this signature to
        `daecore_meta.config_hash`; `_index_is_stale` reads it back and
        marks the index stale on mismatch.

        `repo_root` is included as a defense-in-depth measure: even if
        a user shares a global index path between two repos with
        identical `[[sources]]` shapes, the signature will differ and
        the index will refuse to serve the wrong repo's chunks (it
        will rebuild instead). The per-repo default index path is the
        primary defense; this is the secondary one.

        Excluded: reranker_model (query-time only), fusion (query-time),
        index_path (location, not contents).

        Included: `[induce]` and `[induce.classifier]` knobs that drive
        what fields/spans get persisted into chunks. Toggling induction,
        changing the confidence threshold, swapping the classifier
        bundle, or changing the score threshold all alter persisted
        chunk metadata; if those weren't hashed, an existing DB would
        be served as "fresh" while every chunk carries the old labels.
        Sidecar identity (`.daecore/induced-rules.json` path + mtime_ns)
        is hashed so re-mining new rules invalidates the index even
        when the toml file is unchanged.

        Behavior note: `embedder_model` is the *resolved* (env-then-toml-
        then-default) value. Switching `DAECORE_EMBED_MODEL` between
        sessions WILL flip the signature and force a rebuild on next
        access. This is intentional — query embeddings produced by a
        different model than the stored vectors give garbage retrieval,
        so the cache MUST invalidate when the model changes, regardless
        of whether the swap came from env or toml.
        """
        import hashlib as _hashlib
        import json as _json
        # Sidecar fingerprint: presence + mtime is enough. Hashing file
        # contents on every index_signature() call would be wasted I/O on
        # the watcher hot path; a touch without content change is a
        # spurious invalidation but cheaper than a stale signature.
        sidecar_fp: str | None = None
        if self.repo_root is not None:
            try:
                sidecar = self.repo_root / '.daecore' / 'induced-rules.json'
                st = sidecar.stat()
                sidecar_fp = f'{sidecar.name}:{st.st_mtime_ns}'
            except (OSError, FileNotFoundError):
                sidecar_fp = None
        payload = {
            'embedder_model': self.embedder_model,
            'repo_root': str(self.repo_root.resolve()) if self.repo_root else '',
            'sources': [
                {
                    'name': s.name,
                    'path': s.path,
                    'path_glob': s.path_glob,
                    'glob': s.glob,
                    'recursive': s.recursive,
                    'parser': s.parser,
                    'reconstitute': s.reconstitute,
                    'parser_options': s.parser_options,
                    'exclude_globs': list(s.exclude_globs),
                    'embedding_eligible': s.embedding_eligible,
                }
                for s in self.sources
            ],
            'overrides': [
                {
                    'path_glob': o.path_glob,
                    'content_type': o.content_type,
                    'authority': o.authority,
                    'lifecycle': o.lifecycle,
                }
                for o in self.overrides
            ],
            'roots': [
                {'path': r.path, 'authority': r.authority} for r in self.roots
            ],
            'graph': {
                'enabled': self.graph.enabled,
                'patterns': [{'type': p.type, 'regex': p.regex} for p in self.graph.patterns],
            },
            'induce': {
                'enabled': self.induce.enabled,
                'confidence_threshold': self.induce.confidence_threshold,
                'min_corpus_size': self.induce.min_corpus_size,
                'reinduce_on_index': self.induce.reinduce_on_index,
                'classifier': {
                    'enabled': self.induce.classifier.enabled,
                    'bundle_path': self.induce.classifier.bundle_path,
                    'score_threshold': self.induce.classifier.score_threshold,
                },
            },
            'sidecar': sidecar_fp,
        }
        canonical = _json.dumps(payload, sort_keys=True, separators=(',', ':'))
        return _hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]
