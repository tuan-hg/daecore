"""Config dataclasses and schema-level constants for daecore."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Bump when the daecore.toml schema breaks back-compat. Mismatches surface
# as a hard error from `load_config`; users see the conflict immediately.
CONFIG_SCHEMA_VERSION = 1

# Every registered workspace shares the installation-global logical index base
# at ``~/.daecore/index.db``; rows carry workspace provenance and the active
# pointer selects one immutable generation. ``[index].path`` or
# ``DAECORE_INDEX`` can explicitly relocate that logical base.
DEFAULT_EMBED_MODEL = "Alibaba-NLP/gte-modernbert-base"
DEFAULT_RERANKER_MODEL = "daecore/gte-reranker-modernbert"
DEFAULT_FUSION_MODE = "rrf"
DEFAULT_FUSION_ALPHA = 0.6
DEFAULT_RRF_K = 60

VALID_FUSION_MODES = {"rrf", "tm2c2"}


class ConfigError(ValueError):
    """Raised when daecore.toml is invalid or schema_version mismatches."""


RETIRED_CONFIG_KEYS = frozenset({"graph", "overrides", "roots"})


def validate_current_config_data(data: dict[str, Any]) -> None:
    """Validate structural fields owned by the current configuration schema."""

    retired = sorted(RETIRED_CONFIG_KEYS.intersection(data))
    if retired:
        raise ConfigError(
            "daecore.toml: retired configuration table(s): "
            + ", ".join(retired)
            + " — these features were removed; delete the table(s) to proceed"
        )
    sources = data.get("sources", [])
    if not isinstance(sources, list):
        raise ConfigError("daecore.toml: [[sources]] must be an array of tables")
    for index, source in enumerate(sources):
        if not isinstance(source, dict):
            raise ConfigError(f"daecore.toml: sources[{index}] must be a table")
        if not str(source.get("name") or "").strip() or not str(
            source.get("path") or source.get("path_glob") or ""
        ).strip():
            raise ConfigError(
                f"daecore.toml: sources[{index}] requires name and path or path_glob"
            )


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
    # zero-result routing nudge so an agent picks the right recall tool
    # for the question it actually has. Excluded from
    # `index_signature` — purely query-time metadata.
    purpose: str = ""
    examples: tuple[str, ...] = ()
    # Whether this source's chunks are eligible for COMPREHENSION-CLASSIFIER
    # stamping of the content_types facet set. Default ON: the promoted
    # classifier is the portable, content-based facet authority. The
    # Deterministic frontmatter ``type`` still wins
    # when present and are UNGATED; this flag only governs the learned
    # generalization. Set False to opt a source OUT (e.g. synthetic/generated
    # data whose inferred facets would be noise). With no model bundle the
    # pass falls back to deterministic/NULL, so default-ON costs a model-less
    # workspace only a cheap availability check. Part of index_signature
    # (a change re-stamps facets).
    embedding_eligible: bool = True
    sealed: bool = False
    sealed_globs: tuple[str, ...] = ()
    # Resolved admission provenance. These fields are internal build facts,
    # not user-authored TOML knobs: an explicit ``[[sources]]`` entry is
    # declared, while the two discovery paths stamp cascade or convention.
    origin: str = "declared"
    origin_subtype: str | None = None

    def __post_init__(self) -> None:
        valid = {
            ("declared", None),
            ("discovered", "cascade"),
            ("discovered", "convention"),
        }
        if (self.origin, self.origin_subtype) not in valid:
            raise ValueError(
                "source admission provenance must be declared, "
                "discovered.cascade, or discovered.convention"
            )
        if any(not str(pattern).strip() for pattern in self.sealed_globs):
            raise ValueError("sealed_globs entries must not be empty")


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

    Per-file trailing debounce: a file re-indexes `quiet_window_ms` after
    ITS last edit, but no later than `max_wait_ms` after its first pending
    edit. The quiet window gives a doc under active editing a settle period;
    the max-wait cap bounds staleness so a continuously-touched file still
    gets indexed. Timers are per-file, so a hot file never starves indexing
    of quiet files.

    `enabled`, `quiet_window_ms`, and `max_wait_ms` apply at daecore-mcp
    startup; mid-session changes require a server restart.
    """
    enabled: bool = True
    quiet_window_ms: int = 10000
    max_wait_ms: int = 60000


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

    `auto_reconcile` gates the daemon's boot-time convergence executor: when
    True (default) it auto-runs only CHEAP reconciles (e.g. reclassify) in the
    background; EXPENSIVE rebuilds (schema / embedder re-index) ALWAYS stay
    operator-triggered regardless. False disables background convergence
    entirely, so every drift waits for an explicit `daecore reconcile`.
    """
    auto: bool | None = None
    auto_reconcile: bool = True


@dataclass(frozen=True)
class McpConfig:
    """`[mcp]` table — MCP server behavior."""
    rate_limit_per_min: int = 60
    # 30s headroom over a cold/contended daemon: the first tool after an idle gap
    # can queue behind a warmup or a stacked retrieval, and a too-tight cap turns
    # that into a spurious relay timeout (read as "unreachable").
    tool_timeout_sec: float = 30.0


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
                            signature and re-induces on drift. When False, the
                            existing on-disk sidecar is trusted and no
                            re-induction runs automatically (flip this to True,
                            or remove the sidecar, to force a fresh pass).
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
class SalienceConfig:
    """`[salience]` table — efferent firing-engine knobs.

    The operator surface for the firing pipeline. ``relevance_threshold`` /
    ``advisory_token_budget`` / ``fire_unverified`` / ``nudge_cooldown_seconds``
    map onto the pure ``GateConfig`` the attention gate consumes; ``enabled`` is
    the kill switch read at the daemon ``/salience/evaluate`` route and the host
    relay. Inference is the sole firing model (no explicit-rule cooldown / fire
    cap); the budget is a single per-session global (no per-zone cap in v1),
    released gradually via ``budget_drip_floor_tokens`` /
    ``budget_drip_rate_tokens_per_eval`` rather than opened in full up front.

    ``nudge_cooldown_seconds`` frequency-caps the generic "utilize Daecore"
    adoption reminder that surfaces when nothing FIREs. 0 (the default) disables
    nudging — activation is an operator opt-in at deploy.

    ``fire_unverified`` is the sole loosening of the fail-closed pedigree floor;
    leaving it on raises a persistent doctor signal (see doctor checks).
    """
    enabled: bool = True
    fire_unverified: bool = False
    relevance_threshold: float = 0.30
    # Higher relevance bar for the observation facet to PUSH pre-attentively (the
    # least-actionable residual facet); other facets use `relevance_threshold`.
    observation_relevance_threshold: float = 0.50
    advisory_token_budget: int = 15000
    # The per-eval ceiling drips in rather than opening at `advisory_token_budget`
    # immediately: available budget = min(advisory_token_budget, budget_drip_floor_tokens
    # + budget_drip_rate_tokens_per_eval * evals_seen). A short session cannot spend
    # the whole per-session budget on its first eligible fire. Setting the rate to 0
    # with the floor at or above the total collapses to the old flat-budget behavior.
    budget_drip_floor_tokens: int = 2000
    budget_drip_rate_tokens_per_eval: int = 100
    # Items per fire (top-K) and the minimum evaluations (≈ tool calls) between
    # fires. Together they keep each fire small and pace fires across the session,
    # so a window's budget is well-distributed instead of spent in an early burst.
    max_fire_items: int = 3
    fire_min_gap_evals: int = 5
    nudge_cooldown_seconds: int = 0


VALID_CROSS_WORKSPACE_DEFAULTS = ("all", "active", "global")


@dataclass(frozen=True)
class CrossWorkspaceConfig:
    """`[recall.cross_workspace]` — default recall scope across absorbed workspaces.

    Only meaningful in global (multi-workspace) mode. ``default``:
      ``global``  explicit relevance-first posture: a bare recall spans EVERY
                  workspace, but the active workspace (set via ``daecore use`` /
                  ``set_active_workspace``) is a RANKING PRIOR, not a hard
                  filter. Local rows (active workspace) are dense-floor-exempt
                  and score-boosted; foreign rows must first clear an
                  embedder-calibrated foreign dense-floor to be admitted, then
                  compete on the boosted blended score. Irrelevant foreign
                  disappears; relevant foreign surfaces; local is never
                  suppressed. Falls back gracefully to pure relevance when no
                  active workspace is set.
      ``active``  (default) hard isolation: a bare recall narrows the CORPUS to
                  the request workspace, then the active pointer. If neither
                  resolves, the corpus channel is empty; it never widens.
      ``all``     a bare recall spans EVERY registered workspace with NO boost —
                  pure relevance, the intentionally-merged posture (your own
                  repos, all at once, no local prior).

    A per-call ``workspaces=`` argument on a recall tool always overrides this
    default; ``workspaces='active'`` / ``workspaces='<id>'`` stays the explicit
    HARD-ISOLATION override (fail-closed if unresolvable), ``workspaces='all'``
    stays pure relevance. The local-boost magnitude and foreign dense-floor are
    flagged params (``DAECORE_RECALL_LOCAL_BOOST`` / ``DAECORE_RECALL_FOREIGN_FLOOR``)
    with conservative defaults, tuned by eval. They apply only to an explicitly
    merged corpus posture. Store-owned authored/generated, imported, and derived
    memory is installation-global and workspace-invariant. Query-time only —
    deliberately NOT part of ``index_signature``
    (changing it must never trigger an index rebuild).
    """
    default: str = "active"


@dataclass(frozen=True)
class MaintenanceConfig:
    """`[maintenance]` table — autonomous daemon maintenance tasks.

    Both tasks are DEFAULT-OFF so a clean install changes nothing. Enable
    per-task to let the daemon run memory decay sweeps and coactivation
    synthesis on a configurable interval.

      decay_enabled        Arm the periodic ``apply_decay`` sweep (default False).
      synthesis_enabled    Arm the periodic ``synthesize_coactivations`` pass
                           (default False).
      interval_sec         How often each enabled task fires, in seconds.
                           Default 86400 (daily). Must be >= 1.
    """
    decay_enabled: bool = False
    synthesis_enabled: bool = False
    interval_sec: int = 86400


@dataclass(frozen=True)
class MemoryConfig:
    """`[memory]` table — generated-memory write-path knobs.

    ``near_dup_dedup`` is the kill switch for the write-time near-duplicate
    gate (suppress-and-reinforce). DEFAULT-ON: an exact-id MISS embeds
    the incoming content and (when the daemon wired a probe) reinforces the
    nearest PROJECTED memory whose cosine clears ``near_dup_threshold`` instead
    of accumulating a twin; the incoming wording is preserved as an alternate
    phrasing, while the existing record's classifier stamp and facet confidence
    remain unchanged.
    Set False to restore the pre-gate baseline (probe never consulted; every
    reworded write inserts a brand-new record). The gate is doubly inert without
    a wired probe (bare engine / cold daemon), so it always fails safe to INSERT.

    ``near_dup_threshold`` is the cosine bar (raw cosine in [0,1], NOT the
    RRF-fused recall score). The default 0.94 was calibrated against the live
    operator store (~1009 memories): every nearest-neighbour pair at or above
    0.93 was a true restatement (zero false-suppress) and the first
    distinct-but-similar pairs appear at ~0.92, so 0.94 keeps a safety margin —
    biased toward INSERT so a false suppress (silently dropping a genuinely-new
    write) stays rare. When the gate is disabled this value is inert.
    """
    near_dup_dedup: bool = True
    near_dup_threshold: float = 0.94


@dataclass(frozen=True)
class DiscoveryConfig:
    """`[discovery]` table — the two-lane hybrid admission kill switch.

    Two-lane hybrid discovery: a `daecore.toml` with `[[sources]]` keeps
    those sources SOVEREIGN --
    they bypass the admission cascade entirely (operator intent: purpose
    lines, facet seeds, parser routing, authority). `cascade` controls
    whether a SECOND discovery lane ALSO sweeps the remainder of the repo
    (every path not already resolved by a declared source, minus
    `.daecoreignore`) through the same admission cascade a toml-less
    workspace uses, merging any newly-admitted files into the served source
    list. Declared sources are never touched in identity -- the discovery
    lane only ADDS paths the declared sources don't already resolve to.

    Default True (install-everything): a daecore.toml author gets
    full-repo coverage without hand-declaring every corpus dir.
    Set False to fall back to declared-lane-only -- the pre-hybrid behavior,
    and the operational kill switch if a real-world repo surfaces a
    pathological admission pattern post-ship.

    `cascade_explicit` is True iff the operator explicitly set `[discovery]
    cascade = true|false` in daecore.toml (a `cascade` key present in the
    parsed `[discovery]` table) -- False when the `[discovery]` table is
    absent, or present without a `cascade` key, i.e. whenever `cascade` above
    is standing on its class default rather than an operator choice. Pure
    observability: it lets doctor's cascade-broadened notice
    (`doctor.checks._check_discovery_cascade_notice`) self-silence once the
    operator has made an explicit choice either way, for a workspace that
    declared narrow `[[sources]]` before this two-lane feature existed and
    would otherwise have its corpus silently broadened by the cascade
    default with no operator signal. Deliberately EXCLUDED from
    `index_signature` (unlike `cascade` itself, which IS hashed there) --
    flipping this flag never changes what gets indexed, so it must never
    force a re-embed.
    """
    cascade: bool = True
    # Set by the loader from raw TOML key presence (`'cascade' in d`), never
    # by the operator directly -- see the docstring above and
    # `config.loader._parse_discovery`.
    cascade_explicit: bool = False


def _effective_embedder_max_seq(embedder_model: str) -> int:
    """Resolved dense truncation window (``max_seq_len``) for ``embedder_model``.

    Reads the per-embedder ``EmbedModelSpec.max_seq_len`` -- the effective
    clamp the encoder is actually staged at -- NOT the global
    ``inference.sequence_budget.DENSE_SEQUENCE_BUDGET`` constant. The budget is
    per-embedder: a ModernBERT-family default is clamped at 1024 (rotary
    positions generalize past the tuned length), while a BERT-family bundle
    stays at its native 512. Reading the spec keeps the fingerprint correct and
    forward-compatible regardless of which embedder is configured.

    Falls back to ``DENSE_SEQUENCE_BUDGET`` when the model has no registered
    spec (a fastembed-native id, or a bare test string), so the value is always
    defined. Imported lazily so ``config`` carries no model-layer import at
    module load, and so a ``max_seq_len`` change in the registry flows straight
    into this fingerprint with no config-side edit.
    """
    from daecore.inference.model_registry import get_embed_spec
    from daecore.inference.sequence_budget import DENSE_SEQUENCE_BUDGET
    spec = get_embed_spec(embedder_model)
    return spec.max_seq_len if spec is not None else DENSE_SEQUENCE_BUDGET


def _reranker_passage_geometry_identity(reranker_model: str) -> str | None:
    """Return the registered contract fields that constrain stored passages."""

    from daecore.inference.lora_reranker import RERANK_BUNDLE_SPECS

    spec = RERANK_BUNDLE_SPECS.get(str(reranker_model))
    if spec is None or spec.sequence_profile is None:
        return None
    identity = spec.passage_geometry_identity()
    if identity is None:
        raise ConfigError("registered reranker has no passage geometry identity")
    return str(identity["sha256"])


@dataclass(frozen=True)
class Config:
    repo_root: Path
    config_path: Path | None
    index_path: Path
    embedder_model: str
    reranker_model: str
    fusion: FusionConfig
    sources: tuple[SourceConfig, ...]
    # `[discovery]` table -- two-lane hybrid admission kill switch. Defaulted
    # so existing callers that construct `Config(...)` without it (tests,
    # hand-built sub-configs) keep working unchanged.
    discovery: DiscoveryConfig = field(default_factory=DiscoveryConfig)
    live_reindex: LiveReindexConfig = field(default_factory=LiveReindexConfig)
    induce: InduceConfig = field(default_factory=InduceConfig)
    daemon: DaemonConfig = field(default_factory=DaemonConfig)
    update: UpdateConfig = field(default_factory=UpdateConfig)
    mcp: McpConfig = field(default_factory=McpConfig)
    spatial_bias: SpatialBiasConfig = field(default_factory=SpatialBiasConfig)
    salience: SalienceConfig = field(default_factory=SalienceConfig)
    cross_workspace: CrossWorkspaceConfig = field(default_factory=CrossWorkspaceConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    maintenance: MaintenanceConfig = field(default_factory=MaintenanceConfig)
    # Generated memory is installation-global, so the store lives under the
    # user home rather than `<repo_root>/.daecore/memory/`. None
    # falls back to the per-repo path inside `MemoryStore` (preserves
    # back-compat for tests / scripts that construct stores without a
    # full Config).
    memory_root: Path | None = None
    # Global-index mode fields. `is_global` is set True by the loader for all
    # served configs — the index lives at `~/.daecore/index.db` and every chunk
    # is tagged with `workspace_id`. Default False for hand-built / sub-configs
    # (e.g. per-workspace indexer.py sub-configs which legitimately use the
    # else-branch of index_signature logic). `workspace_id` is the active
    # workspace's id (set by the global build / absorb per-workspace pass; None
    # for the top-level daemon config). `registry_signature` is the global
    # index's `config_hash` (registry membership + embedder), used instead of
    # `index_signature()` for stale detection in global mode.
    is_global: bool = False
    workspace_id: str | None = None
    registry_signature: str | None = None
    # Build-transient snapshot from the exact convention-discovery admission
    # pass. It is never parsed from TOML and never contributes to the config
    # signature; index publication revalidates it before persisting metadata.
    discovery_inventory: Any | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    # Full decision receipt paired with ``discovery_inventory``. This is
    # build-transient evidence, never TOML input and never part of config
    # identity. Indexing projects it into the generation-scoped report.
    admission_report: Any | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    discovery_snapshot_required: bool = field(
        default=False,
        repr=False,
        compare=False,
    )
    discovery_content_snapshot_store: Any | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def index_signature(self, *, full: bool = False) -> str:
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

        Excluded: fusion (query-time), index_path (location, not contents),
        and cross_workspace (query-time recall scope). A registered reranker's
        passage-geometry contract is included because it shares persisted
        passage bytes with dense retrieval; its model and score semantics stay
        query-time-only. Unregistered rerankers remain query-time-only.

        Included (kill-switch promptness): `discovery.cascade` AND a content
        hash of the workspace `.daecoreignore`. The earlier rationale that
        `cascade` was a pure pass-through to `sources` (so it needed no direct
        hashing) was WRONG on the real registry-fold path:
        `loader._compute_registry_signature` resolves every workspace with
        `skip_discovery_lane=True`, so the discovery-lane's merged sources
        NEVER enter the fold. Flipping `cascade=false` (the operator kill
        switch) or adding a `.daecoreignore` entry against a declared source
        would otherwise leave the signature identical -- no auto-rebuild, and
        discovery/ignored content persists until a manual refresh. Hashing both
        directly closes that side channel so the toggle reads the index stale
        promptly.

        Included (embedding geometry): the resolved embedder's dense truncation
        window (`_effective_embedder_max_seq`). Two indexes built at different
        `max_seq_len` clamps are DIFFERENT dense geometries even when the
        embedder model id AND dim are identical, so neither the `embedder_model`
        field here nor `_read_existing_embeddings` (which keys on model-id/dim)
        observes the change. Without this a clamp change (e.g.
        `DENSE_SEQUENCE_BUDGET` 512->1024) would read the index as fresh and
        permanently mix 512- and 1024-truncated vectors on the deep tail.

        Included: `[induce]` and `[induce.classifier]` knobs that drive
        what fields/spans get persisted into chunks. Toggling induction,
        changing the confidence threshold, swapping the classifier
        bundle, or changing the score threshold all alter persisted
        chunk metadata; if those weren't hashed, an existing DB would
        be served as "fresh" while every chunk carries the old labels.
        Sidecar identity is content-addressed so re-mining new rules
        invalidates the index while a metadata-only file touch does not.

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
        # The generated sidecar is small and semantic. Hashing its bytes keeps
        # freshness and resumability stable across metadata-only file touches.
        sidecar_fp: str | None = None
        if self.repo_root is not None:
            try:
                sidecar = self.repo_root / '.daecore' / 'induced-rules.json'
                sidecar_fp = _hashlib.sha256(sidecar.read_bytes()).hexdigest()
            except (OSError, FileNotFoundError):
                sidecar_fp = None
        # `.daecoreignore` fingerprint: CONTENT hash, matching the sidecar
        # policy above. The file is tiny (a handful of gitignore-style
        # lines), so hashing it on the hot path is negligible, and a content
        # hash means only a real edit -- not a bare touch -- flips the
        # signature. An absent file contributes None (a no-op), so workspaces
        # without one are unaffected; adding the first entry moves
        # None -> a hash and reads the index stale, exactly as intended.
        ignore_fp: str | None = None
        if self.repo_root is not None:
            try:
                ignore_bytes = (self.repo_root / '.daecoreignore').read_bytes()
                ignore_fp = _hashlib.sha256(ignore_bytes).hexdigest()[:16]
            except FileNotFoundError:
                ignore_fp = None
        from daecore.inference.model_registry import embed_model_fingerprint

        reranker_geometry = _reranker_passage_geometry_identity(self.reranker_model)
        payload = {
            "embedder_model": self.embedder_model,
            "reranker_passage_geometry_sha256": reranker_geometry,
            # A registered model can change weights or tokenizer under the
            # same public id. Bind its pinned artifact identity so that change
            # reads the existing index stale instead of mixing vector spaces.
            'embedder_fingerprint': embed_model_fingerprint(self.embedder_model),
            # Resolved dense truncation window: two indexes at different
            # `max_seq_len` clamps are different geometries even at the same
            # model id + dim (see docstring "embedding geometry").
            'embedder_max_seq': _effective_embedder_max_seq(self.embedder_model),
            # `[discovery] cascade` kill switch + `.daecoreignore` edits are
            # BOTH folded here so flipping either reads the index stale
            # promptly (see docstring "kill-switch promptness"). NOTE:
            # `discovery.cascade_explicit` is deliberately NOT hashed here --
            # it is an observability-only flag (see `DiscoveryConfig`
            # docstring) that never changes indexing behavior, so folding it
            # in would force a spurious re-embed on every explicit-choice
            # flip (e.g. an operator setting `cascade = true` to silence the
            # doctor notice, with no actual change to `cascade`'s value).
            'discovery_cascade': self.discovery.cascade,
            'daecoreignore': ignore_fp,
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
                    'sealed': s.sealed,
                    'sealed_globs': list(s.sealed_globs),
                    'origin': s.origin,
                    'origin_subtype': s.origin_subtype,
                }
                for s in self.sources
            ],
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
        digest = _hashlib.sha256(canonical.encode('utf-8')).hexdigest()
        return digest if full else digest[:16]
