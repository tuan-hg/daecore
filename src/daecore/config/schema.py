"""Config dataclasses and schema-level constants for daecore."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from daecore.model_ids import (
    EMBEDDER_MODEL_ID,
    RERANKER_MODEL_ID,
)

DEFAULT_EMBED_MODEL = EMBEDDER_MODEL_ID
DEFAULT_RERANKER_MODEL = RERANKER_MODEL_ID

# Shape token for normalized source payloads used by one-time repository
# intake and generation-pinned source manifests. This is deliberately not the
# live configuration-authority schema, which is owned by
# ``config.authority.AUTHORITY_SCHEMA_VERSION``.
SOURCE_CONFIG_SCHEMA_VERSION = 1

# Every registered workspace shares the installation-global logical index base
# at ``~/.daecore/index.db``; rows carry workspace provenance and the active
# pointer selects one immutable generation. ``[index].path`` in the
# configuration authority can explicitly relocate that logical base.


class ConfigError(ValueError):
    """Raised when configuration input is invalid."""


class RetiredConfigKeyError(ConfigError):
    """An explicit configuration still contains a removed setting."""


RETIRED_GLOBAL_CONFIG_MESSAGES = {
    "fusion": (
        "[fusion] is retired: the release owns ranking; remove the table"
    ),
    "recall": (
        "[recall] is retired: each request supplies its workspace scope; "
        "remove the table"
    ),
    "embedder": (
        "[embedder] is retired: Daecore ships one release-fixed embedder; "
        "remove the table"
    ),
    "reranker": (
        "[reranker] is retired: Daecore ships one release-fixed reranker; "
        "remove the table"
    ),
    "induce": (
        "[induce] is retired: structural parsing and parser provenance are "
        "deterministic, and the former rule-mining metadata had no retrieval "
        "consumer; remove the table"
    ),
}
RETIRED_GLOBAL_CONFIG_TABLES = frozenset(RETIRED_GLOBAL_CONFIG_MESSAGES)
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
    retired_global = sorted(RETIRED_GLOBAL_CONFIG_TABLES.intersection(data))
    if retired_global:
        raise ConfigError(
            "daecore.toml: retired configuration table(s): "
            + ", ".join(retired_global)
            + " — "
            + "; ".join(
                RETIRED_GLOBAL_CONFIG_MESSAGES[name] for name in retired_global
            )
            + "; delete the table(s) to proceed"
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
    # for the question it actually has. Excluded from the workspace-local
    # chunk signature, but included in the authority publication identity so
    # edits become visible only with the matching generation.
    purpose: str = ""
    examples: tuple[str, ...] = ()
    # Whether this source's chunks are eligible for CLASSIFIER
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
class LiveReindexConfig:
    """`[live_reindex]` table — file-watcher-driven incremental updates.

    Watcher monitors source globs; on FS events it re-parses the touched
    file and applies a chunk-level diff (insert new, delete missing,
    leave unchanged). Whether it runs is owned by the installation policy set
    through ``daecore sync --auto`` / ``--off``.

    Per-file trailing debounce: a file re-indexes `quiet_window_ms` after
    ITS last edit, but no later than `max_wait_ms` after its first pending
    edit. The quiet window gives a doc under active editing a settle period;
    the max-wait cap bounds staleness so a continuously-touched file still
    gets indexed. Timers are per-file, so a hot file never starves indexing
    of quiet files.

    `quiet_window_ms` and `max_wait_ms` apply at daemon startup; mid-session
    changes require a restart.
    """
    quiet_window_ms: int = 10000
    max_wait_ms: int = 60000


@dataclass(frozen=True)
class PostureConfig:
    """`[posture]` table — principals trusted on the private home posture.

    The daemon home, relay directory, and pidfile are inspected for access
    granted beyond the owning user. A principal named here — a Windows SID
    such as `S-1-5-21-…-1001`, or an account name such as
    `CodexSandboxUsers` with or without the local machine's `MACHINE\\`
    prefix, matched case-insensitively — is reported as trusted with a
    detail naming the grant rather than as exposure, so a deliberate grant
    to a sandbox account does not fail Doctor. A principal of any other
    authority (a domain, `BUILTIN`, `NT AUTHORITY`) is named in full or by
    SID, so a same-named account elsewhere never inherits a local grant.
    The sandbox group of a host `daecore setup` manages (Codex's
    `CodexSandboxUsers` on Windows) is recognised without being listed.
    POSIX posture is mode bits and ownership only; the list has no effect
    there. Applies at daemon startup; a mid-session change requires a
    restart.
    """
    trusted_principals: tuple[str, ...] = ()


@dataclass(frozen=True)
class DaemonConfig:
    """`[daemon]` table — daemon lifetime policy.

    The daemon is demand-lived: it runs while attachments or in-flight work
    hold it and stops a fixed grace period after the final attachment
    disappears. `keep_running = true` suppresses that final-detach shutdown
    after the first demand start; it never starts the daemon at login or
    boot. There is no environment override and no idle timeout.
    """
    keep_running: bool = False


@dataclass(frozen=True)
class McpConfig:
    """`[mcp]` table — MCP server behavior."""
    rate_limit_per_min: int = 60
    # 30s headroom over a cold/contended daemon: the first tool after an idle gap
    # can queue behind a warmup or a stacked retrieval, and a too-tight cap turns
    # that into a spurious relay timeout (read as "unreachable").
    tool_timeout_sec: float = 30.0






@dataclass(frozen=True)
class MaintenanceConfig:
    """`[maintenance]` table — autonomous daemon maintenance tasks.

    Bounded artifact hygiene is default-on and may be disabled explicitly
    from the configuration authority; the environment switch remains an
    emergency override.

      artifact_prune_enabled  Run daily recovery-artifact and managed-model
                              cache collection (default True).
    There is no decay sweep: owned-memory attention is derived from typed
    lifecycle events and exact deadlines, so nothing periodically rewrites
    lifecycle state and no sweep can hide or delete a memory.
    """
    artifact_prune_enabled: bool = True


@dataclass(frozen=True)
class MemoryConfig:
    """Optional suggestions of similar owned memories after a distinct write.

    Hints use the warm searcher's raw cosine and never suppress a write or
    change another memory. The threshold controls which suggestions appear;
    it is neither a recall score nor proof that two claims are equivalent.
    Disabling hints avoids the similarity probe. Exact repeats still reaffirm.
    """
    similar_memory_hints: bool = True
    similar_memory_threshold: float = 0.94


@dataclass(frozen=True)
class DiscoveryConfig:
    """`[discovery]` table — the two-lane hybrid admission kill switch.

    A workspace authority stanza with ``[[sources]]`` keeps those sources
    sovereign:
    they bypass the admission cascade entirely (operator intent: purpose
    lines, facet seeds, parser routing, authority). `cascade` controls
    whether a SECOND discovery lane ALSO sweeps the remainder of the repo
    (every path not already resolved by a declared source, minus the composed
    authority ignore policy) through the same admission cascade a source-less
    stanza uses, merging any newly-admitted files into the served source
    list. Declared sources are never touched in identity -- the discovery
    lane only ADDS paths the declared sources don't already resolve to.

    Default True (install-everything): a declared-source stanza gets
    full-repo coverage without hand-declaring every corpus dir.
    Set False to fall back to declared-lane-only -- the pre-hybrid behavior,
    and the operational kill switch if a real-world repo surfaces a
    pathological admission pattern post-ship.

    `cascade_explicit` is True iff the operator explicitly set
    ``discovery.cascade = true|false`` in the workspace stanza -- False when
    the stanza's ``discovery`` table is
    absent, or present without a `cascade` key, i.e. whenever `cascade` above
    is standing on its class default rather than an operator choice. This
    preserves whether configuration rendering may write an explicit choice
    instead of treating the class default as operator intent. Deliberately EXCLUDED from
    `index_signature` (unlike `cascade` itself, which IS hashed there) --
    flipping this flag never changes what gets indexed, so it must never
    force a re-embed.
    """
    cascade: bool = True
    # Set by the loader from raw TOML key presence (`'cascade' in d`), never
    # by the operator directly -- see the docstring above and
    # `config.loader._parse_discovery`.
    cascade_explicit: bool = False


def effective_embedder_max_seq(embedder_model: str) -> int:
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
    from daecore.inference.model.registry import get_embed_spec
    from daecore.inference.sequence_budget import DENSE_SEQUENCE_BUDGET
    spec = get_embed_spec(embedder_model)
    return spec.max_seq_len if spec is not None else DENSE_SEQUENCE_BUDGET


def _reranker_passage_geometry_identity(reranker_model: str) -> str | None:
    """Return the registered contract fields that constrain stored passages."""

    from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS

    spec = RERANK_BUNDLE_SPECS.get(str(reranker_model))
    if spec is None or spec.sequence_profile is None:
        return None
    identity = spec.passage_geometry_identity()
    if identity is None:
        raise ConfigError("registered reranker has no passage geometry identity")
    return str(identity["sha256"])


@dataclass(frozen=True)
class ArchiveConfig:
    """Workspace-relative archive patterns; explicit live exceptions win."""

    sealed_globs: tuple[str, ...] = ()
    live_globs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ('sealed_globs', 'live_globs'):
            patterns = getattr(self, name)
            if not isinstance(patterns, tuple) or len(patterns) > 128:
                raise ValueError(f'archive.{name} must contain at most 128 patterns')
            for pattern in patterns:
                if not isinstance(pattern, str) or not pattern or pattern != pattern.strip() or len(pattern) > 1024:
                    raise ValueError(f'archive.{name} entries must be trimmed nonempty patterns of at most 1024 characters')
                normalized = pattern.replace('\\', '/')
                if (normalized.startswith(('/', '!')) or ':' in normalized or '..' in normalized.split('/')
                        or any(ord(character) < 32 for character in pattern)):
                    raise ValueError(f'archive.{name} must use workspace-relative patterns without negation or parent traversal')


@dataclass(frozen=True)
class Config:
    repo_root: Path
    config_path: Path | None
    index_path: Path
    embedder_model: str
    reranker_model: str
    sources: tuple[SourceConfig, ...]
    archive: ArchiveConfig = field(default_factory=ArchiveConfig, kw_only=True)
    # `[discovery]` table -- two-lane hybrid admission kill switch. Defaulted
    # so existing callers that construct `Config(...)` without it (tests,
    # hand-built sub-configs) keep working unchanged.
    discovery: DiscoveryConfig = field(default_factory=DiscoveryConfig)
    live_reindex: LiveReindexConfig = field(default_factory=LiveReindexConfig)
    daemon: DaemonConfig = field(default_factory=DaemonConfig)
    posture: PostureConfig = field(default_factory=PostureConfig)
    mcp: McpConfig = field(default_factory=McpConfig)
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
    # (e.g. the per-workspace sub-configs a build makes, which legitimately use the
    # else-branch of index_signature logic). `workspace_id` is the active
    # workspace's id (set by the global build / absorb per-workspace pass; None
    # for the top-level daemon config). `registry_signature` is the global
    # index's `config_hash` (registry membership + embedder), used instead of
    # `index_signature()` for stale detection in global mode.
    is_global: bool = False
    workspace_id: str | None = None
    registry_signature: str | None = None
    # Identity of the installation authority's hard-refresh plane. The index
    # location is operator-controlled; model geometry comes from the release.
    # Published generations persist this exact value so refresh/status compare against served reality, not merely
    # the daemon's boot state.  None is reserved for synthetic/legacy Config
    # objects that were not resolved from the configuration authority.
    authority_geometry_hash: str | None = None
    # Effective corpus ignore policy carried from the configuration
    # authority: the installation `[ignore]` layer for the top-level config,
    # or the composed global+stanza layers for a resolved workspace config.
    # Ordered raw pattern lines, evaluated last-match-wins. Carrying the
    # policy itself (not a repo-file fingerprint) keeps config identity
    # independent of repo-local file reads.
    ignore_patterns: tuple[str, ...] = ()
    # Canonical corpus-policy identity for a resolved workspace config
    # (`authority.workspace_policy_hash`). None for the top-level
    # installation config and for hand-built sub-configs.
    policy_hash: str | None = None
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

        Mtime-only stale checks miss changes — changing the release model
        identity, adding a source, or changing a `parser_options` dict
        leaves the index "fresh" by mtime even though every chunk is
        now wrong. The indexer writes this signature to
        `daecore_meta.config_hash`; `index_is_stale` reads it back and
        marks the index stale on mismatch.

        `repo_root` is included so two workspace configs with identical
        source shapes still have distinct content identities inside the
        shared index.

        Excluded: index_path (location, not contents). A registered reranker's
        passage-geometry contract is included because it shares persisted
        passage bytes with dense retrieval; its model and score semantics stay
        query-time-only. Unregistered rerankers remain query-time-only.

        Included (kill-switch promptness): `discovery.cascade` AND the
        carried `ignore_patterns` policy. Flipping `cascade=false` (the
        operator kill switch) or editing the ignore layers changes what the
        corpus contains, so both are hashed directly — restart, explicit
        refresh, and automatic policy rebuilds all share the same
        stale-index contract even if a filesystem event was missed. The
        policy is the config-carried composition from the configuration
        authority; repo-local `.daecoreignore` files no longer participate
        in config identity.

        Included (embedding geometry): the resolved embedder's dense truncation
        window (`effective_embedder_max_seq`). Two indexes built at different
        `max_seq_len` clamps are DIFFERENT dense geometries even when the
        embedder model id AND dim are identical, so neither the `embedder_model`
        field here nor `_read_existing_embeddings` (which keys on model-id/dim)
        observes the change. Without this a clamp change (e.g.
        `DENSE_SEQUENCE_BUDGET` 512->1024) would read the index as fresh and
        permanently mix 512- and 1024-truncated vectors on the deep tail.

        Behavior note: `embedder_model` is the release-resolved value. A
        Daecore upgrade that changes it flips the signature and forces a
        rebuild. Query embeddings from a different model than the stored
        vectors would produce invalid retrieval, so this identity remains
        explicit even though operators cannot configure it.
        """
        import hashlib as _hashlib
        import json as _json

        from daecore.inference.model.registry import embed_model_fingerprint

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
            'embedder_max_seq': effective_embedder_max_seq(self.embedder_model),
            # `[discovery] cascade` kill switch + the carried ignore policy
            # are BOTH folded here so flipping either reads the index stale
            # promptly (see docstring "kill-switch promptness"). NOTE:
            # `discovery.cascade_explicit` is deliberately NOT hashed here --
            # it is an observability-only flag (see `DiscoveryConfig`
            # docstring) that never changes indexing behavior, so folding it
            # in would force a spurious re-embed on every explicit-choice
            # flip (e.g. an operator setting `cascade = true` to silence the
            # doctor notice, with no actual change to `cascade`'s value).
            'discovery_cascade': self.discovery.cascade,
            'ignore_patterns': list(self.ignore_patterns),
            'archive': {'sealed_globs': list(self.archive.sealed_globs), 'live_globs': list(self.archive.live_globs)},
            'repo_root': str(self.repo_root.resolve()) if self.repo_root else '',
            'sources': [
                {
                    'name': s.name,
                    'path': s.path,
                    'path_glob': s.path_glob,
                    'glob': s.glob,
                    'recursive': s.recursive,
                    'parser': s.parser,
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
        }
        canonical = _json.dumps(payload, sort_keys=True, separators=(',', ':'))
        digest = _hashlib.sha256(canonical.encode('utf-8')).hexdigest()
        return digest if full else digest[:16]


# Codex renders one `approval_mode` value into every Daecore MCP tool block
# (`setup/templates/codex/config.toml.patch`). Closed set: Codex itself only
# recognizes these two approval modes for an MCP tool entry.
VALID_CODEX_APPROVAL_MODES = frozenset({'approve', 'auto'})


@dataclass(frozen=True)
class SetupConfig:
    """Parsed authority ``[setup.*]`` block, with defaults applied."""

    daemon_port: int = 7424
    daemon_bind_host: str = '127.0.0.1'
    # `[setup.codex] approval_mode` — rendered into every Daecore tool block in
    # the Codex config.toml template. Default 'approve' matches Codex's own
    # interactive-approval default. This is the ONLY way to change it: the
    # rendered block is Daecore-owned, and `daecore setup` / `daecore update`
    # force-converge it back to whatever this config resolves to on every run,
    # discarding any direct hand-edit inside the owned block.
    codex_approval_mode: str = 'approve'


def build_setup_config(setup_section: dict, *, approval_source: Path) -> SetupConfig:
    """Validate an authority setup mapping and apply packaged defaults."""
    daemon_section = setup_section.get('daemon', {})
    codex_section = setup_section.get('codex', {})
    codex_approval_mode = str(codex_section.get('approval_mode', 'approve'))
    if codex_approval_mode not in VALID_CODEX_APPROVAL_MODES:
        raise ValueError(
            f'{approval_source}: [setup.codex].approval_mode must be one of '
            f'{sorted(VALID_CODEX_APPROVAL_MODES)} (got {codex_approval_mode!r})',
        )
    return SetupConfig(
        daemon_port=int(daemon_section.get('port', 7424)),
        daemon_bind_host=str(daemon_section.get('bind_host', '127.0.0.1')),
        codex_approval_mode=codex_approval_mode,
    )
