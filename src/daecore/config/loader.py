"""daecore.toml loader.

The single source of truth for "what does my corpus look like and how
should it be indexed". Reads `daecore.toml` from the current repo root (or
a path supplied via CLI / env), falls back to the package-data default
when no user config exists.

Schema (all sections optional unless marked required):

    schema_version = 1                          # MUST equal CONFIG_SCHEMA_VERSION

    [index]
    path = "{repo_root}/.daecore/index.db"        # default; override here or via DAECORE_INDEX

    [embedder]
    model = "Alibaba-NLP/gte-modernbert-base"   # default
    # DAECORE_EMBED_MODEL env var overrides at runtime

    [reranker]
    model = "daecore/gte-reranker-modernbert"   # default
    # DAECORE_RERANKER env var overrides at runtime

    [fusion]
    mode = "rrf"                                # "rrf" | "tm2c2"
    alpha = 0.6                                 # only when mode = "tm2c2"

    [[sources]]                                 # one or more
    name = "decisions"                          # required; may mint `recall_<name>` MCP tool
    path = "docs/decisions/*.md"                # required (or `path_glob`)
    reconstitute = false                        # optional; group an entry's bullets at recall
    [sources.parser_options]                    # passed verbatim to the shape extractor
    labels = ["TRAP", "PATTERN"]

    # NB: there is no `parser =` field. Every source is chunked by the universal
    # auto parser, which detects each file's shape internally.

    [graph]
    enabled = false
    [[graph.patterns]]
    type = "code"                               # "code" | "path" | "slug"
    regex = "\\b(IDR|ADR)-(\\d{3,4})\\b"

"""
from __future__ import annotations

import contextvars
import json
import os
import sys
import tomllib
from pathlib import Path

from daecore import envconf
from daecore.config.schema import (
    CONFIG_SCHEMA_VERSION,
    DEFAULT_EMBED_MODEL,
    DEFAULT_FUSION_ALPHA,
    DEFAULT_FUSION_MODE,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RRF_K,
    VALID_CROSS_WORKSPACE_DEFAULTS,
    VALID_FUSION_MODES,
    VALID_GRAPH_REF_TYPES,
    Config,
    ConfigError,
    CrossWorkspaceConfig,
    DaemonConfig,
    DiscoveryConfig,
    FusionConfig,
    GraphConfig,
    GraphPattern,
    InduceClassifierConfig,
    InduceConfig,
    LiveReindexConfig,
    MaintenanceConfig,
    McpConfig,
    MemoryConfig,
    OverrideConfig,
    RootConfig,
    SalienceConfig,
    SecurityConfig,
    SourceConfig,
    SpatialBiasConfig,
    UpdateConfig,
)
from daecore.config.scope import _build_scope_config
from daecore.paths import home

_COMPANION_SCHEMA_VERSION = 1

_COMPANION_PATH_DEFAULTS = {
    "decisions": {
        "platform": "docs/decisions",
        "tooling": ".agent/decisions",
    },
    "compliance": {
        "diligence": "docs/compliance/diligence",
        "security": "docs/compliance/security",
    },
    "architecture": "docs/architecture",
    "runbooks": "docs/runbooks",
    "agents": {
        "rules": "docs/agents/RULES.md",
        "start": "docs/agents/START.md",
        "logs": "docs/agents/logs",
        "lessons": "docs/agents/logs/lessons.md",
        "errors_resolved": "docs/agents/logs/errors-resolved.md",
    },
    "handoffs": ".claude/handoffs",
}



def _expand(path: str, repo_root: Path) -> Path:
    """Expand ~ and resolve relative paths against repo_root."""
    p = Path(os.path.expanduser(path))
    if not p.is_absolute():
        p = repo_root / p
    return p


def _require(d: dict, key: str, where: str):
    if key not in d:
        raise ConfigError(f"{where}: missing required field '{key}'")
    return d[key]


_SOURCE_NAME_RE = __import__("re").compile(r'^[a-z][a-z0-9_]{0,31}$')


def _parse_source(d: dict, idx: int) -> SourceConfig:
    where = f"sources[{idx}]"
    name = _require(d, "name", where)
    # `source.name` becomes the MCP tool name `recall_<name>`. Reject
    # anything that wouldn't be a valid Python identifier / safe MCP
    # tool name — spaces, hyphens, punctuation, and mixed case all break
    # the auto-registration in server.py.
    if not isinstance(name, str) or not _SOURCE_NAME_RE.match(name):
        raise ConfigError(
            f"{where}.name {name!r} must match {_SOURCE_NAME_RE.pattern} "
            f"(starts with a lowercase letter, then letters/digits/underscores; "
            f"used to build the MCP tool name `recall_<name>`)"
        )
    if "path" not in d and "path_glob" not in d:
        raise ConfigError(f"{where}: must declare either 'path' or 'path_glob'")
    # `parser` is internal and fixed: every source is chunked by the universal
    # `auto` parser, which detects each file's shape and dispatches to the
    # matching extractor. It is NOT a configurable TOML field — a stray
    # `parser =` key is ignored (see `_warn_if_parser_pinned`) so a user cannot
    # pin a removed shape name and break indexing.
    parser = "auto"
    raw_excludes = d.get("exclude_globs") or []
    if not isinstance(raw_excludes, list) or not all(isinstance(g, str) for g in raw_excludes):
        raise ConfigError(f"{where}.exclude_globs must be a list of strings (got {raw_excludes!r})")
    raw_purpose = d.get("purpose", "")
    if not isinstance(raw_purpose, str):
        raise ConfigError(f"{where}.purpose must be a string (got {raw_purpose!r})")
    raw_examples = d.get("examples") or []
    if not isinstance(raw_examples, list) or not all(isinstance(e, str) for e in raw_examples):
        raise ConfigError(f"{where}.examples must be a list of strings (got {raw_examples!r})")
    return SourceConfig(
        name=name,
        path=d.get("path"),
        path_glob=d.get("path_glob"),
        glob=d.get("glob"),
        recursive=bool(d.get("recursive", False)),
        parser=parser,
        reconstitute=bool(d.get("reconstitute", False)),
        parser_options=dict(d.get("parser_options") or {}),
        exclude_globs=tuple(raw_excludes),
        purpose=raw_purpose,
        examples=tuple(raw_examples),
        embedding_eligible=bool(d.get("embedding_eligible", True)),
    )


def _warn_if_parser_pinned(raw_sources: list) -> None:
    """`parser` is internal (always `auto`); warn once if a config still pins it.

    The key is ignored, never an error — a user cannot break indexing by pinning
    a removed shape name. The note tells them the pin had no effect so they can
    drop it.
    """
    pinned = sorted({
        s["parser"] for s in raw_sources
        if isinstance(s, dict)
        and isinstance(s.get("parser"), str)
        and s["parser"] != "auto"
    })
    if pinned:
        names = ", ".join(repr(p) for p in pinned)
        print(
            f"daecore: ignoring `parser = ` in daecore.toml ({names}) -- every "
            "source is chunked by the universal auto parser; remove the key.",
            file=sys.stderr,
        )


# Config-level authority labels. A distinct vocabulary from
# EpistemicClass: `local` is config-only and bridges to the `imported`
# epistemic value at ingest. Validated here so a typo fails the
# load, not silently mis-stamps every matched chunk.
_VALID_AUTHORITIES = frozenset({"canonical", "local", "imported"})


def _parse_override(d: dict, idx: int) -> OverrideConfig:
    where = f"overrides[{idx}]"
    # Local import: keep `daecore.config` importable without pulling the
    # memory package (and its config back-reference) at module load.
    from daecore.memory.coordinates import (
        ROUTING_FACETS,
        ROUTING_FOLD_ALIASES,
        LifecycleState,
    )

    path_glob = _require(d, "path_glob", where)
    if not isinstance(path_glob, str) or not path_glob.strip():
        raise ConfigError(f"{where}.path_glob must be a non-empty string")

    # An override pins the routing column directly, so it is held to the closed
    # set: routing facets plus the foldable legacy aliases
    # (`rule`/`design`, which fold to their successors at ingest). A non-routing
    # pin fails the load here rather than being silently clamped at ingest.
    content_type = d.get("content_type")
    acceptable_cts = ROUTING_FACETS | set(ROUTING_FOLD_ALIASES)
    if content_type is not None and content_type not in acceptable_cts:
        raise ConfigError(
            f"{where}.content_type {content_type!r} must be a routing facet, one of "
            f"{sorted(acceptable_cts)}"
        )
    authority = d.get("authority")
    if authority is not None and authority not in _VALID_AUTHORITIES:
        raise ConfigError(
            f"{where}.authority {authority!r} must be one of {sorted(_VALID_AUTHORITIES)}"
        )
    lifecycle = d.get("lifecycle")
    if lifecycle is not None and lifecycle not in {s.value for s in LifecycleState}:
        raise ConfigError(
            f"{where}.lifecycle {lifecycle!r} must be one of "
            f"{sorted(s.value for s in LifecycleState)}"
        )
    if content_type is None and authority is None and lifecycle is None:
        raise ConfigError(
            f"{where}: must pin at least one of content_type / authority / lifecycle"
        )
    return OverrideConfig(
        path_glob=path_glob,
        content_type=content_type,
        authority=authority,
        lifecycle=lifecycle,
    )


def _parse_root(d: dict, idx: int) -> RootConfig:
    where = f"roots[{idx}]"
    path = _require(d, "path", where)
    if not isinstance(path, str) or not path.strip():
        raise ConfigError(f"{where}.path must be a non-empty string")
    authority = d.get("authority", "canonical")
    if authority not in _VALID_AUTHORITIES:
        raise ConfigError(
            f"{where}.authority {authority!r} must be one of {sorted(_VALID_AUTHORITIES)}"
        )
    return RootConfig(path=path, authority=authority)


def _parse_graph(d: dict) -> GraphConfig:
    if not d:
        return GraphConfig()
    enabled = bool(d.get("enabled", False))
    raw_patterns = d.get("patterns") or []
    patterns: list[GraphPattern] = []
    for i, p in enumerate(raw_patterns):
        ptype = _require(p, "type", f"graph.patterns[{i}]")
        if ptype not in VALID_GRAPH_REF_TYPES:
            raise ConfigError(
                f"graph.patterns[{i}].type must be one of {sorted(VALID_GRAPH_REF_TYPES)}"
            )
        regex = _require(p, "regex", f"graph.patterns[{i}]")
        patterns.append(GraphPattern(type=ptype, regex=regex))
    return GraphConfig(enabled=enabled, patterns=tuple(patterns))


def _parse_fusion(d: dict) -> FusionConfig:
    if not d:
        return FusionConfig()
    mode = d.get("mode", DEFAULT_FUSION_MODE)
    if mode not in VALID_FUSION_MODES:
        raise ConfigError(
            f"fusion.mode must be one of {sorted(VALID_FUSION_MODES)} (got {mode!r})"
        )
    return FusionConfig(
        mode=mode,
        alpha=float(d.get("alpha", DEFAULT_FUSION_ALPHA)),
        rrf_k=int(d.get("rrf_k", DEFAULT_RRF_K)),
    )


def _parse_spatial_bias(d: dict) -> SpatialBiasConfig:
    """Parse `[retrieval.spatial_bias]`; missing keys fall back to canon defaults."""
    if not d:
        return SpatialBiasConfig()
    return SpatialBiasConfig(
        alpha=float(d.get("alpha", SpatialBiasConfig.alpha)),
        beta=float(d.get("beta", SpatialBiasConfig.beta)),
        gamma=float(d.get("gamma", SpatialBiasConfig.gamma)),
        delta=float(d.get("delta", SpatialBiasConfig.delta)),
        epsilon=float(d.get("epsilon", SpatialBiasConfig.epsilon)),
        zeta=float(d.get("zeta", SpatialBiasConfig.zeta)),
    )


def _parse_salience(d: dict) -> SalienceConfig:
    """Parse `[salience]` with env override precedence: env > toml > default.

    ``DAECORE_SALIENCE_ENABLED`` / ``DAECORE_ADVISORY_TOKEN_BUDGET`` have
    non-None registry defaults, so the ``env or toml or default`` idiom used for
    the embedder model does not apply — an unset var would read back as the
    default and silently clobber a TOML value. Presence is checked against
    ``os.environ`` first; only a non-empty env value overrides TOML.
    """
    default = SalienceConfig()

    def _bool_field(key: str, fallback: bool) -> bool:
        if key not in d:
            return fallback
        val = d[key]
        # A quoted-string TOML value (e.g. `fire_unverified = "false"`) coerces
        # truthy under bool(...) and would silently loosen the fail-closed
        # pedigree floor — reject any non-boolean rather than guess.
        if not isinstance(val, bool):
            raise ConfigError(f"salience.{key} must be a boolean (got {val!r})")
        return val

    enabled = _bool_field("enabled", default.enabled)
    fire_unverified = _bool_field("fire_unverified", default.fire_unverified)
    budget = int(d.get("advisory_token_budget", default.advisory_token_budget))
    if os.environ.get('DAECORE_SALIENCE_ENABLED', '').strip():
        enabled = bool(envconf.get('DAECORE_SALIENCE_ENABLED'))  # typed by envconf
    if os.environ.get('DAECORE_ADVISORY_TOKEN_BUDGET', '').strip():
        budget = int(envconf.get('DAECORE_ADVISORY_TOKEN_BUDGET'))
    if budget < 0:
        raise ConfigError(f"salience.advisory_token_budget must be >= 0 (got {budget})")
    budget_drip_floor_tokens = int(
        d.get("budget_drip_floor_tokens", default.budget_drip_floor_tokens)
    )
    if budget_drip_floor_tokens < 0:
        raise ConfigError(
            f"salience.budget_drip_floor_tokens must be >= 0 (got {budget_drip_floor_tokens})"
        )
    budget_drip_rate_tokens_per_eval = int(
        d.get("budget_drip_rate_tokens_per_eval", default.budget_drip_rate_tokens_per_eval)
    )
    if budget_drip_rate_tokens_per_eval < 0:
        raise ConfigError(
            "salience.budget_drip_rate_tokens_per_eval must be >= 0 "
            f"(got {budget_drip_rate_tokens_per_eval})"
        )
    threshold = float(d.get("relevance_threshold", default.relevance_threshold))
    if not (0.0 <= threshold <= 1.0):
        raise ConfigError(
            f"salience.relevance_threshold must be in [0,1] (got {threshold})"
        )
    obs_threshold = float(
        d.get("observation_relevance_threshold", default.observation_relevance_threshold)
    )
    if not (0.0 <= obs_threshold <= 1.0):
        raise ConfigError(
            f"salience.observation_relevance_threshold must be in [0,1] (got {obs_threshold})"
        )
    nudge_cooldown = int(d.get("nudge_cooldown_seconds", default.nudge_cooldown_seconds))
    if os.environ.get('DAECORE_NUDGE_COOLDOWN_SECONDS', '').strip():
        nudge_cooldown = int(envconf.get('DAECORE_NUDGE_COOLDOWN_SECONDS'))
    if nudge_cooldown < 0:
        raise ConfigError(
            f"salience.nudge_cooldown_seconds must be >= 0 (got {nudge_cooldown})"
        )
    max_fire_items = int(d.get("max_fire_items", default.max_fire_items))
    if max_fire_items < 0:
        raise ConfigError(
            f"salience.max_fire_items must be >= 0 (got {max_fire_items})"
        )
    fire_min_gap_evals = int(d.get("fire_min_gap_evals", default.fire_min_gap_evals))
    if fire_min_gap_evals < 0:
        raise ConfigError(
            f"salience.fire_min_gap_evals must be >= 0 (got {fire_min_gap_evals})"
        )
    return SalienceConfig(
        enabled=enabled,
        fire_unverified=fire_unverified,
        relevance_threshold=threshold,
        observation_relevance_threshold=obs_threshold,
        advisory_token_budget=budget,
        budget_drip_floor_tokens=budget_drip_floor_tokens,
        budget_drip_rate_tokens_per_eval=budget_drip_rate_tokens_per_eval,
        max_fire_items=max_fire_items,
        fire_min_gap_evals=fire_min_gap_evals,
        nudge_cooldown_seconds=nudge_cooldown,
    )


def _parse_cross_workspace(d: dict) -> CrossWorkspaceConfig:
    """Parse `[recall.cross_workspace]` — the default cross-workspace recall posture.

    Single key `default` in {"all", "active", "global"} (default "global").
    Validated at load time so a typo fails fast rather than silently flipping the
    recall default.
    """
    default = CrossWorkspaceConfig()
    raw = d.get("default", default.default)
    if raw not in VALID_CROSS_WORKSPACE_DEFAULTS:
        raise ConfigError(
            "recall.cross_workspace.default must be one of "
            f"{VALID_CROSS_WORKSPACE_DEFAULTS} (got {raw!r})"
        )
    return CrossWorkspaceConfig(default=raw)


def _parse_maintenance(d: dict) -> MaintenanceConfig:
    """Parse `[maintenance]` — autonomous daemon maintenance tasks (default OFF).

    Both ``decay_enabled`` and ``synthesis_enabled`` default to False so a
    clean install changes nothing. A quoted-string TOML value (e.g.
    ``decay_enabled = "true"``) coerces truthy under ``bool(...)`` and would
    silently arm a task the operator did not intend — reject any non-boolean
    rather than guess, mirroring the strict ``[salience]`` bool handling.
    ``interval_sec`` must be >= 1.
    """
    default = MaintenanceConfig()
    if not d:
        return default
    decay_enabled = d.get("decay_enabled", default.decay_enabled)
    if not isinstance(decay_enabled, bool):
        raise ConfigError(
            f"maintenance.decay_enabled must be a boolean (got {decay_enabled!r})"
        )
    synthesis_enabled = d.get("synthesis_enabled", default.synthesis_enabled)
    if not isinstance(synthesis_enabled, bool):
        raise ConfigError(
            f"maintenance.synthesis_enabled must be a boolean (got {synthesis_enabled!r})"
        )
    interval_sec = int(d.get("interval_sec", default.interval_sec))
    if interval_sec < 1:
        raise ConfigError(
            f"maintenance.interval_sec must be >= 1 (got {interval_sec})"
        )
    return MaintenanceConfig(
        decay_enabled=decay_enabled,
        synthesis_enabled=synthesis_enabled,
        interval_sec=interval_sec,
    )


def _parse_memory(d: dict) -> MemoryConfig:
    """Parse `[memory]` -- generated-memory write-path knobs (near-dup gate).

    ``near_dup_dedup`` is DEFAULT-ON (the ``MemoryConfig`` field default). A quoted-string TOML value (e.g.
    ``near_dup_dedup = "true"``) coerces truthy under ``bool(...)`` and would
    silently arm a gate the operator did not intend -- reject any non-boolean
    rather than guess, mirroring the strict ``[salience]`` bool handling. The
    cosine threshold is validated into [0,1] at load time so a typo fails fast
    rather than shipping a dead (>1) or always-firing (<=0) gate.
    """
    default = MemoryConfig()
    if not d:
        return default
    dedup = d.get("near_dup_dedup", default.near_dup_dedup)
    if not isinstance(dedup, bool):
        raise ConfigError(
            f"memory.near_dup_dedup must be a boolean (got {dedup!r})"
        )
    threshold = float(d.get("near_dup_threshold", default.near_dup_threshold))
    if not (0.0 <= threshold <= 1.0):
        raise ConfigError(
            f"memory.near_dup_threshold must be in [0,1] (got {threshold})"
        )
    return MemoryConfig(near_dup_dedup=dedup, near_dup_threshold=threshold)


def _parse_discovery(d: dict) -> DiscoveryConfig:
    """Parse `[discovery]` -- the two-lane hybrid admission kill switch.

    ``cascade`` is DEFAULT-ON (install-everything: a daecore.toml author
    still gets full-repo admission-cascade coverage over paths their
    declared ``[[sources]]`` don't reach; see `DiscoveryConfig`). A
    quoted-string TOML value (e.g. ``cascade = "false"``) coerces truthy
    under ``bool(...)`` and would silently leave the cascade running when
    the operator meant to kill it -- reject any non-boolean rather than
    guess, mirroring the strict ``[salience]`` / ``[maintenance]`` /
    ``[memory]`` bool handling.

    ``cascade_explicit`` records WHETHER the operator made that choice at
    all, independent of what the resolved value is: True only when the raw
    ``[discovery]`` table actually carried a ``cascade`` key (an explicit
    ``cascade = true`` counts the same as ``cascade = false`` -- either is
    "the operator decided"). False when ``[discovery]`` is absent entirely,
    or present without a ``cascade`` key (e.g. a future-only ``[discovery]``
    knob with no ``cascade`` line), in which case ``cascade`` above is
    resolving to its class default, not an operator choice. The early
    ``if not d: return default`` branch below already yields the correct
    ``cascade_explicit=False`` for the absent-table case via
    ``DiscoveryConfig()``'s own field default, so it does not need a
    separate branch here.
    """
    default = DiscoveryConfig()
    if not d:
        return default
    cascade = d.get("cascade", default.cascade)
    if not isinstance(cascade, bool):
        raise ConfigError(
            f"discovery.cascade must be a boolean (got {cascade!r})"
        )
    cascade_explicit = isinstance(d, dict) and "cascade" in d
    return DiscoveryConfig(cascade=cascade, cascade_explicit=cascade_explicit)


def _resolve_repo_root(config_path: Path | None, explicit_root: Path | None) -> Path:
    if explicit_root is not None:
        return explicit_root.resolve()
    if config_path is not None:
        return config_path.resolve().parent
    return Path.cwd().resolve()


def _find_repo_root(start: Path) -> Path | None:
    """Walk up looking for a repo root. Returns None if no marker exists."""
    cur = start.resolve()
    while True:
        if (cur / ".git").exists() or (cur / "package.json").exists():
            return cur
        if cur == cur.parent:
            return None
        cur = cur.parent


def _companion_paths_probe(start: Path | None = None) -> dict | None:
    """Soft-discover `<repo>/.companion/settings.json` for path defaults.

    Daecore is a guest in the Companion config contract: malformed JSON,
    unsupported schema versions, and missing files return None so Daecore
    keeps using its own TOML/default config.
    """
    root = _find_repo_root(start or Path.cwd())
    if root is None:
        return None
    settings = root / ".companion" / "settings.json"
    if not settings.exists():
        return None
    try:
        data = json.loads(settings.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"daecore: ignoring malformed .companion/settings.json: {exc}", file=sys.stderr)
        return None
    if data.get("version") != _COMPANION_SCHEMA_VERSION:
        print(
            "daecore: ignoring .companion/settings.json with unsupported version "
            f"{data.get('version')!r} (expected {_COMPANION_SCHEMA_VERSION})",
            file=sys.stderr,
        )
        return None
    paths = data.get("paths") or {}
    return paths if isinstance(paths, dict) else {}


def _deep_merge_dict(base: dict, override: dict | None) -> dict:
    merged = dict(base)
    for key, value in (override or {}).items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = _deep_merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def _default_config_from_companion_paths(paths: dict) -> dict:
    """Build a zero-config corpus from Companion path declarations."""
    merged = _deep_merge_dict(_COMPANION_PATH_DEFAULTS, paths)
    agents = merged["agents"]
    decisions = merged["decisions"]
    docs_root = str(Path(agents["start"]).parent).replace("\\", "/")
    return {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "sources": [
            {
                "name": "lessons",
                "path": agents["lessons"],
                "purpose": "Past failures (TRAPs) and reusable approaches (PATTERNs).",
            },
            {
                "name": "errors",
                "path": agents["errors_resolved"],
                "reconstitute": True,
                "purpose": "Resolved errors with root cause and fix.",
            },
            {
                "name": "decisions",
                "path": decisions["platform"],
                "glob": "*.md",
                "purpose": "ADRs and design rationale.",
            },
            {
                "name": "handoffs",
                "path": merged["handoffs"],
                "glob": "*.md",
                "purpose": "Session continuity notes.",
            },
            {
                "name": "docs_general",
                "path": docs_root,
                "glob": "*.md",
                "recursive": True,
                "purpose": "Catch-all AI documentation not covered by narrower sources.",
                "exclude_globs": [
                    agents["lessons"],
                    agents["errors_resolved"],
                    f"{agents['logs']}/archive/lessons-*.md",
                    f"{agents['logs']}/archive/errors-resolved-*.md",
                    f"{decisions['platform']}/*.md",
                ],
            },
        ],
    }


def _default_config_dict(companion_paths: dict | None = None) -> dict:
    """Built-in fallback when no daecore.toml exists in the repo.

    Targets a generic `docs/` markdown corpus with the universal parser.
    Zero-config experience for "I just have a docs folder" adopters.
    """
    if companion_paths:
        return _default_config_from_companion_paths(companion_paths)
    return {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "sources": [
            {
                "name": "docs",
                "path": "docs",
                "recursive": True,
                "glob": "*.md",
            }
        ],
    }


def _load_default_from_package(companion_paths: dict | None = None) -> dict:
    """Load the shipped `templates/default.toml` from package data.

    Falls back to the in-code `_default_config_dict()` if the file is
    missing — keeps `import daecore.config` working in unusual install layouts
    (editable installs, source checkouts, partial package data).
    """
    if companion_paths:
        return _default_config_dict(companion_paths)
    here = Path(__file__).parent.parent  # src/daecore/config/ → src/daecore/
    default_path = here / "templates" / "default.toml"
    if not default_path.exists():
        return _default_config_dict()
    try:
        with open(default_path, "rb") as f:
            return tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        return _default_config_dict()


def load_config(
    config_path: str | Path | None = None,
    *,
    repo_root: str | Path | None = None,
) -> Config:
    """Load daecore.toml. Falls back to the package default when no file exists.

    Resolution order:
      1. `config_path` if given (must exist -- an explicit arg names a file)
      2. `$DAECORE_CONFIG` env var (ignored WITH A WARNING if it points at a
         missing file -- daecore.toml is an optional override, never required, so
         a dangling ambient pointer falls through, it does not raise)
      3. `<repo_root>/daecore.toml`
      4. Package default

    Repo root resolution (used for resolving relative source paths):
      1. `repo_root` arg if given
      2. `config_path.parent` if config was found
      3. `cwd()`
    """
    explicit_root = Path(repo_root) if repo_root is not None else None

    found_path: Path | None = None
    if config_path is not None:
        found_path = Path(config_path).expanduser().resolve()
        if not found_path.exists():
            raise ConfigError(f"daecore.toml not found at {found_path}")
    else:
        env_path = envconf.get('DAECORE_CONFIG')
        env_resolved = Path(env_path).expanduser().resolve() if env_path else None
        if env_resolved is not None and env_resolved.exists():
            found_path = env_resolved
        else:
            # A dangling $DAECORE_CONFIG (set, but pointing at a now-deleted file)
            # must NOT be a hard error: daecore.toml is an OPTIONAL power-user
            # override, never a requirement, so nothing may depend on its presence.
            # Warn and resolve as if it were unset -- the repo-root daecore.toml if
            # present, else the built-in default. (An explicit `config_path` ARG
            # above stays strict: naming a missing file is a caller error, not an
            # ambient stale pointer.)
            if env_resolved is not None:
                print(
                    f"daecore: $DAECORE_CONFIG points at a missing file "
                    f"({env_resolved}); ignoring it (daecore.toml is an optional "
                    f"override) and resolving from the repo root / built-in default.",
                    file=sys.stderr,
                )
            search_root = explicit_root or Path.cwd()
            candidate = (search_root / "daecore.toml").resolve()
            if candidate.exists():
                found_path = candidate

    if found_path is not None:
        with open(found_path, "rb") as f:
            data = tomllib.load(f)
    else:
        # daecore.toml is an optional power-user override; in the global-registry
        # model its absence is the normal case, so resolve defaults SILENTLY rather
        # than print a "no daecore.toml found" line on every command (it fired twice
        # per invocation — once per load_config call).
        companion_paths = _companion_paths_probe(explicit_root or Path.cwd())
        data = _load_default_from_package(companion_paths)

    return _build_config(data, found_path, explicit_root)


# Re-entrancy guard for the global-mode registry_signature computation.
# Folding each workspace's full `index_signature()` into the signature means
# resolving each workspace's Config via `load_config` -> `_build_config`, which
# itself enters the `is_global` branch. Without a guard that nested call would
# re-resolve the whole registry per workspace (unbounded recursion / O(N^2)).
# A ContextVar (not a module global) keeps concurrent daemon top-level loads
# correct: only the synchronous descendants of the active fold see True, so a
# concurrent thread still computes its own legitimate top-level signature.
_computing_registry_signature: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "daecore_computing_registry_signature", default=False
)


def _compute_registry_signature(registry, embedder_model: str) -> str:
    """Global-mode staleness signature folding EACH workspace's index_signature().

    Single-repo mode uses `Config.index_signature()` for stale detection; global
    mode must be equally sensitive. Membership alone (`registry.signature()`) is
    not enough: editing a registered workspace's `[[sources]]`/`parser`/
    `[[overrides]]`/`[[roots]]`/`[graph]`/`[induce]`/sidecar leaves membership
    unchanged but changes what the build core indexes for that workspace, so the
    shared index would be served stale.

    Folds each registered workspace into the signature in `workspace_id` order.
    A toml-PRESENT workspace is resolved through the same helper the build core
    uses (`indexer._resolve_workspace_config`, a pure parse on this path) and
    folds its `index_signature()`. A toml-LESS or root-gone workspace contributes
    a cheap sentinel INSTEAD of resolving: resolving a toml-less workspace runs
    the admission embedding gate (autodetect), and this fold is on the
    `load_config` hot path (see the loop below), so embedding here would hang
    every CLI call and the daemon startup. The sentinel still flips when a toml
    (re)appears, so a workspace coming/going is detected without embedding.
    `index_signature()` excludes `index_path`, so per-workspace index_path
    differences in global mode do not perturb the fold.

    The `_computing_registry_signature` ContextVar guards the nested
    `_resolve_workspace_config` -> `load_config` -> `_build_config` calls so they
    do not recurse back into this fold.

    Two-lane hybrid discovery: a toml-PRESENT workspace may declare
    `[discovery] cascade = true` (the
    default), which normally sweeps the repo remainder through the SAME
    admission cascade a toml-less workspace uses. That is exactly as
    expensive here as the toml-less autodetect walk this fold already
    avoids via the "NOTOML" sentinel below, so the per-workspace resolve call
    passes `skip_discovery_lane=True` -- the fold's signature reflects ONLY
    the declared `[[sources]]` contribution for a toml-present workspace.
    Per-doc freshness for the discovery-lane REMAINDER is therefore the file
    watcher's and an explicit `refresh`'s job, same as it already is for a
    toml-less workspace's convention-discovered docs (KNOWN GAP, not a bug:
    a new file the discovery lane would admit does not, by itself,
    invalidate this signature).
    """
    import hashlib as _hashlib

    from daecore.retrieval.indexer import _resolve_workspace_config
    from daecore.storage import SCHEMA_VERSION as _schema_version

    parts: list[str] = [registry.signature(), embedder_model, str(_schema_version)]
    token = _computing_registry_signature.set(True)
    try:
        for entry in sorted(registry.workspaces, key=lambda e: e.workspace_id):
            # This fold runs on the load_config hot path -- every CLI call and
            # the daemon startup -- so each per-workspace contribution MUST stay
            # cheap. The trap: `_resolve_workspace_config` for a toml-LESS
            # workspace falls through to convention autodetect, which loads a
            # fresh embedder and embeds the repo's head-samples through
            # onnxruntime (the admission centroid gate). That is the correct work
            # at build/refresh time, but HERE it turns config-load into a
            # seconds-to-minutes hang -- and on a live daemon, a relay
            # spawn-timeout crash-loop. So only a toml-PRESENT workspace is
            # resolved (a pure parse, no model); a toml-less or root-gone
            # workspace contributes a cheap sentinel. The sentinel still flips
            # when a toml (re)appears, so a workspace coming/going is detected and
            # marked stale -- without ever embedding here. Per-doc freshness for a
            # convention workspace is the file watcher's and an explicit
            # `refresh`'s job, never this fingerprint's. Fail-soft: any error maps
            # to MISSING so one bad sibling cannot abort recall.
            try:
                root = Path(entry.root_path)
                if not root.is_dir():
                    sig = "MISSING"
                elif (root / 'daecore.toml').exists():
                    # skip_discovery_lane=True: see the docstring above --
                    # this fold must not pay a full-repo discovery walk per
                    # toml-present workspace on every CLI call / daemon boot.
                    pcfg = _resolve_workspace_config(
                        entry, embedder_model=embedder_model,
                        skip_discovery_lane=True,
                    )
                    sig = pcfg.index_signature() if pcfg is not None else "MISSING"
                else:
                    sig = "NOTOML"
            except Exception:  # noqa: BLE001
                sig = "MISSING"
            parts.append(f"{entry.workspace_id}={sig}")
    finally:
        _computing_registry_signature.reset(token)

    return _hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _build_config(
    data: dict,
    config_path: Path | None,
    explicit_root: Path | None,
) -> Config:
    schema_version = data.get("schema_version", CONFIG_SCHEMA_VERSION)
    if schema_version != CONFIG_SCHEMA_VERSION:
        raise ConfigError(
            f"daecore.toml schema_version={schema_version} but this daecore expects "
            f"{CONFIG_SCHEMA_VERSION}. Update the file or pin an older daecore."
        )

    repo_root = _resolve_repo_root(config_path, explicit_root)

    index_section = data.get("index") or {}
    # Precedence: env > toml > global default. The global default is
    # ~/.daecore/index.db (one shared index tagged by workspace_id).
    # An explicit DAECORE_INDEX / [index].path override is still honored so
    # operators can relocate the index; the override is expanded against
    # repo_root so relative paths work.
    index_path_raw = envconf.get('DAECORE_INDEX') or index_section.get("path")

    embedder_section = data.get("embedder") or {}
    env_embed = envconf.get('DAECORE_EMBED_MODEL')
    toml_embed = embedder_section.get("model")
    embedder_model = env_embed or toml_embed or DEFAULT_EMBED_MODEL

    reranker_section = data.get("reranker") or {}
    env_rerank = envconf.get('DAECORE_RERANKER')
    toml_rerank = reranker_section.get("model")
    reranker_model = env_rerank or toml_rerank or DEFAULT_RERANKER_MODEL

    # When env is set AND TOML has a different value, env wins. Tell
    # the user so they don't silently get the wrong model. Surfacing
    # this once at config-load is the cheapest fix for what's otherwise
    # the most common silent-misconfig UX trap.
    if env_embed and toml_embed and env_embed != toml_embed:
        print(
            f"daecore: DAECORE_EMBED_MODEL={env_embed!r} (env) overrides "
            f"[embedder] model={toml_embed!r} (daecore.toml)",
            file=sys.stderr,
        )
    if env_rerank and toml_rerank and env_rerank != toml_rerank:
        print(
            f"daecore: DAECORE_RERANKER={env_rerank!r} (env) overrides "
            f"[reranker] model={toml_rerank!r} (daecore.toml)",
            file=sys.stderr,
        )

    # Global-only mode: daecore always uses the shared ~/.daecore/index.db tagged
    # by workspace_id. Security is workspace_id tagging in one shared index, not
    # path separation. An explicit DAECORE_INDEX / [index].path override is still
    # honored so operators can relocate the index.
    from daecore.workspace import registry as _registry
    _reg = _registry.load_registry()
    is_global = True
    if index_path_raw is None:
        index_path = home() / 'index.db'
    else:
        # Explicit DAECORE_INDEX / [index].path override -- honored so an operator
        # can relocate the shared index away from the ~/.daecore/index.db default.
        index_path = _expand(index_path_raw, repo_root)
    registry_signature: str | None = None
    # Re-entrancy: when THIS _build_config is itself a per-workspace
    # resolution nested inside an outer registry_signature fold, leave
    # registry_signature None and skip the per-workspace loop. The outer
    # fold reads only the nested config's `index_signature()`, which does
    # not depend on registry_signature, so None here is harmless and breaks
    # the unbounded recursion. _compute_registry_signature no-ops over zero
    # workspaces (returns a stable hash of the empty registry + embedder).
    if not _computing_registry_signature.get():
        registry_signature = _compute_registry_signature(_reg, embedder_model)

    fusion = _parse_fusion(data.get("fusion") or {})
    spatial_bias = _parse_spatial_bias(
        (data.get("retrieval") or {}).get("spatial_bias") or {}
    )
    salience = _parse_salience(data.get("salience") or {})

    raw_sources = data.get("sources") or []
    if not raw_sources:
        raise ConfigError("daecore.toml: at least one [[sources]] entry is required")
    _warn_if_parser_pinned(raw_sources)
    sources = tuple(_parse_source(s, i) for i, s in enumerate(raw_sources))

    seen_names: set[str] = set()
    for s in sources:
        if s.name in seen_names:
            raise ConfigError(f"duplicate source name: {s.name!r}")
        seen_names.add(s.name)

    raw_overrides = data.get("overrides") or []
    if not isinstance(raw_overrides, list):
        raise ConfigError("daecore.toml: [[overrides]] must be an array of tables")
    overrides = tuple(_parse_override(o, i) for i, o in enumerate(raw_overrides))

    raw_roots = data.get("roots") or []
    if not isinstance(raw_roots, list):
        raise ConfigError("daecore.toml: [[roots]] must be an array of tables")
    roots = tuple(_parse_root(r, i) for i, r in enumerate(raw_roots))

    graph = _parse_graph(data.get("graph") or {})

    lr_section = data.get("live_reindex") or {}
    live_reindex = LiveReindexConfig(
        enabled=bool(lr_section.get("enabled", True)),
        quiet_window_ms=int(lr_section.get("quiet_window_ms", 10000)),
        max_wait_ms=int(lr_section.get("max_wait_ms", 60000)),
    )

    # Loader fallbacks MUST match the dataclass defaults — otherwise a user
    # who writes `[induce]` with no threshold gets a different effective
    # value than a user who omits the section entirely. The dataclass
    # defaults are the single source of truth.
    _default_induce = InduceConfig()
    _default_classifier = InduceClassifierConfig()
    induce_section = data.get("induce") or {}
    induce_threshold = float(
        induce_section.get(
            "confidence_threshold", _default_induce.confidence_threshold,
        )
    )
    if not (0.0 <= induce_threshold <= 1.0):
        raise ConfigError(
            f"induce.confidence_threshold must be in [0,1] (got {induce_threshold})"
        )
    induce_min = int(
        induce_section.get("min_corpus_size", _default_induce.min_corpus_size)
    )
    if induce_min < 1:
        raise ConfigError(
            f"induce.min_corpus_size must be >= 1 (got {induce_min})"
        )
    classifier_section = induce_section.get("classifier") or {}
    classifier_threshold = float(
        classifier_section.get(
            "score_threshold", _default_classifier.score_threshold,
        )
    )
    if not (0.0 <= classifier_threshold <= 1.0):
        raise ConfigError(
            f"induce.classifier.score_threshold must be in [0,1] "
            f"(got {classifier_threshold})"
        )
    classifier_cfg = InduceClassifierConfig(
        enabled=bool(classifier_section.get("enabled", _default_classifier.enabled)),
        bundle_path=str(
            classifier_section.get("bundle_path", _default_classifier.bundle_path)
        ),
        score_threshold=classifier_threshold,
    )
    induce_cfg = InduceConfig(
        enabled=bool(induce_section.get("enabled", _default_induce.enabled)),
        confidence_threshold=induce_threshold,
        min_corpus_size=induce_min,
        reinduce_on_index=bool(
            induce_section.get(
                "reinduce_on_index", _default_induce.reinduce_on_index,
            )
        ),
        classifier=classifier_cfg,
    )

    # Memory home: env override wins over the user-home default. Per ADR
    # Decision 6 generated-memory is portable across workspaces, so the
    # default lives in the user-home rather than per-repo. Env-var override
    # exists for power users running multiple isolated Daecore instances.
    memory_home_env = envconf.get('DAECORE_MEMORY_HOME')
    memory_root = (
        Path(memory_home_env).expanduser()
        if memory_home_env
        else home() / 'memory'
    )

    daemon_section = data.get("daemon") or {}
    raw_daemon_timeout = daemon_section.get("idle_timeout_sec")
    daemon_cfg = DaemonConfig(
        idle_timeout_sec=int(raw_daemon_timeout) if raw_daemon_timeout is not None else None,
    )

    update_section = data.get("update") or {}
    raw_update_auto = update_section.get("auto")
    if raw_update_auto is not None and not isinstance(raw_update_auto, bool):
        raise ConfigError(
            f"update.auto must be a boolean (got {raw_update_auto!r})"
        )
    raw_auto_reconcile = update_section.get("auto_reconcile")
    if raw_auto_reconcile is not None and not isinstance(raw_auto_reconcile, bool):
        raise ConfigError(
            f"update.auto_reconcile must be a boolean (got {raw_auto_reconcile!r})"
        )
    update_cfg = UpdateConfig(
        auto=raw_update_auto if raw_update_auto is not None else None,
        auto_reconcile=raw_auto_reconcile if raw_auto_reconcile is not None else True,
    )

    mcp_section = data.get("mcp") or {}
    _default_mcp = McpConfig()
    rate_limit_per_min = int(
        mcp_section.get(
            "rate_limit_per_min", _default_mcp.rate_limit_per_min,
        )
    )
    tool_timeout_sec = float(
        mcp_section.get(
            "tool_timeout_sec", _default_mcp.tool_timeout_sec,
        )
    )
    if rate_limit_per_min < 1:
        raise ConfigError(
            f"mcp.rate_limit_per_min must be >= 1 (got {rate_limit_per_min})"
        )
    if tool_timeout_sec < 0:
        raise ConfigError(
            f"mcp.tool_timeout_sec must be >= 0 (got {tool_timeout_sec})"
        )
    mcp_cfg = McpConfig(
        rate_limit_per_min=rate_limit_per_min,
        tool_timeout_sec=tool_timeout_sec,
    )

    security_section = data.get("security") or {}
    raw_encrypt_at_rest = security_section.get("encrypt_at_rest")
    if raw_encrypt_at_rest is not None and not isinstance(raw_encrypt_at_rest, bool):
        raise ConfigError(
            f"security.encrypt_at_rest must be a boolean (got {raw_encrypt_at_rest!r})"
        )
    security_cfg = SecurityConfig(
        encrypt_at_rest=(
            raw_encrypt_at_rest
            if raw_encrypt_at_rest is not None
            else True
        ),
    )

    # Scope default: env > toml > auto-detect from records file.
    memory_home_env_scope = envconf.get('DAECORE_MEMORY_HOME')
    _records_path_for_scope = (
        Path(memory_home_env_scope).expanduser() / 'records.jsonl'
        if memory_home_env_scope
        else home() / 'memory' / 'records.jsonl'
    )
    scope_cfg = _build_scope_config(data.get("scope") or {}, _records_path_for_scope)
    # Memory coherence in global (multi-workspace) mode. ScopeConfig auto-detect
    # returns 'strict' at >=2 distinct scopes — exactly the multi-workspace
    # absorb case. Left as-is, memory recall would silently narrow to the current
    # workspace while corpus recall spans all of them, contradicting the locked
    # all-merged default. When >=2 workspaces are absorbed AND the mode was
    # auto-detected (not an explicit operator override), span every workspace's
    # memory so both axes default to all-merged. With 0 or 1 workspace there is
    # nothing to merge across, so the auto-detected mode (relaxed/strict) stands.
    # Per-workspace memory isolation is a future multi-client posture.
    if (
        len(_reg.workspaces) > 1
        and getattr(scope_cfg, "_auto_detected", False)
        and scope_cfg.mode != "all"
    ):
        from dataclasses import replace as _replace
        scope_cfg = _replace(scope_cfg, mode="all")
    cross_workspace_cfg = _parse_cross_workspace(
        (data.get("recall") or {}).get("cross_workspace") or {}
    )
    memory_cfg = _parse_memory(data.get("memory") or {})
    maintenance_cfg = _parse_maintenance(data.get("maintenance") or {})
    discovery_cfg = _parse_discovery(data.get("discovery") or {})

    return Config(
        repo_root=repo_root,
        config_path=config_path,
        index_path=index_path,
        embedder_model=embedder_model,
        reranker_model=reranker_model,
        fusion=fusion,
        sources=sources,
        overrides=overrides,
        roots=roots,
        graph=graph,
        discovery=discovery_cfg,
        live_reindex=live_reindex,
        induce=induce_cfg,
        daemon=daemon_cfg,
        update=update_cfg,
        mcp=mcp_cfg,
        security=security_cfg,
        scope=scope_cfg,
        spatial_bias=spatial_bias,
        salience=salience,
        cross_workspace=cross_workspace_cfg,
        memory=memory_cfg,
        maintenance=maintenance_cfg,
        memory_root=memory_root,
        is_global=is_global,
        registry_signature=registry_signature,
    )


def _read_index_embedder(index_path) -> str | None:
    """The embedder model the index at `index_path` was built with, or None when
    the index does not exist yet / predates the meta stamp / cannot be read.

    Pins the daemon's query embedder to the one the global index was built with
    so a workspace-launched query never trips `EmbedderMismatchError`. Fail-soft:
    any read error (missing / locked / encrypted-at-rest index) returns None so
    the caller keeps its configured/default embedder rather than crashing.
    """
    from daecore.storage.index_generations import resolve_index_path

    p = resolve_index_path(Path(index_path))
    if not p.exists():
        return None
    try:
        from daecore import storage
        conn = storage.open_db(str(p))
        try:
            return storage.get_meta(conn, 'embedder_model')
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 — a read-only meta probe must never break serve
        return None


def _load_daemon_config() -> Config:
    """Config for the SERVER PROCESS — daecore's own config, not the workspace
    that happened to launch it.

    Load daecore's own config (`~/.daecore/daecore.toml` if present, else the
    package default) resolved against the shared `~/.daecore/index.db`, IGNORING
    the workspace-launch `DAECORE_CONFIG`/`DAECORE_INDEX` env, and pin the
    embedder to whatever the global index was actually built with. The server's
    `_get_config()` uses this so the served corpus, the registered recall tools,
    and the intent instructions all reflect the GLOBAL config regardless of which
    workspace's MCP launch spawned the daemon.
    """
    # Pop the workspace-launch env so load_config falls through to
    # the global ~/.daecore topology (envconf reads os.environ live). Restore in
    # finally — the pidfile + singleton-attach checks still read the launch env.
    saved = {
        k: os.environ.pop(k)
        for k in ('DAECORE_CONFIG', 'DAECORE_INDEX')
        if k in os.environ
    }
    try:
        global_toml = home() / 'daecore.toml'
        # repo_root=home() forces resolution away from the daemon's cwd (which
        # may be a workspace dir).
        cfg = (
            load_config(global_toml)
            if global_toml.exists()
            else load_config(repo_root=home())
        )
    finally:
        for k, v in saved.items():
            os.environ[k] = v

    stored = _read_index_embedder(cfg.index_path)
    if stored and stored != cfg.embedder_model:
        import dataclasses
        cfg = dataclasses.replace(cfg, embedder_model=stored)
    return cfg
