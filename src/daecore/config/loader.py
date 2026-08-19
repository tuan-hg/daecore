"""Configuration loader.

``load_config()`` reads the installation's single
configuration authority ``~/.daecore/daecore.toml`` (schema_version = 2,
parsed and validated by ``config.authority``): corpus sources and ignore
policy live in per-workspace stanzas there, never in repository-local
files. A fresh home (no registry, no index, no memory store) falls back to
the packaged v2 template; an established installation with a missing
authority file fails closed. Schema-v1 parsing exists only in the bounded
migration/intake paths.

Legacy schema-v1 shape (explicit-path loads only; sections optional unless
marked required):

    schema_version = 1                    # SOURCE_CONFIG_SCHEMA_VERSION

    [index]
    path = "~/.daecore/index.db"                  # default; override here

    [embedder]
    model = "Alibaba-NLP/gte-modernbert-base"   # default

    [reranker]
    model = "daecore/gte-reranker-modernbert"   # default

    [fusion]
    mode = "rrf"                                # "rrf" | "tm2c2"
    alpha = 0.6                                 # only when mode = "tm2c2"

    [[sources]]                                 # one or more
    name = "decisions"                          # required ingestion/provenance identifier
    path = "docs/decisions/*.md"                # required (or `path_glob`)
    reconstitute = false                        # optional; group an entry's bullets at recall
    [sources.parser_options]                    # passed verbatim to the shape extractor
    labels = ["TRAP", "PATTERN"]

    # NB: there is no `parser =` field. Every source is chunked by the universal
    # auto parser, which detects each file's shape internally.

"""
from __future__ import annotations

import json
import math
import os
import tomllib
from pathlib import Path

from daecore import envconf
from daecore.config.schema import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_FUSION_ALPHA,
    DEFAULT_FUSION_MODE,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RRF_K,
    SOURCE_CONFIG_SCHEMA_VERSION,
    VALID_CROSS_WORKSPACE_DEFAULTS,
    VALID_FUSION_MODES,
    Config,
    ConfigError,
    CrossWorkspaceConfig,
    DaemonConfig,
    DiscoveryConfig,
    FusionConfig,
    InduceClassifierConfig,
    InduceConfig,
    LiveReindexConfig,
    MaintenanceConfig,
    McpConfig,
    MemoryConfig,
    RetiredConfigKeyError,
    SalienceConfig,
    SourceConfig,
    SpatialBiasConfig,
    UpdateConfig,
    validate_current_config_data,
)
from daecore.paths import home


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
_SOURCE_ALLOWED_KEYS = frozenset({
    'name', 'path', 'path_glob', 'glob', 'recursive', 'parser',
    'reconstitute', 'parser_options', 'exclude_globs', 'purpose', 'examples',
    'embedding_eligible', 'sealed', 'sealed_globs', 'origin',
    'origin_subtype',
})


def _parse_source(
    d: dict,
    idx: int,
    *,
    allow_internal_provenance: bool = False,
) -> SourceConfig:
    where = f"sources[{idx}]"
    unknown = sorted(set(d) - _SOURCE_ALLOWED_KEYS)
    if unknown:
        raise ConfigError(
            f"{where}: unsupported key(s) {', '.join(unknown)}"
        )
    name = _require(d, "name", where)
    # `source.name` is a durable provenance and diagnostics identifier. Reject
    # spaces, punctuation, and mixed case so serialized source labels remain
    # portable and safe in logs, metadata, and derived cache keys.
    if not isinstance(name, str) or not _SOURCE_NAME_RE.match(name):
        raise ConfigError(
            f"{where}.name {name!r} must match {_SOURCE_NAME_RE.pattern} "
            f"(starts with a lowercase letter, then letters/digits/underscores; "
            "used in provenance, diagnostics, and cache keys)"
        )
    has_path = "path" in d
    has_path_glob = "path_glob" in d
    if not has_path and not has_path_glob:
        raise ConfigError(f"{where}: must declare either 'path' or 'path_glob'")
    if has_path and has_path_glob:
        raise ConfigError(
            f"{where}: declare 'path' or 'path_glob', not both"
        )
    for key in ('path', 'path_glob', 'glob'):
        if d.get(key) is not None and not isinstance(d[key], str):
            raise ConfigError(f"{where}.{key} must be a string")
        if isinstance(d.get(key), str) and not d[key].strip():
            raise ConfigError(f"{where}.{key} must not be empty")
    # `parser` is internal and fixed: every source is chunked by the universal
    # `auto` parser, which detects each file's shape and dispatches to the
    # matching extractor. Reject the retired TOML field so the file cannot
    # claim to configure behavior that the runtime ignores.
    if "parser" in d:
        raise ConfigError(
            f"{where}.parser is not configurable; remove the field"
        )
    parser = "auto"
    raw_parser_options = d.get('parser_options', {})
    if not isinstance(raw_parser_options, dict):
        raise ConfigError(f"{where}.parser_options must be a table")
    try:
        json.dumps(raw_parser_options, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"{where}.parser_options values must be JSON-compatible and finite"
        ) from exc

    def _bool(key: str, default: bool) -> bool:
        value = d.get(key, default)
        if not isinstance(value, bool):
            raise ConfigError(f"{where}.{key} must be a boolean (got {value!r})")
        return value

    raw_excludes = d.get("exclude_globs", [])
    if not isinstance(raw_excludes, list) or not all(
        isinstance(pattern, str) and pattern.strip()
        for pattern in raw_excludes
    ):
        raise ConfigError(
            f"{where}.exclude_globs must be a list of non-empty strings "
            f"(got {raw_excludes!r})"
        )
    raw_purpose = d.get("purpose", "")
    if not isinstance(raw_purpose, str):
        raise ConfigError(f"{where}.purpose must be a string (got {raw_purpose!r})")
    if "purpose" in d and not raw_purpose.strip():
        raise ConfigError(f"{where}.purpose must not be empty")
    raw_examples = d.get("examples", [])
    if not isinstance(raw_examples, list) or not all(
        isinstance(example, str) and example.strip()
        for example in raw_examples
    ):
        raise ConfigError(
            f"{where}.examples must be a list of non-empty strings "
            f"(got {raw_examples!r})"
        )
    raw_sealed_globs = d.get("sealed_globs", [])
    if not isinstance(raw_sealed_globs, list) or not all(
        isinstance(pattern, str) and pattern.strip()
        for pattern in raw_sealed_globs
    ):
        raise ConfigError(
            f"{where}.sealed_globs must be a list of non-empty strings "
            f"(got {raw_sealed_globs!r})"
        )
    if not allow_internal_provenance and (
        "origin" in d or "origin_subtype" in d
    ):
        raise ConfigError(
            f"{where}: origin and origin_subtype are resolved admission facts, "
            "not configurable fields"
        )
    return SourceConfig(
        name=name,
        path=d.get("path"),
        path_glob=d.get("path_glob"),
        glob=d.get("glob"),
        recursive=_bool("recursive", False),
        parser=parser,
        reconstitute=_bool("reconstitute", False),
        parser_options=dict(raw_parser_options),
        exclude_globs=tuple(raw_excludes),
        purpose=raw_purpose,
        examples=tuple(raw_examples),
        embedding_eligible=_bool("embedding_eligible", True),
        sealed=_bool("sealed", False),
        sealed_globs=tuple(raw_sealed_globs),
        origin=str(d.get("origin") or "declared"),
        origin_subtype=d.get("origin_subtype"),
    )


def _parse_sources(
    raw_sources,
    *,
    allow_internal_provenance: bool = False,
) -> tuple[SourceConfig, ...]:
    """Parse one source-table array through the canonical source validator."""
    if not isinstance(raw_sources, list):
        raise ConfigError("daecore.toml: [[sources]] must be an array of tables")
    parsed: list[SourceConfig] = []
    for index, source in enumerate(raw_sources):
        if not isinstance(source, dict):
            raise ConfigError(f"sources[{index}] must be a table")
        parsed.append(
            _parse_source(
                source,
                index,
                allow_internal_provenance=allow_internal_provenance,
            )
        )
    sources = tuple(parsed)
    seen_names: set[str] = set()
    for source in sources:
        if source.name in seen_names:
            raise ConfigError(f"duplicate source name: {source.name!r}")
        seen_names.add(source.name)
    return sources


def _parse_fusion(d: dict) -> FusionConfig:
    if not d:
        return FusionConfig()
    mode = d.get("mode", DEFAULT_FUSION_MODE)
    if mode not in VALID_FUSION_MODES:
        raise ConfigError(
            f"fusion.mode must be one of {sorted(VALID_FUSION_MODES)} (got {mode!r})"
        )
    alpha = float(d.get("alpha", DEFAULT_FUSION_ALPHA))
    rrf_k = int(d.get("rrf_k", DEFAULT_RRF_K))
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ConfigError(f"fusion.alpha must be between 0 and 1 (got {alpha!r})")
    if rrf_k < 1:
        raise ConfigError(f"fusion.rrf_k must be >= 1 (got {rrf_k})")
    return FusionConfig(mode=mode, alpha=alpha, rrf_k=rrf_k)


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

    Single key `default` in {"all", "active", "global"} (default "active").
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

    ``synthesis_enabled`` defaults to False so a clean install changes
    nothing. A quoted-string TOML value (e.g. ``synthesis_enabled = "true"``)
    coerces truthy under ``bool(...)`` and would silently arm a task the
    operator did not intend — reject any non-boolean rather than guess,
    mirroring the strict ``[salience]`` bool handling. ``interval_sec`` must
    be >= 1.
    """
    default = MaintenanceConfig()
    if not d:
        return default
    if "decay_enabled" in d:
        raise RetiredConfigKeyError(
            "delete maintenance.decay_enabled; owned-memory lifecycle is "
            "derived from delivery, reaffirmation, and explicit assessment "
            "against a dormancy deadline, so there is no decay sweep to arm "
            "or disarm"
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


def _parse_induce(d: dict) -> InduceConfig:
    """Parse ``[induce]`` once for runtime config and policy identity."""
    default = InduceConfig()
    classifier_default = InduceClassifierConfig()
    threshold = float(d.get('confidence_threshold', default.confidence_threshold))
    if not (0.0 <= threshold <= 1.0):
        raise ConfigError(
            f'induce.confidence_threshold must be in [0,1] (got {threshold})'
        )
    min_corpus_size = int(d.get('min_corpus_size', default.min_corpus_size))
    if min_corpus_size < 1:
        raise ConfigError(
            f'induce.min_corpus_size must be >= 1 (got {min_corpus_size})'
        )
    classifier = d.get('classifier') or {}
    score_threshold = float(
        classifier.get('score_threshold', classifier_default.score_threshold)
    )
    if not (0.0 <= score_threshold <= 1.0):
        raise ConfigError(
            'induce.classifier.score_threshold must be in [0,1] '
            f'(got {score_threshold})'
        )

    def _bool(mapping: dict, key: str, default_value: bool, where: str) -> bool:
        value = mapping.get(key, default_value)
        if not isinstance(value, bool):
            raise ConfigError(f'{where}.{key} must be a boolean (got {value!r})')
        return value

    classifier_cfg = InduceClassifierConfig(
        enabled=_bool(
            classifier,
            'enabled',
            classifier_default.enabled,
            'induce.classifier',
        ),
        bundle_path=str(
            classifier.get('bundle_path', classifier_default.bundle_path)
        ),
        score_threshold=score_threshold,
    )
    return InduceConfig(
        enabled=_bool(d, 'enabled', default.enabled, 'induce'),
        confidence_threshold=threshold,
        min_corpus_size=min_corpus_size,
        reinduce_on_index=_bool(
            d,
            'reinduce_on_index',
            default.reinduce_on_index,
            'induce',
        ),
        classifier=classifier_cfg,
    )


def _parse_discovery(d: dict) -> DiscoveryConfig:
    """Parse `[discovery]` -- the two-lane hybrid admission kill switch.

    ``cascade`` is DEFAULT-ON: a workspace-stanza author still gets
    full-repo admission-cascade coverage over paths their declared
    ``[[sources]]`` do not reach; see `DiscoveryConfig`. A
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


def load_config(*, repo_root: str | Path | None = None) -> Config:
    """Load the effective configuration.

    The installation's configuration authority
    (``~/.daecore/daecore.toml``, schema v2) is the only file consulted —
    repository-local ``daecore.toml`` files are inert and the retired
    ``$DAECORE_CONFIG``/``--config`` selectors no longer exist. A missing
    authority file falls back to the packaged v2 template on a fresh home
    and fails closed (``AuthorityMissingError``) on an established
    installation.

    Repo root resolution (used for resolving relative source paths):
      1. ``repo_root`` arg if given
      2. the Daecore home
    """
    explicit_root = Path(repo_root) if repo_root is not None else None

    doc = _load_authority_or_template()
    return _build_config(doc.raw, doc.path, explicit_root, authority_doc=doc)


def load_legacy_workspace_policy(
    config_path: str | Path,
    *,
    repo_root: str | Path | None = None,
) -> Config:
    """Load only the repository fields that may enter a workspace stanza.

    Installation-wide tables in a legacy repository file cannot silently
    govern the intake build and then disappear after registration. They must
    be moved to the schema-v2 authority (or handled by ``daecore update``).
    """
    found_path = Path(config_path).expanduser().resolve()
    try:
        data = tomllib.loads(found_path.read_text(encoding='utf-8'))
    except FileNotFoundError as exc:
        raise ConfigError(f"legacy daecore.toml not found at {found_path}") from exc
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f'{found_path}: invalid legacy configuration ({exc})') from exc
    unsupported = sorted(set(data) - {'schema_version', 'sources', 'discovery'})
    if unsupported:
        raise ConfigError(
            f'{found_path}: installation-wide table(s) '
            f'{", ".join(unsupported)} cannot live in a workspace import; '
            'move them to ~/.daecore/daecore.toml or run daecore update'
        )
    explicit_root = Path(repo_root) if repo_root is not None else None
    return _build_config(data, found_path, explicit_root)


def _installation_is_established() -> bool:
    """True when this home has state a silent default must never orphan.

    A registry, an index (base file or generation pointer), a memory store,
    or the byte-exact last-valid authority means an operator configured this
    installation; a missing active file then fails closed instead of silently
    regaining broad defaults. A genuinely fresh home has none of these.

    The generation-pointer name is spelled inline (mirroring
    ``index_generations.POINTER_SUFFIX``, pinned by tests) because this
    probe runs on the cold config path: importing the storage package here
    would load its native extensions into processes that only fold
    configuration identity.
    """
    h = home()
    return (
        (h / 'config.toml').exists()
        or (h / 'index.db').exists()
        or (h / 'index.db.pointer.json').exists()
        or (h / 'memory').exists()
        or (h / 'daecore.toml.last-valid').exists()
    )


def _packaged_authority_template():
    """Parse the packaged schema-v2 template as an in-memory document.

    Fresh installations (and DAECORE_HOME-isolated tests) get the shipped
    defaults — including the noise ``[ignore]`` layer — without a file on
    disk. ``source=None`` keeps ``config_path`` None so nothing mistakes
    the template for an authored authority file.
    """
    from daecore.config.authority import (
        packaged_authority_template_bytes,
        parse_authority_document,
    )

    return parse_authority_document(packaged_authority_template_bytes(), source=None)


def _load_authority_or_template():
    from daecore.config.authority import (
        AuthorityMissingError,
        load_authority_document,
    )

    try:
        return load_authority_document()
    except AuthorityMissingError:
        if _installation_is_established():
            raise
        return _packaged_authority_template()


def _load_authority_for_install():
    """Resolve install's read-only authority candidate without provisioning.

    Ordinary commands fail closed when any established state exists without
    its authority. ``daecore install`` is the explicit exception: with an
    empty registry it may approve the packaged template in memory, then write
    it only after the top-level install approval. Registered workspaces still
    make a missing authority fatal.
    """
    from daecore.config.authority import (
        AuthorityMissingError,
        load_authority_document,
    )
    from daecore.workspace.registry import load_registry

    try:
        return load_authority_document()
    except AuthorityMissingError:
        if load_registry().workspaces:
            raise
        return _packaged_authority_template()


def installation_lora_dir(kind: str) -> Path | None:
    """Configured LoRA bundle directory for ``'embedder'`` or ``'reranker'``.

    Outside the daemon, reads ``[<kind>].lora_dir`` from the configuration
    authority; the daemon uses its boot-pinned config so a hard edit remains
    staged until refresh/restart. The retired ``DAECORE_LORA_*_DIR`` env
    overrides no longer participate. Authority reads are tolerant by design:
    invalid input is handled by config loading and this inference helper falls
    through to packaged locations.
    """
    if kind not in ('embedder', 'reranker'):
        raise ValueError(f'unknown LoRA bundle kind: {kind!r}')
    # A daemon pins one exact Config at boot. Lazy model construction may occur
    # long after that, so rereading the authority here would hot-apply a staged
    # LoRA edit before refresh/restart. Non-daemon commands have no pin and
    # continue to resolve the current authority normally.
    if _PINNED_DAEMON_CONFIG is not None:
        return (
            _PINNED_DAEMON_CONFIG.embedder_lora_dir
            if kind == 'embedder'
            else _PINNED_DAEMON_CONFIG.reranker_lora_dir
        )
    try:
        doc = _load_authority_or_template()
        cfg = _config_from_authority(doc, validate_registry=False)
    except Exception:  # noqa: BLE001 — inference fallback surfaces stay alive
        return None
    return (
        cfg.embedder_lora_dir
        if kind == 'embedder'
        else cfg.reranker_lora_dir
    )


def _config_from_authority(
    doc,
    repo_root: str | Path | None = None,
    *,
    validate_registry: bool = True,
    registry=None,
) -> Config:
    """Build the installation Config from an already-parsed authority document.

    ``validate_registry=False`` is the per-workspace resolution seam: the
    resolver only needs the installation-wide tables plus one stanza (whose
    presence `resolve_workspace_policy` enforces itself), and the full
    registry↔stanza bijection is the top-level load's gate — re-running it
    per workspace would double-validate on hot paths.
    """
    explicit_root = Path(repo_root) if repo_root is not None else None
    return _build_config(
        doc.raw,
        doc.path,
        explicit_root,
        authority_doc=doc,
        validate_registry=validate_registry,
        registry=registry,
    )


def _compute_registry_signature(
    registry,
    embedder_model: str,
    reranker_model: str,
    *,
    authority_doc=None,
    authority_geometry_hash: str | None = None,
) -> str:
    """Global-mode staleness signature derived from the configuration authority.

    The shared index must detect per-workspace policy drift without paying for
    source resolution on the `load_config` hot path. The authority document
    already carries every corpus-policy input, so the fold is pure hashing:

      * registry membership (`registry.signature()`),
      * embedder + reranker passage geometry + index schema version,
      * the installation-wide corpus tables (`[induce]`, `[ignore]`) —
        `[induce]` rewrites persisted chunk metadata for every
        workspace at once, and the global ignore layer feeds every composed
        policy,
      * one canonical `workspace_policy_hash` per registered workspace in
        `workspace_id` order: stanza sources + both ignore layers + cascade.

    Disabled workspaces fold like enabled ones — availability is not a
    policy change and must not perturb identity. A root-gone workspace
    contributes a `MISSING` sentinel; a workspace without a stanza
    contributes `NOSTANZA` (the bare `load_config` path already fails loud
    on that state — the sentinel keeps direct callers such as install-time
    recompute deterministic). The fold never resolves a workspace and never
    reads repository files, so an offline policy edit is visible at the
    first cold-start staleness check without running admission or
    embedding. Per-doc freshness stays the file watcher's and an explicit
    `refresh`'s job — a new file that discovery would admit does not, by
    itself, change this signature.
    """
    import hashlib as _hashlib

    from daecore.config import authority as _authority
    from daecore.config.schema import _reranker_passage_geometry_identity
    from daecore.schema_versions import INDEX_SCHEMA_VERSION as _schema_version

    doc = authority_doc
    if doc is None:
        try:
            doc = _authority.load_authority_document()
        except _authority.AuthorityMissingError:
            # Identity fold only: fail-closed enforcement for an established
            # install lives in `load_config`. Direct callers still get a
            # deterministic signature from the packaged defaults.
            doc = _packaged_authority_template()

    parts: list[str] = [
        registry.signature(),
        embedder_model,
        _reranker_passage_geometry_identity(reranker_model) or "",
        authority_geometry_hash or "",
        str(_schema_version),
    ]
    for entry in sorted(registry.workspaces, key=lambda e: e.workspace_id):
        try:
            root_present = Path(entry.root_path).is_dir()
        except OSError:
            root_present = False
        if not root_present:
            sig = "MISSING"
        else:
            try:
                sig = _authority.workspace_policy_hash(doc, entry.workspace_id)
            except _authority.AuthorityConfigError:
                sig = "NOSTANZA"
        parts.append(f"{entry.workspace_id}={sig}")

    return _hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _build_config(
    data: dict,
    config_path: Path | None,
    explicit_root: Path | None,
    *,
    trusted_source_provenance: bool = False,
    authority_doc=None,
    validate_registry: bool = True,
    registry=None,
) -> Config:
    validate_current_config_data(data)
    if authority_doc is None:
        schema_version = data.get(
            "schema_version", SOURCE_CONFIG_SCHEMA_VERSION,
        )
        if schema_version != SOURCE_CONFIG_SCHEMA_VERSION:
            raise ConfigError(
                f"workspace source input schema_version={schema_version} but "
                f"version {SOURCE_CONFIG_SCHEMA_VERSION} is required; the live "
                "installation authority uses schema_version = 2"
            )
        repo_root = _resolve_repo_root(config_path, explicit_root)
    else:
        # An authority document is schema-gated at parse (schema_version = 2).
        # Relative expansion anchors at the home: the authority file is
        # installation-scoped, never repo-scoped.
        repo_root = explicit_root or home()

    index_section = data.get("index") or {}
    # Precedence: toml > global default. The global default is
    # ~/.daecore/index.db (one shared index tagged by workspace_id). The
    # retired env overrides (DAECORE_INDEX / DAECORE_EMBED_MODEL /
    # DAECORE_RERANKER) no longer participate: geometry lives in the
    # configuration authority only.
    index_path_raw = index_section.get("path")

    embedder_section = data.get("embedder") or {}
    embedder_model = embedder_section.get("model") or DEFAULT_EMBED_MODEL
    embedder_lora_dir = (
        _expand(embedder_section['lora_dir'], repo_root)
        if embedder_section.get('lora_dir')
        else None
    )

    reranker_section = data.get("reranker") or {}
    reranker_model = reranker_section.get("model") or DEFAULT_RERANKER_MODEL
    reranker_lora_dir = (
        _expand(reranker_section['lora_dir'], repo_root)
        if reranker_section.get('lora_dir')
        else None
    )

    # Global-only mode: daecore always uses the shared ~/.daecore/index.db tagged
    # by workspace_id. Security is workspace_id tagging in one shared index, not
    # path separation. An explicit [index].path override is still honored so
    # operators can relocate the index.
    from daecore.workspace import registry as _registry
    _reg = registry if registry is not None else _registry.load_registry()
    is_global = True
    if authority_doc is not None and validate_registry:
        # Every registered workspace must have exactly one stanza (and no
        # stanza may name an unregistered workspace) — fail loud here so
        # every consumer of a bare load sees the same validation.
        from daecore.config.authority import validate_against_registry

        validate_against_registry(authority_doc, _reg)
    if index_path_raw is None:
        index_path = home() / 'index.db'
    else:
        # Explicit [index].path override -- honored so an operator can
        # relocate the shared index away from the ~/.daecore/index.db default.
        index_path = _expand(index_path_raw, repo_root)
    authority_geometry_hash = None
    authority_ignore_patterns: tuple[str, ...] = ()
    if authority_doc is not None:
        from daecore.config.authority import (
            effective_global_ignore_patterns,
            geometry_identity,
        )

        authority_geometry_hash = geometry_identity(
            index_path=index_path,
            embedder_model=embedder_model,
            reranker_model=reranker_model,
            embedder_lora_dir=embedder_lora_dir,
            reranker_lora_dir=reranker_lora_dir,
        )
        authority_ignore_patterns = effective_global_ignore_patterns(
            authority_doc,
        )
    registry_signature = _compute_registry_signature(
        _reg,
        embedder_model,
        reranker_model,
        authority_doc=authority_doc,
        authority_geometry_hash=authority_geometry_hash,
    )

    fusion = _parse_fusion(data.get("fusion") or {})
    spatial_bias = _parse_spatial_bias(
        (data.get("retrieval") or {}).get("spatial_bias") or {}
    )
    salience = _parse_salience(data.get("salience") or {})

    raw_sources = data.get("sources") or []
    if not raw_sources and authority_doc is None:
        raise ConfigError("daecore.toml: at least one [[sources]] entry is required")
    sources = _parse_sources(
        raw_sources,
        allow_internal_provenance=trusted_source_provenance,
    )

    lr_section = data.get("live_reindex") or {}
    if "enabled" in lr_section:
        location = config_path or (repo_root / "daecore.toml")
        raise RetiredConfigKeyError(
            f"delete live_reindex.enabled from {location}; automatic source "
            "sync is installation-wide and is controlled with "
            "`daecore sync --auto` or `daecore sync --off`"
        )
    quiet_window_ms = int(lr_section.get("quiet_window_ms", 10000))
    max_wait_ms = int(lr_section.get("max_wait_ms", 60000))
    if quiet_window_ms < 0:
        raise ConfigError(
            "live_reindex.quiet_window_ms must be >= 0 "
            f"(got {quiet_window_ms})"
        )
    if max_wait_ms < 0:
        raise ConfigError(
            f"live_reindex.max_wait_ms must be >= 0 (got {max_wait_ms})"
        )
    live_reindex = LiveReindexConfig(
        quiet_window_ms=quiet_window_ms,
        max_wait_ms=max_wait_ms,
    )

    induce_cfg = _parse_induce(data.get('induce') or {})

    # Memory home: generated memory is portable across workspaces, so it
    # lives under the user home. Isolated installations select a different
    # home wholesale via DAECORE_HOME; the retired per-plane
    # DAECORE_MEMORY_HOME override no longer participates.
    memory_root = home() / 'memory'

    daemon_section = data.get("daemon") or {}
    raw_daemon_timeout = daemon_section.get("idle_timeout_sec")
    idle_timeout_sec = (
        int(raw_daemon_timeout) if raw_daemon_timeout is not None else None
    )
    if idle_timeout_sec is not None and idle_timeout_sec < 0:
        raise ConfigError(
            f"daemon.idle_timeout_sec must be >= 0 (got {idle_timeout_sec})"
        )
    daemon_cfg = DaemonConfig(
        idle_timeout_sec=idle_timeout_sec,
    )

    update_section = data.get("update") or {}
    if "auto" in update_section:
        raise ConfigError(
            "update.auto is retired because Daecore never installs code "
            "unattended; remove it and run `daecore update` explicitly"
        )
    raw_auto_reconcile = update_section.get("auto_reconcile")
    if raw_auto_reconcile is not None and not isinstance(raw_auto_reconcile, bool):
        raise ConfigError(
            f"update.auto_reconcile must be a boolean (got {raw_auto_reconcile!r})"
        )
    update_cfg = UpdateConfig(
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

    if "security" in data:
        raise ConfigError(
            "[security] is retired: generated memory and retrieval indexes are "
            "always encrypted; remove the table"
        )

    if "scope" in data:
        raise ConfigError(
            "[scope] is retired: workspace selection filters corpus only, and "
            "store-owned memory is installation-global. Remove the [scope] table."
        )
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
        embedder_lora_dir=embedder_lora_dir,
        reranker_lora_dir=reranker_lora_dir,
        discovery=discovery_cfg,
        live_reindex=live_reindex,
        induce=induce_cfg,
        daemon=daemon_cfg,
        update=update_cfg,
        mcp=mcp_cfg,
        spatial_bias=spatial_bias,
        salience=salience,
        cross_workspace=cross_workspace_cfg,
        memory=memory_cfg,
        maintenance=maintenance_cfg,
        memory_root=memory_root,
        is_global=is_global,
        registry_signature=registry_signature,
        authority_geometry_hash=authority_geometry_hash,
        ignore_patterns=authority_ignore_patterns,
    )


_PINNED_DAEMON_CONFIG: Config | None = None


def _resolve_daemon_authority() -> tuple[Config, object]:
    """Resolve one exact authority revision without applying staged state."""
    doc = _load_authority_or_template()
    cfg = _config_from_authority(doc, repo_root=home())
    return cfg, doc


def _load_daemon_boot_state() -> tuple[Config, object]:
    """Resolve one exact authority revision for daemon boot.

    Geometry validation happens after key bootstrap in ``cmd_serve``: an
    encrypted generation cannot be inspected honestly before then.
    """
    return _resolve_daemon_authority()


def _pin_daemon_config(config: Config | None) -> None:
    """Pin the process-stable config shared by every daemon component."""
    global _PINNED_DAEMON_CONFIG
    _PINNED_DAEMON_CONFIG = config


def _load_daemon_config() -> Config:
    """Config for the SERVER PROCESS — daecore's own config, not the workspace
    that happened to launch it.

    Load the installation's configuration authority resolved against the
    shared `~/.daecore/index.db` and pin the embedder to whatever the
    global index was actually built with. The server's `_get_config()`
    uses this so the served corpus, the registered recall tools, and the
    intent instructions all reflect the GLOBAL config regardless of which
    workspace's MCP launch spawned the daemon.
    """
    # Bare load_config resolves the configuration authority regardless of
    # cwd; repo_root=home() anchors any relative expansion at the home
    # rather than the daemon's cwd (which may be a workspace dir). The
    # retired workspace-launch env selectors no longer exist, so no
    # environment scrubbing is needed here.
    if _PINNED_DAEMON_CONFIG is not None:
        return _PINNED_DAEMON_CONFIG
    return _resolve_daemon_authority()[0]
