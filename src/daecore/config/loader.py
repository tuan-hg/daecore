"""Configuration loader.

``load_config()`` reads the installation's single
configuration authority ``~/.daecore/daecore.toml`` (schema_version = 2,
parsed and validated by ``config.authority``): corpus sources and ignore
policy live in per-workspace stanzas there, never in repository-local
files. A fresh home (no registry, no index, no memory store) falls back to
the packaged configuration template; an established installation with a
missing authority file fails closed. Repository-local ``daecore.toml``
files are not consulted.

Internal normalized source shape (used by frozen build inputs and tests;
sections are optional unless marked required). The index always lives at
``<home>/index.db``, and model identities are release-fixed; neither is a
configuration input.

    schema_version = 1                    # SOURCE_CONFIG_SCHEMA_VERSION

    [[sources]]                                 # one or more
    name = "decisions"                          # required ingestion/provenance identifier
    path = "docs/decisions/*.md"                # required (or `path_glob`)
    [sources.parser_options]                    # passed verbatim to the shape extractor
    labels = ["TRAP", "PATTERN"]

    # NB: there is no `parser =` field. Every source is chunked by the universal
    # auto parser, which detects each file's shape internally.

"""
from __future__ import annotations

from pathlib import Path

from daecore.config.schema import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_RERANKER_MODEL,
    SOURCE_CONFIG_SCHEMA_VERSION,
    Config,
    ConfigError,
    DaemonConfig,
    DiscoveryConfig,
    McpConfig,
    PostureConfig,
    build_setup_config,
    validate_current_config_data,
)
from daecore.config.source_parsing import parse_sources
from daecore.paths import home


def _parse_posture(d: dict) -> PostureConfig:
    """Parse `[posture]` — principals trusted on the private home posture."""
    raw = d.get("trusted_principals", [])
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise ConfigError("posture.trusted_principals must be a list of strings")
    principals: list[str] = []
    for item in raw:
        name = item.strip()
        if not name:
            raise ConfigError(
                "posture.trusted_principals must not contain an empty name"
            )
        if name not in principals:
            principals.append(name)
    return PostureConfig(trusted_principals=tuple(principals))


def _parse_discovery(d: dict) -> DiscoveryConfig:
    """Parse `[discovery]` -- the two-lane hybrid admission kill switch.

    ``cascade`` is DEFAULT-ON: a workspace-stanza author still gets
    full-repo admission-cascade coverage over paths their declared
    ``[[sources]]`` do not reach; see `DiscoveryConfig`. A
    quoted-string TOML value (e.g. ``cascade = "false"``) coerces truthy
    under ``bool(...)`` and would silently leave the cascade running when
    the operator meant to kill it -- reject any non-boolean rather than
    guess.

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
    (``~/.daecore/daecore.toml``) is the only file consulted —
    repository-local ``daecore.toml`` files are inert and the retired
    ``$DAECORE_CONFIG``/``--config`` selectors no longer exist. A missing
    authority file falls back to the packaged configuration template on a
    fresh home and fails closed (``AuthorityMissingError``) on an established
    installation.

    Repo root resolution (used for resolving relative source paths):
      1. ``repo_root`` arg if given
      2. the Daecore home
    """
    explicit_root = Path(repo_root) if repo_root is not None else None

    doc = load_authority('ordinary')
    return _build_config(doc.raw, doc.path, explicit_root, authority_doc=doc)


def _installation_is_established() -> bool:
    """True when this home has state a silent default must never orphan.

    A registry, an index (base file or generation pointer), a memory store,
    or the byte-exact last-valid authority means an operator configured this
    installation; a missing active file then fails closed instead of silently
    regaining broad defaults. A genuinely fresh home has none of these.

    The generation-pointer name is spelled inline (mirroring
    ``storage.index.pointer.POINTER_SUFFIX``, pinned by tests) because
    configuration sits below storage and must not import it.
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
    """Parse the packaged configuration template as an in-memory document.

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


def load_authority(purpose: str):
    """Resolve the configuration authority document for ``purpose``.

    ``'ordinary'`` serves every command but install: a missing authority
    fails closed (``AuthorityMissingError``) once the installation is
    established and falls back to the packaged template on a fresh home. An
    active file with an invalid value, or with stanzas that no longer match
    the workspace registry, yields the last accepted document, the validated
    recovery copy, so a mistake never falls back to a default that could
    invert intent; with no usable copy the active file's error is raised.

    ``'exact'`` validates the same way but raises instead of falling back,
    for readers that report the file itself or must not act on stale corpus
    policy.

    ``'install'`` resolves ``daecore setup``'s read-only candidate without
    provisioning: with an empty registry it may approve the packaged template
    in memory, then write it only after the top-level install approval.
    Registered workspaces still make a missing authority fatal.
    """
    if purpose not in ('ordinary', 'exact', 'install'):
        raise ValueError(f'unknown authority purpose: {purpose!r}')
    from daecore.config.authority import (
        AuthorityConfigError,
        AuthorityMissingError,
        load_authority_document,
        validate_against_registry,
    )
    from daecore.workspace.registry import load_registry

    # Read before the file and outside the fallback, so registry damage is
    # reported as the registry's, never as this file's.
    registry = None if purpose == 'install' else load_registry()
    try:
        doc = load_authority_document()
    except AuthorityMissingError:
        if purpose == 'install':
            if load_registry().workspaces:
                raise
        elif _installation_is_established():
            raise
        return _packaged_authority_template()
    except AuthorityConfigError as exc:
        if purpose == 'ordinary':
            return _last_accepted_authority(exc, registry)
        raise
    if purpose == 'install':
        return doc
    try:
        validate_against_registry(doc, registry)
        resolve_authority_values(doc, registry)
    except AuthorityConfigError as exc:
        if purpose == 'ordinary':
            return _last_accepted_authority(exc, registry)
        raise
    return doc


def _last_accepted_authority(error: Exception, registry):
    """The recovery copy standing in for an invalid active file.

    The copy is read under the active file's name and must pass the same
    validation against the same registry; otherwise the active file's own
    error is raised, never one about the copy.
    """
    from daecore.config.authority import (
        authority_config_path,
        parse_authority_document,
        recovery_copy_path,
        validate_against_registry,
    )
    from daecore.config.authority_store import read_recovery_copy

    payload = read_recovery_copy(recovery_copy_path())
    if payload is not None:
        try:
            doc = parse_authority_document(payload, source=authority_config_path())
            validate_against_registry(doc, registry)
            resolve_authority_values(doc, registry)
        except (OSError, ValueError):
            pass
        else:
            return doc
    raise error


def resolve_authority_values(doc, registry=None):
    """Resolve ``doc``'s runtime config and setup values.

    Every value is checked as runtime readers use it, and an error names the
    file; registry membership is the caller's check.
    """
    from daecore.config.authority import (
        GLOBAL_CONFIG_FILENAME,
        AuthorityConfigError,
        _fail,
        workspace_policy_hash,
    )

    try:
        # Registry signatures deliberately use a MISSING sentinel for an
        # offline root. Validate every stanza separately so an offline
        # workspace cannot make an unhashable policy the last-valid authority
        # and fail only when the root returns.
        for workspace_id in sorted(doc.stanzas):
            workspace_policy_hash(doc, workspace_id)
        cfg = config_from_authority(doc, validate_registry=False, registry=registry)
    except AuthorityConfigError:
        raise
    except (ConfigError, TypeError, ValueError) as exc:
        raise _fail(doc.path, str(exc)) from exc
    try:
        setup = build_setup_config(
            doc.raw.get('setup') or {},
            approval_source=doc.path or Path(GLOBAL_CONFIG_FILENAME),
        )
    except ValueError as exc:
        # The setup error already names the file.
        raise AuthorityConfigError(str(exc)) from exc
    return cfg, setup


def config_from_authority(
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


def config_from_source_payload(
    data: dict,
    *,
    config_path: Path | None = None,
    repo_root: str | Path | None = None,
    trusted_provenance: bool = False,
) -> Config:
    """Build a Config from a workspace source payload (``schema_version = 1``).

    Frozen build inputs and test fixtures carry this shape; the installation
    itself is read through :func:`load_config`. ``trusted_provenance`` admits
    the resolved provenance facts a frozen manifest carries, which the
    user-config parser otherwise refuses.
    """
    explicit_root = Path(repo_root) if repo_root is not None else None
    return _build_config(
        data,
        config_path,
        explicit_root,
        trusted_source_provenance=trusted_provenance,
    )


def registry_signature(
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
      * the installation-wide global ignore layer, which feeds every composed
        workspace policy,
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
        if type(schema_version) is not int or schema_version != SOURCE_CONFIG_SCHEMA_VERSION:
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

    embedder_model = DEFAULT_EMBED_MODEL
    reranker_model = DEFAULT_RERANKER_MODEL

    # Global-only mode: daecore always uses the shared <home>/index.db tagged
    # by workspace_id. Security is workspace_id tagging in one shared index, not
    # path separation; DAECORE_HOME moves the index with the installation.
    index_path = home() / 'index.db'
    from daecore.workspace import registry as _registry
    _reg = registry if registry is not None else _registry.load_registry()
    is_global = True
    if authority_doc is not None and validate_registry:
        # Every registered workspace must have exactly one stanza (and no
        # stanza may name an unregistered workspace) — fail loud here so
        # every consumer of a bare load sees the same validation.
        from daecore.config.authority import validate_against_registry

        validate_against_registry(authority_doc, _reg)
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
        )
        authority_ignore_patterns = effective_global_ignore_patterns(
            authority_doc,
        )
    signature = registry_signature(
        _reg,
        embedder_model,
        reranker_model,
        authority_doc=authority_doc,
        authority_geometry_hash=authority_geometry_hash,
    )


    raw_sources = data.get("sources") or []
    if not raw_sources and authority_doc is None:
        raise ConfigError("daecore.toml: at least one [[sources]] entry is required")
    sources = parse_sources(
        raw_sources,
        allow_internal_provenance=trusted_source_provenance,
    )

    # Memory home: generated memory is portable across workspaces, so it
    # lives under the user home. Isolated installations select a different
    # home wholesale via DAECORE_HOME; the retired per-plane
    # DAECORE_MEMORY_HOME override no longer participates.
    memory_root = home() / 'memory'

    daemon_section = data.get("daemon") or {}
    raw_keep_running = daemon_section.get("keep_running")
    if raw_keep_running is not None and not isinstance(raw_keep_running, bool):
        raise ConfigError(
            f"daemon.keep_running must be a boolean (got {raw_keep_running!r})"
        )
    daemon_cfg = DaemonConfig(
        keep_running=bool(raw_keep_running) if raw_keep_running is not None else False,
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
    from daecore.relay_support.protocol import MAX_TOOL_TIMEOUT_SEC

    # Not a number fails the range too; a larger value never means no deadline.
    if not 0 <= tool_timeout_sec <= MAX_TOOL_TIMEOUT_SEC:
        raise ConfigError(
            f"mcp.tool_timeout_sec must be from 0 (no deadline) to {MAX_TOOL_TIMEOUT_SEC:g} seconds "
            f"(got {tool_timeout_sec})"
        )
    mcp_cfg = McpConfig(
        rate_limit_per_min=rate_limit_per_min,
        tool_timeout_sec=tool_timeout_sec,
    )

    discovery_cfg = _parse_discovery(data.get("discovery") or {})
    posture_cfg = _parse_posture(data.get("posture") or {})

    return Config(
        repo_root=repo_root,
        config_path=config_path,
        index_path=index_path,
        embedder_model=embedder_model,
        reranker_model=reranker_model,
        sources=sources,
        discovery=discovery_cfg,
        daemon=daemon_cfg,
        posture=posture_cfg,
        mcp=mcp_cfg,
        memory_root=memory_root,
        is_global=is_global,
        registry_signature=signature,
        authority_geometry_hash=authority_geometry_hash,
        ignore_patterns=authority_ignore_patterns,
    )


_PINNED_DAEMON_CONFIG: Config | None = None


def resolve_daemon_authority(purpose: str = 'ordinary') -> tuple[Config, object]:
    """Resolve one exact authority revision without applying staged state.

    Daemon boot and the update transaction both start here. Boot validates
    geometry only after key bootstrap in ``cmd_serve``: an encrypted
    generation cannot be inspected honestly before then. Update passes
    ``'exact'``: it certifies the active file, so it refuses an invalid one
    before maintenance rather than adopting the recovery copy.
    """
    doc = load_authority(purpose)
    cfg = config_from_authority(doc, repo_root=home())
    return cfg, doc


def pin_daemon_config(config: Config | None) -> None:
    """Pin the process-stable config shared by every daemon component."""
    global _PINNED_DAEMON_CONFIG
    _PINNED_DAEMON_CONFIG = config


def load_daemon_config() -> Config:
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
    return resolve_daemon_authority()[0]
