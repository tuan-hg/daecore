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
    model = "BAAI/bge-base-en-v1.5"             # default
    # DAECORE_EMBED_MODEL env var overrides at runtime

    [reranker]
    model = "jinaai/jina-reranker-v1-turbo-en"  # default
    # DAECORE_RERANKER env var overrides at runtime

    [fusion]
    mode = "rrf"                                # "rrf" | "tm2c2"
    alpha = 0.6                                 # only when mode = "tm2c2"

    [[sources]]                                 # one or more
    name = "lessons"                            # required, used as `recall_<name>` MCP tool
    path = "docs/lessons.md"                    # required (or `path_glob`)
    parser = "auto"                             # optional; auto is the default
    reconstitute = false                        # optional, parser-specific (bullet_errors)
    [sources.parser_options]                    # passed verbatim to parser
    labels = ["TRAP", "PATTERN"]

    [graph]
    enabled = false
    [[graph.patterns]]
    type = "code"                               # "code" | "path" | "slug"
    regex = "\\b(IDR|ADR)-(\\d{3,4})\\b"

    [prepare_context]
    term_patterns = ["api/[a-z][\\w-]*"]        # patterns scraped from
                                                # the loaded file by
                                                # `prepare_context` to
                                                # build the cross-source
                                                # query (e.g. ticket IDs,
                                                # API endpoint paths).
"""
from __future__ import annotations

import json
import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# Bump when the daecore.toml schema breaks back-compat. Mismatches surface
# as a hard error from `load_config`; users see the conflict immediately.
CONFIG_SCHEMA_VERSION = 1
_COMPANION_SCHEMA_VERSION = 1

# The default index lives *inside the repo* at `<repo_root>/.daecore/index.db`
# so two repos can never share an index by default. A global path (e.g.
# `~/.claude/daecore/index.db`) is still supported via `[index].path` in
# `daecore.toml` or `DAECORE_INDEX=...` for users who explicitly want one
# index across multiple checkouts of the same repo.
DEFAULT_INDEX_DIRNAME = ".daecore"
DEFAULT_INDEX_FILENAME = "index.db"


def _default_index_path(repo_root: Path) -> Path:
    """Per-repo default index location.

    Resolves relative to the repo root rather than the user home so two
    different repos with the same `[[sources]]` shape can never collide.
    """
    return repo_root / DEFAULT_INDEX_DIRNAME / DEFAULT_INDEX_FILENAME


DEFAULT_EMBED_MODEL = "BAAI/bge-base-en-v1.5"
DEFAULT_RERANKER_MODEL = "jinaai/jina-reranker-v1-turbo-en"
DEFAULT_FUSION_MODE = "rrf"
DEFAULT_FUSION_ALPHA = 0.6
DEFAULT_RRF_K = 60

VALID_FUSION_MODES = {"rrf", "tm2c2"}
VALID_GRAPH_REF_TYPES = {"code", "path", "slug"}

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
class InduceClassifierConfig:
    """`[induce.classifier]` table — P5a LoRA span-classifier opt-in.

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
    """`[induce]` table — controls the P4b auto-induction pass.

    The five guardrails from the universal-parser plan become four
    user-facing knobs here (the fifth, per-chunk provenance, is
    structural and runs unconditionally on every chunk).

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
      classifier            P5a LoRA span classifier opt-in; see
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


VALID_SCOPE_MODES = {"strict", "relaxed", "all"}


@dataclass(frozen=True)
class ScopeConfig:
    """`[scope]` table — recall scope filter behaviour.

    Three modes:
      ``strict``   current project only (scope == current workspace scope)
      ``relaxed``  current project + records with no scope set
      ``all``      every opted-in project (no scope filtering)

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
class Config:
    repo_root: Path
    config_path: Path | None
    index_path: Path
    embedder_model: str
    reranker_model: str
    fusion: FusionConfig
    sources: tuple[SourceConfig, ...]
    graph: GraphConfig
    prepare_context_patterns: tuple[str, ...]
    live_reindex: LiveReindexConfig = field(default_factory=LiveReindexConfig)
    induce: InduceConfig = field(default_factory=InduceConfig)
    daemon: DaemonConfig = field(default_factory=DaemonConfig)
    scope: ScopeConfig = field(default_factory=ScopeConfig)
    # Per ADR `2026-05-08-daecore-memory-write-policy.md` Decision 6 the
    # generated-memory store moves from `<repo_root>/.daecore/memory/` to a
    # user-home location so memories are portable across workspaces. None
    # falls back to the per-repo path inside `MemoryStore` (preserves
    # back-compat for tests / scripts that construct stores without a
    # full Config).
    memory_root: Path | None = None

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
        prepare_context_patterns (query-time only), index_path (location,
        not contents).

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
                }
                for s in self.sources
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
    # Universal parser is the design — `auto` detects shape per-file and
    # dispatches to the appropriate shape-specific parser internally.
    # Sources may pin a named parser (`markdown_section`, `bullet_lessons`,
    # etc.) for the rare case where shape detection misclassifies, but the
    # default is `auto`. Named parsers remain in the registry as `auto`'s
    # internal dispatch targets, not as user-facing template defaults.
    parser = d.get("parser", "auto")
    if not isinstance(parser, str):
        raise ConfigError(f"{where}.parser must be a string")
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
    )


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
                "parser": "auto",
                "purpose": "Past failures (TRAPs) and reusable approaches (PATTERNs).",
            },
            {
                "name": "errors",
                "path": agents["errors_resolved"],
                "parser": "auto",
                "reconstitute": True,
                "purpose": "Resolved errors with root cause and fix.",
            },
            {
                "name": "decisions",
                "path": decisions["platform"],
                "glob": "*.md",
                "parser": "auto",
                "purpose": "ADRs and design rationale.",
            },
            {
                "name": "handoffs",
                "path": merged["handoffs"],
                "glob": "*.md",
                "parser": "auto",
                "purpose": "Session continuity notes.",
            },
            {
                "name": "docs_general",
                "path": docs_root,
                "glob": "*.md",
                "recursive": True,
                "parser": "auto",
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
                "parser": "auto",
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
    here = Path(__file__).parent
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
      1. `config_path` if given (must exist)
      2. `$DAECORE_CONFIG` env var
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
        env_path = os.environ.get("DAECORE_CONFIG")
        if env_path:
            found_path = Path(env_path).expanduser().resolve()
            if not found_path.exists():
                raise ConfigError(f"$DAECORE_CONFIG points at missing file: {found_path}")
        else:
            search_root = explicit_root or Path.cwd()
            candidate = (search_root / "daecore.toml").resolve()
            if candidate.exists():
                found_path = candidate

    if found_path is not None:
        with open(found_path, "rb") as f:
            data = tomllib.load(f)
    else:
        companion_paths = _companion_paths_probe(explicit_root or Path.cwd())
        data = _load_default_from_package(companion_paths)
        print(
            "daecore: no daecore.toml found; using "
            + (
                ".companion/settings.json paths"
                if companion_paths
                else "built-in default (docs/**/*.md, parser=auto)"
            ),
            file=sys.stderr,
        )

    return _build_config(data, found_path, explicit_root)


def count_distinct_scopes(records_path: Path) -> int:
    """Count distinct non-empty scope values in *records_path*.

    Returns 0 when the file is absent or unreadable.  Used by scope
    auto-detect to decide between ``relaxed`` (0 or 1 scope) and
    ``strict`` (≥2 scopes) defaults.
    """
    if not records_path.exists():
        return 0
    scopes: set[str] = set()
    try:
        for line in records_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            scope_val = obj.get("scope") or ""
            if scope_val:
                scopes.add(scope_val)
    except OSError:
        return 0
    return len(scopes)


def auto_detect_scope_mode(records_path: Path) -> str:
    """Return ``"strict"`` when ≥2 distinct scopes are in the store, else ``"relaxed"``."""
    return "strict" if count_distinct_scopes(records_path) >= 2 else "relaxed"


def _build_scope_config(raw: dict, records_path: Path) -> ScopeConfig:
    """Parse ``[scope]`` TOML section; apply auto-detect when no explicit mode."""
    explicit_mode = raw.get("mode")
    if explicit_mode is not None:
        explicit_mode = str(explicit_mode)
        if explicit_mode not in VALID_SCOPE_MODES:
            raise ConfigError(
                f"scope.mode must be one of {sorted(VALID_SCOPE_MODES)} "
                f"(got {explicit_mode!r})"
            )
        return ScopeConfig(mode=explicit_mode, _auto_detected=False)
    detected = auto_detect_scope_mode(records_path)
    return ScopeConfig(mode=detected, _auto_detected=True)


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
    # Precedence: env > toml > per-repo default. The per-repo default
    # (`<repo_root>/.daecore/index.db`) is critical for security: a global
    # default (the old shape) would let two repos with similar configs
    # silently share an index file and serve cross-repo content.
    index_path_raw = os.environ.get("DAECORE_INDEX") or index_section.get("path")
    if index_path_raw is None:
        index_path = _default_index_path(repo_root)
    else:
        index_path = _expand(index_path_raw, repo_root)

    embedder_section = data.get("embedder") or {}
    env_embed = os.environ.get("DAECORE_EMBED_MODEL")
    toml_embed = embedder_section.get("model")
    embedder_model = env_embed or toml_embed or DEFAULT_EMBED_MODEL

    reranker_section = data.get("reranker") or {}
    env_rerank = os.environ.get("DAECORE_RERANKER")
    toml_rerank = reranker_section.get("model")
    reranker_model = env_rerank or toml_rerank or DEFAULT_RERANKER_MODEL

    # When env is set AND TOML has a different value, env wins. Tell
    # the user so they don't silently get the wrong model. Surfacing
    # this once at config-load is the cheapest fix for what's otherwise
    # the most common silent-misconfig UX trap.
    import sys as _sys
    if env_embed and toml_embed and env_embed != toml_embed:
        print(
            f"daecore: DAECORE_EMBED_MODEL={env_embed!r} (env) overrides "
            f"[embedder] model={toml_embed!r} (daecore.toml)",
            file=_sys.stderr,
        )
    if env_rerank and toml_rerank and env_rerank != toml_rerank:
        print(
            f"daecore: DAECORE_RERANKER={env_rerank!r} (env) overrides "
            f"[reranker] model={toml_rerank!r} (daecore.toml)",
            file=_sys.stderr,
        )

    fusion = _parse_fusion(data.get("fusion") or {})

    raw_sources = data.get("sources") or []
    if not raw_sources:
        raise ConfigError("daecore.toml: at least one [[sources]] entry is required")
    sources = tuple(_parse_source(s, i) for i, s in enumerate(raw_sources))

    seen_names: set[str] = set()
    for s in sources:
        if s.name in seen_names:
            raise ConfigError(f"duplicate source name: {s.name!r}")
        seen_names.add(s.name)

    graph = _parse_graph(data.get("graph") or {})

    pc_section = data.get("prepare_context") or {}
    prepare_context_patterns = tuple(pc_section.get("term_patterns") or ())

    lr_section = data.get("live_reindex") or {}
    live_reindex = LiveReindexConfig(
        enabled=bool(lr_section.get("enabled", True)),
        debounce_ms=int(lr_section.get("debounce_ms", 500)),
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
    memory_home_env = os.environ.get('DAECORE_MEMORY_HOME')
    memory_root = (
        Path(memory_home_env).expanduser()
        if memory_home_env
        else Path.home() / '.daecore' / 'memory'
    )

    daemon_section = data.get("daemon") or {}
    raw_daemon_timeout = daemon_section.get("idle_timeout_sec")
    daemon_cfg = DaemonConfig(
        idle_timeout_sec=int(raw_daemon_timeout) if raw_daemon_timeout is not None else None,
    )

    # Scope default: env > toml > auto-detect from records file.
    memory_home_env_scope = os.environ.get('DAECORE_MEMORY_HOME')
    _records_path_for_scope = (
        Path(memory_home_env_scope).expanduser() / 'records.jsonl'
        if memory_home_env_scope
        else Path.home() / '.daecore' / 'memory' / 'records.jsonl'
    )
    scope_cfg = _build_scope_config(data.get("scope") or {}, _records_path_for_scope)

    return Config(
        repo_root=repo_root,
        config_path=config_path,
        index_path=index_path,
        embedder_model=embedder_model,
        reranker_model=reranker_model,
        fusion=fusion,
        sources=sources,
        graph=graph,
        prepare_context_patterns=prepare_context_patterns,
        live_reindex=live_reindex,
        induce=induce_cfg,
        daemon=daemon_cfg,
        scope=scope_cfg,
        memory_root=memory_root,
    )
