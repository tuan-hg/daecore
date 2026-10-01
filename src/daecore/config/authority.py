"""Configuration authority — ``<home>/daecore.toml``.

One file owns installation configuration and workspace corpus policy:
installation-wide tables at top level, plus exactly one
``[workspace."ws-<id>"]`` stanza per registered workspace carrying that
workspace's declared ``[[sources]]``, ``ignore`` patterns, and ``discovery``
choice. The registry (``config.toml``) stays machine-owned membership only.
Repository-local ``daecore.toml`` / ``.daecoreignore`` files are unsupported
leftovers and first workspace intake refuses them rather than importing them.

This module owns the document model: byte-exact identity, strict parsing,
the stanza allow-list, and registry cross-validation. Effective per-workspace
policy (ignore composition and the canonical policy hash) also lives here so
every consumer — live reconciliation, cold-start staleness, build receipts,
publication rechecks — reads one identity function.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tomllib
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from daecore.config.schema import (
    RETIRED_GLOBAL_CONFIG_MESSAGES,
    ArchiveConfig,
    ConfigError,
    SourceConfig,
)

AUTHORITY_SCHEMA_VERSION = 2
GLOBAL_CONFIG_FILENAME = 'daecore.toml'
RECOVERY_FILENAME = 'daecore.toml.last-valid'

WORKSPACE_ID_RE = re.compile(r'^ws-[a-z0-9]+$')
STANZA_ALLOWED_TABLES = frozenset({'sources', 'ignore', 'discovery', 'archive'})

# The authority schema is deliberately closed and strictly typed. A
# misspelled setting or quoted number must never be accepted by the observer
# and then coerced into a different runtime value. Nested mappings describe child tables; scalar
# leaves carry their exact TOML type. Numeric fields accept TOML integers or
# floats where the runtime consumes a real number, but never booleans (Python's
# ``bool`` is an ``int`` subclass).
_NUMBER = (int, float)
_GLOBAL_TABLE_SCHEMA: dict[str, dict[str, object]] = {
    'index': {'path': str},
    'live_reindex': {
        'quiet_window_ms': int,
        'max_wait_ms': int,
        # Retained only so the loader can emit its precise retired-key error.
        'enabled': bool,
    },
    'daemon': {
        'keep_running': bool,
        # Retained only so the loader can emit its precise retired-key error.
        'idle_timeout_sec': int,
    },
    'posture': {'trusted_principals': list},
    'update': {
        # Retained only so the loader can emit its precise retired-key errors.
        'auto': bool,
        'auto_reconcile': bool,
    },
    'mcp': {'rate_limit_per_min': int, 'tool_timeout_sec': _NUMBER},
    'memory': {'similar_memory_hints': bool, 'similar_memory_threshold': _NUMBER},
    'maintenance': {
        'artifact_prune_enabled': bool,
        # Retained only so the loader can emit its precise retired-key error.
        'decay_enabled': bool,
    },
    'setup': {
        'daemon': {'port': int, 'bind_host': str},
        'codex': {'approval_mode': str},
    },
}
GLOBAL_TABLE_NAMES = frozenset(_GLOBAL_TABLE_SCHEMA)
_TOP_LEVEL_KEYS = frozenset(
    {'schema_version', 'workspace', 'ignore', *_GLOBAL_TABLE_SCHEMA}
)

_RETIRED_TOP_LEVEL_TABLES = RETIRED_GLOBAL_CONFIG_MESSAGES


class AuthorityConfigError(ConfigError):
    """The authority document is invalid; the message names the file."""


class AuthorityMissingError(AuthorityConfigError):
    """The active authority document does not exist on disk."""


@dataclass(frozen=True)
class WorkspaceStanza:
    """One ``[workspace."ws-<id>"]`` table, fully validated."""

    workspace_id: str
    sources: tuple[SourceConfig, ...] = ()
    ignore_patterns: tuple[str, ...] = ()
    cascade: bool = True
    # True iff the operator explicitly wrote `cascade =` in the stanza —
    # mirrors DiscoveryConfig.cascade_explicit (observability only).
    cascade_explicit: bool = False
    archive: ArchiveConfig = field(default_factory=ArchiveConfig)


@dataclass(frozen=True)
class AuthorityDocument:
    """Parsed and validated configuration document."""

    path: Path | None
    raw: dict = field(repr=False)
    content_sha256: str = ''
    global_ignore_patterns: tuple[str, ...] = ()
    stanzas: dict[str, WorkspaceStanza] = field(default_factory=dict)


def _where(source: Path | None) -> str:
    return str(source) if source is not None else GLOBAL_CONFIG_FILENAME


def _fail(source: Path | None, message: str) -> AuthorityConfigError:
    return AuthorityConfigError(f'{_where(source)}: {message}')


def validate_ignore_pattern(
    pattern: str,
    *,
    where: str,
    source: Path | None,
) -> str:
    """Validate one canonical installation-authority ignore rule."""
    clean = pattern.strip()
    if not clean:
        raise _fail(source, f'{where}.patterns must not contain empty patterns')
    if clean != pattern or '\n' in clean or '\r' in clean:
        raise _fail(
            source,
            f'{where}.patterns entries must be one trimmed pattern each',
        )
    if clean.startswith('#') or clean == '!':
        raise _fail(
            source,
            f'{where}.patterns contains a non-rule {pattern!r}; use TOML '
            'comments outside the array',
        )
    return clean


def _pattern_list(raw: object, *, where: str, source: Path | None) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(p, str) for p in raw):
        raise _fail(source, f'{where}.patterns must be a list of strings')
    return tuple(
        validate_ignore_pattern(pattern, where=where, source=source)
        for pattern in raw
    )


def _validate_closed_table(
    raw: object,
    schema: dict[str, object],
    *,
    where: str,
    source: Path | None,
) -> None:
    if not isinstance(raw, dict):
        raise _fail(source, f'{where} must be a table')
    unknown = sorted(set(raw) - set(schema))
    if unknown:
        raise _fail(
            source,
            f'{where} carries unsupported key(s) {", ".join(unknown)}',
        )
    for key, child_schema in schema.items():
        if key not in raw:
            continue
        child_where = f'{where}.{key}'
        if isinstance(child_schema, dict):
            _validate_closed_table(
                raw[key], child_schema, where=child_where, source=source,
            )
            continue

        expected = child_schema
        allowed = expected if isinstance(expected, tuple) else (expected,)
        value = raw[key]
        if type(value) not in allowed:
            label = (
                'number' if expected == _NUMBER
                else {
                    str: 'string',
                    int: 'integer',
                    bool: 'boolean',
                    list: 'list',
                }.get(expected, 'supported scalar')
            )
            raise _fail(
                source,
                f'{child_where} must be a {label} (got {value!r})',
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise _fail(source, f'{child_where} must be finite (got {value!r})')
        if expected is str and not value.strip():
            raise _fail(source, f'{child_where} must not be empty')


def _parse_stanza(
    workspace_id: str, table: object, *, source: Path | None
) -> WorkspaceStanza:
    where = f'workspace."{workspace_id}"'
    if not isinstance(table, dict):
        raise _fail(source, f'{where} must be a table')
    unknown = sorted(set(table) - STANZA_ALLOWED_TABLES)
    if unknown:
        raise _fail(
            source,
            f'{where} carries unsupported key(s) {", ".join(unknown)}; '
            'workspace stanzas hold only sources, ignore, discovery, and archive — '
            'installation-wide settings belong at top level',
        )

    ignore_patterns: tuple[str, ...] = ()
    ignore_table = table.get('ignore')
    if ignore_table is not None:
        if not isinstance(ignore_table, dict) or set(ignore_table) - {'patterns'}:
            raise _fail(source, f'{where}.ignore accepts only a patterns list')
        ignore_patterns = _pattern_list(
            ignore_table.get('patterns', []), where=f'{where}.ignore', source=source
        )

    cascade = True
    cascade_explicit = False
    discovery_table = table.get('discovery')
    if discovery_table is not None:
        if not isinstance(discovery_table, dict):
            raise _fail(source, f'{where}.discovery must be a table')
        unknown = sorted(set(discovery_table) - {'cascade'})
        if unknown:
            raise _fail(
                source,
                f'{where}.discovery carries unsupported key(s) '
                f'{", ".join(unknown)}; only cascade is configurable',
            )
        if 'cascade' in discovery_table:
            raw_cascade = discovery_table['cascade']
            if not isinstance(raw_cascade, bool):
                raise _fail(source, f'{where}.discovery.cascade must be a boolean')
            cascade = raw_cascade
            cascade_explicit = True

    sources: tuple[SourceConfig, ...] = ()
    raw_sources = table.get('sources')
    if raw_sources is not None:
        if not isinstance(raw_sources, list):
            raise _fail(source, f'{where}.sources must be an array of tables')
        # Deferred import: the loader imports this module for document
        # resolution, and source parsing shares the loader's field rules.
        from daecore.config.loader import parse_sources

        try:
            sources = parse_sources(raw_sources)
        except AuthorityConfigError:
            raise
        except ConfigError as exc:
            raise AuthorityConfigError(f'{_where(source)}: {where}.{exc}') from exc

    archive_table = table.get('archive', {})
    _validate_closed_table(archive_table, {'sealed_globs': list, 'live_globs': list},
                           where=f'{where}.archive', source=source)
    try:
        archive = ArchiveConfig(**{name: tuple(values) for name, values in archive_table.items()})
    except ValueError as exc:
        raise _fail(source, f'{where}.{exc}') from exc

    return WorkspaceStanza(
        workspace_id=workspace_id,
        sources=sources,
        ignore_patterns=ignore_patterns,
        cascade=cascade,
        cascade_explicit=cascade_explicit,
        archive=archive,
    )


def parse_authority_document(
    payload: bytes, *, source: Path | None
) -> AuthorityDocument:
    """Parse and structurally validate an authority document from exact bytes."""

    if payload.startswith(b'\xef\xbb\xbf'):
        raise _fail(
            source,
            'file starts with a UTF-8 BOM; save it as plain UTF-8 without BOM',
        )
    try:
        text = payload.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise _fail(source, f'file is not valid UTF-8: {exc}') from exc
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise _fail(source, f'invalid TOML: {exc}') from exc

    schema_version = data.get('schema_version')
    if type(schema_version) is not int or schema_version != AUTHORITY_SCHEMA_VERSION:
        raise _fail(
            source,
            f'schema_version = {AUTHORITY_SCHEMA_VERSION} is required '
            f'(found {schema_version!r}); this release does not read or '
            'migrate older configuration layouts',
        )

    if 'sources' in data:
        raise _fail(
            source,
            'top-level [[sources]] is not supported; corpus sources live in '
            '[workspace."ws-<id>"] stanzas',
        )

    retired = sorted(set(data).intersection(_RETIRED_TOP_LEVEL_TABLES))
    if retired:
        raise _fail(
            source,
            '; '.join(_RETIRED_TOP_LEVEL_TABLES[name] for name in retired),
        )
    unknown_top = sorted(set(data) - _TOP_LEVEL_KEYS)
    if unknown_top:
        raise _fail(
            source,
            'unsupported top-level key(s) ' + ', '.join(unknown_top),
        )
    for table, schema in _GLOBAL_TABLE_SCHEMA.items():
        if table in data:
            _validate_closed_table(
                data[table], schema, where=table, source=source
            )

    global_ignore: tuple[str, ...] = ()
    ignore_table = data.get('ignore')
    if ignore_table is not None:
        if not isinstance(ignore_table, dict) or set(ignore_table) - {'patterns'}:
            raise _fail(source, '[ignore] accepts only a patterns list')
        global_ignore = _pattern_list(
            ignore_table.get('patterns', []), where='ignore', source=source
        )

    stanzas: dict[str, WorkspaceStanza] = {}
    workspace_table = data.get('workspace')
    if workspace_table is not None:
        if not isinstance(workspace_table, dict):
            raise _fail(source, '[workspace] must hold per-workspace tables')
        for key, value in workspace_table.items():
            if not WORKSPACE_ID_RE.fullmatch(key):
                raise _fail(
                    source,
                    f'[workspace."{key}"] is not a workspace id; stanza keys '
                    'are stable ids of the form ws-<id> (see the registry)',
                )
            stanzas[key] = _parse_stanza(key, value, source=source)

    return AuthorityDocument(
        path=source,
        raw=data,
        content_sha256=hashlib.sha256(payload).hexdigest(),
        global_ignore_patterns=global_ignore,
        stanzas=stanzas,
    )


@lru_cache(maxsize=1)
def packaged_authority_template_bytes() -> bytes:
    """Exact bytes of the one shipped configuration template."""
    return files('daecore').joinpath('templates/global-config.toml').read_bytes()


@lru_cache(maxsize=1)
def packaged_default_ignore_patterns() -> tuple[str, ...]:
    """Noise defaults, sourced only from the packaged authority template."""
    return parse_authority_document(
        packaged_authority_template_bytes(), source=None
    ).global_ignore_patterns


def effective_global_ignore_patterns(
    doc: AuthorityDocument,
) -> tuple[str, ...]:
    """Compose the shipped noise floor with operator-authored global rules.

    The packaged template spells out the floor for discoverability. Files
    authored from scratch may omit it; those files retain the same safe
    baseline, and their later rules can still negate a default deliberately.
    Avoid duplicating the floor when the document came from the template.
    """
    defaults = packaged_default_ignore_patterns()
    authored = tuple(doc.global_ignore_patterns)
    if authored[:len(defaults)] == defaults:
        return authored
    return defaults + authored


def authority_config_path() -> Path:
    from daecore.paths import home

    return home() / GLOBAL_CONFIG_FILENAME


def recovery_copy_path() -> Path:
    from daecore.paths import home

    return home() / RECOVERY_FILENAME


def load_authority_document(path: Path | None = None) -> AuthorityDocument:
    """Read and parse the active authority document.

    A missing file raises the typed :class:`AuthorityMissingError` so callers
    can distinguish "restore the current authority" from "fix its contents".
    """
    target = path if path is not None else authority_config_path()
    try:
        payload = target.read_bytes()
    except FileNotFoundError as exc:
        raise AuthorityMissingError(
            f'{target}: configuration authority not found; restore it from '
            f'{RECOVERY_FILENAME}; this release does not synthesize authority '
            'for an established installation'
        ) from exc
    return parse_authority_document(payload, source=target)


POLICY_HASH_SCHEMA = 'daecore.workspace-policy.v2'
GLOBAL_CORPUS_POLICY_SCHEMA = 'daecore.global-corpus-policy.v3'
GEOMETRY_IDENTITY_SCHEMA = 'daecore.authority-geometry.v2'


@dataclass(frozen=True)
class WorkspacePolicy:
    """Effective corpus policy for one workspace under the authority document.

    ``ignore_patterns`` is the ordered composition: installation ``[ignore]``
    lines first, workspace stanza lines after. Evaluation stays last-match-wins,
    so the workspace layer has the final word, including ``!`` re-allows.
    ``policy_hash`` is the canonical corpus-policy identity (full sha256 hex).
    """

    workspace_id: str
    sources: tuple[SourceConfig, ...]
    ignore_patterns: tuple[str, ...]
    ignore_rules: tuple[tuple[bool, str], ...]
    cascade: bool
    cascade_explicit: bool
    policy_hash: str
    archive: ArchiveConfig = field(default_factory=ArchiveConfig)


def _source_policy_payload(source: SourceConfig) -> dict:
    """Normalized source identity for hashing — mirrors ``index_signature``.

    Parsed (not raw) fields, so an omitted default and an explicit default
    hash identically. ``purpose``/``examples`` are generation-pinned routing
    metadata. They do not change chunks, but including them ensures an
    accepted edit reaches serving through the same atomic publication
    boundary as the source set.
    """
    return {
        'name': source.name,
        'path': source.path,
        'path_glob': source.path_glob,
        'glob': source.glob,
        'recursive': source.recursive,
        'parser': source.parser,
        'parser_options': source.parser_options,
        'exclude_globs': list(source.exclude_globs),
        'purpose': source.purpose,
        'examples': list(source.examples),
        'embedding_eligible': source.embedding_eligible,
        'sealed': source.sealed,
        'sealed_globs': list(source.sealed_globs),
        'origin': source.origin,
        'origin_subtype': source.origin_subtype,
    }


def _global_corpus_policy_payload(doc: AuthorityDocument) -> dict:
    """Normalized installation-wide settings that change persisted corpus."""
    from daecore.document_formats import (
        CONVENTION_DOCUMENT_SUFFIXES,
        EVALUATION_REPORT_SUFFIXES,
    )

    return {
        'schema': GLOBAL_CORPUS_POLICY_SCHEMA,
        'global_ignore': list(effective_global_ignore_patterns(doc)),
        # A shipped discovery change must invalidate previously selected source
        # manifests even when the operator's TOML has not changed.
        'discovery_suffixes': sorted(CONVENTION_DOCUMENT_SUFFIXES),
        'evaluation_report_suffixes': sorted(EVALUATION_REPORT_SUFFIXES),
    }


def resolve_workspace_policy(
    doc: AuthorityDocument, workspace_id: str
) -> WorkspacePolicy:
    """Compose the effective corpus policy for ``workspace_id``."""

    stanza = doc.stanzas.get(workspace_id)
    if stanza is None:
        raise _fail(
            doc.path,
            f'no [workspace."{workspace_id}"] stanza exists in the '
            'configuration authority',
        )

    from daecore.admission.ignore_policy import compile_pattern_layers

    global_patterns = effective_global_ignore_patterns(doc)
    composed_patterns = global_patterns + tuple(
        stanza.ignore_patterns
    )
    rules = tuple(
        compile_pattern_layers(global_patterns, stanza.ignore_patterns)
    )

    payload = {
        'schema': POLICY_HASH_SCHEMA,
        'global_corpus': _global_corpus_policy_payload(doc),
        'global_ignore': list(global_patterns),
        'workspace_ignore': list(stanza.ignore_patterns),
        'cascade': stanza.cascade,
        'archive': asdict(stanza.archive),
        'sources': [_source_policy_payload(s) for s in stanza.sources],
    }
    canonical = json.dumps(
        payload, allow_nan=False, sort_keys=True, separators=(',', ':'),
    )
    digest = hashlib.sha256(canonical.encode('utf-8')).hexdigest()

    return WorkspacePolicy(
        workspace_id=workspace_id,
        sources=stanza.sources,
        ignore_patterns=composed_patterns,
        ignore_rules=rules,
        cascade=stanza.cascade,
        cascade_explicit=stanza.cascade_explicit,
        policy_hash=digest,
        archive=stanza.archive,
    )


def workspace_policy_hash(doc: AuthorityDocument, workspace_id: str) -> str:
    """The canonical corpus-policy identity for one workspace."""

    return resolve_workspace_policy(doc, workspace_id).policy_hash


@dataclass(frozen=True)
class ChangeSet:
    """What one stable save of the authority file obliges the daemon to do."""

    semantic_noop: bool
    changed_workspaces: tuple[str, ...]
    global_corpus_change: bool
    staged_refresh: bool
    staged_restart: bool
    staged_setup: bool


def _identity(payload: object) -> str:
    canonical = json.dumps(
        payload, allow_nan=False, sort_keys=True, separators=(',', ':'),
    )
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def geometry_identity(
    *,
    index_path: Path | str,
    embedder_model: str,
    reranker_model: str,
) -> str:
    """Canonical identity of the authority settings that require refresh.

    This small value is persisted in every published generation.  Comparing
    the live authority against what the served generation actually carries is
    the sole hard-refresh decision; a daemon boot stamp cannot prove that an
    index was rebuilt. The current schema deliberately drops retired
    model-selector fields rather than carrying compatibility slots; an older
    generation must pass through the governed refresh path once.
    """
    def canonical_path(value: Path | str | None) -> str | None:
        if value is None:
            return None
        return os.path.normcase(os.path.abspath(os.fspath(value)))

    return _identity({
        'schema': GEOMETRY_IDENTITY_SCHEMA,
        'index_path': canonical_path(index_path),
        'embedder_model': str(embedder_model),
        'reranker_model': str(reranker_model),
    })


def setup_identity(setup_config) -> str:
    """Canonical identity of the setup plane actually rendered to hosts."""
    return _identity(asdict(setup_config))


def semantic_group_identities(doc: AuthorityDocument, registry=None) -> dict[str, str]:
    """Return normalized identities for each non-workspace response class.

    The effective dataclasses are the authority: omitted defaults and explicit
    defaults compare equal, and every supported value is parsed by the same
    code used at runtime before an observer may call a save valid.
    """
    from daecore.config.loader import config_from_authority
    from daecore.config.schema import build_setup_config

    try:
        cfg = config_from_authority(
            doc,
            validate_registry=False,
            registry=registry,
        )
        setup = build_setup_config(
            doc.raw.get('setup') or {},
            approval_source=doc.path or Path(GLOBAL_CONFIG_FILENAME),
        )
    except AuthorityConfigError:
        raise
    except (ConfigError, TypeError, ValueError) as exc:
        raise _fail(doc.path, str(exc)) from exc

    process_stable = {
        'live_reindex': asdict(cfg.live_reindex),
        'daemon': asdict(cfg.daemon),
        'posture': asdict(cfg.posture),
        'mcp': asdict(cfg.mcp),
        'memory': asdict(cfg.memory),
        'maintenance': asdict(cfg.maintenance),
    }
    return {
        'geometry': geometry_identity(
            index_path=cfg.index_path,
            embedder_model=cfg.embedder_model,
            reranker_model=cfg.reranker_model,
        ),
        'global_corpus': _identity(_global_corpus_policy_payload(doc)),
        'process_stable': _identity(process_stable),
        'setup': setup_identity(setup),
    }


def validate_authority_document(doc: AuthorityDocument, registry) -> None:
    """Validate one document exactly as runtime consumers will interpret it."""
    try:
        validate_against_registry(doc, registry)
        # Registry signatures deliberately use a MISSING sentinel for an
        # offline root. Validate every stanza separately so an offline
        # workspace cannot make an unhashable policy the last-valid authority
        # and fail only when the root returns.
        for workspace_id in sorted(doc.stanzas):
            workspace_policy_hash(doc, workspace_id)
        semantic_group_identities(doc, registry)
    except AuthorityConfigError:
        raise
    except (ConfigError, TypeError, ValueError) as exc:
        raise _fail(doc.path, str(exc)) from exc


def classify_change(
    old_doc: AuthorityDocument, new_doc: AuthorityDocument, registry
) -> ChangeSet:
    """Classify a validated save relative to the previously applied document.

    Only registered workspaces participate in the per-workspace diff — an
    unknown stanza never reaches here (registry validation rejects it first).
    A workspace with a stanza on one side only counts as changed.
    """
    changed: list[str] = []
    for entry in sorted(registry.workspaces, key=lambda e: e.workspace_id):
        ws_id = entry.workspace_id
        in_old = ws_id in old_doc.stanzas
        in_new = ws_id in new_doc.stanzas
        if in_old != in_new:
            changed.append(ws_id)
            continue
        if not in_new:
            continue
        if workspace_policy_hash(old_doc, ws_id) != workspace_policy_hash(
            new_doc, ws_id
        ):
            changed.append(ws_id)

    old_groups = semantic_group_identities(old_doc, registry)
    new_groups = semantic_group_identities(new_doc, registry)
    global_corpus = old_groups['global_corpus'] != new_groups['global_corpus']
    staged_refresh = old_groups['geometry'] != new_groups['geometry']
    staged_restart = old_groups['process_stable'] != new_groups['process_stable']
    staged_setup = old_groups['setup'] != new_groups['setup']

    semantic_noop = not (
        changed
        or global_corpus
        or staged_refresh
        or staged_restart
        or staged_setup
    )
    return ChangeSet(
        semantic_noop=semantic_noop,
        changed_workspaces=tuple(changed),
        global_corpus_change=global_corpus,
        staged_refresh=staged_refresh,
        staged_restart=staged_restart,
        staged_setup=staged_setup,
    )


def validate_against_registry(doc: AuthorityDocument, registry) -> None:
    """Enforce the exactly-one-stanza-per-registered-workspace contract.

    Disabled workspaces keep their stanza: disablement is a registry state,
    not a configuration deletion.
    """
    registered = {entry.workspace_id for entry in registry.workspaces}
    declared = set(doc.stanzas)
    missing = sorted(registered - declared)
    if missing:
        raise _fail(
            doc.path,
            'registered workspace(s) without a stanza: '
            + ', '.join(missing)
            + f'; restore {RECOVERY_FILENAME} or run \'daecore update\'',
        )
    unknown = sorted(declared - registered)
    if unknown:
        raise _fail(
            doc.path,
            'stanza(s) for unregistered workspace(s): '
            + ', '.join(unknown)
            + '; remove the stanza or absorb the workspace',
        )
