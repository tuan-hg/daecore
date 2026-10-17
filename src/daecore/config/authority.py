"""Configuration authority — ``<home>/daecore.toml``.

One file owns installation configuration and workspace corpus policy:
installation-wide tables at top level, plus exactly one
``[workspace."ws-<id>"]`` stanza per registered workspace carrying that
workspace's declared ``[[sources]]``, ``ignore`` patterns, and ``discovery``
choice. The registry (``config.toml``) stays machine-owned membership only.
Repository-local ``daecore.toml`` / ``.daecoreignore`` files are not
consulted.

This module owns the document model: byte-exact identity, strict typing,
unknown-key reporting, and registry cross-validation. Effective per-workspace
policy (ignore composition and the canonical policy hash) also lives here so
every consumer — live reconciliation, cold-start staleness, build receipts,
publication rechecks — reads one identity function.
"""
from __future__ import annotations

import difflib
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

from daecore.config.schema import ArchiveConfig, ConfigError, SourceConfig
from daecore.config.source_parsing import PARSER_OPTION_KEYS, SOURCE_KEYS, parse_sources

AUTHORITY_SCHEMA_VERSION = 2
GLOBAL_CONFIG_FILENAME = 'daecore.toml'
RECOVERY_FILENAME = 'daecore.toml.last-valid'

WORKSPACE_ID_RE = re.compile(r'^ws-[a-z0-9]+$')
STANZA_ALLOWED_TABLES = frozenset({'sources', 'ignore', 'discovery', 'archive'})

# The authority schema is strictly typed: a quoted number or a wrong scalar
# type is an error, never coerced into a different runtime value. Nested
# mappings describe child tables; scalar leaves carry their exact TOML type.
# Numeric fields accept TOML integers or floats where the runtime consumes a
# real number, but never booleans (Python's ``bool`` is an ``int`` subclass).
_NUMBER = (int, float)
_GLOBAL_TABLE_SCHEMA: dict[str, dict[str, object]] = {
    'daemon': {'keep_running': bool},
    'posture': {'trusted_principals': list},
    'mcp': {'rate_limit_per_min': int, 'tool_timeout_sec': _NUMBER},
    'setup': {
        'daemon': {'port': int},
        'codex': {'approval_mode': str},
    },
}
GLOBAL_TABLE_NAMES = frozenset(_GLOBAL_TABLE_SCHEMA)
_TOP_LEVEL_KEYS = frozenset(
    {'schema_version', 'workspace', 'ignore', *_GLOBAL_TABLE_SCHEMA}
)

# A key the schema does not know is reported and ignored, so a setting that a
# later release retires never stops Daecore from starting. A near-miss of a
# known key in the same table is an error instead: ignoring a misspelt opt-out
# would silently invert it. The cutoff is measured: it catches any
# one-character slip in a key of four or more characters and matches no
# retired key (tests/config/test_unknown_keys.py).
NEAR_MISS_CUTOFF = 0.75
_BARE_KEY_RE = re.compile(r'^[A-Za-z0-9_-]+$')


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
    """Parsed and validated configuration document.

    ``raw`` holds only the keys the schema knows; ``unknown_keys`` names each
    ignored key by its full path, sorted.
    """

    path: Path | None
    raw: dict = field(repr=False)
    content_sha256: str = ''
    global_ignore_patterns: tuple[str, ...] = ()
    stanzas: dict[str, WorkspaceStanza] = field(default_factory=dict)
    unknown_keys: tuple[str, ...] = ()


def _where(source: Path | None) -> str:
    return str(source) if source is not None else GLOBAL_CONFIG_FILENAME


def _fail(source: Path | None, message: str) -> AuthorityConfigError:
    # Settings messages, including the configuration errors wrapped here, name
    # the key and the rule; a value they echo comes last as ` (got ...)`, so
    # Doctor can show the rule without the value.
    return AuthorityConfigError(f'{_where(source)}: {message}')


def _key_path(where: str, key: str) -> str:
    """Join a key to its table path, quoting it as TOML would when needed.

    The quoted form is ASCII-only, so a key can never smuggle a control
    character into a terminal, and a pathological path is shortened in the
    middle, keeping its table and key, so it fits a Doctor detail.
    """
    shown = key if _BARE_KEY_RE.fullmatch(key) else json.dumps(key)
    path = f'{where}.{shown}' if where else shown
    return path if len(path) <= 200 else f'{path[:97]}...{path[-100:]}'


def _similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _drop_unknown(
    table: dict,
    known,
    *,
    where: str,
    source: Path | None,
    unknown: list[str],
) -> None:
    """Remove the keys ``known`` lacks from ``table``, recording each one.

    A key close enough to a known key to be its misspelling is an error that
    names the likely intended key.
    """
    for key in [key for key in table if key not in known]:
        score, guess = max((_similarity(key, name), name) for name in sorted(known))
        if score >= NEAR_MISS_CUTOFF:
            raise _fail(
                source,
                f'{_key_path(where, key)} is not a known setting; '
                f'did you mean {_key_path(where, guess)}?',
            )
        unknown.append(_key_path(where, key))
        del table[key]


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
            f'{where}.patterns contains a non-rule; use TOML comments '
            f'outside the array (got {pattern!r})',
        )
    return clean


def _pattern_list(raw: object, *, where: str, source: Path | None) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(p, str) for p in raw):
        raise _fail(source, f'{where}.patterns must be a list of strings')
    return tuple(
        validate_ignore_pattern(pattern, where=where, source=source)
        for pattern in raw
    )


def _validate_table(
    raw: object,
    schema: dict[str, object],
    *,
    where: str,
    source: Path | None,
    unknown: list[str],
) -> None:
    if not isinstance(raw, dict):
        raise _fail(source, f'{where} must be a table')
    _drop_unknown(raw, schema, where=where, source=source, unknown=unknown)
    for key, child_schema in schema.items():
        if key not in raw:
            continue
        child_where = f'{where}.{key}'
        if isinstance(child_schema, dict):
            _validate_table(
                raw[key], child_schema, where=child_where, source=source,
                unknown=unknown,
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
        if expected == _NUMBER:
            try:
                finite = math.isfinite(value)
            except OverflowError:  # an integer too large for the float it becomes
                finite = False
            if not finite:
                raise _fail(source, f'{child_where} must be a finite number')
        if expected is str and not value.strip():
            raise _fail(source, f'{child_where} must not be empty')
        if child_where == 'setup.daemon.port' and not 1 <= value <= 65535:
            raise _fail(source, f'{child_where} must be from 1 to 65535 (got {value!r})')


def _parse_stanza(
    workspace_id: str, table: object, *, source: Path | None, unknown: list[str],
) -> WorkspaceStanza:
    where = f'workspace."{workspace_id}"'
    if not isinstance(table, dict):
        raise _fail(source, f'{where} must be a table')
    _drop_unknown(
        table, STANZA_ALLOWED_TABLES, where=where, source=source, unknown=unknown,
    )

    ignore_patterns: tuple[str, ...] = ()
    ignore_table = table.get('ignore')
    if ignore_table is not None:
        if not isinstance(ignore_table, dict):
            raise _fail(source, f'{where}.ignore must be a table')
        _drop_unknown(
            ignore_table, {'patterns'}, where=f'{where}.ignore', source=source,
            unknown=unknown,
        )
        ignore_patterns = _pattern_list(
            ignore_table.get('patterns', []), where=f'{where}.ignore', source=source
        )

    cascade = True
    cascade_explicit = False
    discovery_table = table.get('discovery')
    if discovery_table is not None:
        if not isinstance(discovery_table, dict):
            raise _fail(source, f'{where}.discovery must be a table')
        _drop_unknown(
            discovery_table, {'cascade'}, where=f'{where}.discovery',
            source=source, unknown=unknown,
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
        for index, raw_source in enumerate(raw_sources):
            if not isinstance(raw_source, dict):
                continue
            source_where = f'{where}.sources[{index}]'
            _drop_unknown(
                raw_source, SOURCE_KEYS, where=source_where, source=source,
                unknown=unknown,
            )
            options = raw_source.get('parser_options')
            if isinstance(options, dict):
                _drop_unknown(
                    options, PARSER_OPTION_KEYS,
                    where=f'{source_where}.parser_options', source=source,
                    unknown=unknown,
                )
        try:
            sources = parse_sources(raw_sources)
        except AuthorityConfigError:
            raise
        except ConfigError as exc:
            raise AuthorityConfigError(f'{_where(source)}: {where}.{exc}') from exc

    archive_table = table.get('archive', {})
    _validate_table(archive_table, {'sealed_globs': list, 'live_globs': list},
                    where=f'{where}.archive', source=source, unknown=unknown)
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
            f'schema_version = {AUTHORITY_SCHEMA_VERSION} is required; this '
            'release does not read or migrate older configuration layouts '
            f'(got {schema_version!r})',
        )

    unknown: list[str] = []
    _drop_unknown(data, _TOP_LEVEL_KEYS, where='', source=source, unknown=unknown)
    for table, schema in _GLOBAL_TABLE_SCHEMA.items():
        if table in data:
            _validate_table(
                data[table], schema, where=table, source=source, unknown=unknown,
            )

    global_ignore: tuple[str, ...] = ()
    ignore_table = data.get('ignore')
    if ignore_table is not None:
        if not isinstance(ignore_table, dict):
            raise _fail(source, 'ignore must be a table')
        _drop_unknown(
            ignore_table, {'patterns'}, where='ignore', source=source,
            unknown=unknown,
        )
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
                    'workspace stanza names must be workspace ids of the form '
                    f'ws-<id> (see the registry) (got {key!r})',
                )
            stanzas[key] = _parse_stanza(
                key, value, source=source, unknown=unknown,
            )

    return AuthorityDocument(
        path=source,
        raw=data,
        content_sha256=hashlib.sha256(payload).hexdigest(),
        global_ignore_patterns=global_ignore,
        stanzas=stanzas,
        unknown_keys=tuple(sorted(unknown)),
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
    hash identically.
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

    from daecore.ignore_policy import compile_pattern_layers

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
