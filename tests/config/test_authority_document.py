"""Configuration authority document parsing and validation.

The installation's single configuration authority is ``~/.daecore/daecore.toml``
(``schema_version = 2``): installation-wide tables plus exactly one
``[workspace."ws-<id>"]`` stanza per registered workspace. These tests pin the
document model: strict schema gating, the stanza allow-list, source parsing
through the shared ``[[sources]]`` rules, and registry cross-validation.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from daecore.config.authority import (
    AUTHORITY_SCHEMA_VERSION,
    AuthorityConfigError,
    AuthorityMissingError,
    load_authority_document,
    parse_authority_document,
    validate_against_registry,
    validate_authority_document,
)
from daecore.config.schema import ConfigError
from daecore.workspace.registry import Registry, WorkspaceEntry

VALID_DOC = b"""\
schema_version = 2

[ignore]
patterns = ["node_modules/", "*.tmp"]

# alpha workspace
[workspace."ws-alpha"]

[workspace."ws-alpha".discovery]
cascade = true

[workspace."ws-alpha".ignore]
patterns = ["docs/archive/", "!docs/archive/INDEX.md"]

[[workspace."ws-alpha".sources]]
name = "notes"
path = "docs"
recursive = true
glob = "*.md"

[workspace."ws-beta"]
"""


def _registry(*ids: str, disabled: tuple[str, ...] = ()) -> Registry:
    entries = tuple(
        WorkspaceEntry(
            workspace_id=ws_id,
            display_name=ws_id.removeprefix("ws-"),
            root_path=f"C:/repos/{ws_id}",
            disabled=ws_id in disabled,
        )
        for ws_id in ids
    )
    return Registry(workspaces=entries)


def test_valid_document_parses() -> None:
    doc = parse_authority_document(VALID_DOC, source=Path("daecore.toml"))
    assert AUTHORITY_SCHEMA_VERSION == 2
    assert doc.global_ignore_patterns == ("node_modules/", "*.tmp")
    assert set(doc.stanzas) == {"ws-alpha", "ws-beta"}
    alpha = doc.stanzas["ws-alpha"]
    assert alpha.cascade is True
    assert alpha.cascade_explicit is True
    assert alpha.ignore_patterns == ("docs/archive/", "!docs/archive/INDEX.md")
    assert [s.name for s in alpha.sources] == ["notes"]
    beta = doc.stanzas["ws-beta"]
    assert beta.sources == ()
    assert beta.ignore_patterns == ()
    assert beta.cascade is True
    assert beta.cascade_explicit is False


def test_content_sha256_is_over_exact_bytes() -> None:
    import hashlib

    doc = parse_authority_document(VALID_DOC, source=None)
    assert doc.content_sha256 == hashlib.sha256(VALID_DOC).hexdigest()
    # A comment-only change flips the byte identity even though semantics hold.
    other = parse_authority_document(
        VALID_DOC.replace(b"# alpha workspace", b"# renamed comment"), source=None
    )
    assert other.content_sha256 != doc.content_sha256


def test_schema_version_missing_rejected() -> None:
    with pytest.raises(AuthorityConfigError, match="schema_version"):
        parse_authority_document(b'[ignore]\npatterns = []\n', source=None)


def test_schema_version_one_is_explicitly_unsupported() -> None:
    with pytest.raises(AuthorityConfigError, match="does not read or migrate"):
        parse_authority_document(b"schema_version = 1\n", source=None)


@pytest.mark.parametrize('value', ['2.0', '"2"', 'true'])
def test_schema_version_requires_an_integer(value):
    with pytest.raises(AuthorityConfigError, match='schema_version'):
        parse_authority_document(f'schema_version = {value}\n'.encode(), source=None)


@pytest.mark.parametrize('key', ['myrepo', 'ws-alpha\n'])
def test_workspace_key_must_be_workspace_id(key) -> None:
    payload = f'schema_version = 2\n[workspace.{json.dumps(key)}]\n'.encode()
    with pytest.raises(AuthorityConfigError, match='workspace id') as error:
        parse_authority_document(payload, source=None)
    assert key in str(error.value)


def test_source_name_cannot_end_with_a_newline():
    payload = b'schema_version = 2\n[[workspace."ws-alpha".sources]]\nname = "docs\\n"\npath = "docs"\n'
    with pytest.raises(AuthorityConfigError, match='sources\\[0\\].name'):
        parse_authority_document(payload, source=None)


def test_stanza_rejects_installation_wide_table() -> None:
    payload = (
        b'schema_version = 2\n'
        b'[workspace."ws-alpha".embedder]\nmodel = "x"\n'
    )
    with pytest.raises(AuthorityConfigError, match="embedder"):
        parse_authority_document(payload, source=None)


def test_stanza_ignore_allows_only_patterns() -> None:
    payload = (
        b'schema_version = 2\n'
        b'[workspace."ws-alpha".ignore]\nglobs = ["x"]\n'
    )
    with pytest.raises(AuthorityConfigError, match="patterns"):
        parse_authority_document(payload, source=None)


def test_stanza_ignore_patterns_must_be_strings() -> None:
    payload = (
        b'schema_version = 2\n'
        b'[workspace."ws-alpha".ignore]\npatterns = [1]\n'
    )
    with pytest.raises(AuthorityConfigError, match="patterns"):
        parse_authority_document(payload, source=None)


def test_stanza_discovery_allows_only_cascade_bool() -> None:
    payload = (
        b'schema_version = 2\n'
        b'[workspace."ws-alpha".discovery]\ncascade = "yes"\n'
    )
    with pytest.raises(AuthorityConfigError, match="cascade"):
        parse_authority_document(payload, source=None)
    payload = (
        b'schema_version = 2\n'
        b'[workspace."ws-alpha".discovery]\nlane = true\n'
    )
    with pytest.raises(AuthorityConfigError, match="lane"):
        parse_authority_document(payload, source=None)


def test_stanza_sources_use_shared_source_rules() -> None:
    bad_name = (
        b'schema_version = 2\n'
        b'[[workspace."ws-alpha".sources]]\nname = "Bad-Name"\npath = "docs"\n'
    )
    with pytest.raises(ConfigError, match="Bad-Name"):
        parse_authority_document(bad_name, source=None)

    missing_path = (
        b'schema_version = 2\n'
        b'[[workspace."ws-alpha".sources]]\nname = "docs"\n'
    )
    with pytest.raises(ConfigError, match="path"):
        parse_authority_document(missing_path, source=None)

    duplicate = (
        b'schema_version = 2\n'
        b'[[workspace."ws-alpha".sources]]\nname = "docs"\npath = "docs"\n'
        b'[[workspace."ws-alpha".sources]]\nname = "docs"\npath = "notes"\n'
    )
    with pytest.raises(ConfigError, match="duplicate"):
        parse_authority_document(duplicate, source=None)

    empty_path = (
        b'schema_version = 2\n'
        b'[[workspace."ws-alpha".sources]]\nname = "docs"\npath = ""\n'
    )
    with pytest.raises(ConfigError, match="must not be empty"):
        parse_authority_document(empty_path, source=None)

    ambiguous_path = (
        b'schema_version = 2\n'
        b'[[workspace."ws-alpha".sources]]\n'
        b'name = "docs"\npath = "docs"\npath_glob = "docs/*.md"\n'
    )
    with pytest.raises(ConfigError, match="not both"):
        parse_authority_document(ambiguous_path, source=None)

    non_table = (
        b'schema_version = 2\n'
        b'workspace."ws-alpha".sources = ["docs"]\n'
    )
    with pytest.raises(ConfigError, match="must be a table"):
        parse_authority_document(non_table, source=None)


def test_top_level_sources_rejected() -> None:
    payload = (
        b'schema_version = 2\n'
        b'[[sources]]\nname = "docs"\npath = "docs"\n'
    )
    with pytest.raises(AuthorityConfigError, match="workspace"):
        parse_authority_document(payload, source=None)


def test_unknown_top_level_key_is_rejected() -> None:
    with pytest.raises(AuthorityConfigError, match="embeder"):
        parse_authority_document(
            b'schema_version = 2\n[embeder]\nmodel = "typo"\n',
            source=None,
        )


@pytest.mark.parametrize(
    ('body', 'field'),
    [
        ('[index]\npath = 7\n', 'index.path'),
        ('[memory]\nsimilar_memory_threshold = "0.6"\n', 'memory.similar_memory_threshold'),
        ('[mcp]\nrate_limit_per_min = true\n', 'mcp.rate_limit_per_min'),
        ('[live_reindex]\nquiet_window_ms = "500"\n', 'live_reindex.quiet_window_ms'),
        ('[daemon]\nkeep_running = "yes"\n', 'daemon.keep_running'),
        ('[posture]\ntrusted_principals = "Everyone"\n', 'posture.trusted_principals'),
        ('[mcp]\ntool_timeout_sec = "30"\n', 'mcp.tool_timeout_sec'),
        ('[setup.daemon]\nbind_host = ""\n', 'setup.daemon.bind_host'),
    ],
)
def test_global_scalar_types_are_strict(body: str, field: str) -> None:
    payload = f'schema_version = 2\n{body}'.encode()
    with pytest.raises(AuthorityConfigError, match=field.replace('.', r'\.')):
        parse_authority_document(payload, source=None)


def test_unknown_source_key_is_rejected() -> None:
    payload = (
        b'schema_version = 2\n'
        b'[[workspace."ws-alpha".sources]]\n'
        b'name = "docs"\npath = "docs"\nrecusrive = true\n'
    )
    with pytest.raises(AuthorityConfigError, match="recusrive"):
        parse_authority_document(payload, source=None)


@pytest.mark.parametrize('body', [
    'live_globs = "docs/current.md"', 'live_globs = [false]',
    'live_globs = [""]', 'live_globs = [" docs/current.md"]',
    'live_globs = ["../outside.md"]', 'live_globs = ["/docs/current.md"]',
    'live_globs = ["C:/docs/current.md"]', 'live_globs = ["!docs/current.md"]',
    'sealed_globs = ["docs/old.md\\nextra"]', 'live_glob = ["docs/current.md"]',
])
def test_archive_policy_rejects_invalid_or_ambiguous_patterns(body):
    payload = ('schema_version = 2\n[workspace."ws-alpha".archive]\n' + body).encode()
    with pytest.raises(AuthorityConfigError, match='archive'):
        parse_authority_document(payload, source=None)


@pytest.mark.parametrize(('patterns', 'valid'), [
    pytest.param(['docs/*.md'] * 128, True, id='maximum-pattern-count'),
    pytest.param(['docs/*.md'] * 129, False, id='too-many-patterns'),
    pytest.param(['x' * 1024], True, id='maximum-pattern-length'),
    pytest.param(['x' * 1025], False, id='pattern-too-long'),
])
def test_archive_pattern_limits_accept_the_boundary_and_refuse_excess(patterns, valid):
    payload = ('schema_version = 2\n[workspace."ws-alpha".archive]\nlive_globs = '
               + json.dumps(patterns)).encode()
    if valid:
        parsed = parse_authority_document(payload, source=None)
        assert parsed.stanzas['ws-alpha'].archive.live_globs == tuple(patterns)
    else:
        with pytest.raises(AuthorityConfigError, match='archive.live_globs'):
            parse_authority_document(payload, source=None)


@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('parser_options', '""'),
        ('exclude_globs', '""'),
        ('examples', '""'),
        ('sealed_globs', '""'),
    ],
)
def test_source_collection_fields_do_not_coerce_falsey_scalars(
    field: str, value: str,
) -> None:
    payload = (
        'schema_version = 2\n'
        '[[workspace."ws-alpha".sources]]\n'
        'name = "docs"\npath = "docs"\n'
        f'{field} = {value}\n'
    ).encode()

    with pytest.raises(AuthorityConfigError, match=field):
        parse_authority_document(payload, source=None)


@pytest.mark.parametrize('value', ['nan', '1979-05-27'])
def test_parser_options_must_be_finite_and_identity_serializable(
    value: str,
) -> None:
    payload = (
        'schema_version = 2\n'
        '[[workspace."ws-alpha".sources]]\n'
        'name = "docs"\npath = "docs"\n'
        '[workspace."ws-alpha".sources.parser_options]\n'
        f'value = {value}\n'
    ).encode()

    with pytest.raises(AuthorityConfigError, match='parser_options'):
        parse_authority_document(payload, source=None)


def test_semantically_invalid_supported_table_is_rejected() -> None:
    doc = parse_authority_document(
        b'schema_version = 2\n[memory]\nsimilar_memory_threshold = 2\n',
        source=Path('daecore.toml'),
    )
    with pytest.raises(AuthorityConfigError, match="memory.similar_memory_threshold"):
        validate_authority_document(doc, _registry())


@pytest.mark.parametrize(
    ('body', 'field'),
    [
        ('[memory]\nsimilar_memory_threshold = -0.1\n', 'memory.similar_memory_threshold'),
        ('[memory]\nsimilar_memory_threshold = 1.1\n', 'memory.similar_memory_threshold'),
        ('[mcp]\nrate_limit_per_min = 0\n', 'mcp.rate_limit_per_min'),
        ('[live_reindex]\nquiet_window_ms = -1\n', 'live_reindex.quiet_window_ms'),
        ('[live_reindex]\nmax_wait_ms = -1\n', 'live_reindex.max_wait_ms'),
        ('[daemon]\nidle_timeout_sec = 60\n', 'daemon.idle_timeout_sec'),
    ],
)
def test_global_numeric_ranges_are_validated(body: str, field: str) -> None:
    doc = parse_authority_document(
        f'schema_version = 2\n{body}'.encode(), source=None,
    )
    with pytest.raises(AuthorityConfigError, match=field.replace('.', r'\.')):
        validate_authority_document(doc, _registry())


@pytest.mark.parametrize('table', ('embedder', 'reranker', 'induce', 'fusion', 'recall'))
def test_removed_tables_get_precise_authority_errors(table: str) -> None:
    with pytest.raises(AuthorityConfigError, match=rf'\[{table}\] is retired'):
        parse_authority_document(
            f'schema_version = 2\n[{table}]\nenabled = true\n'.encode(),
            source=Path('daecore.toml'),
        )


def test_global_ignore_rejects_empty_pattern() -> None:
    payload = b'schema_version = 2\n[ignore]\npatterns = ["  "]\n'
    with pytest.raises(AuthorityConfigError, match="patterns"):
        parse_authority_document(payload, source=None)


@pytest.mark.parametrize('pattern', [' padded/ ', '# not a rule', '!'])
def test_global_ignore_rejects_noncanonical_pattern_entries(pattern: str) -> None:
    import json

    payload = (
        'schema_version = 2\n[ignore]\npatterns = '
        f'[{json.dumps(pattern)}]\n'
    ).encode()
    with pytest.raises(AuthorityConfigError, match='patterns'):
        parse_authority_document(payload, source=None)


def test_non_finite_numeric_value_is_rejected() -> None:
    payload = b'schema_version = 2\n[memory]\nsimilar_memory_threshold = nan\n'
    with pytest.raises(AuthorityConfigError, match='finite'):
        parse_authority_document(payload, source=None)


def test_invalid_toml_is_an_authority_error_naming_the_file() -> None:
    with pytest.raises(AuthorityConfigError, match="broken.toml"):
        parse_authority_document(b"schema_version = [", source=Path("broken.toml"))


def test_utf8_bom_is_a_clear_error() -> None:
    with pytest.raises(AuthorityConfigError, match="BOM"):
        parse_authority_document(b"\xef\xbb\xbfschema_version = 2\n", source=None)


def test_validate_against_registry_accepts_exact_match() -> None:
    doc = parse_authority_document(VALID_DOC, source=None)
    validate_against_registry(doc, _registry("ws-alpha", "ws-beta"))


def test_validate_against_registry_missing_stanza_fails() -> None:
    doc = parse_authority_document(VALID_DOC, source=None)
    with pytest.raises(AuthorityConfigError, match="ws-gamma"):
        validate_against_registry(doc, _registry("ws-alpha", "ws-beta", "ws-gamma"))


def test_validate_against_registry_unknown_stanza_fails() -> None:
    doc = parse_authority_document(VALID_DOC, source=None)
    with pytest.raises(AuthorityConfigError, match="ws-beta"):
        validate_against_registry(doc, _registry("ws-alpha"))


def test_disabled_workspace_still_requires_stanza() -> None:
    doc = parse_authority_document(VALID_DOC, source=None)
    validate_against_registry(
        doc, _registry("ws-alpha", "ws-beta", disabled=("ws-beta",))
    )


def test_load_authority_document_defaults_to_home(tmp_path: Path) -> None:
    from daecore.paths import home

    target = home() / "daecore.toml"
    target.write_bytes(VALID_DOC)
    doc = load_authority_document()
    assert doc.path == target
    assert set(doc.stanzas) == {"ws-alpha", "ws-beta"}


def test_load_authority_document_missing_raises_typed_error() -> None:
    with pytest.raises(AuthorityMissingError):
        load_authority_document()
