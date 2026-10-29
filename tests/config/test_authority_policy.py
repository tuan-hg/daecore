"""Effective workspace policy and the canonical policy hash.

``resolve_workspace_policy`` composes the shipped defaults, installation
``[ignore]``, and workspace stanza in that order (last-match-wins) and
carries the stanza's sources and discovery choice. ``workspace_policy_hash``
is the single corpus-policy identity every consumer reads: live diffing,
cold-start staleness, build receipts, and publication rechecks.
"""
from __future__ import annotations

import re

import pytest

from daecore.config import (
    AuthorityConfigError,
    packaged_default_ignore_patterns,
    parse_authority_document,
    resolve_workspace_policy,
    workspace_policy_hash,
)
from daecore.ignore_policy import WorkspaceIgnore


def _doc(payload: str):
    return parse_authority_document(payload.encode('utf-8'), source=None)


BASE = """\
schema_version = 2

[ignore]
patterns = ["*.log", "build/"]

[workspace."ws-alpha"]

[workspace."ws-alpha".ignore]
patterns = ["!keep.log", "notes/"]

[[workspace."ws-alpha".sources]]
name = "docs"
path = "docs"
recursive = true
glob = "*.md"

[workspace."ws-beta"]
"""


def test_policy_composes_layers_in_order(tmp_path) -> None:
    policy = resolve_workspace_policy(_doc(BASE), 'ws-alpha')
    assert policy.ignore_patterns == (
        *packaged_default_ignore_patterns(),
        '*.log',
        'build/',
        '!keep.log',
        'notes/',
    )
    rules = WorkspaceIgnore(tmp_path, policy.ignore_patterns)
    assert rules.is_ignored('debug.log') is True
    assert rules.is_ignored('keep.log') is False       # later negation wins
    assert rules.is_ignored('notes/todo.md') is True
    assert rules.is_ignored('docs/readme.md') is False


def test_workspace_negation_beats_global_exclude_but_not_reverse(tmp_path) -> None:
    reversed_doc = _doc(
        """\
schema_version = 2

[ignore]
patterns = ["!keep.log"]

[workspace."ws-alpha"]

[workspace."ws-alpha".ignore]
patterns = ["*.log"]
"""
    )
    rules = WorkspaceIgnore(
        tmp_path, resolve_workspace_policy(reversed_doc, 'ws-alpha').ignore_patterns,
    )
    # The workspace layer comes last, so its exclude wins over the earlier
    # global re-allow.
    assert rules.is_ignored('keep.log') is True


def test_policy_hash_is_full_sha256_hex() -> None:
    digest = workspace_policy_hash(_doc(BASE), 'ws-alpha')
    assert re.fullmatch(r'[0-9a-f]{64}', digest)


def test_policy_hash_sensitive_to_layer_ordering() -> None:
    doc = _doc(BASE)
    swapped = _doc(
        """\
schema_version = 2

[ignore]
patterns = ["!keep.log", "notes/"]

[workspace."ws-alpha"]

[workspace."ws-alpha".ignore]
patterns = ["*.log", "build/"]

[[workspace."ws-alpha".sources]]
name = "docs"
path = "docs"
recursive = true
glob = "*.md"
"""
    )
    # Guard against the replace above accidentally producing the same doc.
    assert (
        resolve_workspace_policy(doc, 'ws-alpha').ignore_patterns
        != resolve_workspace_policy(swapped, 'ws-alpha').ignore_patterns
    )
    assert workspace_policy_hash(doc, 'ws-alpha') != workspace_policy_hash(
        swapped, 'ws-alpha'
    )


def test_policy_hash_ignores_comments_and_formatting() -> None:
    commented = BASE.replace(
        'schema_version = 2', 'schema_version = 2\n# a comment\n'
    )
    assert workspace_policy_hash(_doc(BASE), 'ws-alpha') == workspace_policy_hash(
        _doc(commented), 'ws-alpha'
    )
    assert _doc(BASE).content_sha256 != _doc(commented).content_sha256


def test_policy_hash_includes_the_global_ignore_layer() -> None:
    edited = _doc(BASE.replace('"build/"]', '"build/", "dist/"]'))
    assert workspace_policy_hash(_doc(BASE), 'ws-alpha') != workspace_policy_hash(
        edited, 'ws-alpha'
    )


def test_shipped_discovery_rules_change_the_policy_identity(monkeypatch):
    from daecore import document_formats

    doc = _doc(BASE)
    baseline = workspace_policy_hash(doc, 'ws-alpha')
    monkeypatch.setattr(document_formats, 'CONVENTION_DOCUMENT_SUFFIXES',
                        document_formats.CONVENTION_DOCUMENT_SUFFIXES | {'.custom'})

    assert workspace_policy_hash(doc, 'ws-alpha') != baseline


def test_policy_hash_differs_per_workspace_and_flips_on_source_edit() -> None:
    doc = _doc(BASE)
    assert workspace_policy_hash(doc, 'ws-alpha') != workspace_policy_hash(
        doc, 'ws-beta'
    )
    edited = _doc(BASE.replace('glob = "*.md"', 'glob = "*.rst"'))
    assert workspace_policy_hash(doc, 'ws-alpha') != workspace_policy_hash(
        edited, 'ws-alpha'
    )
    # ws-beta has no stanza content of its own; the source edit is invisible.
    assert workspace_policy_hash(doc, 'ws-beta') == workspace_policy_hash(
        edited, 'ws-beta'
    )


def test_cascade_flip_changes_the_hash() -> None:
    flipped = _doc(
        BASE.replace(
            '[workspace."ws-beta"]',
            '[workspace."ws-beta"]\n[workspace."ws-beta".discovery]\ncascade = false',
        )
    )
    assert workspace_policy_hash(_doc(BASE), 'ws-beta') != workspace_policy_hash(
        flipped, 'ws-beta'
    )


def test_empty_stanza_policy_uses_global_layer_only() -> None:
    policy = resolve_workspace_policy(_doc(BASE), 'ws-beta')
    assert policy.sources == ()
    assert policy.ignore_patterns == (
        *packaged_default_ignore_patterns(),
        '*.log',
        'build/',
    )
    assert policy.cascade is True


def test_omitted_or_empty_global_ignore_keeps_the_packaged_noise_floor(tmp_path) -> None:
    for ignore_table in ('', '\n[ignore]\npatterns = []\n'):
        doc = _doc(
            'schema_version = 2\n'
            f'{ignore_table}\n'
            '[workspace."ws-alpha"]\n'
        )
        policy = resolve_workspace_policy(doc, 'ws-alpha')
        assert policy.ignore_patterns == packaged_default_ignore_patterns()
        rules = WorkspaceIgnore(tmp_path, policy.ignore_patterns)
        assert rules.is_ignored('node_modules/package/index.js')


def test_unknown_workspace_id_fails_loud() -> None:
    with pytest.raises(AuthorityConfigError, match='ws-nope'):
        resolve_workspace_policy(_doc(BASE), 'ws-nope')
    with pytest.raises(AuthorityConfigError, match='ws-nope'):
        workspace_policy_hash(_doc(BASE), 'ws-nope')
