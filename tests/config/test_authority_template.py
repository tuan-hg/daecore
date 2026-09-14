"""The packaged configuration template is the single noise-default authority.

The walker reads its fallback patterns from this template rather than carrying
a shadow list, and the template parses as a valid empty-installation document.
"""
from __future__ import annotations

from pathlib import Path

from daecore.admission.discovery import DEFAULT_NOISE_IGNORE_PATTERNS
from daecore.config.authority import parse_authority_document
from daecore.workspace.registry import Registry

TEMPLATE = (
    Path(__file__).resolve().parents[2]
    / 'src' / 'daecore' / 'templates' / 'global-config.toml'
)


def test_template_parses_as_valid_authority_document() -> None:
    doc = parse_authority_document(TEMPLATE.read_bytes(), source=TEMPLATE)
    assert doc.stanzas == {}


def test_template_ignore_patterns_match_code_defaults() -> None:
    doc = parse_authority_document(TEMPLATE.read_bytes(), source=TEMPLATE)
    assert set(doc.global_ignore_patterns) == set(DEFAULT_NOISE_IGNORE_PATTERNS)


def test_template_satisfies_empty_registry_validation() -> None:
    from daecore.config.authority import validate_against_registry

    doc = parse_authority_document(TEMPLATE.read_bytes(), source=TEMPLATE)
    validate_against_registry(doc, Registry(workspaces=()))
