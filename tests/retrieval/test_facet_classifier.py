"""Tests for the current deterministic corpus-facet boundary."""
from __future__ import annotations

import pytest

from daecore.retrieval.facet_classifier import (
    DeterministicFacets,
    parse_frontmatter,
    resolve_deterministic_facets,
)


def test_frontmatter_extracts_supported_keys_case_insensitively() -> None:
    text = "---\nTYPE: Decision\nDate: 2026-07-01\nUPDATED: 2026-07-22\n---\n# Body\n"

    assert parse_frontmatter(text) == {
        "type": "decision",
        "date": "2026-07-01",
        "updated": "2026-07-22",
    }


@pytest.mark.parametrize("text", [None, "", "# no frontmatter", "---\nstatus: active\n---\n"])
def test_frontmatter_without_supported_values_is_empty(text: str | None) -> None:
    assert parse_frontmatter(text) == {}


def test_frontmatter_accepts_quoted_type() -> None:
    assert parse_frontmatter('---\ntype: "procedure"\n---\n') == {"type": "procedure"}


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        ("trap", "trap"),
        ("decision", "decision"),
        ("constraint", "constraint"),
        ("mechanism", "mechanism"),
        ("procedure", "procedure"),
        ("observation", "observation"),
    ],
)
def test_valid_declared_types_project_to_current_routing_facets(
    declared: str,
    expected: str,
) -> None:
    assert resolve_deterministic_facets({"type": declared}) == DeterministicFacets(
        content_type=expected,
        source="frontmatter",
    )


@pytest.mark.parametrize(
    "frontmatter",
    [
        None,
        {},
        {"type": "bogus"},
        {"type": "pattern"},
        {"type": "rule"},
        {"type": "design"},
    ],
)
def test_missing_or_nonrouting_type_defers_to_classifier(
    frontmatter: dict[str, str] | None,
) -> None:
    assert resolve_deterministic_facets(frontmatter) == DeterministicFacets(None, None)
