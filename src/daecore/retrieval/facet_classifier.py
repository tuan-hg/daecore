"""Declared content types for corpus ingest.

A valid frontmatter ``type`` is the author's declaration. It is kept as
provenance beside the classifier's labels and never replaces them; file paths
are deliberately not a content-type signal because repository layouts are not
portable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# --- Declared facet resolution (provenance beside the learned classifier) ---

_FRONTMATTER_BLOCK_RE = re.compile(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)


def parse_frontmatter(text: str | None) -> dict[str, str]:
    """Extract facet + temporal keys from a leading YAML frontmatter block,
    lowercased. Returns {} when there is no frontmatter or none of the keys are
    present. Regex-only (no YAML dep) — matches the builtin parser's frontmatter
    style. ``type`` declares the section's facet, which the indexer keeps as
    provenance; ``date`` and ``updated`` feed the corpus-date resolver, which reads a lowercased
    timestamp unchanged (RFC 3339 allows a lower-case ``t`` and ``z``).
    """
    if not text:
        return {}
    block_match = _FRONTMATTER_BLOCK_RE.match(text)
    if not block_match:
        return {}
    block = block_match.group(1)
    out: dict[str, str] = {}
    for key in ("type", "date", "updated"):
        km = re.search(rf'^{key}:\s*["\']?(.+?)["\']?\s*$', block, re.MULTILINE | re.IGNORECASE)
        if km:
            out[key] = km.group(1).strip().lower()
    return out


@dataclass(frozen=True)
class DeterministicFacets:
    """A declared facet, from a signal other than the text itself. A None
    content_type means nothing was declared; `source` names the declaring tier
    (`frontmatter`, or `source_name` for a source named for a facet).
    """
    content_type: str | None
    source: str | None


def resolve_deterministic_facets(
    frontmatter: dict[str, str] | None,
) -> DeterministicFacets:
    """Resolve the frontmatter declaration for one section.

    A missing or non-current type declares nothing.
    """
    fm = frontmatter or {}
    content_type: str | None = None
    source: str | None = None
    fm_type = fm.get("type")
    if fm_type is not None:
        from daecore.memory.records.coordinates import ROUTING_FACETS

        if fm_type in ROUTING_FACETS:
            content_type, source = fm_type, "frontmatter"
        # A retired or unknown ``type`` declares nothing; file-path shape
        # is intentionally not a content_type signal.
    return DeterministicFacets(
        content_type=content_type,
        source=source,
    )


__all__ = [
    "DeterministicFacets",
    "parse_frontmatter",
    "resolve_deterministic_facets",
]
