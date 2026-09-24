"""Deterministic content-type resolution for corpus ingest.

A valid frontmatter ``type`` wins over learned classification. Otherwise the
content-based classifier decides; file paths are deliberately
not a content-type signal because repository layouts are not portable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# --- Deterministic facet resolution (wins over the learned classifier) -----

_FRONTMATTER_BLOCK_RE = re.compile(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)


def parse_frontmatter(text: str | None) -> dict[str, str]:
    """Extract facet + temporal keys from a leading YAML frontmatter block,
    lowercased. Returns {} when there is no frontmatter or none of the keys are
    present. Regex-only (no YAML dep) — matches the builtin parser's frontmatter
    style. ``type`` assigns the chunk's facet label (consumed by
    facet-filtered recall and facet-weighted ranking); ``date`` and
    ``updated`` feed the corpus-date resolver, which reads a lowercased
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
    """Facets resolved from non-embedding signals. A None content_type means
    'no deterministic signal — fall through to the classifier'. `source` names
    the winning content-type tier.
    """
    content_type: str | None
    source: str | None


def resolve_deterministic_facets(
    frontmatter: dict[str, str] | None,
) -> DeterministicFacets:
    """Resolve the deterministic (non-learned) facet tiers for one section.

    A missing or non-current type falls through to the classifier.
    """
    fm = frontmatter or {}
    content_type: str | None = None
    source: str | None = None
    fm_type = fm.get("type")
    if fm_type is not None:
        from daecore.memory.coordinates import ROUTING_FACETS

        if fm_type in ROUTING_FACETS:
            content_type, source = fm_type, "frontmatter"
        # When no frontmatter ``type`` applies, the
        # content_type stays None and falls through to the comprehension
        # classifier downstream — file-path shape is intentionally not a
        # content_type signal.
    return DeterministicFacets(
        content_type=content_type,
        source=source,
    )


__all__ = [
    "DeterministicFacets",
    "parse_frontmatter",
    "resolve_deterministic_facets",
]
