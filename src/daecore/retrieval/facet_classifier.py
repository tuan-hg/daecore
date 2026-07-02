"""Deterministic facet resolution for corpus ingest.

Resolution order for a section's content type: config override (path pin) >
frontmatter `type:` > retired trap source shape > the comprehension classifier
(`inference/comprehension_classifier.py`, gated per-source by
`embedding_eligible`) > unstamped. The deterministic tiers live here as pure
functions so the precedence policy is unit-testable without a model or a
corpus; the learned tier lives in its own serving module.

content_type is seeded from explicit declarations — an operator's path pin or a
document's own frontmatter `type:` — plus the retired lesson/error source shapes
whose public recall path is now the trap facet. Other file-path shapes are
deliberately NOT a content_type signal: where a file lives is hardcoded per repo
and does not travel, so a doc's facet is left to the content-based
comprehension classifier (portable) over a path guess. (authority and lifecycle
still read structural signals — roots-prefix and the section heading — because
those are provenance and status, not a content_type claim.)
"""
from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from typing import Sequence


# --- Deterministic facet resolution (wins over the learned classifier) -----

# Status keyword (substring, lowercased) → lifecycle value. Order matters:
# a superseding/terminal state is checked before an active one so a heading
# like "Superseded by ADR-12 (locked)" resolves to superseded, not active.
# Values are LifecycleState string values (validated against the enum at
# config load); kept literal here to avoid importing the memory package.
_HEADING_LIFECYCLE: tuple[tuple[str, str], ...] = (
    ("superseded", "superseded"),
    ("deprecated", "deprecated"),
    ("refuted", "refuted"),
    ("debunked", "refuted"),
    ("archived", "archived"),
    ("open decision", "pending_validation"),
    ("open question", "pending_validation"),
    ("unresolved", "pending_validation"),
    ("proposed", "pending_validation"),
    ("draft", "pending_validation"),
    ("locked", "active"),
    ("accepted", "active"),
    ("promoted", "active"),
    ("ratified", "active"),
)

_FRONTMATTER_BLOCK_RE = re.compile(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)


def parse_frontmatter(text: str | None) -> dict[str, str]:
    """Extract facet + temporal keys from a leading YAML frontmatter block,
    lowercased. Returns {} when there is no frontmatter or none of the keys are
    present. Regex-only (no YAML dep) — matches the builtin parser's frontmatter
    style. `type`/`status`/`authority` drive facet routing; `date`/`updated`
    feed the corpus_date resolver (lowercasing a YYYY-MM-DD value is a no-op).
    """
    if not text:
        return {}
    block_match = _FRONTMATTER_BLOCK_RE.match(text)
    if not block_match:
        return {}
    block = block_match.group(1)
    out: dict[str, str] = {}
    for key in ("type", "status", "authority", "date", "updated"):
        km = re.search(rf'^{key}:\s*["\']?(.+?)["\']?\s*$', block, re.MULTILINE | re.IGNORECASE)
        if km:
            out[key] = km.group(1).strip().lower()
    return out


def lifecycle_from_text(value: str | None) -> str | None:
    """First status keyword found in `value` → its lifecycle, else None.

    Used for both a section heading (`section_path`) and a frontmatter
    `status:` value. Heuristic by nature — a wrong stamp degrades gracefully
    (the chunk stays recall-able), which is why frontmatter `status:` (when
    present) is consulted before the noisier heading text.
    """
    if not value:
        return None
    low = value.lower()
    for keyword, lifecycle in _HEADING_LIFECYCLE:
        if keyword in low:
            return lifecycle
    return None


def _match_override(source_path: str | None, overrides: Sequence) -> object | None:
    """First override whose `path_glob` matches `source_path` (POSIX, fnmatch).

    Mirrors `server/watcher.py`'s `fnmatchcase`-on-POSIX-relpath convention so
    a pin behaves the same as an `exclude_globs` entry. First match wins.
    """
    if not overrides or not source_path:
        return None
    posix = source_path.replace("\\", "/")
    for ov in overrides:
        if fnmatch.fnmatchcase(posix, ov.path_glob):
            return ov
    return None


def _match_root_authority(source_path: str | None, roots: Sequence) -> str | None:
    """Authority of the longest `[[roots]]` path that contains `source_path`.

    A root `path` is a directory prefix: it matches the file itself or
    anything beneath it. Longest match wins, so a nested `local` root overrides
    a broader `canonical` one.
    """
    if not roots or not source_path:
        return None
    posix = source_path.replace("\\", "/")
    best_authority: str | None = None
    best_len = -1
    for r in roots:
        rp = r.path.replace("\\", "/").rstrip("/")
        if (posix == rp or posix.startswith(rp + "/")) and len(rp) > best_len:
            best_len = len(rp)
            best_authority = r.authority
    return best_authority


@dataclass(frozen=True)
class DeterministicFacets:
    """Facets resolved from non-embedding signals. A None content_type means
    'no deterministic signal — fall through to the classifier'. `source` names
    the winning content_type tier (override | frontmatter | source_parser).
    """
    content_type: str | None
    lifecycle: str | None
    authority: str | None
    source: str | None  # winning content_type tier: override | frontmatter | source_parser


def resolve_deterministic_facets(
    source_path: str | None,
    section_path: str | None,
    content: str,
    frontmatter: dict[str, str] | None,
    overrides: Sequence = (),
    roots: Sequence = (),
) -> DeterministicFacets:
    """Resolve the deterministic (non-learned) facet tiers for one section.

    content_type: override > frontmatter `type:` (valid enum member or fold
    alias only). authority: override > frontmatter > `[[roots]]` longest-path
    match. lifecycle: override > frontmatter `status:` > status-bearing
    heading. Any tier that yields nothing falls through; a None content_type
    defers to the comprehension classifier downstream. Legacy frontmatter
    labels fold to their successor facets (`rule` → `constraint`,
    `design` → `mechanism`).

    `content` is accepted but not consulted: the deterministic tiers read only
    the path, section heading, and frontmatter; the section text is the
    comprehension classifier's input, not a deterministic signal.
    """
    fm = frontmatter or {}
    ov = _match_override(source_path, overrides)

    content_type: str | None = None
    source: str | None = None
    if ov is not None and ov.content_type:
        content_type, source = ov.content_type, "override"
    else:
        fm_type = fm.get("type")
        if fm_type is not None:
            # Local import avoids importing the memory package at module load.
            # Fold-alias keys are acceptable inputs alongside enum members so a
            # legacy frontmatter `type: rule` / `type: design` still resolves
            # (and folds to its successor below) rather than silently deferring
            # to the classifier.
            from daecore.memory.coordinates import ContentType, ROUTING_FOLD_ALIASES
            acceptable = {c.value for c in ContentType} | set(ROUTING_FOLD_ALIASES)
            if fm_type in acceptable:
                content_type, source = fm_type, "frontmatter"
        # When neither an override nor a frontmatter `type:` applies, the
        # content_type stays None and falls through to the comprehension
        # classifier downstream — file-path shape is intentionally not a
        # content_type signal.
    # Fold + close to the routing column (INV-1). The fold applies to EVERY tier
    # (override + frontmatter): a legacy `rule`/`design`-pinned chunk stays
    # reachable through its successor facet (`constraint`/`mechanism`). A
    # deterministic label outside ROUTING_FACETS (e.g. a frontmatter
    # `type: pattern`) is dropped so it defers to the comprehension classifier
    # downstream rather than stamping a non-routing value with NULL posteriors
    # into the routing column.
    if content_type is not None:
        from daecore.memory.coordinates import ROUTING_FACETS, ROUTING_FOLD_ALIASES
        content_type = ROUTING_FOLD_ALIASES.get(content_type, content_type)
        if content_type not in ROUTING_FACETS:
            content_type = None
            source = None

    authority: str | None = None
    if ov is not None and ov.authority:
        authority = ov.authority
    elif fm.get("authority") in ("canonical", "local", "imported"):
        authority = fm["authority"]
    else:
        authority = _match_root_authority(source_path, roots)

    lifecycle: str | None = None
    if ov is not None and ov.lifecycle:
        lifecycle = ov.lifecycle
    else:
        lifecycle = lifecycle_from_text(fm.get("status")) or lifecycle_from_text(section_path)

    return DeterministicFacets(
        content_type=content_type,
        lifecycle=lifecycle,
        authority=authority,
        source=source,
    )


__all__ = [
    "DeterministicFacets",
    "lifecycle_from_text",
    "parse_frontmatter",
    "resolve_deterministic_facets",
]
