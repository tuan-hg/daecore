"""Deterministic facet resolution for corpus ingest.

Resolution order for a section's content type: config override (path pin) >
frontmatter `type:` > built-in path signal (`label_section`) > the
comprehension classifier (`retrieval/comprehension_classifier.py`, gated
per-source by `embedding_eligible`) > unstamped. The deterministic tiers live
here as pure functions so the precedence policy is unit-testable without a
model or a corpus; the learned tier lives in its own serving module.

Deterministic seeds are anchored to INDEPENDENT structural signals (source
path, frontmatter, the lessons entry prefix) — never to model judgment — so
they stay authoritative over any classifier output.
"""
from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from typing import Sequence


def label_section(source_path: str | None, content: str) -> str | None:
    """Independent-signal content-type seed, or None when no signal applies.

    Anchored to the source path and the lessons-bullet entry prefix. The two
    log families (errors-resolved, lessons) both seed `trap`: a resolved error
    is a trap carrying resolution evidence, and a lessons entry — TRAP and
    PATTERN prefixed alike — is a generalized learning, which routes through
    the same trap facet. An RFC documents structure and rationale by
    construction, so an `/rfcs/` path seeds `design`.
    """
    sp = (source_path or "").replace("\\", "/").lower()
    if "docs/decisions/" in sp:
        return "decision"
    if ".agent/rules/" in sp or "/rules/" in sp or sp.endswith("rules.md"):
        return "rule"
    if "/rfcs/" in sp:
        return "design"
    if "errors-resolved" in sp:
        return "trap"  # a resolved error is a trap carrying resolution evidence
    # Filename-anchor the lessons log so the seed reaches the archive
    # (logs/archive/lessons-YYYY-MM.md) — an 'archive/' segment breaks a
    # 'logs/lessons' substring, mirroring how 'errors-resolved' anchors above.
    # Only prefixed entries are seeded; unprefixed lessons content (headings,
    # rule sections) falls through to the later tiers.
    if sp.rsplit("/", 1)[-1].startswith("lessons"):
        head = content.lstrip()[:48].upper()
        if head.startswith(("TRAP", "PATTERN", "REVIEW_PATTERN")):
            return "trap"
    return None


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

    A root `path` is a directory prefix (RFC §7): it matches the file itself or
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
    the winning content_type tier (override | frontmatter | path).
    """
    content_type: str | None
    lifecycle: str | None
    authority: str | None
    source: str | None


def resolve_deterministic_facets(
    source_path: str | None,
    section_path: str | None,
    content: str,
    frontmatter: dict[str, str] | None,
    overrides: Sequence = (),
    roots: Sequence = (),
) -> DeterministicFacets:
    """Resolve the deterministic (non-learned) facet tiers for one section.

    content_type: override > frontmatter `type:` (valid enum only) > built-in
    path signal (`label_section`). authority: override > frontmatter >
    `[[roots]]` longest-path match. lifecycle: override > frontmatter `status:`
    > status-bearing heading. Any tier that yields nothing falls through; a
    None content_type defers to the comprehension classifier downstream.
    A frontmatter `constraint` folds into `rule` — constraint is a sub-slice
    of rule, not a distinct routing facet.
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
            from daecore.memory.coordinates import ContentType
            if fm_type in {c.value for c in ContentType}:
                content_type, source = fm_type, "frontmatter"
        if content_type is None:
            path_label = label_section(source_path, content)
            if path_label:
                content_type, source = path_label, "path"
    # The fold applies to EVERY tier (override included): a constraint-pinned
    # chunk must stay reachable through the rule facet filter, which no longer
    # carries a separate constraint value.
    if content_type == "constraint":
        content_type = "rule"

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
    "label_section",
    "lifecycle_from_text",
    "parse_frontmatter",
    "resolve_deterministic_facets",
]
