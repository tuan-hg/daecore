"""Per-document temporal stamp resolution for the corpus index.

A document's `corpus_date` is an ISO-8601 date string (or None) derived once
at ingest and stamped onto every chunk of that document. It orders corpus hits
in the timeline view. Resolution order (first non-None wins) reflects
descending author intent:

  1. frontmatter `date:` (or `updated:`) — explicit, authored.
  2. an in-body supersession/update marker near the document head.
  3. the file's last git commit date — a filesystem-level fallback.

`corpus_date` is temporal metadata only: it is deliberately NOT part of the
index signature / facet reproducibility, so a git-derived date changing across
rebuilds (the doc was recommitted) is correct and not a "same corpus → same
facets" violation. Every tier is fail-soft — none may raise into the ingest
path, so an unresolved date degrades to None (NULL column), never an exception.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

# Anchored YYYY-MM-DD. Used to validate frontmatter/marker values and to slice
# the date out of a git ISO-8601 committer timestamp (which leads with the
# date). Not a full calendar check — a structurally-valid date is enough for
# ordering, and a malformed one resolves to the next tier rather than raising.
_ISO_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")

# In-body marker: an explicit `superseded`/`updated`-prefixed date only. Kept
# deliberately narrow — scanning the whole body for any date would false-match
# an unrelated date mentioned in prose. Searched against the document head only.
_BODY_MARKER_RE = re.compile(
    r"(?im)^\s*(?:>?\s*)?(?:\*{0,2})(?:superseded|updated)\b[^\n]*?"
    r"(\d{4}-\d{2}-\d{2})",
)

# Git fallback timeout. A hung `git log` must never stall a rebuild; a few
# seconds is ample for a single-file last-commit lookup on any real repo.
_GIT_TIMEOUT_SECONDS = 5.0


def _normalize_iso_date(raw: str | None) -> str | None:
    """First structurally-valid YYYY-MM-DD inside `raw`, else None.

    Tolerates a trailing time component (an author writing a full timestamp)
    by taking only the leading date; rejects anything without a date shape.
    """
    if not raw or not isinstance(raw, str):
        return None
    m = _ISO_DATE_RE.search(raw)
    return m.group(1) if m else None


def _date_from_frontmatter(frontmatter: dict[str, str] | None) -> str | None:
    """Frontmatter `date:` then `updated:` — explicit author intent.

    Reads the dict produced by `facet_classifier.parse_frontmatter` (which is
    extended to surface these keys). Values are validated to a date shape so a
    free-text `date: soon` falls through instead of stamping garbage.
    """
    if not frontmatter:
        return None
    for key in ("date", "updated"):
        resolved = _normalize_iso_date(frontmatter.get(key))
        if resolved is not None:
            return resolved
    return None


def _date_from_body(content: str | None) -> str | None:
    """An explicit `superseded`/`updated`-prefixed date in the document head."""
    if not content:
        return None
    m = _BODY_MARKER_RE.search(content)
    return m.group(1) if m else None


def _git_commit_date(source_path: str | None, repo_root: Path | str | None) -> str | None:
    """Last git commit date for `source_path`, or None — never raises.

    Returns the date portion of `git log -1 --format=%cI`. Fail-soft on every
    failure mode so the ingest path is insulated from the environment: a
    non-git repo (`git rev-parse` fails / no `.git`), an untracked file (empty
    output), a missing git binary (FileNotFoundError), a non-zero exit
    (CalledProcessError), a hang (TimeoutExpired), or anything else all map to
    None. This tier is best-effort temporal metadata, not a correctness gate.
    """
    if not source_path or repo_root is None:
        return None
    root = Path(repo_root)
    try:
        # Cheap repo-presence probe first: outside a work tree, `git log`
        # would emit a fatal to stderr and exit non-zero anyway, but checking
        # explicitly keeps the common non-repo case quiet and fast.
        probe = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=True,
        )
        if probe.stdout.strip() != "true":
            return None
        result = subprocess.run(
            ["git", "log", "-1", "--format=%cI", "--", source_path],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=True,
        )
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
        OSError,
    ):
        return None
    except Exception:
        # Defense in depth: ingest must survive any unforeseen failure here.
        return None
    return _normalize_iso_date(result.stdout.strip())


def resolve_corpus_date(
    source_path: str | None,
    content: str | None,
    frontmatter: dict[str, str] | None,
    *,
    repo_root: Path | str | None = None,
) -> str | None:
    """Resolve a document's ISO-8601 `corpus_date`, or None.

    First non-None of: frontmatter `date:`/`updated:` > in-body
    supersession/update marker (searched in `content`, expected to be the
    document head) > last git commit date. `content` must be the file head
    text, not a parsed section body, so the body-marker tier sees real markers.
    """
    return (
        _date_from_frontmatter(frontmatter)
        or _date_from_body(content)
        or _git_commit_date(source_path, repo_root)
    )
