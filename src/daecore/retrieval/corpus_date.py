"""Per-document temporal stamp resolution for the corpus index.

A document's `corpus_date` is derived once at ingest and stamped onto every
chunk of that document: a day (``YYYY-MM-DD``) where only a day is known, or a
UTC instant (with fractional seconds when present) where a timestamp exists. A
timestamp is converted to UTC before any day is taken from it, so a commit made
late in the evening west of UTC belongs to the next UTC day. It orders corpus
hits in the timeline view. Resolution order (first non-None wins) reflects
descending author intent:

  1. frontmatter `date:` (or `updated:`) — explicit, authored.
  2. an in-body supersession/update marker near the document head.
  3. the file's last git commit instant — a filesystem-level fallback.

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

from daecore.subprocesses import no_window_kwargs
from daecore.time_utils import leading_instant, utc_instant

# Anchored YYYY-MM-DD. Used to take the day out of a frontmatter or marker value
# that names no offset. Not a full calendar check — a structurally-valid date is
# enough for ordering; the timeline treats an impossible day as no date.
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

# Full-history walk timeout for the batched date map. One bounded walk per
# (repo, HEAD) replaces two subprocesses per undated document; on failure the
# per-file lookup remains as the degrade path, so a huge-history timeout costs
# nothing but the old behavior.
_GIT_BATCH_TIMEOUT_SECONDS = 30.0

# repo_root str -> (checked_monotonic, head_sha). HEAD is revalidated at most
# once per TTL so one ingest batch pays a single probe, while a long-lived
# daemon that re-indexes after new commits still picks up fresh dates.
_HEAD_CACHE: dict[str, tuple[float, str | None]] = {}
_HEAD_TTL_SECONDS = 60.0

# (repo_root str, head sha) -> {posix relpath: ISO date} or None (walk failed).
_REPO_DATES_CACHE: dict[tuple[str, str], dict[str, str] | None] = {}


def _normalize_iso_date(raw: str | None) -> str | None:
    """The UTC instant of a timestamp that names its offset, else its day, else None.

    An author's full timestamp keeps its time; a bare date or a time with no
    offset keeps only its leading day; anything without a date shape is None.
    """
    if not raw or not isinstance(raw, str):
        return None
    instant = leading_instant(raw)
    if instant is not None:
        return instant
    m = _ISO_DATE_RE.search(raw)
    if m is None:
        return None
    return leading_instant(raw[m.start():]) or m.group(1)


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
    return (leading_instant(content[m.start(1):]) or m.group(1)) if m else None


def _git_head(root: Path) -> str | None:
    """HEAD sha for `root`, TTL-cached, or None when git is unusable there.

    The probe doubles as the repo-presence check: outside a work tree (or
    without a git binary) it fails and the whole git tier degrades to None,
    matching the historical per-file probe semantics.
    """
    import time
    rkey = str(root)
    now = time.monotonic()
    cached = _HEAD_CACHE.get(rkey)
    if cached and now - cached[0] < _HEAD_TTL_SECONDS:
        return cached[1]
    head: str | None = None
    try:
        probe = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=True,
            **no_window_kwargs(),
        )
        lines = probe.stdout.split()
        if lines and lines[0] == "true" and len(lines) > 1:
            head = lines[1]
    except Exception:  # noqa: BLE001 untriaged
        head = None
    _HEAD_CACHE[rkey] = (now, head)
    return head


def _git_repo_dates(root: Path, head: str) -> dict[str, str] | None:
    """One full-history `git log --name-only` walk -> {posix relpath: UTC instant}.

    Newest-first, so the first commit listing a path is its last-touch date
    (`setdefault`). `core.quotepath=false` keeps non-ASCII names raw so keys
    match the POSIX repo-relative form stored in `chunks.source_path`.
    Returns None (cached) when the walk fails; callers then degrade to the
    per-file lookup.
    """
    key = (str(root), head)
    if key in _REPO_DATES_CACHE:
        return _REPO_DATES_CACHE[key]
    try:
        walk = subprocess.run(
            ["git", "-c", "core.quotepath=false", "log",
             "--format=%x01%cI", "--name-only"],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_BATCH_TIMEOUT_SECONDS,
            check=True,
            **no_window_kwargs(),
        )
    except Exception:  # noqa: BLE001 untriaged
        _REPO_DATES_CACHE[key] = None
        return None
    dates: dict[str, str] = {}
    current: str | None = None
    for line in walk.stdout.splitlines():
        if line.startswith("\x01"):
            current = utc_instant(line[1:])
        elif line and current:
            dates.setdefault(line, current)
    _REPO_DATES_CACHE[key] = dates
    return dates


def _git_commit_date_single(source_path: str, root: Path) -> str | None:
    """Per-file `git log -1` fallback — the pre-batch degrade path."""
    try:
        result = subprocess.run(
            ["git", "log", "-1", "--format=%cI", "--", source_path],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=True,
            **no_window_kwargs(),
        )
    except Exception:  # noqa: BLE001 untriaged
        return None
    return utc_instant(result.stdout.strip())


def _git_commit_date(source_path: str | None, repo_root: Path | str | None) -> str | None:
    """Last git commit instant for `source_path`, in UTC, or None — never raises.

    Served from a per-(repo, HEAD) date map built by ONE bounded history walk,
    so a full rebuild over an undated corpus costs two subprocesses total
    instead of two per document. Fail-soft on every failure mode: a non-git
    repo, a missing git binary, a failed walk (degrades to the per-file
    lookup), an untracked file (absent from the map) all map to None. This
    tier is best-effort temporal metadata, not a correctness gate.
    """
    if not source_path or repo_root is None:
        return None
    root = Path(repo_root)
    head = _git_head(root)
    if head is None:
        return None
    dates = _git_repo_dates(root, head)
    if dates is None:
        return _git_commit_date_single(source_path, root)
    return dates.get(str(source_path).replace("\\", "/"))


def resolve_corpus_date(
    source_path: str | None,
    content: str | None,
    frontmatter: dict[str, str] | None,
    *,
    repo_root: Path | str | None = None,
) -> str | None:
    """Resolve a document's `corpus_date` (a day or a UTC instant), or None.

    First non-None of: frontmatter `date:`/`updated:` > in-body
    supersession/update marker (searched in `content`, expected to be the
    document head) > last git commit instant. `content` must be the file head
    text, not a parsed section body, so the body-marker tier sees real markers.
    """
    return (
        _date_from_frontmatter(frontmatter)
        or _date_from_body(content)
        or _git_commit_date(source_path, repo_root)
    )
