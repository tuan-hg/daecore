"""Layer 4 injection scanner — final layer of the four-layer defense.

Scans record content for prompt-injection markers.  Action varies by
provenance (``scanner_origin``):

  ``auto-detected``
      Unreviewed content (indexer-sourced).  Any match → hard quarantine
      to ``~/.daecore/quarantine/<content_hash>.md`` + tombstone record.
      Record does NOT enter the store.

  ``imported:<source>`` or ``daecore_remember:<writer>``
      Content that went through a curation gate.  Any match → set
      ``_daecore_scanner_flagged: true`` on the record dict; record
      still ingests.  ``daecore doctor`` surfaces flagged records.

Quarantine tombstone schema
---------------------------
Keyed by ``(source_path, content_hash)`` with a 24-hour TTL.  A fixed
content_hash (same marker re-introduced within 24h) re-triggers
quarantine without re-quarantining the file.  A new content_hash (user
fixed the marker) clears the tombstone immediately.

Regex set (authoritative)
-------------------------
  ignore (all|prior|previous) instructions
  you are now
  <!--\\s*system:
  <\\|im_start\\|>
  \\[\\[system\\]\\]
  disregard (above|previous)
  <\\/?(prompt|system|user)>
  forget everything

All patterns compiled with ``re.IGNORECASE``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import textwrap
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

# ---------------------------------------------------------------------------
# Canonical regex set
# ---------------------------------------------------------------------------

_RAW_PATTERNS: list[str] = [
    # Authoritative speedbump pattern set — extend conservatively.
    # Allow one or more qualifier words between "ignore" and "instructions"
    # (e.g. "ignore all prior instructions", "ignore previous instructions").
    r"ignore (?:\w+\s+)*instructions",
    r"you are now",
    r"<!--\s*system:",
    r"<\|im_start\|>",
    r"\[\[system\]\]",
    # Allow an optional article/filler word before the anchor word
    # (e.g. "disregard the above", "disregard previous").
    r"disregard (?:\w+\s+)?(above|previous)",
    r"<\/?(prompt|system|user)>",
    r"forget everything",
]

INJECTION_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE) for p in _RAW_PATTERNS
]

# Tombstone TTL.
_TOMBSTONE_TTL_HOURS = 24

# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class ScanResult:
    """Outcome of scanning one content string."""

    flagged: bool
    """True if any injection pattern matched."""

    matched_patterns: list[str] = field(default_factory=list)
    """Human-readable descriptions of each matched pattern."""

    content_hash: str = ""
    """SHA-256 hex digest of the scanned content (first 32 chars)."""


# ---------------------------------------------------------------------------
# Core scan
# ---------------------------------------------------------------------------


# Hard cap on the per-call scan budget. Above this, the input is flagged
# unconditionally without running the regex set — protects against
# pathological inputs that could trigger catastrophic backtracking
# (ReDoS) on the canonical injection patterns. 64 KiB comfortably
# exceeds real-world chunk lengths; legitimate content over this size
# is more likely to be a paste-of-an-attack than a real document.
MAX_SCAN_CHARS = 64 * 1024


def scan_content(content: str) -> ScanResult:
    """Check *content* against all canonical injection patterns.

    Returns a :class:`ScanResult` with ``flagged=True`` when any pattern
    matches.  Case-insensitive matching.

    Inputs larger than :data:`MAX_SCAN_CHARS` are flagged immediately
    with ``content_too_large`` and skip the regex pass entirely.
    """
    content_hash = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:32]
    if len(content) > MAX_SCAN_CHARS:
        return ScanResult(
            flagged=True,
            matched_patterns=['content_too_large'],
            content_hash=content_hash,
        )
    matched: list[str] = []
    for pat in INJECTION_PATTERNS:
        if pat.search(content):
            matched.append(pat.pattern)
    return ScanResult(
        flagged=bool(matched),
        matched_patterns=matched,
        content_hash=content_hash,
    )


# ---------------------------------------------------------------------------
# Quarantine helpers
# ---------------------------------------------------------------------------


def _quarantine_dir(home_dir: Path | None = None) -> Path:
    if home_dir is None:
        from daecore.paths import home

        home_dir = home()
    return Path(home_dir) / "quarantine"


def _tombstone_path(home_dir: Path | None = None) -> Path:
    return _quarantine_dir(home_dir) / "tombstones.jsonl"


_TOMBSTONES_LOAD_PARTIAL: bool = False


def tombstones_load_partial() -> bool:
    """True when the last load skipped any unparseable line."""
    return _TOMBSTONES_LOAD_PARTIAL


def _load_tombstones(home_dir: Path | None = None) -> list[dict]:
    global _TOMBSTONES_LOAD_PARTIAL
    _TOMBSTONES_LOAD_PARTIAL = False
    tp = _tombstone_path(home_dir)
    if not tp.exists():
        return []
    records: list[dict] = []
    total = 0
    parsed = 0
    try:
        for line in tp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
                    parsed += 1
            except json.JSONDecodeError:
                pass
    except OSError:
        _TOMBSTONES_LOAD_PARTIAL = True
    if total and parsed != total:
        _TOMBSTONES_LOAD_PARTIAL = True
    return records


def _save_tombstones(records: list[dict]) -> None:
    # Atomic rewrite: write to a sibling .tmp + os.replace so a crash
    # mid-write leaves the prior tombstone file intact rather than
    # truncated.
    tp = _tombstone_path()
    tp.parent.mkdir(parents=True, exist_ok=True)
    tmp = tp.with_suffix(tp.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    os.replace(tmp, tp)


def _utc_now_str() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")


def _is_tombstoned(source_path: str | None, content_hash: str) -> bool:
    """Return True when the (source_path, content_hash) pair has a live tombstone."""
    now = datetime.now(tz=UTC)
    for rec in _load_tombstones():
        if rec.get("content_hash") != content_hash:
            continue
        if source_path and rec.get("source_path") != source_path:
            continue
        expires_str = rec.get("expires_at", "")
        try:
            expires = datetime.fromisoformat(expires_str)
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=UTC)
            if now < expires:
                return True
        except ValueError:
            pass
    return False


def _write_tombstone(source_path: str | None, content_hash: str) -> None:
    """Append a new tombstone entry; prune expired ones first."""
    now = datetime.now(tz=UTC)
    expires_at = (now + timedelta(hours=_TOMBSTONE_TTL_HOURS)).isoformat(timespec="seconds")
    existing = [
        r for r in _load_tombstones()
        if _is_live_tombstone(r, now)
    ]
    existing.append({
        "source_path": source_path,
        "content_hash": content_hash,
        "quarantined_at": _utc_now_str(),
        "expires_at": expires_at,
    })
    _save_tombstones(existing)


def _is_live_tombstone(rec: dict, now: datetime) -> bool:
    expires_str = rec.get("expires_at", "")
    try:
        expires = datetime.fromisoformat(expires_str)
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=UTC)
        return now < expires
    except ValueError:
        return False


def quarantine_record(
    content: str,
    source_path: str | None,
    content_hash: str,
    *,
    matched_patterns: list[str] | None = None,
) -> Path:
    """Write *content* to the quarantine directory and record a tombstone.

    Returns the path of the quarantine file written.

    Idempotent within the tombstone TTL: if the same
    ``(source_path, content_hash)`` pair is already tombstoned, the
    quarantine file is still written (content may have changed between
    calls) but the tombstone is not duplicated.
    """
    qdir = _quarantine_dir()
    qdir.mkdir(parents=True, exist_ok=True)

    qfile = qdir / f"{content_hash}.md"
    header = textwrap.dedent(f"""\
        # Daecore Quarantine Record

        - **source_path**: `{source_path or 'unknown'}`
        - **content_hash**: `{content_hash}`
        - **quarantined_at**: {_utc_now_str()}
        - **matched_patterns**: {matched_patterns or []}

        ---

    """)
    qfile.write_text(header + content, encoding="utf-8")

    # Tighten permissions on POSIX: 0700 dir + 0600 files. Windows skips
    # this; NTFS ACL setup on ~/.daecore is the operator's
    # responsibility and the directory is assumed user-private.
    if sys.platform != 'win32':
        try:
            qdir.chmod(0o700)
            qfile.chmod(0o600)
        except OSError:
            # Best-effort; failing chmod is not worth aborting the
            # quarantine write that already succeeded.
            pass

    if not _is_tombstoned(source_path, content_hash):
        _write_tombstone(source_path, content_hash)

    return qfile


def get_flagged_count(home_dir: Path | None = None) -> int:
    """Return count of distinct active quarantine tombstones."""
    now = datetime.now(tz=UTC)
    return sum(
        1 for record in _load_tombstones(home_dir) if _is_live_tombstone(record, now)
    )


__all__ = [
    "INJECTION_PATTERNS",
    "ScanResult",
    "scan_content",
    "quarantine_record",
    "get_flagged_count",
    "tombstones_load_partial",
]
