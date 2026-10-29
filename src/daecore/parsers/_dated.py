"""Dated Markdown entries and incident bullets."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from daecore.input_budget import bounded_parse, charge

from ._chunks import append_sized_chunks
from ._source import (
    ChunkDict,
    read_source_text,
    relpath,
)

DEFAULT_LESSON_LABELS = ("TRAP", "PATTERN", "REVIEW_PATTERN")


def _bullet_date_re(labels: tuple[str, ...]):
    pattern = '|'.join(re.escape(label) for label in labels)
    return re.compile(rf'^- (?:{pattern})\s*\((\d{{4}}-\d{{2}}-\d{{2}})\)')


def _label_re(labels: tuple[str, ...]):
    pattern = '|'.join(re.escape(label) for label in labels)
    return re.compile(rf'^- ({pattern})')


@bounded_parse
def parse_dated_entries(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> list[ChunkDict]:
    """One chunk per bullet entry.

    Options:
      labels (list[str]): bullet labels to recognize. Default
        ("TRAP", "PATTERN", "REVIEW_PATTERN").
    """
    labels = tuple(options.get("labels") or DEFAULT_LESSON_LABELS)
    bullet_date_re = _bullet_date_re(labels)
    label_re = _label_re(labels)

    chunks: list[ChunkDict] = []
    current_date: str | None = None
    rel = relpath(filepath, repo_root)

    try:
        lines = _read_lines(filepath)
    except OSError:
        return []
    for line in lines:
        line = line.strip()
        date_match = re.match(r'^## (\d{4}-\d{2}-\d{2})', line)
        if date_match:
            current_date = date_match.group(1)
            continue
        if line.startswith('- '):
            type_match = label_re.match(line)
            entry_type = type_match.group(1) if type_match else 'UNKNOWN'
            embedded = bullet_date_re.match(line)
            bullet_date = embedded.group(1) if embedded else current_date
            append_sized_chunks(
                chunks,
                source=source_name,
                source_path=rel,
                content=line[2:],
                date=bullet_date,
                type=entry_type,
            )
    return chunks


class _Incidents:
    """The current heading context and the bullets attached to it."""

    _BULLET = re.compile(r'^- \*\*([^*]+):\*\*\s*(.*)$')
    # A count distinguishes a compaction group from an entry titled Archived.
    _GROUP = re.compile(r'^Archived\s+(\d{4}-\d{2}-\d{2})\s*\(')
    _ENTRY = re.compile(r'^(\d{4}-\d{2}-\d{2})\s*[-–—]?\s*(.*)')
    _LEAD_DASH = re.compile(r'^[-–—]\s*')

    def __init__(self, source, source_path):
        self.source, self.source_path = source, source_path
        self.date = self.title = None
        self.chunks: list[ChunkDict] = []

    def _heading(self, heading):
        group = self._GROUP.match(heading)
        if group:
            # A group supplies inherited date context, not an entry title.
            self.date, self.title = group.group(1), None
            return
        heading = self._LEAD_DASH.sub('', heading).strip()
        dated = self._ENTRY.match(heading)
        if dated:
            self.date, self.title = dated.group(1), dated.group(2).strip() or None
            return
        self.title = heading or None
        # An unreadable year-leading date clears inheritance, so the new entry
        # is NULL-dated. Letter-leading continuations keep the preceding date.
        if re.match(r'\d{4}', heading):
            self.date = None

    def _append(self, label, body):
        date_label = self.date or 'undated'
        if self.title is not None:
            content = f"{self.title}\n**{label}:** {body}"
            section_path = f'## {date_label} — {self.title} :: {label}'
            header_length = len(self.title) + 1
        else:
            content = f"**{label}:** {body}"
            section_path = f'## {date_label} :: {label}'
            header_length = 0
        append_sized_chunks(
            self.chunks, source=self.source, source_path=self.source_path, content=content,
            section_path=section_path, header_length=header_length, date=self.date, title=self.title,
        )

    def consume(self, line):
        stripped = line.strip()
        if stripped.startswith('## '):
            self._heading(stripped[3:].strip())
            return
        # A bullet before any heading is unattached. A title with an
        # unreadable date still gives an entry to which its bullets belong.
        if self.date is None and self.title is None:
            return
        bullet = self._BULLET.match(stripped)
        if bullet is None:
            return
        label, body = bullet.group(1).strip(), bullet.group(2).strip()
        if body:
            self._append(label, body)


@bounded_parse
def parse_dated_incidents(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> list[ChunkDict]:
    """One chunk per `- **Label:**` bullet, grouped under its entry header.

    Bullet-level chunking gives each Issue/Fix/Verification its own focused
    semantic unit, prepends the entry title for context, and keeps a `:: Label`
    suffix on `section_path` so all bullets of one entry stay grouped under
    a stable URL prefix.

    The entry-header grammar is uniform so no entry is half-dropped at ingest,
    whichever header style a file (or its compacted archive) uses:
      - `## Archived YYYY-MM-DD (N entries)`  group header — a date context the
        entries below inherit; not itself an entry.
      - `## [-–—]? YYYY-MM-DD [-–—]? Title`   dated entry (leading decoration
        dash optional; date→title separator optional).
      - `## [-–—]? Title`                     dateless entry — a genuine title
        (no leading year) inherits the nearest preceding group-header / dated
        date; a header that LEADS with a year-like token the ISO grammar could
        not parse (e.g. a localized `2026年05月06日` date) gets a NULL date
        rather than silently inheriting the previous entry's date (which would
        misdate it).
    A bullet seen before any date context is skipped (no date to attach).
    """
    read = _Incidents(source_name, relpath(filepath, repo_root))
    try:
        lines = _read_lines(filepath)
    except OSError:
        return []
    for line in lines:
        read.consume(line)
    return read.chunks


def _read_lines(filepath):
    """Reserve line storage before splitting the shared frozen text."""
    content = read_source_text(filepath)
    line_count = 1 + sum(content.count(char) for char in '\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029')
    charge(allocation=len(content) * 4 + line_count * 96, objects=line_count, work=len(content))
    return content.splitlines()
