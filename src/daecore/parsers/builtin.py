"""Per-shape markdown extractors.

These are the regex extractors the single `auto` dispatcher
(`parsers/auto.py`) routes to once it has detected a file's shape. They are
NOT selectable parsers — `auto` is the only parser key a daecore.toml source
names; it detects the shape per file and calls the matching extractor here:

  parse_dated_entries     `- TYPE (date): body` bullets, configurable label set.
  parse_dated_incidents   `## YYYY-MM-DD - Title` + `- **Label:**` bullets. Auto-
                          reconstitutes sibling bullets at retrieval time when
                          `reconstitute = true` on the source.
  parse_sections          Generic `## H2` chunker. Plain-markdown default / safe
                          superset for low-confidence detections.
  parse_titled_sections   H1/frontmatter doc-title + H2 section chunker. ADR-style
                          with optional YAML frontmatter handling.
  parse_jsonl_records     One chunk per JSONL record (`.jsonl`/`.ndjson`).
  parse_csv_records       Strict header-aware CSV row groups (`.csv`).
  parse_json_document     JSON-pointer document/record units (`.json`).
  parse_plaintext_blocks  Fixed-size overlapping blocks (`.txt`).
"""
from __future__ import annotations

import csv
import json
import os
import re
from collections import deque
from pathlib import Path
from typing import Any

from daecore.parsers import (
    ChunkDict,
    ExtractionOutcome,
    expand_paths,
    open_source_text,
    read_source_text,
    relpath,
    resolve_source_path,
)

# ----------------------------------------------------------------------------
# Helpers shared by parsers
# ----------------------------------------------------------------------------

# Cap each section chunk. At ~6000 chars (~1500 tokens) a max-size chunk's
# tail still exceeds the embed<->rerank sequence budget (see
# daecore.inference.sequence_budget.DENSE_SEQUENCE_BUDGET) — a deliberate
# width tradeoff: raising that budget 512->1024 shrank the blind spot (the
# unembedded/unreranked tail of a max-size chunk is now the last ~500
# tokens / ~2000 chars, down from ~1000 tokens / ~4000 chars) but did not
# close it. Shrinking every chunk to ~2000 chars would close it, but that
# was tried and measurably regressed broad-query retrieval, so chunks stay
# at the context-preserving width; full tail coverage is left to the
# retrieval layer (or a future chunk-cap change), not solved by shrinking.
MAX_SECTION_CHARS = 6000

# Also reused (unchanged, no separate constant) as the runaway-span cap in
# `_atomic_spans`: an unterminated fence / EOF-open table can extend at most
# this far past its own start before it degrades to a soft boundary.

# When a single section exceeds MAX_SECTION_CHARS, split with a small
# overlap so context isn't broken at the cut. Splitting (rather than
# truncating) preserves the tail. ~50 tokens ≈ 200 chars.
SECTION_SPLIT_OVERLAP_CHARS = 200


def _to_chunk(*, source: str, source_path: str, content: str, **extra) -> ChunkDict:
    out: ChunkDict = {
        "source": source,
        "source_path": source_path,
        "content": content,
    }
    out.update({k: v for k, v in extra.items() if v is not None})
    return out


# ATX heading matchers per level (## = 2 … ###### = 6). The trailing space makes
# each level exact: `^## ` never matches `### ` (whose third char is `#`, not a
# space). Recurse the section split no deeper than H4 — below that, fragmentation
# outweighs the breadcrumb gain and H5/H6 stay inline in their parent chunk.
_HEADING_RES = {lvl: re.compile(rf'^{"#" * lvl} (.+)$', re.M) for lvl in range(2, 7)}
_MAX_HEADING_SPLIT_LEVEL = 4


def _headings_at_level(content: str, level: int, spans):
    """Real ATX headings at `level`, skipping any inside an atomic span (a fake
    heading in a fenced example or a table cell is not a section boundary)."""
    return [m for m in _HEADING_RES[level].finditer(content)
            if _atomic_at(m.start(), spans) is None]


def _split_heading_level(content: str, level: int):
    """Yield (heading, body) for each ATX section at `level`. Text before the
    first heading is yielded as (None, preamble) so it isn't dropped; a level
    with no heading yields a single (None, content).
    """
    matches = _headings_at_level(content, level, _atomic_spans(content))
    if not matches:
        yield None, content
        return
    if matches[0].start() > 0:
        preamble = content[:matches[0].start()].strip()
        if preamble:
            yield None, preamble
    for i, m in enumerate(matches):
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        yield m.group(1).strip(), content[body_start:body_end].strip()


def _iter_section_leaves(content: str, *, level: int = 2, prefix: tuple = ()):
    """Yield (heading_path, body) leaves for hierarchical chunking. Split at
    `level`; recurse one level deeper ONLY for a section that BOTH exceeds the
    size cap AND contains deeper headings — so short sections stay whole and long
    ones break on real H3/H4 boundaries instead of arbitrary char cuts. Each
    deep leaf lands near the start of its own chunk (inside the embed window)
    rather than in a dense-invisible tail. `heading_path` is the tuple of ATX
    headings (`## H2`, `### H3`, …) from root to leaf; the empty tuple is
    pre-heading preamble.
    """
    for heading, body in _split_heading_level(content, level):
        if not body:
            continue
        path = prefix if heading is None else prefix + (f'{"#" * level} {heading}',)
        if (heading is not None and level < _MAX_HEADING_SPLIT_LEVEL
                and len(body) > MAX_SECTION_CHARS
                and _headings_at_level(body, level + 1, _atomic_spans(body))):
            yield from _iter_section_leaves(body, level=level + 1, prefix=path)
        else:
            yield path, body


# A fenced code block (``` or ~~~, run length ≥ 3) or a contiguous run of
# markdown table rows is ATOMIC: chunking must never cut inside one, or a chunk
# ends mid-code / mid-table and embeds as a corrupt fragment while its partner
# chunk carries a dangling fence or an orphan row with no header.
_FENCE_LINE_RE = re.compile(r'^[ \t]*(`{3,}|~{3,})(.*)$')
_TABLE_LINE_RE = re.compile(r'^[ \t]*\|')


def _atomic_spans(body: str) -> list[tuple[int, int]]:
    """Char spans `[start, end)` of blocks that must not be split across chunks:
    fenced code blocks and contiguous (≥2-row) markdown tables. Non-overlapping,
    ascending by start. A span left open through end-of-body — an unterminated
    fence, or a table with no trailing content — is capped at MAX_SECTION_CHARS
    from its start rather than running to end-of-body: uncapped, a single
    stray/unterminated fence would swallow the rest of the document into one
    oversized atomic span, collapsing every chunk after it into one giant
    tail chunk (and hiding any real headings in that tail from
    `_headings_at_level`). A span that closes normally — a real fence closer,
    or a table followed by a non-table line — is unaffected here, however
    large: reaching a real close is what proves it's bounded, not runaway.
    """
    spans: list[tuple[int, int]] = []
    fence_start: int | None = None
    fence_marker = ''
    table_start: int | None = None
    table_rows = 0
    pos = 0

    def close_table(upto: int) -> None:
        nonlocal table_start, table_rows
        if table_start is not None and table_rows >= 2:
            spans.append((table_start, upto))
        table_start = None
        table_rows = 0

    for line in body.splitlines(keepends=True):
        line_end = pos + len(line)
        if fence_start is not None:
            m = _FENCE_LINE_RE.match(line)
            if (m and m.group(1)[0] == fence_marker[0]
                    and len(m.group(1)) >= len(fence_marker)
                    and not m.group(2).strip()):
                spans.append((fence_start, line_end))
                fence_start = None
            pos = line_end
            continue
        m = _FENCE_LINE_RE.match(line)
        if m:
            close_table(pos)
            fence_start, fence_marker = pos, m.group(1)
        elif _TABLE_LINE_RE.match(line):
            if table_start is None:
                table_start = pos
                table_rows = 0
            table_rows += 1
        else:
            close_table(pos)
        pos = line_end

    if fence_start is not None:
        # Unterminated fence: no closing marker was ever found, so cap the
        # reach at MAX_SECTION_CHARS from the opening fence instead of
        # letting it run to end-of-body. Past the cap this degrades to a
        # SOFT boundary — normal heading/body splitting resumes for
        # whatever follows (see module docstring above `_atomic_spans`).
        spans.append((fence_start, min(len(body), fence_start + MAX_SECTION_CHARS)))
    elif table_start is not None and table_rows >= 2:
        # Same runaway guard for a table left open through end-of-body.
        spans.append((table_start, min(len(body), table_start + MAX_SECTION_CHARS)))
    return spans


def _atomic_at(idx: int, spans: list[tuple[int, int]]) -> tuple[int, int] | None:
    """The atomic span containing `idx` (start ≤ idx < end), or None."""
    for start, end in spans:
        if start <= idx < end:
            return (start, end)
        if start > idx:
            break
    return None


def _split_long_body(body: str) -> list[str]:
    """Split body into ≤MAX_SECTION_CHARS windows with overlap, never cutting
    inside a fenced code block or a markdown table.

    Prefers a sentence boundary near the cut so the split text stays readable;
    returns a single-element list when the body fits. An atomic block larger
    than the cap ships whole — one oversized-but-intact chunk — rather than as
    corrupt fragments; the embedder truncates it, but it never leaves a dangling
    fence or orphan table row in a neighbour chunk. A block that never properly
    closes is pre-capped by `_atomic_spans` before it reaches here, so a
    stray/unterminated fence still splits normally past the cap instead of
    shipping as one document-swallowing chunk.
    """
    if len(body) <= MAX_SECTION_CHARS:
        return [body]
    spans = _atomic_spans(body)
    parts: list[str] = []
    pos = 0
    n = len(body)
    while pos < n:
        end = min(pos + MAX_SECTION_CHARS, n)
        if end < n:
            in_atomic = _atomic_at(end, spans)
            if in_atomic is not None:
                a_start, a_end = in_atomic
                # Keep the block whole: cut before it when this chunk already
                # holds content, else extend past it (may exceed the cap).
                end = a_start if a_start > pos else a_end
            else:
                # Look back for a sentence → paragraph → line boundary, but never
                # one that lands inside an atomic block.
                for needle in ('. ', '\n\n', '\n'):
                    cut = body.rfind(needle, max(pos, end - 500), end)
                    if cut > pos and _atomic_at(cut + len(needle), spans) is None:
                        end = cut + len(needle)
                        break
        parts.append(body[pos:end].strip())
        if end >= n:
            break
        # Advance. If the cut lands exactly at an atomic's start, begin the next chunk
        # there with no overlap — overlapping back would re-cut before the block
        # on every iteration. Otherwise apply the normal overlap, clearing it
        # out of any atomic it lands in.
        if any(a_start == end for a_start, _ in spans):
            pos = end
        else:
            nxt = max(end - SECTION_SPLIT_OVERLAP_CHARS, pos + 1)
            landed = _atomic_at(nxt, spans)
            pos = landed[1] if (landed is not None and landed[1] <= end) else nxt
    return [p for p in parts if p]


def _append_sized_chunks(
    chunks: list[ChunkDict], *, source: str, source_path: str, content: str,
    section_path: str | None = None, **extra,
) -> None:
    """Append `content` as one chunk, or several cap-sized parts (with a
    `(part N/M)` suffix on section_path) when it exceeds MAX_SECTION_CHARS.

    Bullet- and record-shaped extractors emit one chunk per entry; without this,
    an oversized bullet or record becomes a single chunk that silently truncates
    at the embedder's window. Mirrors the section chunker's `(part N/M)` scheme.
    """
    if len(content) <= MAX_SECTION_CHARS:
        chunks.append(_to_chunk(
            source=source, source_path=source_path, content=content,
            section_path=section_path, **extra))
        return
    parts = _split_long_body(content)
    for idx, part in enumerate(parts):
        if len(parts) > 1:
            sp = (f'{section_path} (part {idx + 1}/{len(parts)})'
                  if section_path else f'part {idx + 1}/{len(parts)}')
        else:
            sp = section_path
        chunks.append(_to_chunk(
            source=source, source_path=source_path, content=part,
            section_path=sp, **extra))


def _build_section_chunks(
    *,
    content: str,
    source: str,
    source_path: str,
    title: str | None,
    date: str | None = None,
) -> list[ChunkDict]:
    chunks: list[ChunkDict] = []
    for path, body in _iter_section_leaves(content):
        if not body or len(body) < 30:
            continue
        bodies = _split_long_body(body)
        for part_idx, body_part in enumerate(bodies):
            text_parts: list[str] = []
            if title:
                text_parts.append(title)
            text_parts.extend(path)  # full heading path: ## H2, ### H3, …
            text_parts.append(body_part)
            text = '\n\n'.join(text_parts)
            base = ' > '.join(path) if path else None
            if len(bodies) > 1:
                section_path = (
                    f"{base} (part {part_idx + 1}/{len(bodies)})"
                    if base else f"part {part_idx + 1}/{len(bodies)}"
                )
            else:
                section_path = base
            chunks.append(_to_chunk(
                source=source,
                source_path=source_path,
                content=text,
                date=date,
                title=title,
                section_path=section_path,
            ))
    return chunks


# A leading frontmatter block: YAML (`---`) or TOML (`+++`) fenced at the very
# top of the file. The closing fence must match the opening (backreference).
_FRONTMATTER_BLOCK = re.compile(r'\A(---|\+\+\+)[ \t]*\r?\n(.*?)\r?\n\1[ \t]*\r?\n', re.DOTALL)


def _resolve_title(content: str, filepath: Path, *, title_field: str = "title") -> str | None:
    """Doc-title precedence shared by both section extractors:
    a `<title_field>` in a LEADING frontmatter block > first `# H1` > filename stem.

    The title is read only from a top-of-file frontmatter block (YAML `---` or
    TOML `+++`, accepting `title:` or `title =`), never a `title:` line buried
    in body prose or a code fence. Both extractors call this, so a dual-title
    file resolves to one consistent title regardless of which shape the detector
    picks — the divergence is removed at the extractor, not in the detector.
    """
    block = _FRONTMATTER_BLOCK.match(content)
    if block:
        fm = re.search(
            rf'^{re.escape(title_field)}\s*[:=]\s*["\']?(.+?)["\']?\s*$',
            block.group(2), re.M,
        )
        if fm:
            return fm.group(1).strip()
    h1 = re.search(r'^# (.+)$', content, re.M)
    return h1.group(1).strip() if h1 else Path(filepath).stem


# ----------------------------------------------------------------------------
# dated_entries — `- TYPE (date): body` bullets
# ----------------------------------------------------------------------------

DEFAULT_LESSON_LABELS = ("TRAP", "PATTERN", "REVIEW_PATTERN")


def _bullet_date_re(labels: tuple[str, ...]):
    pattern = '|'.join(re.escape(label) for label in labels)
    return re.compile(rf'^- (?:{pattern})\s*\((\d{{4}}-\d{{2}}-\d{{2}})\)')


def _label_re(labels: tuple[str, ...]):
    pattern = '|'.join(re.escape(label) for label in labels)
    return re.compile(rf'^- ({pattern})')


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
        lines = read_source_text(filepath).splitlines()
    except OSError:
        return []
    for line in lines:
        line = line.strip()
        date_match = re.match(r'^## (\d{4}-\d{2}-\d{2})', line)
        if date_match:
            current_date = date_match.group(1)
            continue
        if line.startswith('- ') and len(line) > 20:
            type_match = label_re.match(line)
            entry_type = type_match.group(1) if type_match else 'UNKNOWN'
            embedded = bullet_date_re.match(line)
            bullet_date = embedded.group(1) if embedded else current_date
            _append_sized_chunks(
                chunks,
                source=source_name,
                source_path=rel,
                content=line[2:],
                date=bullet_date,
                type=entry_type,
            )
    return chunks


# ----------------------------------------------------------------------------
# dated_incidents — `## YYYY-MM-DD - Title` + `- **Label:**` bullets
# ----------------------------------------------------------------------------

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
    chunks: list[ChunkDict] = []
    current_date: str | None = None
    current_title: str | None = None
    rel = relpath(filepath, repo_root)

    bullet_re = re.compile(r'^- \*\*([^*]+):\*\*\s*(.*)$')
    # Group header requires the `(N entries)` count, so a real entry titled
    # "Archived <date> ..." is not mistaken for a compaction group marker.
    group_re = re.compile(r'^Archived\s+(\d{4}-\d{2}-\d{2})\s*\(')
    entry_re = re.compile(r'^(\d{4}-\d{2}-\d{2})\s*[-–—]?\s*(.*)')
    lead_dash_re = re.compile(r'^[-–—]\s*')  # one leading decoration dash only

    try:
        lines = read_source_text(filepath).splitlines()
    except OSError:
        return []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('## '):
            heading = stripped[3:].strip()
            grp = group_re.match(heading)
            if grp:
                # Compaction group header: a date context the entries below
                # inherit; the group line is not itself an entry.
                current_date = grp.group(1)
                current_title = None
                continue
            # Entry header: drop a single leading decoration dash, then read
            # an optional leading date. A dateless entry keeps the current
            # date (nearest preceding dated entry / group header).
            heading = lead_dash_re.sub('', heading).strip()
            dated = entry_re.match(heading)
            if dated:
                current_date = dated.group(1)
                current_title = dated.group(2).strip() or None
            else:
                current_title = heading or None
                # A header leading with a year-like token that did NOT parse
                # as an ISO date (a localized date the grammar can't read) is
                # a new entry with an unreadable date: drop the inherited
                # date so its bullets are NULL-dated, not misdated to the
                # previous entry. Letter-leading titles still inherit (the
                # archive group-header / dateless-continuation case).
                if re.match(r'\d{4}', heading):
                    current_date = None
            continue
        if current_date is None and current_title is None:
            # No header context at all — a bullet before any heading cannot
            # be attached to an entry, so skip it. A bullet under a header
            # whose date was unreadable (current_title set, current_date
            # None) is still emitted below, NULL-dated rather than dropped.
            continue
        bullet_match = bullet_re.match(stripped)
        if not bullet_match:
            continue
        label = bullet_match.group(1).strip()
        body = bullet_match.group(2).strip()
        if not body:
            continue
        date_label = current_date or 'undated'
        if current_title is not None:
            content = f"{current_title}\n**{label}:** {body}"
            section_path = f'## {date_label} — {current_title} :: {label}'
        else:
            content = f"**{label}:** {body}"
            section_path = f'## {date_label} :: {label}'
        _append_sized_chunks(
            chunks,
            source=source_name,
            source_path=rel,
            content=content,
            section_path=section_path,
            date=current_date,
            title=current_title,
        )
    return chunks


# ----------------------------------------------------------------------------
# sections — H2 chunker, no doc-title prefix
# ----------------------------------------------------------------------------

def parse_sections(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> list[ChunkDict]:
    """Generic H2 chunker. Default for plain markdown.

    Options:
      doc_title_from_first_h1 (bool): if true (default), use first `# H1` as
        doc-title and prepend to each chunk for context. False = section text only.
    """
    use_h1_title = bool(options.get("doc_title_from_first_h1", True))
    try:
        content = read_source_text(filepath)
    except OSError:
        return []
    if not content.strip():
        return []

    title = _resolve_title(content, filepath) if use_h1_title else None

    return _build_section_chunks(
        content=content,
        source=source_name,
        source_path=relpath(filepath, repo_root),
        title=title,
    )


# ----------------------------------------------------------------------------
# titled_sections — title + section + optional YAML frontmatter
# ----------------------------------------------------------------------------

def parse_titled_sections(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> list[ChunkDict]:
    """Section-level chunks with frontmatter title/date detection.

    Options:
      title_field (str): YAML frontmatter field to use as title (default "title")
      date_field (str): YAML frontmatter field for date (default "date")
      date_from_filename (bool): fallback to YYYY-MM-DD prefix in filename (default true)
    """
    title_field = options.get("title_field", "title")
    date_field = options.get("date_field", "date")
    date_from_filename = bool(options.get("date_from_filename", True))

    try:
        content = read_source_text(filepath)
    except OSError:
        return []
    if not content.strip():
        return []

    title = _resolve_title(content, filepath, title_field=title_field)

    # Accept both YAML (`date: 2026-05-06`) and TOML (`date = "2026-05-06"`)
    # frontmatter syntax, mirroring _resolve_title's `[:=]` + optional-quote
    # handling so a `+++` doc keeps its date instead of silently dropping it.
    date_match = re.search(
        rf'^{re.escape(date_field)}\s*[:=]\s*["\']?(\d{{4}}-\d{{2}}-\d{{2}})',
        content, re.M,
    )
    if not date_match and date_from_filename:
        date_match = re.match(r'(\d{4}-\d{2}-\d{2})', Path(filepath).stem)
    date = date_match.group(1) if date_match else None

    return _build_section_chunks(
        content=content,
        source=source_name,
        source_path=relpath(filepath, repo_root),
        title=title,
        date=date,
    )


# ----------------------------------------------------------------------------
# jsonl_records — one chunk per JSONL record.
# ----------------------------------------------------------------------------

# Schemas vary widely between JSONL files. The parser opportunistically
# extracts typed fields by trying multiple common key names. Order matters:
# the first non-None value wins. Add to these tuples (not narrow per-file
# config) when a recurring schema appears in real corpora.
_JSONL_DATE_KEYS = ('date', 'ts', 'created_at', 'timestamp', 'event_date')
_JSONL_TITLE_KEYS = ('title', 'summary', 'name', 'subject')
_JSONL_TYPE_KEYS = ('type', 'severity', 'category', 'kind', 'event_type', 'event')
_JSON_DOCUMENT_TITLE_KEYS = ('title', 'name', 'subject', 'summary')


def _render_jsonl_record(record: Any, prefix: str = '', max_depth: int = 4) -> list[str]:
    """Flatten a JSON record to `key: value` lines for embed-friendly text.

    Nested dicts get dot-notation keys (`cause.category: outage-fallback`).
    Lists become indexed (`tags[0]: foo`). Stops at `max_depth` to avoid
    pathological nesting blowing the embed-context budget.
    """
    if max_depth <= 0:
        return [f'{prefix}: <truncated>']
    lines: list[str] = []
    if not isinstance(record, dict):
        return [f'{prefix}: {record}']
    for key, val in record.items():
        full_key = f'{prefix}.{key}' if prefix else str(key)
        if isinstance(val, dict):
            lines.extend(_render_jsonl_record(val, full_key, max_depth - 1))
        elif isinstance(val, list):
            for i, item in enumerate(val):
                idx_key = f'{full_key}[{i}]'
                if isinstance(item, dict):
                    lines.extend(_render_jsonl_record(item, idx_key, max_depth - 1))
                else:
                    lines.append(f'{idx_key}: {item}')
        elif val is not None:
            lines.append(f'{full_key}: {val}')
    return lines


def _jsonl_extract(record: dict, keys: tuple[str, ...]) -> str | None:
    """First non-None value in `record` whose key is in `keys`, stringified."""
    for k in keys:
        v = record.get(k)
        if v is not None:
            return v if isinstance(v, str) else str(v)
    return None


def _jsonl_normalize_date(raw: str | None) -> str | None:
    """Trim ISO-8601 timestamps to YYYY-MM-DD (daecore date field is date-only).

    Returns None on unparseable input; the field is optional.
    """
    if not raw or not isinstance(raw, str):
        return None
    if len(raw) >= 10 and raw[4] == '-' and raw[7] == '-':
        return raw[:10]
    return None


def parse_jsonl_records_outcome(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> ExtractionOutcome:
    """Stream one chunkable unit per JSONL row with file-level diagnostics.

    The embedder sees a flattened `key: value` text rendering of each record,
    NOT raw JSON, so similarity matches natural prose rather than JSON syntax.
    Nested objects flatten via dot-notation keys.

    Typed metadata extracted opportunistically (first non-None wins, see
    `_JSONL_*_KEYS` tuples).

    A malformed JSON row and a valid non-object row are both excluded, but they
    remain distinguishable in the returned counts. Short object records retain
    their row identity rather than disappearing under a prose-oriented floor.
    """
    del options
    chunks: list[ChunkDict] = []
    rel = relpath(filepath, repo_root)
    records_seen = 0
    records_emitted = 0
    skipped_records = 0
    malformed_records = 0
    try:
        with open_source_text(filepath, newline='') as handle:
            for line_number, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                records_seen += 1
                try:
                    record = json.loads(stripped)
                except (json.JSONDecodeError, RecursionError):
                    malformed_records += 1
                    continue
                if not isinstance(record, dict):
                    skipped_records += 1
                    continue

                rendered = '\n'.join(_render_jsonl_record(record))
                if not rendered.strip():
                    skipped_records += 1
                    continue

                date = _jsonl_normalize_date(_jsonl_extract(record, _JSONL_DATE_KEYS))
                title = _jsonl_extract(record, _JSONL_TITLE_KEYS)
                entry_type = _jsonl_extract(record, _JSONL_TYPE_KEYS)

                _append_sized_chunks(
                    chunks,
                    source=source_name,
                    source_path=rel,
                    content=rendered,
                    section_path=f'record_{line_number}',
                    date=date,
                    title=title,
                    type=entry_type,
                )
                records_emitted += 1
    except OSError:
        return ExtractionOutcome([], 'unreadable', 'input_unreadable')

    counts = {
        'records_seen': records_seen,
        'records_emitted': records_emitted,
        'skipped_records': skipped_records,
        'malformed_records': malformed_records,
    }
    if chunks:
        reason = (
            'jsonl_parsed_with_issues'
            if malformed_records or skipped_records
            else 'chunks_emitted'
        )
        return ExtractionOutcome(chunks, 'parsed', reason, **counts)
    if not records_seen:
        return ExtractionOutcome([], 'empty', 'jsonl_empty', **counts)
    if malformed_records:
        return ExtractionOutcome([], 'malformed', 'jsonl_no_valid_records', **counts)
    return ExtractionOutcome([], 'unsupported', 'jsonl_no_object_records', **counts)


def parse_jsonl_records(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> list[ChunkDict]:
    """Compatibility surface returning only emitted JSONL chunks."""
    return parse_jsonl_records_outcome(
        filepath, source_name, options, repo_root,
    ).chunks


# ----------------------------------------------------------------------------
# csv_records — strict header-aware groups of tabular rows.
# ----------------------------------------------------------------------------

_CSV_DEFAULT_ROWS_PER_CHUNK = 25
_CSV_MAX_ROWS_PER_CHUNK = 1_000
_CSV_MAX_COLUMNS = 128


def _csv_rows_per_chunk(options: dict[str, Any]) -> int:
    raw = options.get('csv_rows_per_chunk', _CSV_DEFAULT_ROWS_PER_CHUNK)
    if isinstance(raw, bool) or not isinstance(raw, int):
        return _CSV_DEFAULT_ROWS_PER_CHUNK
    return min(_CSV_MAX_ROWS_PER_CHUNK, max(1, raw))


def _render_csv_row(header: list[str], row: list[str], row_number: int) -> str:
    lines = [f'row: {row_number}']
    lines.extend(
        f'{column}: {value.strip()}'
        for column, value in zip(header, row, strict=True)
    )
    return '\n'.join(lines)


def _split_plain_value(value: str, max_chars: int) -> list[str]:
    """Split an opaque scalar without inventing Markdown atomic semantics."""
    if max_chars < 1:
        raise ValueError('scalar split budget must be positive')
    if not value:
        return ['']
    return [value[start:start + max_chars] for start in range(0, len(value), max_chars)]


def _render_oversized_csv_row(
    header: list[str],
    row: list[str],
    row_number: int,
) -> list[str]:
    """Bound a giant row while repeating its record and header identity."""
    prefix = f'row: {row_number}\ncolumns: {", ".join(header)}\n'
    if len(prefix) >= MAX_SECTION_CHARS:
        return []

    rendered: list[str] = []
    current: list[str] = []
    current_length = len(prefix)

    def flush() -> None:
        nonlocal current_length
        if current:
            rendered.append(prefix + '\n'.join(current))
            current.clear()
            current_length = len(prefix)

    for column, raw_value in zip(header, row, strict=True):
        value = raw_value.strip()
        line = f'{column}: {value}'
        separator = 1 if current else 0
        if current_length + separator + len(line) <= MAX_SECTION_CHARS:
            current.append(line)
            current_length += separator + len(line)
            continue

        flush()
        value_budget = MAX_SECTION_CHARS - len(prefix) - len(column) - 34
        if value_budget < 1:
            return []
        parts = _split_plain_value(value, value_budget)
        for index, part in enumerate(parts, start=1):
            continuation = (
                f'\ncontinuation: {index}/{len(parts)}'
                if len(parts) > 1
                else ''
            )
            rendered.append(prefix + f'{column}: {part}' + continuation)
    flush()
    return rendered


def parse_csv_records_outcome(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> ExtractionOutcome:
    """Parse a conventional header-first CSV into bounded row groups.

    Every row is rendered as column-labelled text, so the header context stays
    in the embedding input. Empty rows are ignored. A missing, duplicate, or
    over-wide header and any inconsistent data-row width reject the whole file;
    silently shifting values into the wrong columns is worse than no chunks.
    """
    rel = relpath(filepath, repo_root)
    title = Path(filepath).stem
    limit = _csv_rows_per_chunk(options)
    chunks: list[ChunkDict] = []
    group: list[tuple[int, str]] = []
    group_chars = 0
    records_seen = 0
    records_emitted = 0
    skipped_records = 0

    def flush() -> None:
        nonlocal group_chars
        if not group:
            return
        start = group[0][0]
        end = group[-1][0]
        _append_sized_chunks(
            chunks,
            source=source_name,
            source_path=rel,
            content='\n\n'.join(rendered for _number, rendered in group),
            section_path=f'rows_{start}_{end}',
            title=title,
            type='csv-records',
        )
        group.clear()
        group_chars = 0

    header: list[str] | None = None
    try:
        with open_source_text(filepath, newline='') as handle:
            reader = csv.reader(handle, strict=True)
            for row in reader:
                if not any(cell.strip() for cell in row):
                    skipped_records += 1
                    continue
                if header is None:
                    header = [cell.strip() for cell in row]
                    if header:
                        header[0] = header[0].lstrip('\ufeff')
                    if len(header) > _CSV_MAX_COLUMNS:
                        return ExtractionOutcome(
                            [], 'malformed', 'csv_header_too_wide',
                            skipped_records=skipped_records,
                        )
                    if any(not column for column in header):
                        return ExtractionOutcome(
                            [], 'malformed', 'csv_blank_header',
                            skipped_records=skipped_records,
                        )
                    normalized = [column.casefold() for column in header]
                    if len(set(normalized)) != len(normalized):
                        return ExtractionOutcome(
                            [], 'malformed', 'csv_duplicate_header',
                            skipped_records=skipped_records,
                        )
                    if len(f'row: 1\ncolumns: {", ".join(header)}\n') >= MAX_SECTION_CHARS:
                        return ExtractionOutcome(
                            [], 'malformed', 'csv_header_render_too_large',
                            skipped_records=skipped_records,
                        )
                    continue

                records_seen += 1
                if len(row) != len(header):
                    return ExtractionOutcome(
                        [],
                        'malformed',
                        'csv_inconsistent_row_width',
                        records_seen=records_seen,
                        skipped_records=skipped_records,
                        malformed_records=1,
                    )

                row_number = records_seen
                rendered = _render_csv_row(header, row, row_number)
                if len(rendered) > MAX_SECTION_CHARS:
                    flush()
                    continuations = _render_oversized_csv_row(
                        header, row, row_number,
                    )
                    if not continuations:
                        return ExtractionOutcome(
                            [],
                            'malformed',
                            'csv_header_render_too_large',
                            records_seen=records_seen,
                            skipped_records=skipped_records,
                            malformed_records=1,
                        )
                    for index, content in enumerate(continuations, start=1):
                        section_path = (
                            f'row_{row_number} (part {index}/{len(continuations)})'
                            if len(continuations) > 1
                            else f'row_{row_number}'
                        )
                        chunks.append(_to_chunk(
                            source=source_name,
                            source_path=rel,
                            content=content,
                            section_path=section_path,
                            title=title,
                            type='csv-records',
                        ))
                    records_emitted += 1
                    continue

                separator = 2 if group else 0
                if group and (
                    len(group) >= limit
                    or group_chars + separator + len(rendered) > MAX_SECTION_CHARS
                ):
                    flush()
                    separator = 0
                group.append((row_number, rendered))
                group_chars += separator + len(rendered)
                records_emitted += 1
    except (csv.Error, UnicodeError):
        return ExtractionOutcome(
            [],
            'malformed',
            'csv_malformed',
            records_seen=records_seen,
            skipped_records=skipped_records,
            malformed_records=1,
        )
    except OSError:
        return ExtractionOutcome([], 'unreadable', 'input_unreadable')

    flush()
    counts = {
        'records_seen': records_seen,
        'records_emitted': records_emitted,
        'skipped_records': skipped_records,
    }
    if header is None:
        return ExtractionOutcome([], 'empty', 'csv_empty', **counts)
    if not records_seen:
        return ExtractionOutcome([], 'empty', 'csv_no_data_rows', **counts)
    return ExtractionOutcome(chunks, 'parsed', 'chunks_emitted', **counts)


def parse_csv_records(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> list[ChunkDict]:
    """Compatibility surface returning only emitted CSV chunks."""
    return parse_csv_records_outcome(
        filepath, source_name, options, repo_root,
    ).chunks


# ----------------------------------------------------------------------------
# json_document — ordinary JSON as deterministic JSON-pointer units.
# ----------------------------------------------------------------------------

JSON_MAX_INPUT_BYTES = 16 * 1024 * 1024


def _json_pointer_token(value: object) -> str:
    return str(value).replace('~', '~0').replace('/', '~1')


class _JsonPointerTooLong(ValueError):
    pass


def _json_child_pointer(pointer: str, token: object) -> str:
    return f'{pointer.rstrip("/")}/{_json_pointer_token(token)}'


def _json_scalar_lines(pointer: str, value: Any) -> list[str]:
    """Render a scalar with its exact pointer repeated on every continuation."""
    rendered = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, sort_keys=True)
    )
    prefix = f'{pointer}: '
    if len(prefix) >= MAX_SECTION_CHARS:
        raise _JsonPointerTooLong(pointer)
    if len(prefix) + len(rendered) <= MAX_SECTION_CHARS:
        return [prefix + rendered]

    value_budget = MAX_SECTION_CHARS - len(prefix) - 32
    if value_budget < 1:
        raise _JsonPointerTooLong(pointer)
    parts = _split_plain_value(rendered, value_budget)
    return [
        prefix + part + f'\ncontinuation: {index}/{len(parts)}'
        for index, part in enumerate(parts, start=1)
    ]


def _json_semantic_units(document: dict | list) -> list[tuple[str, Any, list[str]]]:
    """Flatten JSON without merging independent array records.

    Top-level array items always remain independent. Nested arrays containing
    objects/arrays are also record collections; scalar-only nested arrays stay
    with their owning object so small semantic siblings can share one chunk.
    Traversal is iterative, avoiding a second Python recursion limit after the
    decoder accepts a deeply nested document.
    """
    pending: deque[tuple[str, Any]] = deque()
    if isinstance(document, list):
        pending.extend((f'/{index}', item) for index, item in enumerate(document))
    else:
        pending.append(('/', document))

    units: list[tuple[str, Any, list[str]]] = []
    while pending:
        unit_pointer, unit_value = pending.popleft()
        stack: list[tuple[str, Any]] = [(unit_pointer, unit_value)]
        lines: list[str] = []
        child_units: list[tuple[str, Any]] = []
        while stack:
            pointer, value = stack.pop()
            if isinstance(value, dict):
                if not value:
                    lines.extend(_json_scalar_lines(pointer, {}))
                    continue
                children = [
                    (_json_child_pointer(pointer, key), value[key])
                    for key in sorted(value, key=str)
                ]
                stack.extend(reversed(children))
                continue
            if isinstance(value, list):
                if not value:
                    lines.extend(_json_scalar_lines(pointer, []))
                    continue
                children = [
                    (_json_child_pointer(pointer, index), item)
                    for index, item in enumerate(value)
                ]
                if any(isinstance(item, dict | list) for item in value):
                    child_units.extend(children)
                else:
                    stack.extend(reversed(children))
                continue
            lines.extend(_json_scalar_lines(pointer, value))

        if lines:
            units.append((unit_pointer, unit_value, lines))
        pending.extend(child_units)
    return units


def _pack_json_lines(lines: list[str]) -> list[str]:
    """Pack already-bounded pointer lines without splitting any line."""
    parts: list[str] = []
    current: list[str] = []
    current_length = 0
    for line in lines:
        if len(line) > MAX_SECTION_CHARS:
            raise ValueError('JSON pointer line exceeds rendered-unit cap')
        separator = 1 if current else 0
        if current and current_length + separator + len(line) > MAX_SECTION_CHARS:
            parts.append('\n'.join(current))
            current = []
            current_length = 0
            separator = 0
        current.append(line)
        current_length += separator + len(line)
    if current:
        parts.append('\n'.join(current))
    return parts


def parse_json_document_outcome(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> ExtractionOutcome:
    """Parse ordinary JSON into deterministic JSON-pointer record units.

    Object scalar siblings stay within their semantic record. Array records do
    not merge merely to meet a character floor. Every scalar continuation
    repeats its RFC-6901 pointer, and both input and rendered units are bounded.
    """
    del options
    try:
        with resolve_source_path(filepath).open('rb') as handle:
            if os.fstat(handle.fileno()).st_size > JSON_MAX_INPUT_BYTES:
                return ExtractionOutcome([], 'unsupported', 'json_input_too_large')
            raw = handle.read(JSON_MAX_INPUT_BYTES + 1)
    except OSError:
        return ExtractionOutcome([], 'unreadable', 'input_unreadable')
    if len(raw) > JSON_MAX_INPUT_BYTES:
        return ExtractionOutcome([], 'unsupported', 'json_input_too_large')
    content = raw.decode('utf-8', errors='replace')
    if not content.strip():
        return ExtractionOutcome([], 'empty', 'empty_input')
    try:
        document = json.loads(content)
    except (json.JSONDecodeError, UnicodeError, RecursionError):
        return ExtractionOutcome([], 'malformed', 'json_malformed', malformed_records=1)
    if not isinstance(document, dict | list):
        return ExtractionOutcome([], 'unsupported', 'json_scalar_root')
    if not document:
        return ExtractionOutcome([], 'empty', 'json_empty_document')

    rel = relpath(filepath, repo_root)
    chunks: list[ChunkDict] = []
    records_emitted = 0
    try:
        units = _json_semantic_units(document)
    except _JsonPointerTooLong:
        return ExtractionOutcome([], 'unsupported', 'json_pointer_too_long')
    for pointer, value, lines in units:
        parts = _pack_json_lines(lines)
        if not parts:
            continue
        record = value if isinstance(value, dict) else {}
        date = _jsonl_normalize_date(_jsonl_extract(record, _JSONL_DATE_KEYS))
        title = _jsonl_extract(record, _JSON_DOCUMENT_TITLE_KEYS) or Path(filepath).stem
        entry_type = _jsonl_extract(record, _JSONL_TYPE_KEYS)
        for index, rendered in enumerate(parts, start=1):
            section_path = f'json {pointer}'
            if len(parts) > 1:
                section_path += f' (part {index}/{len(parts)})'
            chunks.append(_to_chunk(
                source=source_name,
                source_path=rel,
                content=rendered,
                section_path=section_path,
                date=date,
                title=title,
                type=entry_type,
            ))
        records_emitted += 1
    if not chunks:
        return ExtractionOutcome([], 'empty', 'json_no_renderable_values')
    return ExtractionOutcome(
        chunks,
        'parsed',
        'chunks_emitted',
        records_seen=records_emitted,
        records_emitted=records_emitted,
    )


def parse_json_document(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> list[ChunkDict]:
    """Compatibility surface returning only emitted ordinary-JSON chunks."""
    return parse_json_document_outcome(
        filepath, source_name, options, repo_root,
    ).chunks


# ----------------------------------------------------------------------------
# plaintext_blocks — fixed-size + overlap blocks.
# ----------------------------------------------------------------------------

def parse_plaintext_blocks(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> list[ChunkDict]:
    """Plain-text file → fixed-size blocks with overlap.

    No markdown parsing, no semantic chunking. Reuses `_split_long_body`
    so the block envelope matches the rest of the pipeline:
    ~MAX_SECTION_CHARS chars / SECTION_SPLIT_OVERLAP_CHARS overlap,
    sentence-boundary-preferring at cuts.

    Semantic / embedding-similarity chunking is DELIBERATELY not the default
    here — the literature consistently shows fixed-size+overlap matching or
    beating semantic split in production RAG.

    Optional metadata from filename: YYYY-MM-DD prefix sets `date`; file
    stem becomes `title` (override with `title_from_filename = false`).
    """
    try:
        content = read_source_text(filepath)
    except OSError:
        return []
    if not content.strip():
        return []

    rel = relpath(filepath, repo_root)
    stem = Path(filepath).stem

    date_match = re.match(r'(\d{4}-\d{2}-\d{2})', stem)
    date = date_match.group(1) if date_match else None

    use_stem_title = bool(options.get('title_from_filename', True))
    title = stem if use_stem_title else None

    blocks = _split_long_body(content)
    chunks: list[ChunkDict] = []
    for i, block in enumerate(blocks):
        body = block.strip()
        if len(body) < 30:
            continue
        section_path = (
            f'block {i + 1}/{len(blocks)}' if len(blocks) > 1 else None
        )
        chunks.append(_to_chunk(
            source=source_name,
            source_path=rel,
            content=body,
            date=date,
            title=title,
            section_path=section_path,
        ))
    return chunks


# ----------------------------------------------------------------------------
# Convenience: collect chunks across a SourceConfig's files in one call.
# ----------------------------------------------------------------------------

def collect_for_source(
    source_config,
    repo_root: Path,
) -> list[ChunkDict]:
    """Apply the source's parser to every file the source resolves to.

    Used by the indexer to bridge SourceConfig → chunk list.
    """
    from daecore.parsers import get as get_parser
    parser = get_parser(source_config.parser)
    out: list[ChunkDict] = []
    for path in expand_paths(
        source_config.path,
        source_config.path_glob,
        source_config.glob,
        source_config.recursive,
        repo_root,
        exclude_globs=source_config.exclude_globs,
    ):
        out.extend(parser(path, source_config.name, source_config.parser_options, repo_root))
    return out
