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
  parse_plaintext_blocks  Fixed-size overlapping blocks (`.txt`).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from daecore.parsers import ChunkDict, expand_paths, relpath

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
        # Advance. If we cut exactly at an atomic's start, begin the next chunk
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

    with open(filepath, encoding='utf-8', errors='replace') as f:
        for line in f:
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

    with open(filepath, encoding='utf-8', errors='replace') as f:
        for line in f:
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
        content = Path(filepath).read_text(encoding='utf-8', errors='replace')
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
        content = Path(filepath).read_text(encoding='utf-8', errors='replace')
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


def parse_jsonl_records(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> list[ChunkDict]:
    """One chunk per JSONL record. Record fields → typed metadata.

    The embedder sees a flattened `key: value` text rendering of each record,
    NOT raw JSON, so similarity matches natural prose rather than JSON syntax.
    Nested objects flatten via dot-notation keys.

    Typed metadata extracted opportunistically (first non-None wins, see
    `_JSONL_*_KEYS` tuples).

    Malformed lines (non-JSON or non-object) are skipped. Records shorter
    than 30 chars of rendered text are dropped (matches the section parser
    floor).
    """
    chunks: list[ChunkDict] = []
    rel = relpath(filepath, repo_root)
    try:
        with open(filepath, encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
    except OSError:
        return []

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue

        rendered = '\n'.join(_render_jsonl_record(record))
        if len(rendered) < 30:
            continue

        date = _jsonl_normalize_date(_jsonl_extract(record, _JSONL_DATE_KEYS))
        title = _jsonl_extract(record, _JSONL_TITLE_KEYS)
        entry_type = _jsonl_extract(record, _JSONL_TYPE_KEYS)

        _append_sized_chunks(
            chunks,
            source=source_name,
            source_path=rel,
            content=rendered,
            section_path=f'record_{i + 1}',
            date=date,
            title=title,
            type=entry_type,
        )
    return chunks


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
        content = Path(filepath).read_text(encoding='utf-8', errors='replace')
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
