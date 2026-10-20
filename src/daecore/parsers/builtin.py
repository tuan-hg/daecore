"""Per-shape markdown extractors.

These are the regex extractors the single `auto` dispatcher
(`parsers/auto.py`) routes to once it has detected a file's shape. They are
NOT selectable parsers — `auto` is the only parser key an authority source
names; it detects the shape per file and calls the matching extractor here:

  parse_dated_entries          `- TYPE (date): body` bullets, configurable label set.
  parse_dated_incidents        `## YYYY-MM-DD - Title` + `- **Label:**` bullets.
  parse_sections               Generic `## H2` chunker. Plain-markdown default / safe
                               superset for low-confidence detections.
  parse_titled_sections        H1/frontmatter doc-title + H2 section chunker. ADR-style
                               with optional YAML frontmatter handling.
  parse_jsonl_records_outcome  One chunk per JSONL record (`.jsonl`/`.ndjson`).
  parse_csv_records_outcome    Strict header-aware CSV row groups (`.csv`).
  parse_json_document_outcome  JSON-pointer document/record units (`.json`).
  parse_plaintext_blocks       Fixed-size overlapping blocks (`.txt`).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections import deque
from pathlib import Path
from typing import Any

from daecore.chunking.structural import (
    MAX_SECTION_CHARS,
    TextPart,
    split_body_parts,
)
from daecore.chunking.structural import (
    atomic_at as _atomic_at,
)
from daecore.chunking.structural import (
    atomic_spans as _atomic_spans,
)
from daecore.chunking.structural import (
    split_labeled_value as _split_labeled_value,
)
from daecore.chunking.structural import (
    split_long_body as _split_long_body,
)
from daecore.chunking.structural import (
    split_plain_value as _split_plain_value,
)
from daecore.file_read import open_checked_regular
from daecore.input_budget import JSON_MAX_INPUT_BYTES, admit_json, bounded_parse, charge
from daecore.json_records import iter_json_record_fields
from daecore.parsers import (
    ChunkDict,
    ExtractionOutcome,
    open_source_text,
    read_source_text,
    relpath,
    resolve_source_path,
)
from daecore.time_utils import leading_instant

# ----------------------------------------------------------------------------
# Helpers shared by parsers
# ----------------------------------------------------------------------------


def _to_chunk(*, source: str, source_path: str, content: str, **extra) -> ChunkDict:
    # Metadata strings (notably the file title) are shared references here.
    # Their repeated serialization counts toward output, not retained copies.
    charge(allocation=1024 + len(content) * 4, objects=1)
    output_bytes = len(content.encode('utf-8'))
    for value in extra.values():
        if isinstance(value, str):
            output_bytes += len(value.encode('utf-8'))
    charge(output=output_bytes)
    out: ChunkDict = {
        "source": source,
        "source_path": source_path,
        "content": content,
    }
    out.update({k: v for k, v in extra.items() if v is not None})
    return out


def _mark_split_group(chunks: list[ChunkDict], start: int) -> None:
    """Bind generated fragments to their record and complete classifier input.

    The identity covers each fragment's section path and text, never its
    position, so an edit elsewhere in the file keeps this record's stamp.
    Identical repeated records share one identity and one classification.
    """
    if len(chunks) - start < 2:
        return
    digest = hashlib.sha256()
    for index in range(start, len(chunks)):
        for field in (chunks[index].get('section_path') or '', chunks[index]['content']):
            text = field.encode('utf-8')
            digest.update(len(text).to_bytes(8, 'big'))
            digest.update(text)
    group = digest.hexdigest()
    for index in range(start, len(chunks)):
        charge(allocation=256, output=len(group), objects=1)
        chunks[index]['metadata'] = {**(chunks[index].get('metadata') or {}), 'classification_group': group}


# ATX heading matchers per level (## = 2 … ###### = 6). The trailing space makes
# each level exact: `^## ` never matches `### ` (whose third char is `#`, not a
# space). Recurse the section split no deeper than H4 — below that, fragmentation
# outweighs the breadcrumb gain and H5/H6 stay inline in their parent chunk.
_HEADING_RES = {lvl: re.compile(rf'^{"#" * lvl} (.+)$', re.M) for lvl in range(2, 7)}
_MAX_HEADING_SPLIT_LEVEL = 4


def _headings_at_level(content: str, level: int, spans):
    """Real ATX headings at `level`, skipping any inside an atomic span (a fake
    heading in a fenced example or a table cell is not a section boundary)."""
    matches = []
    for match in _HEADING_RES[level].finditer(content):
        charge(allocation=256, objects=1, work=1)
        if _atomic_at(match.start(), spans) is None:
            matches.append(match)
    return matches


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


def _append_sized_chunks(
    chunks: list[ChunkDict], *, source: str, source_path: str, content: str,
    section_path: str | None = None,
    header_length: int = 0,
    **extra,
) -> None:
    """Append `content` as one chunk, or several cap-sized parts (with a
    `(part N/M)` suffix on section_path) when it exceeds MAX_SECTION_CHARS.

    Bullet- and record-shaped extractors emit one chunk per entry; without this,
    an oversized bullet or record becomes a single chunk that silently truncates
    at the embedder's window. Mirrors the section chunker's `(part N/M)` scheme.
    ``header_length`` follows the splitter's exact cuts, including partial frames.
    """
    if len(content) <= MAX_SECTION_CHARS:
        chunks.append(_to_chunk(
            source=source, source_path=source_path, content=content,
            section_path=section_path, header_length=header_length, **extra))
        return
    parts = split_body_parts(TextPart(content, header_length))
    start = len(chunks)
    for idx, part in enumerate(parts):
        if len(parts) > 1:
            sp = (
                f'{section_path} (part {idx + 1}/{len(parts)})'
                if section_path
                else f'part {idx + 1}/{len(parts)}'
            )
        else:
            sp = section_path
        if len(part.text) > MAX_SECTION_CHARS:
            raise AssertionError('sized chunk exceeds final envelope')
        chunks.append(_to_chunk(
            source=source, source_path=source_path, content=part.text,
            section_path=sp,
            header_length=part.header_length,
            **extra))
    _mark_split_group(chunks, start)


_PARAGRAPH_BREAK_RE = re.compile(r'\r?\n[ \t]*\r?\n')


def _paragraphs(part: TextPart) -> list[TextPart]:
    """Whole paragraphs of ``body``: the text between blank lines, where a
    blank line inside a fenced block or a table belongs to that block and is
    no boundary. Leading indentation survives, so an indented code paragraph
    is still code when it opens a part."""
    body = part.text
    spans = _atomic_spans(body)
    units: list[TextPart] = []
    start = 0
    for match in _PARAGRAPH_BREAK_RE.finditer(body):
        # The break's last newline sits inside a fence for a blank line within
        # the block and outside it for the blank line after the closing line.
        if _atomic_at(match.end() - 1, spans) is not None:
            continue
        units.append(part.slice(start, match.start()))
        start = match.end()
    units.append(part.slice(start))
    return [unit.stripped('\r\n') for unit in units if unit.text.strip()]


def _pack_paragraphs(body: TextPart, max_chars: int) -> list[TextPart]:
    """Pack whole paragraphs into ≤max_chars parts; never start one mid-word.

    The windowed splitter cuts at a sentence boundary but starts its next
    window an overlap earlier, so continuation parts of prose begin at an
    arbitrary character. Memory files are read back as evidence excerpts, so
    each part must begin at a paragraph. A fenced block or table is one
    paragraph however many blank lines it holds. Only a single paragraph
    longer than the budget goes through the structural splitter, which frames
    an oversized block in every part and is the one place a mid-sentence
    start can remain.
    """
    if len(body.text) <= max_chars:
        return [body]
    parts: list[TextPart] = []
    current: list[TextPart] = []
    current_len = 0
    for paragraph in _paragraphs(body):
        pieces = (
            [paragraph]
            if len(paragraph.text) <= max_chars
            else split_body_parts(paragraph, max_chars=max_chars)
        )
        for piece in pieces:
            join_cost = 2 if current else 0
            if current and current_len + join_cost + len(piece.text) > max_chars:
                parts.append(TextPart.join(current, '\n\n'))
                current, current_len = [], 0
                join_cost = 0
            current.append(piece)
            current_len += join_cost + len(piece.text)
    if current:
        parts.append(TextPart.join(current, '\n\n'))
    return parts


def _strip_document_head(content: str, title: str | None) -> str:
    """Drop a leading frontmatter block and a first `# H1` equal to the title.

    Used only when every chunk already opens with an explicit lead built from
    that head: repeating the frontmatter and the title line inside the first
    chunk's body would index the same words twice.
    """
    stripped = _FRONTMATTER_BLOCK.sub('', content, count=1)
    if title:
        stripped = re.sub(
            rf'\A\s*# {re.escape(title)}[ \t]*\r?\n', '', stripped, count=1,
        )
    return stripped


def _build_section_chunks(
    *,
    content: str,
    source: str,
    source_path: str,
    title: str | None,
    date: str | None = None,
    lead: str | None = None,
    paragraph_pack: bool = False,
    strip_document_head: bool = False,
) -> list[ChunkDict]:
    """Section-leaf chunks, each led by the document title or an explicit lead.

    ``lead`` replaces the title as the text every chunk opens with (the title
    itself stays the chunk's ``title`` metadata); ``paragraph_pack`` packs an
    oversized section body by paragraphs instead of overlapping windows;
    ``strip_document_head`` removes the leading frontmatter and title line
    from the body the lead already summarizes.
    """
    chunks: list[ChunkDict] = []
    lead_text = lead if lead is not None else title
    original = content
    if strip_document_head:
        stripped = _strip_document_head(content, title)
        # Native imports formerly retried the original text when every stripped
        # body was below 30 characters. Keep that already-indexed head (which may
        # contain facts absent from the lead) while recovering the short bodies.
        # This threshold preserves that fallback; it never excludes a payload.
        if any(len(body) >= 30 for _, body in _iter_section_leaves(stripped)):
            content = stripped

    def _split(text: TextPart, budget: int) -> list[TextPart]:
        if paragraph_pack:
            return _pack_paragraphs(text, budget)
        return split_body_parts(text, max_chars=budget)

    for path, body in _iter_section_leaves(content):
        if not body:
            continue
        # Recover short payloads without introducing a title-only row that
        # the former floor omitted. Preserve previously emitted larger chunks'
        # bytes; adding a chunk can still change the source's projected identity.
        if len(body) < 30 and not path:
            title_only = re.fullmatch(r'# ([^\r\n]+)', body.strip())
            if title_only and (
                title is None  # The caller explicitly disabled the H1 title.
                or (title_only.group(1) == title and lead_text
                    and lead_text.startswith(title))
            ):
                continue
        prefix_parts: list[str] = []
        if lead_text:
            prefix_parts.append(lead_text)
        prefix_parts.extend(path)
        prefix = '\n\n'.join(prefix_parts)
        join_cost = 2 if prefix else 0

        # Preserve the existing split exactly when its final emitted text fits.
        # Only a proven final-envelope overflow pays the smaller body budget.
        bodies = _split(TextPart(body), MAX_SECTION_CHARS)
        if prefix and any(
            len(prefix) + join_cost + len(part.text) > MAX_SECTION_CHARS
            for part in bodies
        ):
            body_budget = MAX_SECTION_CHARS - len(prefix) - join_cost
            if body_budget >= 64:
                bodies = _split(TextPart(body), body_budget)
            else:
                # A pathological title/breadcrumb can consume the whole
                # envelope. Segment the assembled text rather than emitting an
                # over-budget chunk; repeating that frame would be impossible.
                bodies = _split(TextPart(f'{prefix}\n\n{body}', len(prefix) + 2), MAX_SECTION_CHARS)
                prefix = ''
                prefix_parts = []
        start = len(chunks)
        for part_idx, body_part in enumerate(bodies):
            text_parts = list(prefix_parts)
            text_parts.append(body_part.text)
            text = '\n\n'.join(text_parts)
            if len(text) > MAX_SECTION_CHARS:
                raise AssertionError('section chunk exceeds final envelope')
            # The frame is the title or lead and heading lines joined ahead of
            # the body; recall shows a file's frame once, not on every passage.
            header_length = len(text) - len(body_part.text) + body_part.header_length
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
                header_length=header_length,
            ))
        _mark_split_group(chunks, start)
    if not chunks and strip_document_head:
        # Stripping the head left no section body. Rebuild from
        # the unstripped text so the parser still bounds the output: the
        # caller's whole-file fallback is the one unbounded path, and a
        # pathological title must be segmented here, not stored raw there.
        return _build_section_chunks(
            content=original,
            source=source,
            source_path=source_path,
            title=title,
            date=date,
            lead=lead,
            paragraph_pack=paragraph_pack,
            strip_document_head=False,
        )
    return chunks


# A leading frontmatter block: YAML (`---`) or TOML (`+++`) fenced at the very
# top of the file. The closing fence must match the opening (backreference).
_FRONTMATTER_BLOCK = re.compile(r'\A(---|\+\+\+)[ \t]*\r?\n(.*?)\r?\n\1[ \t]*\r?\n', re.DOTALL)


def _frontmatter_field(content: str, field_name: str) -> str | None:
    """One single-line scalar field from a LEADING frontmatter block, or None.

    Accepts YAML (`field: value`) and TOML (`field = "value"`) spellings and
    strips one layer of matching quotes. Never reads a `field:` line from body
    prose, never runs onto the next frontmatter line when the value is empty,
    and returns None for a YAML block scalar (`>`, `|`, with an optional
    chomping sign), whose text lives on the following lines.
    """
    block = _FRONTMATTER_BLOCK.match(content)
    if not block:
        return None
    fm = re.search(
        rf'^{re.escape(field_name)}[ \t]*[:=][ \t]*(.*)$',
        block.group(2), re.M,
    )
    if not fm:
        return None
    value = fm.group(1).strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
        value = value[1:-1].strip()
    if not value or value.rstrip('+-') in ('>', '|'):
        return None
    return value


def _resolve_title(content: str, filepath: Path, *, title_field: str = "title") -> str | None:
    """Doc-title precedence shared by both section extractors:
    a `<title_field>` in a LEADING frontmatter block > first `# H1` > filename stem.

    The title is read only from a top-of-file frontmatter block (YAML `---` or
    TOML `+++`, accepting `title:` or `title =`), never a `title:` line buried
    in body prose or a code fence. Both extractors call this, so a dual-title
    file resolves to one consistent title regardless of which shape the detector
    picks — the divergence is removed at the extractor, not in the detector.
    """
    from_frontmatter = _frontmatter_field(content, title_field)
    if from_frontmatter:
        return from_frontmatter
    h1 = re.search(r'^# (.+)$', content, re.M)
    return h1.group(1).strip() if h1 else Path(filepath).stem


def _section_chunk_options(
    content: str, title: str | None, options: dict[str, Any],
) -> dict[str, Any]:
    """Resolve the optional lead and packing mode both section extractors share.

    `lead_field` names a frontmatter field whose value follows the title in
    every chunk's opening line; `chunking: paragraph` packs oversized bodies by
    paragraph. Native memory imports set both so each mirrored chunk opens with
    the file's own one-line description and starts at a paragraph.
    """
    lead = title
    lead_field = options.get('lead_field')
    if lead_field and title:
        description = _frontmatter_field(content, str(lead_field))
        if description and description != title:
            lead = f'{title} — {description}'
    return {
        'lead': lead,
        'paragraph_pack': options.get('chunking') == 'paragraph',
        # The lead carries the head, so the body must not repeat it.
        'strip_document_head': bool(lead_field),
    }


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
        content = read_source_text(filepath)
        line_count = 1 + sum(content.count(char) for char in '\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029')
        charge(allocation=len(content) * 4 + line_count * 96, objects=line_count, work=len(content))
        lines = content.splitlines()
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
        content = read_source_text(filepath)
        line_count = 1 + sum(content.count(char) for char in '\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029')
        charge(allocation=len(content) * 4 + line_count * 96, objects=line_count, work=len(content))
        lines = content.splitlines()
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
            header_length = len(current_title) + 1
        else:
            content = f"**{label}:** {body}"
            section_path = f'## {date_label} :: {label}'
            header_length = 0
        _append_sized_chunks(
            chunks,
            source=source_name,
            source_path=rel,
            content=content,
            section_path=section_path,
            header_length=header_length,
            date=current_date,
            title=current_title,
        )
    return chunks


# ----------------------------------------------------------------------------
# sections — H2 chunker, no doc-title prefix
# ----------------------------------------------------------------------------

@bounded_parse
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
        **_section_chunk_options(content, title, options),
    )


# ----------------------------------------------------------------------------
# titled_sections — title + section + optional YAML frontmatter
# ----------------------------------------------------------------------------

@bounded_parse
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
    # The whole value is kept so a timestamp reaches UTC before its day is taken.
    date_match = re.search(
        rf'^{re.escape(date_field)}\s*[:=]\s*["\']?(\d{{4}}-\d{{2}}-\d{{2}}[^"\'\n]*)',
        content, re.M,
    )
    if not date_match and date_from_filename:
        date_match = re.match(r'(\d{4}-\d{2}-\d{2})', Path(filepath).stem)
    date = _written_date(date_match.group(1)) if date_match else None

    return _build_section_chunks(
        content=content,
        source=source_name,
        source_path=relpath(filepath, repo_root),
        title=title,
        date=date,
        **_section_chunk_options(content, title, options),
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


def _jsonl_extract(record: dict, keys: tuple[str, ...]) -> str | None:
    """First non-None value in `record` whose key is in `keys`, stringified."""
    for k in keys:
        v = record.get(k)
        if v is not None:
            return v if isinstance(v, str) else str(v)
    return None


def _written_date(raw: str | None) -> str | None:
    """A passage's written time: the UTC instant of a timestamp that names its
    offset, else the value's leading YYYY-MM-DD.

    Returns None on unparseable input; the field is optional.
    """
    if not raw or not isinstance(raw, str):
        return None
    instant = leading_instant(raw)
    if instant is not None:
        return instant
    if len(raw) >= 10 and raw[4] == '-' and raw[7] == '-':
        return raw[:10]
    return None


def _render_oversized_jsonl_record(
    lines: list[str],
    record_number: int,
) -> list[str]:
    """Bound one record while repeating record and field identity."""
    prefix = f'record: {record_number}\n'
    payload_budget = MAX_SECTION_CHARS - len(prefix) - 96
    if payload_budget < 1:
        return []

    units: list[str] = []
    for field_number, line in enumerate(lines, start=1):
        if len(line) <= payload_budget:
            units.append(line)
            continue
        key, separator, value = line.partition(': ')
        if not separator:
            key = f'line {field_number}'
            value = line
        local_label = f'field {key}'
        value_budget = payload_budget - len(key) - len(local_label) - 16
        if value_budget < 1:
            units.extend(
                _split_labeled_value(line, payload_budget, f'field {field_number}')
            )
            continue
        parts = _split_plain_value(value, value_budget)
        units.extend(
            f'{local_label} segment {index}/{len(parts)}\n{key}: {part}'
            for index, part in enumerate(parts, start=1)
        )

    groups: list[list[str]] = []
    current: list[str] = []
    current_length = 0
    for unit in units:
        separator = 1 if current else 0
        if current and current_length + separator + len(unit) > payload_budget:
            groups.append(current)
            current = []
            current_length = 0
            separator = 0
        current.append(unit)
        current_length += separator + len(unit)
    if current:
        groups.append(current)

    rendered: list[str] = []
    total = len(groups)
    for index, group in enumerate(groups, start=1):
        content = prefix + f'segment: {index}/{total}\n' + '\n'.join(group)
        if len(content) > MAX_SECTION_CHARS:
            raise AssertionError('JSONL continuation exceeds final envelope')
        rendered.append(content)
    return rendered


@bounded_parse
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
                admit_json(stripped)
                try:
                    record = json.loads(stripped)
                except (ValueError, RecursionError):
                    malformed_records += 1
                    continue
                if not isinstance(record, dict):
                    skipped_records += 1
                    continue

                rendered_lines = list(iter_json_record_fields(record))
                rendered = '\n'.join(rendered_lines)
                if not rendered.strip():
                    skipped_records += 1
                    continue

                date = _written_date(_jsonl_extract(record, _JSONL_DATE_KEYS))
                title = _jsonl_extract(record, _JSONL_TITLE_KEYS)
                entry_type = _jsonl_extract(record, _JSONL_TYPE_KEYS)

                if len(rendered) <= MAX_SECTION_CHARS:
                    chunks.append(_to_chunk(
                        source=source_name,
                        source_path=rel,
                        content=rendered,
                        section_path=f'record_{line_number}',
                        date=date,
                        title=title,
                        type=entry_type,
                    ))
                else:
                    continuations = _render_oversized_jsonl_record(
                        rendered_lines,
                        line_number,
                    )
                    if not continuations:
                        skipped_records += 1
                        continue
                    for index, content in enumerate(continuations, start=1):
                        chunks.append(_to_chunk(
                            source=source_name,
                            source_path=rel,
                            content=content,
                            section_path=(
                                f'record_{line_number} '
                                f'(segment {index}/{len(continuations)})'
                            ),
                            date=date,
                            title=title,
                            type=entry_type,
                        ))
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



# ----------------------------------------------------------------------------
# csv_records — strict header-aware groups of tabular rows.
# ----------------------------------------------------------------------------

_CSV_DEFAULT_ROWS_PER_CHUNK = 25
_CSV_MAX_ROWS_PER_CHUNK = 1_000
_CSV_MAX_COLUMNS = 128


def _csv_input_lines(lines):
    """Reserve worst-case cell storage before the standard CSV parser runs.

    Quotes can reduce the number of fields, so counting every comma is a
    conservative bound. Line storage is charged by open_source_text; only
    field-object/list overhead remains. csv.reader owns all quoting rules.
    """
    for line in lines:
        charge(allocation=(line.count(',') + 1) * 96)
        yield line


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


def _render_oversized_csv_row(
    header: list[str],
    row: list[str],
    row_number: int,
) -> list[str]:
    """Bound a giant row while repeating its record and header identity."""
    prefix = f'row: {row_number}\ncolumns: {", ".join(header)}\n'
    payload_budget = MAX_SECTION_CHARS - len(prefix) - 96
    if payload_budget < 1:
        return []

    units: list[str] = []
    for column, raw_value in zip(header, row, strict=True):
        value = raw_value.strip()
        line = f'{column}: {value}'
        if len(line) <= payload_budget:
            units.append(line)
            continue
        local_label = f'field {column}'
        value_budget = payload_budget - len(column) - len(local_label) - 16
        if value_budget < 1:
            return []
        parts = _split_plain_value(value, value_budget)
        for index, part in enumerate(parts, start=1):
            units.append(
                f'{local_label} segment {index}/{len(parts)}\n'
                f'{column}: {part}'
            )

    groups: list[list[str]] = []
    current: list[str] = []
    current_length = 0
    for unit in units:
        separator = 1 if current else 0
        if current and current_length + separator + len(unit) > payload_budget:
            groups.append(current)
            current = []
            current_length = 0
            separator = 0
        current.append(unit)
        current_length += separator + len(unit)
    if current:
        groups.append(current)

    rendered: list[str] = []
    total = len(groups)
    for index, group in enumerate(groups, start=1):
        content = prefix + f'segment: {index}/{total}\n' + '\n'.join(group)
        if len(content) > MAX_SECTION_CHARS:
            raise AssertionError('CSV continuation exceeds final envelope')
        rendered.append(content)
    return rendered


@bounded_parse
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
            reader = csv.reader(_csv_input_lines(handle), strict=True)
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
                            f'row_{row_number} (segment {index}/{len(continuations)})'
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



# ----------------------------------------------------------------------------
# json_document — ordinary JSON as deterministic JSON-pointer units.
# ----------------------------------------------------------------------------

def _json_pointer_token(value: object) -> str:
    return str(value).replace('~', '~0').replace('/', '~1')


class _JsonPointerTooLong(ValueError):
    pass


def _json_child_pointer(pointer: str, token: object) -> str:
    charge(allocation=256 + (len(pointer) + len(str(token)) * 2 + 1) * 4, objects=1)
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
    count = (len(rendered) + value_budget - 1) // value_budget
    charge(allocation=4 * (len(rendered) + count * (len(prefix) + 96)), objects=count)
    parts = _split_plain_value(rendered, value_budget)
    return [
        prefix + part + f'\nsegment: {index}/{len(parts)}'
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


@bounded_parse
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
        with open_checked_regular(resolve_source_path(filepath)) as fd:
            size = os.fstat(fd).st_size
            if size > JSON_MAX_INPUT_BYTES:
                return ExtractionOutcome([], 'unsupported', 'json_input_too_large')
            charge(allocation=size * 12)
            with os.fdopen(os.dup(fd), 'rb') as handle:
                raw = handle.read(size + 1)
    except OSError:
        return ExtractionOutcome([], 'unreadable', 'input_unreadable')
    if len(raw) > JSON_MAX_INPUT_BYTES:
        return ExtractionOutcome([], 'unsupported', 'json_input_too_large')
    content = raw.decode('utf-8', errors='replace')
    if not content.strip():
        return ExtractionOutcome([], 'empty', 'empty_input')
    admit_json(content)
    try:
        document = json.loads(content)
    except (ValueError, UnicodeError, RecursionError):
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
        date = _written_date(_jsonl_extract(record, _JSONL_DATE_KEYS))
        title = _jsonl_extract(record, _JSON_DOCUMENT_TITLE_KEYS) or Path(filepath).stem
        entry_type = _jsonl_extract(record, _JSONL_TYPE_KEYS)
        start = len(chunks)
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
        _mark_split_group(chunks, start)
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



# ----------------------------------------------------------------------------
# plaintext_blocks — fixed-size + overlap blocks.
# ----------------------------------------------------------------------------

@bounded_parse
def parse_plaintext_blocks(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> list[ChunkDict]:
    """Plain-text file → fixed-size blocks with overlap.

    No markdown parsing, no semantic chunking. Reuses `_split_long_body`
    so the block envelope matches the rest of the pipeline:
    ~MAX_SECTION_CHARS chars with the shared structural overlap,
    sentence-boundary-preferring at cuts.

    Boundaries are deterministic. Model-based semantic splitting would add
    inference solely to choose cuts; structural splitting and exact token
    sizing are sufficient for this contract. This is a cost and complexity
    choice, not a claim of measured superiority over semantic splitting.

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
        body = (
            block
            if re.match(r'^line \d+ segment \d+/\d+\n', block)
            else block.strip()
        )
        if not body:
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
