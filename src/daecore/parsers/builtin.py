"""Built-in markdown parsers.

Each handles a specific markdown shape; pick via daecore.toml `parser = "..."`:

  bullet_lessons    `- TYPE (date): body` bullets, configurable label set.
  bullet_errors     `## YYYY-MM-DD - Title` + `- **Label:**` bullets. Auto-
                    reconstitutes sibling bullets at retrieval time when
                    `reconstitute = true` on the source.
  markdown_section  Generic `## H2` chunker. Plain-markdown default.
  markdown_h1_h2    H1 doc-title + H2 section chunker. ADR-style with optional
                    YAML frontmatter handling.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from daecore.parsers import ChunkDict, expand_paths, register, relpath

# ----------------------------------------------------------------------------
# Helpers shared by parsers
# ----------------------------------------------------------------------------

# Cap each section chunk so embedders with a 512-token window don't silently
# truncate. ~6000 chars ≈ 1500 tokens; the rest is content the embedder
# would have dropped anyway.
MAX_SECTION_CHARS = 6000

# When a single section exceeds MAX_SECTION_CHARS we split with a small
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


def _split_h2_sections(content: str):
    """Yield (heading, body) tuples for each `## H2` section.

    Pre-H2 preamble (frontmatter, intro paragraphs) yielded as
    ('', preamble) so it isn't dropped. If no H2 heading exists, yields a
    single ('', content) pair.
    """
    matches = list(re.finditer(r'^## (.+)$', content, re.M))
    if not matches:
        yield '', content
        return
    if matches[0].start() > 0:
        preamble = content[:matches[0].start()].strip()
        if preamble:
            yield '', preamble
    for i, m in enumerate(matches):
        heading = m.group(1).strip()
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        body = content[body_start:body_end].strip()
        yield heading, body


def _split_long_body(body: str) -> list[str]:
    """Split body into ≤MAX_SECTION_CHARS windows with overlap.

    Prefers a sentence boundary near the cut so the split text stays
    readable; returns a single-element list when the body fits.
    """
    if len(body) <= MAX_SECTION_CHARS:
        return [body]
    parts: list[str] = []
    pos = 0
    while pos < len(body):
        end = min(pos + MAX_SECTION_CHARS, len(body))
        if end < len(body):
            # Look back up to 500 chars for a sentence boundary; fall back
            # to a paragraph boundary; then the hard cut.
            for needle in ('. ', '\n\n', '\n'):
                cut = body.rfind(needle, max(pos, end - 500), end)
                if cut > pos:
                    end = cut + len(needle)
                    break
        parts.append(body[pos:end].strip())
        if end >= len(body):
            break
        pos = max(end - SECTION_SPLIT_OVERLAP_CHARS, pos + 1)
    return [p for p in parts if p]


def _build_section_chunks(
    *,
    content: str,
    source: str,
    source_path: str,
    title: str | None,
    date: str | None = None,
) -> list[ChunkDict]:
    chunks: list[ChunkDict] = []
    for heading, body in _split_h2_sections(content):
        if not body or len(body) < 30:
            continue
        bodies = _split_long_body(body)
        for part_idx, body_part in enumerate(bodies):
            text_parts: list[str] = []
            if title:
                text_parts.append(title)
            if heading:
                text_parts.append(f"## {heading}")
            text_parts.append(body_part)
            text = '\n\n'.join(text_parts)
            if heading:
                section_path = (
                    f"## {heading} (part {part_idx + 1}/{len(bodies)})"
                    if len(bodies) > 1 else f"## {heading}"
                )
            else:
                section_path = (
                    f"part {part_idx + 1}/{len(bodies)}" if len(bodies) > 1 else None
                )
            chunks.append(_to_chunk(
                source=source,
                source_path=source_path,
                content=text,
                date=date,
                title=title,
                section_path=section_path,
            ))
    return chunks


# ----------------------------------------------------------------------------
# bullet_lessons — `- TYPE (date): body` bullets
# ----------------------------------------------------------------------------

DEFAULT_LESSON_LABELS = ("TRAP", "PATTERN", "REVIEW_PATTERN")


def _bullet_date_re(labels: tuple[str, ...]):
    pattern = '|'.join(re.escape(label) for label in labels)
    return re.compile(rf'^- (?:{pattern})\s*\((\d{{4}}-\d{{2}}-\d{{2}})\)')


def _label_re(labels: tuple[str, ...]):
    pattern = '|'.join(re.escape(label) for label in labels)
    return re.compile(rf'^- ({pattern})')


@register("dated_entries", "bullet_lessons")
def parse_bullet_lessons(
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
                chunks.append(_to_chunk(
                    source=source_name,
                    source_path=rel,
                    content=line[2:],
                    date=bullet_date,
                    type=entry_type,
                ))
    return chunks


# ----------------------------------------------------------------------------
# bullet_errors — `## YYYY-MM-DD - Title` + `- **Label:**` bullets
# ----------------------------------------------------------------------------

@register("dated_incidents", "bullet_errors")
def parse_bullet_errors(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> list[ChunkDict]:
    """One chunk per `- **Label:**` bullet inside each `## YYYY-MM-DD - Title` section.

    Bullet-level chunking gives each Issue/Fix/Verification its own focused
    semantic unit, prepends the entry title for context, and keeps a `:: Label`
    suffix on `section_path` so all bullets of one entry stay grouped under
    a stable URL prefix.
    """
    chunks: list[ChunkDict] = []
    current_date: str | None = None
    current_title: str | None = None
    rel = relpath(filepath, repo_root)

    bullet_re = re.compile(r'^- \*\*([^*]+):\*\*\s*(.*)$')

    with open(filepath, encoding='utf-8', errors='replace') as f:
        for line in f:
            stripped = line.strip()
            header_match = re.match(
                r'^## (\d{4}-\d{2}-\d{2})\s*[-–—]\s*(.*)', stripped
            )
            if header_match:
                current_date = header_match.group(1)
                current_title = header_match.group(2).strip()
                continue
            if not current_date:
                continue
            bullet_match = bullet_re.match(stripped)
            if not bullet_match:
                continue
            label = bullet_match.group(1).strip()
            body = bullet_match.group(2).strip()
            if not body:
                continue
            content = f"{current_title}\n**{label}:** {body}"
            chunks.append(_to_chunk(
                source=source_name,
                source_path=rel,
                content=content,
                date=current_date,
                title=current_title,
                section_path=f'## {current_date} — {current_title} :: {label}',
            ))
    return chunks


# ----------------------------------------------------------------------------
# markdown_section — H2 chunker, no doc-title prefix
# ----------------------------------------------------------------------------

@register("sections", "markdown_section")
def parse_markdown_section(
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

    title: str | None = None
    if use_h1_title:
        h1 = re.search(r'^# (.+)$', content, re.M)
        title = h1.group(1).strip() if h1 else Path(filepath).stem

    return _build_section_chunks(
        content=content,
        source=source_name,
        source_path=relpath(filepath, repo_root),
        title=title,
    )


# ----------------------------------------------------------------------------
# markdown_h1_h2 — title + section + optional YAML frontmatter
# ----------------------------------------------------------------------------

@register("titled_sections", "markdown_h1_h2")
def parse_markdown_h1_h2(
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

    title_match = re.search(
        rf'^{re.escape(title_field)}:\s*["\']?(.+?)["\']?\s*$', content, re.M
    )
    if title_match:
        title = title_match.group(1).strip()
    else:
        h1 = re.search(r'^# (.+)$', content, re.M)
        title = h1.group(1).strip() if h1 else Path(filepath).stem

    date_match = re.search(
        rf'^{re.escape(date_field)}:\s*(\d{{4}}-\d{{2}}-\d{{2}})', content, re.M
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
# jsonl_records — one chunk per JSONL record (P2 deliverable, 2026-05-13)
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


@register('jsonl_records')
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

        chunks.append(_to_chunk(
            source=source_name,
            source_path=rel,
            content=rendered,
            date=date,
            title=title,
            type=entry_type,
            section_path=f'record_{i + 1}',
        ))
    return chunks


# ----------------------------------------------------------------------------
# plaintext_blocks — fixed-size + overlap blocks (P3 deliverable, 2026-05-13)
# ----------------------------------------------------------------------------

@register('plaintext_blocks')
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
    beating semantic split in production RAG (see plan doc P5 lever notes).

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
