"""Markdown section geometry, title context and paragraph packing."""
from __future__ import annotations

import datetime
import re
import tomllib
from pathlib import Path
from typing import Any

import daecore.chunking.structural as structural
from daecore.chunking.structural import (
    TextPart,
    split_body_parts,
)
from daecore.chunking.structural import (
    atomic_at as _atomic_at,
)
from daecore.chunking.structural import (
    atomic_spans as _atomic_spans,
)
from daecore.documents._markdown import front_matter
from daecore.input_budget import bounded_parse, charge

from ._chunks import mark_split_group, to_chunk, written_date
from ._source import (
    ChunkDict,
    read_source_text,
    relpath,
)

# The space makes each heading level exact. H5/H6 remain inline once the
# hierarchical splitter reaches its H4 limit.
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
                and len(body) > structural.MAX_SECTION_CHARS
                and _headings_at_level(body, level + 1, _atomic_spans(body))):
            yield from _iter_section_leaves(body, level=level + 1, prefix=path)
        else:
            yield path, body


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
    block = front_matter(content)
    stripped = content[block.end():] if block else content
    if title:
        stripped = re.sub(
            rf'\A\s*# {re.escape(title)}[ \t]*\r?\n', '', stripped, count=1,
        )
    return stripped


class _Sections:
    """Emit section leaves with one consistent title, framing and packing policy.

    An explicit lead replaces the repeated title text while title metadata
    remains unchanged. With the paragraph and lead options, bodies pack
    paragraphs and may strip a document head already represented by that lead.
    """

    def __init__(self, *, source, source_path, title, date=None, lead=None,
                 paragraph_pack=False, strip_document_head=False):
        self.source, self.source_path = source, source_path
        self.title, self.date = title, date
        self.lead_text = lead if lead is not None else title
        self.paragraph_pack, self.strip_document_head = paragraph_pack, strip_document_head

    def _split(self, text, budget):
        return (_pack_paragraphs(text, budget) if self.paragraph_pack
                else split_body_parts(text, max_chars=budget))

    def _title_only(self, path, body):
        # Recover short payloads without adding a title-only row that the
        # former floor omitted. Previously emitted larger chunks stay exact.
        if len(body) >= 30 or path:
            return False
        title_only = re.fullmatch(r'# ([^\r\n]+)', body.strip())
        return bool(title_only and (
            self.title is None  # The caller explicitly disabled the H1 title.
            or (title_only.group(1) == self.title and self.lead_text
                and self.lead_text.startswith(self.title))
        ))

    def _framed_parts(self, path, body):
        prefix_parts = [self.lead_text] if self.lead_text else []
        prefix_parts.extend(path)
        prefix = '\n\n'.join(prefix_parts)
        join_cost = 2 if prefix else 0
        # Preserve the existing split when its final text fits. Only a proven
        # final-envelope overflow pays the smaller body budget.
        bodies = self._split(TextPart(body), structural.MAX_SECTION_CHARS)
        if not prefix or not any(len(prefix) + join_cost + len(part.text) > structural.MAX_SECTION_CHARS for part in bodies):
            return prefix_parts, bodies
        body_budget = structural.MAX_SECTION_CHARS - len(prefix) - join_cost
        if body_budget >= 64:
            return prefix_parts, self._split(TextPart(body), body_budget)
        # A pathological frame can consume the whole envelope. Split the
        # assembled text: repeating that frame in every part is impossible.
        return [], self._split(TextPart(f'{prefix}\n\n{body}', len(prefix) + 2), structural.MAX_SECTION_CHARS)

    def _append_leaf(self, chunks, path, body):
        prefix_parts, bodies = self._framed_parts(path, body)
        start = len(chunks)
        base = ' > '.join(path) if path else None
        for index, part in enumerate(bodies, start=1):
            text = '\n\n'.join([*prefix_parts, part.text])
            if len(text) > structural.MAX_SECTION_CHARS:
                raise AssertionError('section chunk exceeds final envelope')
            # Recall shows a file's frame once, not on every passage.
            header_length = len(text) - len(part.text) + part.header_length
            section_path = base
            if len(bodies) > 1:
                section_path = f'{base} (part {index}/{len(bodies)})' if base else f'part {index}/{len(bodies)}'
            chunks.append(to_chunk(
                source=self.source, source_path=self.source_path, content=text,
                date=self.date, title=self.title, section_path=section_path, header_length=header_length,
            ))
        mark_split_group(chunks, start)

    def _chunks(self, content):
        chunks: list[ChunkDict] = []
        for path, body in _iter_section_leaves(content):
            if body and not self._title_only(path, body):
                self._append_leaf(chunks, path, body)
        return chunks

    def build(self, content):
        original = content
        if self.strip_document_head:
            stripped = _strip_document_head(content, self.title)
            # When every stripped body is under 30 characters, keep the head:
            # its frontmatter facts stay indexed beside the recovered short
            # bodies, and this threshold excludes no payload.
            if any(len(body) >= 30 for _, body in _iter_section_leaves(stripped)):
                content = stripped
        chunks = self._chunks(content)
        if not chunks and self.strip_document_head:
            # Keep head recovery bounded even for a title with no section body.
            # The caller's whole-file fallback is the unbounded path.
            return self._chunks(original)
        return chunks


def _frontmatter_field(content: str, field_name: str) -> str | None:
    """One single-line scalar field from a LEADING frontmatter block, or None.

    Accepts YAML (`field: value`) and TOML (`field = "value"`) spellings and
    strips one layer of matching quotes. Never reads a `field:` line from body
    prose, never runs onto the next frontmatter line when the value is empty,
    and returns None for a YAML block scalar (`>`, `|`, with an optional
    chomping sign), whose text lives on the following lines.
    """
    block = front_matter(content)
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


def _frontmatter_date(content: str, field_name: str) -> str | None:
    """A date field of the LEADING frontmatter block, whole, or None.

    A TOML (`+++`) block is read by TOML's own rules, so a `date:` line inside
    one of its strings is text and a bare date or time counts. A YAML (`---`)
    block's top-level line gives the value after one optional quote, up to the
    next quote, so a trailing comment does not hide it. The whole value is kept
    so a timestamp reaches UTC before its day is taken.
    """
    block = front_matter(content)
    if not block:
        return None
    if block.group(1) == '+++':
        try:
            value = tomllib.loads(block.group(2)).get(field_name)
        except tomllib.TOMLDecodeError:
            return None
        if isinstance(value, datetime.date):
            value = value.isoformat()
        return value if isinstance(value, str) and re.match(r'\d{4}-\d{2}-\d{2}', value) else None
    stated = re.search(rf'^{re.escape(field_name)}[ \t]*[:=][ \t]*["\']?(\d{{4}}-\d{{2}}-\d{{2}}[^"\'\n]*)',
                       block.group(2), re.M)
    return stated.group(1) if stated else None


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
    paragraph. A source's parser options set them.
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

    return _Sections(
        source=source_name,
        source_path=relpath(filepath, repo_root),
        title=title,
        **_section_chunk_options(content, title, options),
    ).build(content)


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

    stated = _frontmatter_date(content, date_field)
    named = re.match(r'(\d{4}-\d{2}-\d{2})', Path(filepath).stem) if date_from_filename and not stated else None
    date = written_date(stated or (named.group(1) if named else None))

    return _Sections(
        source=source_name,
        source_path=relpath(filepath, repo_root),
        title=title,
        date=date,
        **_section_chunk_options(content, title, options),
    ).build(content)
