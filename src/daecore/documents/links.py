"""Written links: where a text says it points, found exactly as it was written.

A link exists only because something was written. The forms counted here are
found outside fenced and indented code, HTML comments and front matter:

1. Explicit links: Markdown links of every style (inline, reference, collapsed,
   shortcut and autolinks), HTML ``<a href>`` links and wiki links
   ``[[name]]``, ``[[name#heading]]`` and ``[[name|label]]``. Images never count.
2. Paths written as inline code, such as ```docs/storage.md```.
3. Paths written in plain prose. They are extracted and stored, but no reader
   follows or counts them until their audited sample shows zero wrong links
   (``PROSE_PATHS_QUALIFIED``).
4. A section number written directly after an explicit link to a document,
   such as ``[storage](specs/storage.md) §7``; it names a heading inside that
   document.

Form 1 is ``explicit``; forms 2 to 4 are mentions. A web address, a code
repository's included, counts only when written as a link, and then stays an
external reference; written bare it is not a link.

Each link keeps its exact written text, its UTF-8 byte span in the normalized
text, the outline entry holding it, and an unresolved target: a path as
written (percent-decoded, backslashes as slashes, query dropped, fragment
apart), a wiki name or a web address. Resolving a target depends on where the
text lives and what is visible, so it happens when read (``resolution``); a link
to a file indexed later becomes walkable without rewriting anything. A link's
span is always exactly its written text; a construct the parser rewrote beyond
recognition (tab-expanded indentation, a dropped escape) is found by its own
text on its lines, and failing that its span covers those lines.
"""

from __future__ import annotations

import posixpath
import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass
from typing import Literal
from urllib.parse import unquote, urlsplit

from daecore.document_formats import PARSER_DOCUMENT_SUFFIXES
from daecore.documents._html import html_fragment
from daecore.documents._markdown import markdown, mask_front_matter
from daecore.documents.text import TextPositions
from daecore.evidence_identity import CANONICAL_BODY_LENGTH, MINIMUM_LOOKUP_LENGTH

LinkForm = Literal['explicit', 'mention']
LinkKind = Literal['markdown', 'html', 'wiki', 'code', 'prose', 'section', 'id']
TargetKind = Literal['self', 'path', 'rooted', 'absolute', 'name', 'address', 'id']

PROSE_PATHS_QUALIFIED = False
"""Whether readers follow and count paths written in plain prose. They ship only
after their audited sample shows zero wrong links."""


_SCHEME = re.compile(r'([A-Za-z][A-Za-z0-9+.-]+):')
_DRIVE = re.compile(r'[A-Za-z]:(?:/|\Z)')
_SECTION_NUMBER = r'\d+(?:\.\d+)*(?!\w|\.\w)'
_SECTION_AFTER = re.compile(rf'[ \t\u00a0]*(§[ \t\u00a0]*({_SECTION_NUMBER}))')
_NUMBERED_HEADING = re.compile(rf'\A\s*§?\s*({_SECTION_NUMBER})')
_WIKI = re.compile(r'(?<!!)\[\[([^\[\]\n|#]*)(?:#([^\[\]\n|]*))?(?:\|[^\[\]\n]*)?\]\]')
_BARE_ADDRESS = re.compile(r'(?<![\w@/])https?://[^\s<>\[\]"\'`]+', re.IGNORECASE)
_PROSE_PATH = re.compile(
    r'(?<![\w@/\\.:-])'
    r'((?:[A-Za-z]:[\\/]|\.{1,2}/)?(?:[\w.-]+[\\/])+[\w.-]*\w\.[A-Za-z][A-Za-z0-9]{0,9})'
    r'(?![\w/\\])',
)
_CODE_REJECT = re.compile(r'[\s*?<>|"\'`=,;]|://')
_LINE_REFERENCE = re.compile(r'(?::\d+(?::\d+)?|#L\d+(?:C\d+)?(?:-L\d+(?:C\d+)?)?)\Z')
_FILE_NAME = re.compile(r'(?:\A|/)[^/]*[^/.](\.[A-Za-z][A-Za-z0-9]{0,9})\Z')
_ID_MENTION = re.compile(
    rf'(?<![\w/\\])(?:mem|imp|corp|doc)_[0-9a-f]{{{MINIMUM_LOOKUP_LENGTH},{CANONICAL_BODY_LENGTH}}}'
    r'(?![\w/\\]|\.[A-Za-z0-9])',
)


@dataclass(frozen=True, slots=True)
class WrittenLink:
    """One written link, in text order, with its unresolved target."""

    ordinal: int
    entry: int
    start: int
    end: int
    form: LinkForm
    kind: LinkKind
    written: str
    target_kind: TargetKind
    target: str
    fragment: str | None = None
    section: str | None = None

    @property
    def relationship(self) -> Literal['points_to', 'mentions']:
        """The graph kind, distinct from the syntax that wrote this link."""
        return 'points_to' if self.form == 'explicit' else 'mentions'


def _segments(path: str, *, climb: bool) -> str:
    """Collapse empty and ``.`` segments and ``name/..`` pairs; keep a trailing slash."""
    folder = path.endswith('/')
    parts: list[str] = []
    for segment in path.split('/'):
        if segment in ('', '.'):
            continue
        if segment == '..':
            if parts and parts[-1] != '..':
                parts.pop()
                continue
            if not climb:
                continue
        parts.append(segment)
    joined = '/'.join(parts)
    if not joined:
        return './' if folder else ''
    return joined + '/' if folder else joined


def _file_url(href: str) -> tuple[TargetKind, str, str | None]:
    try:
        parts = urlsplit(href)
    except ValueError:
        # A malformed address still names no indexed path; it stays unresolved.
        return 'absolute', _absolute(href[len('file:'):]), None
    path = unquote(parts.path)
    if re.match(r'/[A-Za-z]:', path):
        path = path[1:]
    host = parts.netloc.lower()
    if host and host != 'localhost':
        path = f'//{parts.netloc}{path}'
    fragment = unquote(parts.fragment) if '#' in href else None
    return 'absolute', _absolute(path), fragment


def _absolute(path: str) -> str:
    path = path.replace('\\', '/')
    prefix = '//' if path.startswith('//') else '/' if path.startswith('/') else ''
    return prefix + _segments(path[len(prefix):], climb=False)


def link_target(href: str) -> tuple[TargetKind, str, str | None]:
    """How a written destination names its target: its kind, target and fragment."""
    href = href.strip()
    scheme = _SCHEME.match(href)
    if scheme is not None:
        if scheme.group(1).lower() == 'file':
            return _file_url(href)
        address, _, fragment = href.partition('#')
        return 'address', address, unquote(fragment) if '#' in href else None
    if href.startswith('//'):
        address, _, fragment = href.partition('#')
        return 'address', address, unquote(fragment) if '#' in href else None
    unc = href.startswith('\\\\')
    base, mark, fragment = href.partition('#')
    path = unquote(base.partition('?')[0]).replace('\\', '/')
    fragment_value = unquote(fragment) if mark else None
    if not path:
        return 'self', '', fragment_value
    if unc or _DRIVE.match(path) or path.startswith('~'):
        return 'absolute', _absolute(path), fragment_value
    if path.startswith('/'):
        return 'rooted', _segments(path, climb=False) or './', fragment_value
    return 'path', _segments(path, climb=True) or './', fragment_value


def code_path(code: str) -> str | None:
    """The path a span of inline code names, or None when it is not a path.

    A path with a separator may name any file. A bare filename must use a
    supported document suffix, so ``os.path`` and ``obj.name`` stay code.
    """
    value = code.strip()
    if not value or len(value) > 1024 or _CODE_REJECT.search(value) or value[0] in '-$%@':
        return None
    value = _LINE_REFERENCE.sub('', value)
    shaped = _FILE_NAME.search(value.replace('\\', '/'))
    if shaped is None:
        return None
    if '/' not in value and '\\' not in value and shaped.group(1).lower() not in PARSER_DOCUMENT_SUFFIXES:
        return None
    return value


_LEADING_SECTION_NUMBER = re.compile(r'\A§?[ ]*\d+(?:\.\d+)*[.)]?(?:[ ]+|\Z)')


def heading_key(text: str) -> str:
    """Heading text as the heading-text fallback compares it.

    Accents and case are ignored, spaces, hyphens and underscores are the
    same, punctuation drops out, and a leading section number is ignored, so
    the fragment ``7-resume`` and the heading "7. Résumé" meet at ``resume``.
    """
    decomposed = unicodedata.normalize('NFKD', text)
    plain = ''.join(char for char in decomposed if not unicodedata.combining(char))
    spaced = re.sub(r'[\s_-]+', ' ', plain.casefold()).strip()
    spaced = _LEADING_SECTION_NUMBER.sub('', spaced)
    return ' '.join(re.sub(r'[^\w ]+', '', spaced).split())


def heading_number(title: str) -> str | None:
    """The complete leading section number, preserving its written digits."""
    match = _NUMBERED_HEADING.match(title)
    return match.group(1) if match is not None else None


@dataclass(slots=True)
class _Found:
    start: int
    end: int
    written: str
    form: LinkForm
    kind: LinkKind
    target_kind: TargetKind
    target: str
    fragment: str | None = None
    section: str | None = None


class _Taken:
    """Content spans other constructs already hold, merged so overlap is one lookup.

    Spans arrive a whole extraction pass at a time and are merged in one sorted
    sweep, so a paragraph of many interleaved links costs linear time.
    """

    def __init__(self, spans=()) -> None:
        self._starts: list[int] = []
        self._ends: list[int] = []
        self.extend(spans)

    def extend(self, spans) -> None:
        spans = list(spans)
        if not spans:
            return
        merged: list[list[int]] = []
        for start, end in sorted([*zip(self._starts, self._ends, strict=True), *spans]):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        self._starts = [start for start, _end in merged]
        self._ends = [end for _start, end in merged]

    def overlaps(self, start: int, end: int) -> bool:
        index = bisect_right(self._starts, start)
        if index and self._ends[index - 1] > start:
            return True
        return index < len(self._starts) and self._starts[index] < end


class _Placement:
    """Where one token's content lies in the source text.

    Content line ``i`` comes from source line ``map[0] + i`` less the prefix the
    parser removed (indentation, quote and list markers), so it is that line's
    suffix. A table cell shares its row with other cells, so it is placed only
    within its own cell, between the row's unescaped pipes. A construct the
    parser rewrote -- indentation expanded from tabs, a dropped escape -- is
    looked for by its own written text within its lines or cell, and failing
    that covers them. Either way a span is always exactly the source text it
    reports as written.
    """

    def __init__(
        self, token, text: str, positions: TextPositions, *, cell: tuple[int, int] | None = None,
    ):
        self.text = text
        self._token = token
        self._positions = positions
        self._cell = cell
        self._mapped: tuple[int, list[int]] | bool | None = None
        self._lines: list[tuple[int, int, int | None, int, int]] | None = None
        self._offsets: list[int] = []

    def _bounds(self, line: int) -> tuple[int, int]:
        if self._cell is not None:
            return self._cell
        positions = self._positions
        following = line + 1
        return positions.line_char(line), (
            positions.line_char(following) - 1
            if following < positions.line_count else positions.char_length
        )

    def _place_lines(self) -> list[tuple[int, int, int | None, int, int]]:
        if self._lines is not None:
            return self._lines
        positions, text = self._positions, self.text
        first = self._token.map[0] if self._token.map else 0
        last = self._token.map[1] if self._token.map else first + 1
        lines = []
        offset = 0
        for index, piece in enumerate(self._token.content.split('\n')):
            line = first + index
            origin = None
            line_start = line_end = positions.char_length
            if line < min(last, positions.line_count):
                line_start, line_end = self._bounds(line)
                if self._cell is not None:
                    found = text.find(piece, line_start, line_end) if piece else -1
                    origin = found if found >= 0 else None
                else:
                    column = _place(text[line_start:line_end], piece)
                    origin = line_start + column if column is not None else None
            lines.append((offset, len(piece), origin, line_start, line_end))
            offset += len(piece) + 1
        self._lines = lines
        self._offsets = [entry[0] for entry in lines]
        return lines

    def _line(self, position: int) -> tuple[int, int, int | None, int, int]:
        lines = self._place_lines()
        return lines[max(0, bisect_right(self._offsets, position) - 1)]

    def _cell_map(self) -> tuple[int, list[int]] | None:
        """A cell's content offsets mapped onto its trimmed source text, computed once."""
        if self._cell is None:
            return None
        if self._mapped is None:
            cell_start, cell_end = self._cell
            source = self.text[cell_start:cell_end]
            leading = len(source) - len(source.lstrip())
            offsets = _cell_offsets(source.strip(), self._token.content)
            self._mapped = (cell_start + leading, offsets) if offsets is not None else False
        return self._mapped or None

    def span(self, start: int, end: int) -> tuple[int, int]:
        """The source character span of a content span."""
        mapped = self._cell_map()
        if mapped is not None:
            origin, offsets = mapped
            return origin + offsets[start], origin + offsets[end]
        first = self._line(start)
        last = self._line(max(start, end - 1)) if end > start else first
        if first[2] is not None and last[2] is not None:
            return first[2] + (start - first[0]), last[2] + (end - last[0])
        piece = self._token.content[start:end]
        found = self.text.find(piece, first[3], last[4]) if piece else -1
        if found >= 0:
            return found, found + len(piece)
        return first[3], last[4]


def _place(source: str, piece: str) -> int | None:
    """The content line's origin, allowing the parser's indentation rewrites.

    NUL replacement preserves character positions. Partially consumed tabs
    can add leading spaces; their virtual origin still places every construct
    after that indentation at its original source character.
    """
    if not piece:
        return None
    source = source.replace('\x00', '\ufffd')
    if source.endswith(piece):
        return len(source) - len(piece)
    trimmed = source.rstrip()
    if trimmed.endswith(piece):
        return len(trimmed) - len(piece)
    content = piece.lstrip(' \t')
    if content and trimmed.endswith(content):
        return len(trimmed) - len(piece)
    found = source.find(piece)
    return found if found >= 0 else None


# Quote markers and indentation that hold a table row, and a list marker that
# opens an item whose first line is the row.
_ROW_CONTAINER = re.compile(r'(?:[ \t]*>)*[ \t]*(?:(?:[-+*]|\d{1,9}[.)])[ \t]+(?=\|))?')


def _row_cells(text: str, positions: TextPositions, line: int) -> list[tuple[int, int]]:
    """Source ranges of one table row's cells: the text between unescaped pipes.

    Like the table parser, a pipe right after a backslash is escaped, and a
    pipe opening or closing the row bounds it rather than a cell.
    """
    start = positions.line_char(line)
    following = line + 1
    end = positions.line_char(following) - 1 if following < positions.line_count else positions.char_length
    row = text[start:end]
    offset = _ROW_CONTAINER.match(row).end()
    cells, cursor = [], offset
    for index in range(offset, len(row)):
        if row[index] == '|' and (index == 0 or row[index - 1] != '\\'):
            cells.append((cursor, index))
            cursor = index + 1
    cells.append((cursor, len(row)))
    if len(cells) > 1 and row[offset:].lstrip().startswith('|') and not row[cells[0][0]:cells[0][1]].strip():
        cells = cells[1:]
    if len(cells) > 1 and row.rstrip().endswith('|') and not row[cells[-1][0]:].strip():
        cells = cells[:-1]
    return [(start + cell_start, start + cell_end) for cell_start, cell_end in cells]


def _cell_offsets(source: str, content: str) -> list[int] | None:
    """Where each content character of a cell sits in its source, and its end.

    The parser replaces NUL and drops the backslash of an escaped pipe.
    None when the content is not the cell's text.
    """
    source = source.replace('\x00', '\ufffd')
    offsets, index = [], 0
    for character in content:
        if source[index:index + 1] == character:
            offsets.append(index)
            index += 1
        elif character == '|' and source[index:index + 2] == '\\|':
            offsets.append(index + 1)
            index += 2
        else:
            return None
    offsets.append(index)
    return offsets


def _found(placement, start: int, end: int, form: LinkForm, kind: LinkKind,
           target_kind: TargetKind, target: str, fragment=None, section=None) -> _Found | None:
    """One located link, or None for a construct with no source text to point at."""
    source_start, source_end = placement.span(start, end)
    if source_end <= source_start:
        return None
    return _Found(
        source_start, source_end, placement.text[source_start:source_end],
        form, kind, target_kind, target, fragment, section,
    )


def _destination(href: str, kind: LinkKind, start: int, end: int, placement) -> _Found | None:
    target_kind, target, fragment = link_target(href)
    return _found(placement, start, end, 'explicit', kind, target_kind, target, fragment)


def _section_after(found: _Found, content: str, after: int, placement) -> _Found | None:
    """A section number written right after an explicit link to a document."""
    if found.form != 'explicit' or found.target_kind == 'address':
        return None
    match = _SECTION_AFTER.match(content, after)
    if match is None:
        return None
    return _found(
        placement, match.start(1), match.end(1), 'mention', 'section',
        found.target_kind, found.target, None, match.group(2),
    )


def _escaped(content: str, position: int) -> bool:
    """Whether an odd run of backslashes escapes the character at ``position``."""
    run = 0
    while position - run - 1 >= 0 and content[position - run - 1] == '\\':
        run += 1
    return run % 2 == 1


def _id_links(content: str, taken: _Taken, placement) -> list[_Found]:
    found = []
    for match in _ID_MENTION.finditer(content):
        if taken.overlaps(*match.span()):
            continue
        mention = _found(placement, *match.span(), 'mention', 'id', 'id', match.group())
        if mention is not None:
            found.append(mention)
    return found


def _text_links(content: str, taken: _Taken, placement, *, markdown_text: bool,
                id_mentions: bool = False, id_content: str | None = None) -> list[_Found]:
    """Wiki links and prose paths outside other constructs."""
    found: list[_Found] = []
    if markdown_text and '[[' in content:
        wiki_spans = []
        for match in _WIKI.finditer(content):
            name = match.group(1).strip()
            fragment = match.group(2).strip() if match.group(2) is not None else None
            if (
                (not name and not fragment)
                or _escaped(content, match.start())
                or taken.overlaps(match.start(), match.end())
            ):
                continue
            wiki_spans.append((match.start(), match.end()))
            wiki = _found(
                placement, match.start(), match.end(), 'explicit', 'wiki',
                'name' if name else 'self', name, fragment or None,
            )
            if wiki is None:
                continue
            found.append(wiki)
            section = _section_after(wiki, content, match.end(), placement)
            if section is not None:
                found.append(section)
        taken.extend(wiki_spans)
    if '://' in content:
        # A bare web address is not a link, and no prose path starts inside one.
        taken.extend(match.span() for match in _BARE_ADDRESS.finditer(content))
    if id_mentions:
        found.extend(_id_links(id_content if id_content is not None else content, taken, placement))
    if '/' not in content and '\\' not in content:
        return found
    for match in _PROSE_PATH.finditer(content):
        if taken.overlaps(match.start(1), match.end(1)):
            continue
        target_kind, target, _ = link_target(match.group(1))
        prose = _found(placement, match.start(1), match.end(1), 'mention', 'prose', target_kind, target)
        if prose is not None:
            found.append(prose)
    return found


def _inline_links(
    token, text: str, positions: TextPositions, *, cell: tuple[int, int] | None, id_mentions: bool = False,
) -> list[_Found]:
    placement = _Placement(token, text, positions, cell=cell)
    content = token.content
    html = html_fragment(token)
    html_tags = {tag.start: tag for tag in html.tags if tag.name == 'a'}
    raw_text = _Taken(html.raw_text)
    found: list[_Found] = []
    spans = []
    depth = 0
    id_content = list(content) if id_mentions else None
    for child in token.children or ():
        if id_content is not None and child.type in ('em_open', 'em_close', 'strong_open', 'strong_close'):
            offset = child.meta.get('emphasis_offset')
            if offset is not None:
                start = offset - int(child.type == 'strong_open')
                id_content[start:start + len(child.markup)] = ' ' * len(child.markup)
        span = child.meta.get('span') if child.meta else None
        if child.type == 'link_close':
            depth = max(0, depth - 1)
            continue
        if span is None:
            if child.type == 'link_open':
                depth += 1
            continue
        spans.append(span)
        if child.type == 'link_open':
            depth += 1
            if depth > 1 or raw_text.overlaps(span[0], span[0] + 1):
                continue
            link = _destination(child.attrGet('href') or '', 'markdown', *span, placement)
            if link is None:
                continue
            found.append(link)
            section = _section_after(link, content, span[1], placement)
            if section is not None:
                found.append(section)
        elif depth or raw_text.overlaps(span[0], span[0] + 1):
            continue
        elif child.type == 'code_inline':
            if id_mentions:
                found.extend(_id_links(content, _Taken([(0, span[0]), (span[1], len(content))]), placement))
            path = code_path(child.content)
            if path is not None:
                target_kind, target, _ = link_target(path)
                mention = _found(placement, *span, 'mention', 'code', target_kind, target)
                if mention is not None:
                    found.append(mention)
        elif child.type == 'html_inline':
            tag = html_tags.get(span[0])
            if tag is not None:
                found.extend(_html_link(tag, content, placement))
    found.extend(_text_links(content, _Taken([*spans, *html.raw_text]), placement,
                             markdown_text=True, id_mentions=id_mentions,
                             id_content=''.join(id_content) if id_content is not None else None))
    return found


def _html_block_links(token, text: str, positions: TextPositions) -> list[_Found]:
    placement = _Placement(token, text, positions)
    return [link for tag in html_fragment(token).tags if tag.name == 'a'
            for link in _html_link(tag, token.content, placement)]


def _html_link(tag, content: str, placement) -> list[_Found]:
    href = next((value for key, value in tag.attributes if key == 'href' and value is not None), None)
    if href is None:
        return []
    link = _destination(href, 'html', tag.start, tag.end, placement)
    if link is None:
        return []
    section = _section_after(link, content, tag.after, placement) if tag.after is not None else None
    return [link, section] if section is not None else [link]


class _WholeText:
    """Placement for text that is its own source: every offset is exact."""

    def __init__(self, text: str):
        self.text = text

    def span(self, start: int, end: int) -> tuple[int, int]:
        return start, end


def _numbered(found: list[_Found], positions: TextPositions, heading_starts: list[int]) -> tuple[WrittenLink, ...]:
    ordered = sorted(found, key=lambda link: (link.start, link.end, link.kind))
    links = []
    for ordinal, link in enumerate(ordered):
        links.append(WrittenLink(
            ordinal=ordinal,
            entry=bisect_right(heading_starts, link.start),
            start=positions.char_to_byte(link.start),
            end=positions.char_to_byte(link.end),
            form=link.form,
            kind=link.kind,
            written=link.written,
            target_kind=link.target_kind,
            target=link.target,
            fragment=link.fragment,
            section=link.section,
        ))
    return tuple(links)


def links_from_tokens(tokens, text: str, positions: TextPositions, heading_starts: list[int], *,
                      id_mentions: bool = False) -> tuple[WrittenLink, ...]:
    """The written links of one parsed Markdown text, in text order."""
    found: list[_Found] = []
    in_table = False
    # Each row's cells, and how many of them this row's tokens have taken.
    rows: dict[int, tuple[list[tuple[int, int]], list[int]]] = {}
    for token in tokens:
        if token.type in ('table_open', 'table_close'):
            in_table = token.type == 'table_open'
        elif token.type == 'inline':
            cell = None
            if in_table and token.map:
                line = token.map[0]
                if line not in rows:
                    rows[line] = (_row_cells(text, positions, line), [0])
                cells, used = rows[line]
                if used[0] < len(cells):
                    cell = cells[used[0]]
                used[0] += 1
            found.extend(_inline_links(token, text, positions, cell=cell, id_mentions=id_mentions))
        elif token.type == 'html_block':
            found.extend(_html_block_links(token, text, positions))
    return _numbered(found, positions, heading_starts)


def written_links(text: str, *, markdown_text: bool, id_mentions: bool = False) -> tuple[WrittenLink, ...]:
    """The written links of one normalized text, in text order.

    Plain text has no link syntax or code, so only its prose paths can count.
    """
    positions = TextPositions(text)
    if markdown_text:
        tokens = markdown().parse(mask_front_matter(text))
        return links_from_tokens(tokens, text, positions, [], id_mentions=id_mentions)
    return _numbered(
        _text_links(text, _Taken(), _WholeText(text), markdown_text=False, id_mentions=id_mentions), positions, [],
    )


def join_path(folder: str, target: str) -> str:
    """A written relative target joined to the folder holding the text."""
    joined = posixpath.join(folder, target) if folder else target
    return _segments(joined, climb=True) or './'


__all__ = [
    'PROSE_PATHS_QUALIFIED',
    'LinkForm',
    'LinkKind',
    'TargetKind',
    'WrittenLink',
    'code_path',
    'heading_key',
    'join_path',
    'link_target',
    'links_from_tokens',
    'heading_number',
    'written_links',
]
