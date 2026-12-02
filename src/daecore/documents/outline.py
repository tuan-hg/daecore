"""Document outlines: the headings of a text document and where each one's text lies.

A Markdown outline comes from a CommonMark parse of the normalized text, with
GitHub's table extension and raw HTML recognised, so a heading written inside
fenced or indented code, an HTML block or leading front matter is never a
heading. Every ATX and setext heading at levels 1 to 6 outside a block quote or
list is an outline entry. A heading nested in a quote or list still takes its
GitHub anchor -- GitHub numbers duplicates over every heading on the page -- and
is kept as an anchor inside the section that holds it.

The passage chunker cuts sections with its own line rules, because changing
where passages are cut would change ranking. The outline is the authority for
document structure; passages remain the authority for search.

Each entry records its level, rendered title, heading path, duplicate number
among entries with the same path, GitHub anchor, and four UTF-8 byte offsets
into the normalized text: where its heading starts and ends, where its own text
ends (the next heading of any level) and where its subtree ends (the next
heading at its level or above). Tolerant word fingerprints, with and without
the heading, help locate sections after edits. Separate exact-text fingerprints
of the body and subtree decide whether cited support changed.
Entry 0 is the whole file; its own text is whatever precedes the first heading.
A plain-text document has only that entry.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from markdown_it.token import Token

from daecore.documents._html import html_fragment
from daecore.documents._markdown import declared_name, mask_front_matter
from daecore.documents._markdown import markdown as _parser
from daecore.documents.links import WrittenLink, links_from_tokens, written_links
from daecore.documents.model import AnchorKind, ReaderResult, Section
from daecore.documents.ranges import TextRange
from daecore.documents.sections import sections_from_headings
from daecore.documents.slugs import SlugCounter
from daecore.documents.text import TextPositions, document_words, fingerprint, word_fingerprint

DocumentFormat = Literal['markdown', 'text']

# A trailing ``{#name}`` names an anchor in Pandoc and kramdown; GitHub renders it
# as text, so the GitHub anchor is still taken from the full heading.
_HEADING_ATTRIBUTE = re.compile(r'(.*?)[ \t]*\{#([^\s{}]+)\}')
_EMPTY_WORDS = word_fingerprint('')


@dataclass(frozen=True, slots=True)
class OutlineEntry:
    """One heading, or the whole file at ordinal 0."""

    ordinal: int
    level: int
    title: str | None
    path: tuple[str, ...]
    duplicate: int
    slug: str | None
    parent: int | None
    start: int
    heading_end: int
    own_end: int
    subtree_end: int
    own_fingerprint: bytes
    body_fingerprint: bytes
    body_text_fingerprint: bytes
    subtree_fingerprint: bytes


@dataclass(frozen=True, slots=True)
class OutlineAnchor:
    """A named position a link fragment can point at, inside one entry's own text."""

    name: str
    kind: AnchorKind
    entry: int
    offset: int


@dataclass(frozen=True, slots=True)
class DocumentOutline:
    """One text document's normalized text, outline entries, anchors, written
    links and the name its front matter declares. ``generated`` holds the
    character ranges of the lines its decoder wrote, such as a page heading or
    a page's links, in order: they are not the file's own words."""

    format: DocumentFormat
    text: str
    entries: tuple[OutlineEntry, ...]
    anchors: tuple[OutlineAnchor, ...]
    links: tuple[WrittenLink, ...] = ()
    declared_name: str | None = None
    generated: tuple[tuple[int, int], ...] = ()

    @property
    def headings(self) -> tuple[OutlineEntry, ...]:
        return self.entries[1:]


def _rendered_text(children) -> str:
    """The text a reader sees in one inline run: markup and image alt text drop out."""
    parts: list[str] = []
    for child in children or ():
        if child.type in {'text', 'text_special', 'code_inline'}:
            parts.append(child.content)
        elif child.type in {'softbreak', 'hardbreak'}:
            parts.append('\n')
    return ''.join(parts)


def _html_anchor_names(token) -> list[str]:
    """An id on any real element, or a name on an anchor element."""
    return [value for tag in html_fragment(token).tags for key, value in tag.attributes
            if value and (key == 'id' or (key == 'name' and tag.name == 'a'))]


@dataclass(slots=True)
class _Heading:
    level: int
    title: str
    slug: str
    attribute: str | None
    start: int
    heading_end: int


def _entry(
    positions: TextPositions,
    *,
    ordinal: int,
    level: int,
    title: str | None,
    path: tuple[str, ...],
    duplicate: int,
    slug: str | None,
    parent: int | None,
    start: int,
    heading_end: int,
    own_end: int,
    subtree_end: int,
    within=lambda _start, _end: (),
) -> OutlineEntry:
    """One entry. ``within(start, end)`` gives the decoder's lines inside ``text[start:end]``, measured from
    ``start``, which its exact fingerprints cover too."""
    text = positions.text
    return OutlineEntry(
        ordinal=ordinal,
        level=level,
        title=title,
        path=path,
        duplicate=duplicate,
        slug=slug,
        parent=parent,
        start=positions.char_to_byte(start),
        heading_end=positions.char_to_byte(heading_end),
        own_end=positions.char_to_byte(own_end),
        subtree_end=positions.char_to_byte(subtree_end),
        own_fingerprint=word_fingerprint(text[start:own_end]),
        body_fingerprint=word_fingerprint(text[heading_end:own_end]),
        body_text_fingerprint=fingerprint(text[heading_end:own_end], within(heading_end, own_end)),
        subtree_fingerprint=fingerprint(text[heading_end:subtree_end], within(heading_end, subtree_end)),
    )


def _entries(positions: TextPositions, sections: Sequence[Section], slugs: Sequence[str] = (),
             generated: tuple[tuple[int, int], ...] = ()) -> tuple[OutlineEntry, ...]:
    """Each entry with its fingerprints. A heading's exact ones also cover where the decoder's ``generated`` lines lie
    in its section, so the same words changing hands from the author to the decoder change it; the whole file's stay
    the digest of its text, which finds a moved copy of the file."""
    starts = [first for first, _last in generated]
    ends = [last for _first, last in generated]

    def within(first: int, last: int) -> tuple[tuple[int, int], ...]:
        # The lines are in order and apart: those ending after ``first`` up to those starting before ``last``.
        return tuple((max(start, first) - first, min(end, last) - first)
                     for start, end in generated[bisect_right(ends, first):bisect_left(starts, last)])

    end = positions.char_length
    root = _entry(
        positions, ordinal=0, level=0, title=None, path=(), duplicate=0, slug=None,
        parent=None, start=0, heading_end=0, own_end=sections[0].span.start if sections else end, subtree_end=end,
    )
    entries = [root]
    seen: dict[tuple[str, ...], int] = {}
    for index, section in enumerate(sections):
        parent = section.parent + 1 if section.parent is not None else 0
        path = (*entries[parent].path, section.title)
        duplicate = seen.get(path, 0)
        seen[path] = duplicate + 1
        entries.append(_entry(
            positions, ordinal=index + 1, level=section.level, title=section.title, path=path,
            duplicate=duplicate, slug=slugs[index] if slugs else None, parent=parent,
            start=section.span.start, heading_end=section.span.end, own_end=section.own_end, subtree_end=section.subtree_end,
            within=within,
        ))
    return tuple(entries)


def explicit_text_outline(result: ReaderResult) -> DocumentOutline:
    """Project the structure supplied by a text reader into citation bytes, without parsing its words.

    Each heading takes the GitHub anchor of its title, numbered over the outline's headings, so a link fragment
    names it as it names a Markdown heading.
    """
    if result.storage_kind != 'text':
        raise ValueError('an explicit text outline requires text storage')
    positions = result.document.positions
    byte = positions.char_to_byte
    starts = [s.span.start for s in result.outline]
    anchors = tuple(OutlineAnchor(a.name, a.kind, a.section + 1 if a.section is not None else 0, byte(a.offset))
                    for a in result.anchors)
    links = tuple(WrittenLink(
        ordinal=i, entry=bisect_right(starts, link.span.start), start=byte(link.span.start), end=byte(link.span.end),
        form=link.form, kind=link.kind, written=positions.text[link.span.start:link.span.end],
        target_kind=link.target_kind, target=link.target, fragment=link.fragment, section=link.section,
    ) for i, link in enumerate(result.links))
    slugs = SlugCounter()
    generated = decoder_lines(result)
    return DocumentOutline('text', positions.text,
                           _entries(positions, result.outline, [slugs.claim(s.title) for s in result.outline], generated),
                           anchors, links, generated=generated)


def decoder_lines(result: ReaderResult) -> tuple[tuple[int, int], ...]:
    """The character ranges of the units a decoder wrote itself, such as a page heading or a page's links, in
    order."""
    return tuple((unit.span.start, unit.span.end) for unit in result.units if unit.generated_role is not None)


def _plain_outline(text: str, positions: TextPositions) -> DocumentOutline:
    return DocumentOutline('text', text, _entries(positions, ()), (), written_links(text, markdown_text=False))


def outline_document(text: str, *, markdown: bool, heading_attributes: bool = True) -> DocumentOutline:
    """Outline one normalized text; a non-Markdown document is a single entry."""
    positions = TextPositions(text)
    if not markdown:
        return _plain_outline(text, positions)
    outline, _ = parse_markdown_outline(positions, heading_attributes=heading_attributes, locate_blocks=False)
    return outline


def parse_markdown_outline(
    positions: TextPositions, *, heading_attributes: bool = True, locate_blocks: bool = True,
) -> tuple[DocumentOutline, list[Token]]:
    """Outline normalized text and return the same block tokens for readers of its units."""
    text = positions.text
    tokens = _parser(locate_blocks=locate_blocks).parse(mask_front_matter(text))
    slugs = SlugCounter()
    headings: list[_Heading] = []
    loose: list[tuple[str, AnchorKind, int]] = []
    for index, token in enumerate(tokens):
        if token.type == 'heading_open':
            inline = tokens[index + 1]
            rendered = _rendered_text(inline.children)
            slug = slugs.claim(rendered)
            first_line, end_line = token.map
            start = positions.line_char(first_line)
            if token.level:
                # Its anchor is counted either way; an empty one names nothing.
                if slug:
                    loose.append((slug, 'heading', start))
                continue
            title = document_words(rendered)
            attribute = None
            written = _HEADING_ATTRIBUTE.fullmatch(title) if heading_attributes else None
            if written is not None and written.group(1):
                title, attribute = written.group(1), written.group(2)
            headings.append(_Heading(
                level=int(token.tag[1]),
                title=title,
                slug=slug,
                attribute=attribute,
                start=start,
                heading_end=positions.line_char(end_line),
            ))
        elif token.type == 'html_block':
            start = positions.line_char(token.map[0])
            loose.extend((name, 'html', start) for name in _html_anchor_names(token))
        elif token.type == 'inline':
            start = positions.line_char(token.map[0])
            loose.extend((name, 'html', start) for name in _html_anchor_names(token))

    sections = sections_from_headings(
        [(TextRange('document', h.start, h.heading_end), h.title, h.level) for h in headings], positions.char_length)
    entries = _entries(positions, sections, [h.slug for h in headings])

    starts = [heading.start for heading in headings]
    anchors: list[OutlineAnchor] = []
    for position, heading in enumerate(headings, start=1):
        if heading.attribute is not None:
            anchors.append(OutlineAnchor(
                heading.attribute, 'attribute', position, positions.char_to_byte(heading.start),
            ))
    for name, kind, start in loose:
        holder = bisect_right(starts, start)
        anchors.append(OutlineAnchor(name, kind, holder, positions.char_to_byte(start)))
    anchors.sort(key=lambda anchor: (anchor.offset, anchor.entry, anchor.kind, anchor.name))
    return DocumentOutline(
        'markdown',
        text,
        entries,
        tuple(anchors),
        links_from_tokens(tokens, text, positions, starts),
        declared_name(text),
    ), tokens


@dataclass(frozen=True, slots=True)
class HeadingLocator:
    """What a citation remembers of the heading it pointed at."""

    path: tuple[str, ...]
    duplicate: int = 0
    own_fingerprint: bytes | None = None
    body_fingerprint: bytes | None = None
    ordinal: int | None = None
    heading_count: int | None = None
    slug: str | None = None


@dataclass(frozen=True, slots=True)
class HeadingMatch:
    """The one current heading a locator names, or the tie that stopped the match."""

    entry: OutlineEntry | None
    rule: Literal['heading', 'words', 'body', 'position'] | None
    candidates: tuple[OutlineEntry, ...] = ()

    @property
    def ambiguous(self) -> bool:
        return self.entry is None and len(self.candidates) > 1


def _single(
    matches: list[OutlineEntry],
    rule: Literal['heading', 'words', 'body', 'position'],
) -> HeadingMatch | None:
    if len(matches) == 1:
        return HeadingMatch(matches[0], rule)
    if len(matches) > 1:
        return HeadingMatch(None, None, tuple(matches))
    return None


def match_heading(outline: DocumentOutline, locator: HeadingLocator) -> HeadingMatch:
    """Find the heading a locator names, strongest evidence first.

    The order: the same heading; the same words, heading and all, for a section
    that moved; the same words without the heading, for a heading that was
    renamed; and the same position, while the document still has as many
    headings. Among several headings with the same path, the words decide first
    and the duplicate number last, the way GitHub numbers repeated anchors. A
    tie on words is reported, never broken by guessing, and a locator whose
    section had no words of its own never matches on words.
    """
    headings = list(outline.headings)
    same_path = [entry for entry in headings if entry.path == locator.path]
    if same_path:
        narrowed = same_path
        for key in ('own_fingerprint', 'body_fingerprint'):
            wanted = getattr(locator, key)
            if len(narrowed) > 1 and wanted is not None and wanted != _EMPTY_WORDS:
                by_words = [entry for entry in narrowed if getattr(entry, key) == wanted]
                if by_words:
                    narrowed = by_words
        if len(narrowed) > 1:
            narrowed = [entry for entry in narrowed if entry.duplicate == locator.duplicate]
        found = _single(narrowed, 'heading')
        if found is not None and found.entry is not None:
            return found
    for key, rule in (('own_fingerprint', 'words'), ('body_fingerprint', 'body')):
        wanted = getattr(locator, key)
        if wanted is None or wanted == _EMPTY_WORDS:
            continue
        found = _single([entry for entry in headings if getattr(entry, key) == wanted], rule)
        if found is not None:
            return found
    if (
        locator.ordinal is not None
        and locator.heading_count == len(headings)
        and 1 <= locator.ordinal <= len(headings)
    ):
        return HeadingMatch(outline.entries[locator.ordinal], 'position')
    return HeadingMatch(None, None)


__all__ = [
    'AnchorKind',
    'DocumentFormat',
    'DocumentOutline',
    'HeadingLocator',
    'HeadingMatch',
    'OutlineAnchor',
    'OutlineEntry',
    'decoder_lines',
    'explicit_text_outline',
    'match_heading',
    'outline_document',
    'parse_markdown_outline',
]
