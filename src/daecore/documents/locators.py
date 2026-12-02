"""Citation locators: what a citation remembers of the document words it cites.

A locator is written once, when an agent cites a document, and is never
rewritten. It names the document by its scope -- a workspace, or the consent
unit a mirrored note file was imported under -- and its path; the heading
holding the cited words, with the fingerprints that find it again after a
rename or a move within the file; the quoted words with a short context on
either side; and the fingerprints of the whole file and of the cited scope, so
a later read can tell whether the words or their surroundings changed.

The cited scope is the own text of the section holding the quoted words. A
citation of a heading without a quote covers that section with its
subsections, and a citation of a file without a quote covers the whole file.
A citation of a recalled passage covers the smallest section or subtree
containing all its words, or the file when it crosses top-level sections.
A section's scope is its text without its
heading line, so renaming a heading changes where the words are, not what
they say.

Reading a locator against the document as indexed now tells what happened to
the cited text: nothing (``current``); the words or the cited heading are
still there but other text in the cited scope changed (``modified``); or the
words, the section or the file are gone (``stale``). A status describes
indexed text only; it never says the memory is true.
"""

from __future__ import annotations

import json
import re
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain, islice
from typing import Any, Literal

from daecore.digests import is_sha256
from daecore.documents import source_maps
from daecore.documents.outline import DocumentOutline, HeadingLocator, OutlineEntry, match_heading
from daecore.documents.text import TextPositions

CitedScope = Literal['section', 'subtree', 'file']
CitationStatus = Literal['current', 'modified', 'stale']

CONTEXT_CHARS = 32
"""Characters of context kept before and after a quote."""

_WORD = re.compile(r'\S+')

REFIND_PASSAGE = 'find the passage again with recall or browse and cite the id it has now'
"""What an agent does about a citation whose passage changed or moved."""


class LocatorError(ValueError):
    """Cited words cannot be placed in the document; ``code`` is stable."""

    def __init__(self, code: str, message: str, *, field: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.field = field


@dataclass(frozen=True, slots=True)
class DocumentLocator:
    """Where one citation points inside one document, as it was when cited."""

    scope: str
    path: str
    heading: HeadingLocator | None
    quote: str | None
    prefix: str | None
    suffix: str | None
    span: tuple[int, int] | None
    cited: CitedScope
    file_fingerprint: bytes
    scope_fingerprint: bytes

    def to_binding(self) -> dict[str, Any]:
        """The locator as a citation stores it."""
        heading = None
        if self.heading is not None:
            heading = {
                'path': list(self.heading.path),
                'duplicate': self.heading.duplicate,
                'slug': self.heading.slug,
                'own_fingerprint': _hex(self.heading.own_fingerprint),
                'body_fingerprint': _hex(self.heading.body_fingerprint),
                'ordinal': self.heading.ordinal,
                'heading_count': self.heading.heading_count,
            }
        return {
            'fingerprint_kind': 'exact',
            'scope': self.scope,
            'path': self.path,
            'heading': heading,
            'prefix': self.prefix,
            'suffix': self.suffix,
            'cited': self.cited,
            'file_fingerprint': self.file_fingerprint.hex(),
            'scope_fingerprint': self.scope_fingerprint.hex(),
        }

    @property
    def durable_identity(self) -> str:
        """What names the cited words across rebuilds: the document, and the
        section holding a quote or the cited heading; the quoted words join
        them in the edge. Fingerprints and positions are not part of it, so
        re-citing the same words after an unrelated edit is the same citation,
        while the same words in two sections are two citations."""
        where = '' if self.heading is None else '\x1f'.join(self.heading.path) + f'\n{self.heading.duplicate}'
        if self.quote is not None:
            anchor = f'quote\n{where}'
        elif self.heading is not None:
            anchor = f'{self.cited}\n{where}'
        else:
            # The whole file, or the text before its first heading.
            anchor = self.cited
        return f'document\nscope={self.scope}\npath={self.path}\n{anchor}'


LOCATOR_FIELDS = frozenset({
    'fingerprint_kind', 'scope', 'path', 'heading', 'prefix', 'suffix', 'cited', 'file_fingerprint', 'scope_fingerprint',
})
_HEADING_FIELDS = frozenset({
    'path', 'duplicate', 'slug', 'own_fingerprint', 'body_fingerprint', 'ordinal', 'heading_count',
})


def _digest(value: Any, name: str) -> bytes:
    if not is_sha256(value):
        raise ValueError(f'locator {name} must be a 64-character hexadecimal digest')
    return bytes.fromhex(value)


def _text(value: Any, name: str, *, optional: bool) -> str | None:
    if value is None and optional:
        return None
    if type(value) is not str or not value:
        raise ValueError(f'locator {name} must be non-empty text')
    return value


def _count(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f'locator {name} must be a non-negative integer')
    return value


def locator_from_binding(
    binding: Any, *, quote: str | None, span: list[int] | None,
) -> DocumentLocator:
    """Read a stored locator back, refusing any shape a locator never has.

    The quote and its byte span live beside the locator in the citation entry.
    """
    if not isinstance(binding, dict) or set(binding) != LOCATOR_FIELDS:
        raise ValueError('document locator must contain exactly ' + ', '.join(sorted(LOCATOR_FIELDS)))
    if binding['fingerprint_kind'] != 'exact':
        raise ValueError('document locator fingerprints must describe exact normalized text or record bytes')
    cited = binding['cited']
    if cited not in ('section', 'subtree', 'file'):
        raise ValueError('locator cited scope must be section, subtree or file')
    heading = binding['heading']
    heading_locator = None
    if heading is not None:
        if not isinstance(heading, dict) or set(heading) != _HEADING_FIELDS:
            raise ValueError('locator heading must contain exactly ' + ', '.join(sorted(_HEADING_FIELDS)))
        titles = heading['path']
        if not isinstance(titles, list) or not titles or any(type(title) is not str for title in titles):
            raise ValueError('locator heading path must be a non-empty list of titles')
        # A heading of punctuation or symbols alone has an empty slug.
        slug = heading['slug']
        if slug is not None and type(slug) is not str:
            raise ValueError('locator heading slug must be text or null')
        heading_locator = HeadingLocator(
            path=tuple(titles),
            duplicate=_count(heading['duplicate'], 'heading duplicate'),
            own_fingerprint=_digest(heading['own_fingerprint'], 'heading own fingerprint'),
            body_fingerprint=_digest(heading['body_fingerprint'], 'heading body fingerprint'),
            ordinal=_count(heading['ordinal'], 'heading ordinal'),
            heading_count=_count(heading['heading_count'], 'heading count'),
            slug=slug,
        )
        if not 1 <= heading_locator.ordinal <= heading_locator.heading_count:
            raise ValueError('locator heading ordinal must name one of the recorded headings')
        if heading_locator.duplicate >= heading_locator.heading_count:
            raise ValueError('locator heading duplicate must be less than the heading count')
    # A section needs neither: the text before the first heading has no heading.
    if cited == 'file' and heading_locator is not None:
        raise ValueError('a file-scoped locator has no heading')
    if cited == 'subtree' and heading_locator is None:
        raise ValueError('a subtree-scoped locator cites a heading')
    prefix = _text(binding['prefix'], 'prefix', optional=True)
    suffix = _text(binding['suffix'], 'suffix', optional=True)
    if quote is None and (prefix is not None or suffix is not None):
        raise ValueError('quote context requires a quote')
    return DocumentLocator(
        scope=_text(binding['scope'], 'scope', optional=False),
        path=_text(binding['path'], 'path', optional=False),
        heading=heading_locator,
        quote=quote,
        prefix=prefix,
        suffix=suffix,
        span=tuple(span) if span is not None else None,
        cited=cited,
        file_fingerprint=_digest(binding['file_fingerprint'], 'file fingerprint'),
        scope_fingerprint=_digest(binding['scope_fingerprint'], 'scope fingerprint'),
    )


def _hex(value: bytes | None) -> str | None:
    return value.hex() if value is not None else None


def _heading_locator(outline: DocumentOutline, entry: OutlineEntry) -> HeadingLocator | None:
    if entry.ordinal == 0:
        return None
    return HeadingLocator(
        path=entry.path,
        duplicate=entry.duplicate,
        own_fingerprint=entry.own_fingerprint,
        body_fingerprint=entry.body_fingerprint,
        ordinal=entry.ordinal,
        heading_count=len(outline.headings),
        slug=entry.slug,
    )


def _holding(outline: DocumentOutline, byte_offset: int) -> OutlineEntry:
    """The outline entry whose own text holds a byte offset."""
    holder = outline.entries[0]
    for entry in outline.headings:
        if entry.start <= byte_offset:
            holder = entry
        else:
            break
    return holder


def quote_spans(text: str, words: str, start: int = 0, end: int | None = None) -> Iterator[tuple[int, int]]:
    """Every character span of ``text[start:end]`` holding ``words``, overlapping
    ones included. The whitespace between words may differ in kind and length,
    as in a re-wrapped paragraph or other line endings."""
    tokens = _WORD.findall(words)
    if not tokens:
        return
    pattern = re.compile(r'(?=(' + r'\s+'.join(re.escape(token) for token in tokens) + '))')
    for match in pattern.finditer(text, start, len(text) if end is None else end):
        yield match.span(1)


def _quotes(outline: DocumentOutline, words: str, start: int = 0, end: int | None = None) -> Iterator[tuple[int, int]]:
    """``quote_spans`` in the document's text, without a match that touches a line its decoder wrote: those words
    are not the file's, so they are never quoted, and a quote of the file's own words never counts them."""
    spans = quote_spans(outline.text, words, start, end)
    written = outline.generated
    if not written:
        yield from spans
        return
    starts = [first for first, _last in written]
    for span in spans:
        # The lines are in order and apart, so only the last one starting before the match ends can touch it.
        before = bisect_left(starts, span[1]) - 1
        if before < 0 or written[before][1] <= span[0]:
            yield span


def _touches(lines: tuple[tuple[int, int], ...], span: tuple[int, int]) -> bool:
    """Whether a character span touches one of a document's decoder lines."""
    return any(start < span[1] and span[0] < end for start, end in lines)


# How many matches an ambiguity refusal places. Matches sharing one line or
# heading never reach four places, so the rest are counted, not kept or placed:
# the refusal runs under the writer lock.
_PLACED_MATCHES_MAX = 64


def _first_and_count(spans: Iterator[tuple[int, int]]) -> tuple[list[tuple[int, int]], int]:
    """The first spans an ambiguity refusal can place, and how many there are in all."""
    first = list(islice(spans, _PLACED_MATCHES_MAX))
    return first, len(first) + sum(1 for _ in spans)


def _places(outline: DocumentOutline, positions: TextPositions, found: list[tuple[int, int]]) -> str:
    """Where the first matches lie: the heading holding each, else its line."""
    places: list[str] = []
    line, counted = 1, 0
    for start, _ in found:
        entry = _holding(outline, positions.char_to_byte(start))
        if entry.ordinal:
            place = 'under ' + ' > '.join(entry.path)
        else:
            # Matches come in text order, so each stretch of text is counted once.
            line += outline.text.count('\n', counted, start)
            counted = start
            place = f'on line {line}'
        if place not in places:
            places.append(place)
        if len(places) > 3:
            break
    shown = places[:3]
    listed = shown[0] if len(shown) == 1 else ', '.join(shown[:-1]) + ' and ' + shown[-1]
    return listed + (' among others' if len(places) > 3 else '')


def _covering(outline: DocumentOutline, start: int, end: int) -> tuple[OutlineEntry, CitedScope]:
    """The smallest existing scope containing a complete UTF-8 byte span."""
    entry = _holding(outline, start)
    if end <= entry.own_end:
        return entry, 'section'
    while end > entry.subtree_end:
        entry = outline.entries[entry.parent or 0]
    return entry, 'subtree' if entry.ordinal else 'file'


def _scope_fingerprint(entry: OutlineEntry, cited: CitedScope) -> bytes:
    return entry.body_text_fingerprint if cited == 'section' else entry.subtree_fingerprint


def _char_range(positions: TextPositions, entry: OutlineEntry, *, subtree: bool) -> tuple[int, int]:
    """The character range of an entry's own text, or of its subtree."""
    end_byte = entry.subtree_end if subtree else entry.own_end
    return positions.byte_to_char(entry.start), positions.byte_to_char(end_byte)


def _covered(text: str, span: tuple[int, int], runs: list[tuple[int, int]]) -> bool:
    """Whether every character of a matched span other than whitespace lies on one of a passage's own runs, given
    as sorted character ranges: words between the runs, such as a quote marker the passage left out or a copied
    table cell, are the document's and not the passage's."""
    at, end = span
    for run_start, run_end in runs:
        if run_end <= at:
            continue
        if text[at:min(run_start, end)].strip():
            return False
        at = max(at, run_end)
        if at >= end:
            return True
    return not text[at:end].strip()


def _passage_chars(positions: TextPositions, passage: tuple[int, int]) -> tuple[int, int] | None:
    """A passage's UTF-8 byte offsets as a character range; None unless they bound whole characters of the text."""
    if passage[0] > passage[1]:
        return None
    try:
        return positions.byte_to_char(passage[0]), positions.byte_to_char(passage[1])
    except ValueError:
        return None


def locate_citation(
    outline: DocumentOutline,
    *,
    scope: str,
    path: str,
    quote: str | None = None,
    entry: int | None = None,
    passage: tuple[int, int] | None = None,
    runs: tuple[tuple[int, int], ...] | None = None,
    renewing: DocumentLocator | None = None,
) -> DocumentLocator:
    """Build the locator for one citation into one document.

    ``passage`` is where a stored passage lies, as UTF-8 byte offsets: it
    places the cited scope, and a quote must occur exactly once inside it.
    ``runs``, the byte ranges of the passage's own runs, narrows that: the
    quote's words must lie on them, never on a line the decoder wrote.
    Otherwise ``entry`` names a cited heading by outline ordinal (0
    is the whole file), and a quote must occur exactly once in the file, or
    exactly once in the cited heading's subtree; otherwise it is refused.
    ``renewing`` is the locator a citation was bound under, when a renewal
    seeks its words again: they must occur exactly once in the scope it
    names, its heading found in the current outline by the heading matcher
    (the text before the first heading when it names none), and only in that
    heading's own text when it was bound in a section. The locator keeps the
    quoted words as the document writes them.
    """
    text = outline.text
    positions = TextPositions(text)
    region_entry: OutlineEntry | None = None
    region_span: tuple[int, int] | None = None
    cited: CitedScope = 'section'
    if passage is not None:
        region_span = _passage_chars(positions, passage)
        if region_span is None:
            raise LocatorError('stale_id', f'the cited passage is not in the document; {REFIND_PASSAGE}')
        region_entry, cited = _covering(outline, *passage)
    elif renewing is not None:
        region_entry = outline.entries[0]
        if renewing.heading is not None:
            match = match_heading(outline, renewing.heading)
            if match.entry is None:
                raise LocatorError('stale_id', (
                    'the section that held the quoted words is no longer in the document, or several headings now '
                    'match it; cite the words where they are now'
                ))
            region_entry = match.entry
    elif entry is not None:
        if not 0 <= entry < len(outline.entries):
            raise LocatorError('stale_id', f'the cited heading is not in the document; {REFIND_PASSAGE}')
        region_entry = outline.entries[entry]
        cited = 'subtree' if entry else 'file'
    file_fingerprint = outline.entries[0].subtree_fingerprint
    if quote is not None:
        searched: tuple[int, ...] = region_span or ()
        if passage is not None:
            spans = _quotes(outline, quote, *region_span)
            if runs is not None:
                run_chars = sorted(chars for chars in (_passage_chars(positions, run) for run in runs) if chars)
                spans = (span for span in spans if _covered(text, span, run_chars))
            found, count = _first_and_count(spans)
            within = 'the cited passage'
        elif renewing is not None:
            searched = ((0, len(text)) if renewing.cited == 'file' else
                        _char_range(positions, region_entry, subtree=renewing.cited == 'subtree'))
            found, count = _first_and_count(_quotes(outline, quote, *searched))
            within = 'the section that held the quoted words'
        else:
            found, count = _first_and_count(_quotes(outline, quote))
            within = 'the cited document'
            if count > 1 and region_entry is not None:
                searched = _char_range(positions, region_entry, subtree=True)
                found, count = _first_and_count(_quotes(outline, quote, *searched))
                within = 'the cited heading'
        if not count:
            if any(_touches(outline.generated, span) for span in quote_spans(text, quote, *searched)):
                raise LocatorError('quote_not_found', (
                    f"target_quote is in {within} only where the file's reader wrote it, such as a page heading "
                    "or a line listing a page's links, which are not the file's words; quote the file's own words"
                ))
            raise LocatorError('quote_not_found', (
                f'target_quote does not occur in {within}; quote its words as written there '
                '(spacing and line breaks may differ)'
            ))
        if count > 1:
            raise LocatorError('ambiguous_quote', (
                f'target_quote occurs {count} times in {within}, '
                f'{_places(outline, positions, found)}; quote more of the surrounding words so it occurs once'
            ))
        char_start, char_end = found[0]
        byte_start = positions.char_to_byte(char_start)
        byte_end = positions.char_to_byte(char_end)
        holder, cited = _covering(outline, byte_start, byte_end)
        prefix, suffix = _quote_context(text, positions, holder, cited, (char_start, char_end))
        return DocumentLocator(
            scope=scope,
            path=path,
            heading=_heading_locator(outline, holder),
            # The words as the document spaces them: a later change to that
            # spacing counts, while the spacing an agent typed does not.
            quote=text[char_start:char_end],
            prefix=prefix,
            suffix=suffix,
            span=(byte_start, byte_end),
            cited=cited,
            file_fingerprint=file_fingerprint,
            scope_fingerprint=_scope_fingerprint(holder, cited),
        )
    if region_entry is None or cited == 'file':
        return DocumentLocator(
            scope=scope, path=path, heading=None, quote=None, prefix=None, suffix=None,
            span=None, cited='file', file_fingerprint=file_fingerprint,
            scope_fingerprint=file_fingerprint,
        )
    return DocumentLocator(
        scope=scope,
        path=path,
        heading=_heading_locator(outline, region_entry),
        quote=None,
        prefix=None,
        suffix=None,
        span=None,
        cited=cited,
        file_fingerprint=file_fingerprint,
        scope_fingerprint=_scope_fingerprint(region_entry, cited),
    )


@dataclass(frozen=True, slots=True)
class MappedPlace:
    """Where a stored passage lies in its document, as UTF-8 byte offsets: ``span`` runs from the start of its first
    placed run to the end of its last, a line its decoder wrote included; ``own`` holds the ranges of its own runs,
    the only words a quote binds to, in document order, and is empty when the passage holds none."""

    span: tuple[int, int]
    own: tuple[tuple[int, int], ...]


def mapped_place(outline: DocumentOutline, source_map: str | None) -> MappedPlace | None:
    """A stored passage's place, from the source map the build stored (``documents.source_maps``); the passage's
    words are never searched for. None when no run has a place, or a run is not whole numbers inside the text."""
    try:
        runs = source_maps.places(json.loads(source_map) if source_map is not None else [], len(outline.text))
    except ValueError:
        return None
    if not runs:
        return None
    positions = TextPositions(outline.text)
    placed = sorted((positions.char_to_byte(start), positions.char_to_byte(end), own) for start, end, own in runs)
    return MappedPlace((placed[0][0], max(end for _start, end, _own in placed)),
                       tuple((start, end) for start, end, own in placed if own))


def mapped_span(outline: DocumentOutline, source_map: str | None) -> tuple[int, int] | None:
    """The UTF-8 byte range a stored passage covers (``mapped_place``); None when it has no place."""
    place = mapped_place(outline, source_map)
    return None if place is None else place.span


def locate_records_file(
    *, scope: str, path: str, input_digest: bytes, quote: str | None,
) -> DocumentLocator:
    """Build the locator for one citation into a records file.

    A JSON, JSON Lines, CSV or log file stores no quote position, so it is
    cited whole, fingerprinted by the bytes it was parsed from, and never quoted.
    """
    if quote is not None:
        raise LocatorError(
            'invalid_request',
            'a records file is cited as a whole; omit target_quote', field='target_quote',
        )
    return DocumentLocator(
        scope=scope, path=path, heading=None, quote=None, prefix=None, suffix=None,
        span=None, cited='file', file_fingerprint=input_digest, scope_fingerprint=input_digest,
    )


@dataclass(frozen=True, slots=True)
class LocatorReading:
    """What a stored locator finds in its document as indexed now.

    ``heading`` is the heading of the section holding the cited words, or the
    cited heading, as titled now (None for the text before the first heading
    or the whole file), and ``entry`` its outline ordinal, which tells headings
    of the same title apart (0 for the text before the first heading, None for
    the whole file); ``span`` is where quoted words lie now. None of them is
    known when the citation is stale or its words' place is unconfirmed.
    """

    status: CitationStatus
    heading: tuple[str, ...] | None = None
    span: tuple[int, int] | None = None
    entry: int | None = None


_GONE = LocatorReading('stale')
_AMBIGUOUS = (-1, -1)


def _quote_context(
    text: str, positions: TextPositions, holder: OutlineEntry, cited: CitedScope, span: tuple[int, int],
) -> tuple[str | None, str | None]:
    """Up to CONTEXT_CHARS on each side of quoted words, within their own scope."""
    own_start, own_end = _char_range(positions, holder, subtree=cited != 'section')
    return (text[max(own_start, span[0] - CONTEXT_CHARS):span[0]] or None,
            text[span[1]:min(own_end, span[1] + CONTEXT_CHARS)] or None)


def _context_fits(text: str, span: tuple[int, int], locator: DocumentLocator) -> bool:
    """Whether a copy of quoted words could be the cited one, to tell copies apart."""
    return (
        (locator.prefix is None or text.endswith(locator.prefix, 0, span[0]))
        and (locator.suffix is None or text.startswith(locator.suffix, span[1]))
    )


def _headings_kept(holder: OutlineEntry, locator: DocumentLocator) -> bool:
    """Whether the headings above quoted words are those they had when cited."""
    return tuple(holder.path) == (() if locator.heading is None else tuple(locator.heading.path))


def _place_quote(
    outline: DocumentOutline, positions: TextPositions, locator: DocumentLocator,
    within: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    """Where the quoted words are now, as a character span: the section they
    were in decides among several copies, then the context kept beside them.
    ``within`` confines them to one passage's character range, inside which
    the section still decides. None when they are gone; ``_AMBIGUOUS`` when
    neither tells the copies apart."""
    text = outline.text
    found = _quotes(outline, locator.quote or '', *(within or ()))
    first = next(found, None)
    if first is None:
        return None
    second = next(found, None)
    if second is None:
        return first
    region = outline.entries[0] if locator.heading is None else match_heading(outline, locator.heading).entry
    bounds = _char_range(positions, region, subtree=locator.cited != 'section') if region is not None else None
    inside: list[tuple[int, int]] = []
    fitting: list[tuple[int, int]] = []
    inside_fitting: list[tuple[int, int]] = []
    # Scan every copy so a late context match can still win. Two retained
    # candidates suffice for each decision, regardless of the number of matches.
    for span in chain((first, second), found):
        in_region = bounds is not None and bounds[0] <= span[0] and span[1] <= bounds[1]
        if in_region and len(inside) < 2:
            inside.append(span)
        if _context_fits(text, span, locator):
            if len(fitting) < 2:
                fitting.append(span)
            if in_region and len(inside_fitting) < 2:
                inside_fitting.append(span)
    if len(inside) == 1:
        return inside[0]
    if inside:
        fitting = inside_fitting
    return fitting[0] if len(fitting) == 1 else _AMBIGUOUS


def read_locator(
    locator: DocumentLocator, outline: DocumentOutline | None, input_digest: bytes,
    *, passage: tuple[int, int] | None = None,
) -> LocatorReading:
    """Judge a stored locator against its document as indexed now.

    ``passage`` is where a cited imported memory's own words lie in the
    document now, as UTF-8 byte offsets: its quoted words are judged only
    there, and a quoteless citation of it by the scope holding that passage.

    ``outline`` is the text document's outline, or None for a records file,
    which is judged by the bytes it was parsed from. An edit outside the
    cited scope, the parent section's own text included, leaves the citation
    current; a renamed heading whose words remain is found by those words.
    Only a whole-file citation is judged by the file's complete normalized text;
    every other quoteless citation by its section's, with spacing intact. An edit
    that moves a heading still changes the sections it touched. Quoted words are
    judged by themselves, the context stored beside them and the headings above
    them: other edits in their section leave them current, as long as the
    document still holds them exactly as quoted. Quoted words that now occur
    more than once, where neither their section nor their context tells which
    copy was cited, stay current only while the cited section is unchanged;
    otherwise they still exist but their place is unconfirmed, so the citation
    reads as modified.
    """
    if outline is None:
        if locator.cited != 'file' or locator.quote is not None:
            return _GONE
        return LocatorReading('current' if input_digest == locator.file_fingerprint else 'modified')
    text = outline.text
    positions = TextPositions(text)
    within = _passage_chars(positions, passage) if passage is not None else None
    if passage is not None and within is None:
        return _GONE
    if locator.quote is not None:
        placed = _place_quote(outline, positions, locator, within)
        if placed is None:
            return _GONE
        if placed == _AMBIGUOUS:
            region = outline.entries[0] if locator.heading is None else match_heading(outline, locator.heading).entry
            if region is not None:
                # The cited heading vouches for the words only where it holds a copy the author wrote: its fingerprint
                # leaves out its own heading line, and a renamed heading is matched by the words beneath it. Inside
                # the passage, when the citation is of one.
                start, end = _char_range(positions, region, subtree=locator.cited != 'section')
                if not any(start <= first and last <= end
                           for first, last in _quotes(outline, locator.quote, *(within or ()))):
                    region = None
            if region is not None and _scope_fingerprint(region, locator.cited) == locator.scope_fingerprint:
                return LocatorReading('current', region.path or None, entry=region.ordinal)
            return LocatorReading('modified')
        byte_start, byte_end = positions.char_to_byte(placed[0]), positions.char_to_byte(placed[1])
        holder, cited = _covering(outline, byte_start, byte_end)
        current = _headings_kept(holder, locator) and (
            _scope_fingerprint(holder, cited) == locator.scope_fingerprint
            # Exact words keep a re-indented or re-wrapped quote from passing
            # as unchanged; a quote stored with other spacing than the
            # document's falls back to its section.
            or (text[placed[0]:placed[1]] == locator.quote.replace('\r\n', '\n')
                and _quote_context(text, positions, holder, cited, placed) == (locator.prefix, locator.suffix))
        )
        return LocatorReading(
            'current' if current else 'modified', holder.path or None, (byte_start, byte_end), holder.ordinal,
        )
    if locator.cited == 'file':
        return LocatorReading('current' if outline.entries[0].subtree_fingerprint == locator.file_fingerprint else 'modified')
    if passage is not None:
        entry = _covering(outline, *passage)[0]
    elif locator.heading is None:
        entry = outline.entries[0]
    else:
        match = match_heading(outline, locator.heading)
        if match.entry is None:
            return LocatorReading('modified') if match.ambiguous else _GONE
        entry = match.entry
    scope = _scope_fingerprint(entry, locator.cited)
    return LocatorReading(
        'current' if scope == locator.scope_fingerprint else 'modified', entry.path or None, entry=entry.ordinal,
    )


__all__ = [
    'CONTEXT_CHARS',
    'LOCATOR_FIELDS',
    'REFIND_PASSAGE',
    'CitationStatus',
    'CitedScope',
    'DocumentLocator',
    'LocatorError',
    'LocatorReading',
    'MappedPlace',
    'locate_citation',
    'locate_records_file',
    'locator_from_binding',
    'mapped_place',
    'mapped_span',
    'quote_spans',
    'read_locator',
]
