"""Citation locators: what a citation remembers of the document words it cites, and what became of them."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import chain
from typing import Any, Literal

from daecore.digests import is_sha256
from daecore.documents import source_maps
from daecore.documents._quoted_words import (
    CONTEXT_CHARS,
    CitedScope,
    Span,
    byte_span_chars,
    char_range,
    covered,
    covering,
    first_and_count,
    named_places,
    quote_context,
    quote_spans,
    scope_fingerprint,
    touches,
    written_spans,
)
from daecore.documents.outline import DocumentOutline, HeadingLocator, OutlineEntry, match_heading
from daecore.documents.text import TextPositions

CitationStatus = Literal['current', 'modified', 'stale']
"""Whether cited text reads as it did, still stands beside or among changed text, or is gone from what is indexed."""

REFIND_PASSAGE = 'find the passage again with recall or browse and cite the id it has now'
"""What an agent does about a citation whose passage changed or moved."""


class LocatorError(ValueError):
    """Cited words cannot be placed in the document; ``code`` is stable."""

    def __init__(self, code: str, message: str, *, field: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.field = field


# -- the stored record -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DocumentLocator:
    """Where one citation points inside one document, as it was when cited; never rewritten."""

    scope: str  # A workspace, or the import source of a mirrored note file.
    path: str
    heading: HeadingLocator | None
    quote: str | None
    prefix: str | None
    suffix: str | None
    span: Span | None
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
        """What names the cited words across rebuilds: the document and the section holding the quote or the cited
        heading. Fingerprints and positions stay out, so citing the same words after an unrelated edit is the same
        citation, while the same words in two sections are two."""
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


def _hex(value: bytes | None) -> str | None:
    return value.hex() if value is not None else None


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


def _titles(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or any(type(title) is not str for title in value):
        raise ValueError('locator heading path must be a non-empty list of titles')
    return tuple(value)


def _heading_from_binding(heading: Any) -> HeadingLocator | None:
    if heading is None:
        return None
    if not isinstance(heading, dict) or set(heading) != _HEADING_FIELDS:
        raise ValueError('locator heading must contain exactly ' + ', '.join(sorted(_HEADING_FIELDS)))
    titles = _titles(heading['path'])
    # A heading of punctuation or symbols alone has an empty slug.
    slug = heading['slug']
    if slug is not None and type(slug) is not str:
        raise ValueError('locator heading slug must be text or null')
    read = HeadingLocator(
        path=titles,
        duplicate=_count(heading['duplicate'], 'heading duplicate'),
        own_fingerprint=_digest(heading['own_fingerprint'], 'heading own fingerprint'),
        body_fingerprint=_digest(heading['body_fingerprint'], 'heading body fingerprint'),
        ordinal=_count(heading['ordinal'], 'heading ordinal'),
        heading_count=_count(heading['heading_count'], 'heading count'),
        slug=slug,
    )
    if not 1 <= read.ordinal <= read.heading_count:
        raise ValueError('locator heading ordinal must name one of the recorded headings')
    if read.duplicate >= read.heading_count:
        raise ValueError('locator heading duplicate must be less than the heading count')
    return read


def _require_heading_for(cited: CitedScope, heading: HeadingLocator | None) -> None:
    """A section may have no heading, as the text before the first one."""
    if cited == 'file' and heading is not None:
        raise ValueError('a file-scoped locator has no heading')
    if cited == 'subtree' and heading is None:
        raise ValueError('a subtree-scoped locator cites a heading')


def _context_from_binding(binding: dict[str, Any], quote: str | None) -> tuple[str | None, str | None]:
    context = tuple(_text(binding[name], name, optional=True) for name in ('prefix', 'suffix'))
    if quote is None and context != (None, None):
        raise ValueError('quote context requires a quote')
    return context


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
    heading = _heading_from_binding(binding['heading'])
    _require_heading_for(cited, heading)
    prefix, suffix = _context_from_binding(binding, quote)
    return DocumentLocator(
        scope=_text(binding['scope'], 'scope', optional=False),
        path=_text(binding['path'], 'path', optional=False),
        heading=heading,
        quote=quote,
        prefix=prefix,
        suffix=suffix,
        span=tuple(span) if span is not None else None,
        cited=cited,
        file_fingerprint=_digest(binding['file_fingerprint'], 'file fingerprint'),
        scope_fingerprint=_digest(binding['scope_fingerprint'], 'scope fingerprint'),
    )


# -- citing ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Region:
    """The part of a document a citation names: its entry and scope, and where its quote is sought."""

    entry: OutlineEntry
    cited: CitedScope
    within: str  # How a refusal names the part.
    bounds: Span | tuple[()] = ()  # Its characters; the whole document when empty.
    runs: list[Span] | None = None  # A passage's own characters, the only ones a quote binds to.
    narrower: _Region | None = None  # Decides when this part holds the quote more than once.
    repair: str = 'quote more of the surrounding words'  # What makes a repeated quote occur once here.


class _Placing:
    """One citation being placed in one document."""

    def __init__(self, outline: DocumentOutline, scope: str, path: str) -> None:
        self._outline, self._scope, self._path = outline, scope, path
        self._positions = TextPositions(outline.text)

    def passage(self, passage: Span, runs: tuple[Span, ...] | None) -> _Region:
        bounds = byte_span_chars(self._positions, passage)
        if bounds is None:
            raise LocatorError('stale_id', f'the cited passage is not in the document; {REFIND_PASSAGE}')
        own = None if runs is None else sorted(filter(None, (byte_span_chars(self._positions, run) for run in runs)))
        return _Region(*covering(self._outline, *passage), 'the cited passage', bounds, own)

    def renewed(self, renewing: DocumentLocator) -> _Region:
        """The scope a citation was bound under, its heading found in the outline as it is now."""
        entry = self._outline.entries[0]
        if renewing.heading is not None:
            entry = match_heading(self._outline, renewing.heading).entry
            if entry is None:
                raise LocatorError('stale_id', (
                    'the section that held the quoted words is no longer in the document, or several headings now '
                    'match it; cite the words where they are now'
                ))
        bounds = () if renewing.cited == 'file' else char_range(
            self._positions, entry, subtree=renewing.cited == 'subtree')
        return _Region(entry, 'section', 'the section that held the quoted words', bounds)

    def named(self, ordinal: int) -> _Region:
        """The whole document, narrowed to a named heading when the document holds the quote more than once."""
        if not 0 <= ordinal < len(self._outline.entries):
            raise LocatorError('stale_id', f'the cited heading is not in the document; {REFIND_PASSAGE}')
        entry = self._outline.entries[ordinal]
        document = _Region(entry, 'subtree' if ordinal else 'file', 'the cited document')
        if self._outline.headings:
            document = replace(document, repair=f'name the heading that holds yours, or {document.repair},')
        if not ordinal:
            return document
        bounds = char_range(self._positions, entry, subtree=True)
        return replace(document, narrower=replace(document, within='the cited heading', bounds=bounds))

    def matches(self, quote: str, region: _Region) -> Iterator[Span]:
        spans = written_spans(self._outline, quote, *region.bounds)
        if region.runs is None:
            return spans
        return (span for span in spans if covered(self._outline.text, span, region.runs))

    def find(self, quote: str, region: _Region) -> Span:
        """The characters of the only copy of ``quote`` in the region."""
        found, count = first_and_count(self.matches(quote, region))
        if count > 1 and region.narrower is not None:
            region = region.narrower
            found, count = first_and_count(self.matches(quote, region))
        if not count:
            raise self._absent(quote, region)
        if count > 1:
            raise LocatorError('ambiguous_quote', (
                f'target_quote occurs {count} times in {region.within}, '
                f'{named_places(self._outline, self._positions, found)}; {region.repair} so it occurs once'
            ))
        return found[0]

    def _absent(self, quote: str, region: _Region) -> LocatorError:
        text = self._outline.text
        if any(touches(self._outline.generated, span) for span in quote_spans(text, quote, *region.bounds)):
            return LocatorError('quote_not_found', (
                f"target_quote is in {region.within} only where the file's reader wrote it, such as a page heading "
                "or a line listing a page's links, which are not the file's words; quote the file's own words"
            ))
        return LocatorError('quote_not_found', (
            f'target_quote does not occur in {region.within}; quote its words as written there '
            '(spacing and line breaks may differ)'
        ))

    def quoting(self, words: Span) -> DocumentLocator:
        """The locator of the words at a character span, kept as the document spaces them: a later change to that
        spacing counts, while the spacing an agent typed does not."""
        span = self._positions.char_to_byte(words[0]), self._positions.char_to_byte(words[1])
        entry, cited = covering(self._outline, *span)
        scope = char_range(self._positions, entry, subtree=cited != 'section')
        prefix, suffix = quote_context(self._positions, scope, words)
        return DocumentLocator(
            scope=self._scope, path=self._path, heading=_heading_locator(self._outline, entry),
            quote=self._outline.text[slice(*words)], prefix=prefix, suffix=suffix, span=span, cited=cited,
            file_fingerprint=self._outline.entries[0].subtree_fingerprint,
            scope_fingerprint=scope_fingerprint(entry, cited),
        )

    def whole(self, region: _Region) -> DocumentLocator:
        """The locator of a region cited without a quote."""
        entry, cited = region.entry, region.cited
        if cited == 'file':
            entry = self._outline.entries[0]
        return DocumentLocator(
            scope=self._scope, path=self._path, heading=_heading_locator(self._outline, entry),
            quote=None, prefix=None, suffix=None, span=None, cited=cited,
            file_fingerprint=self._outline.entries[0].subtree_fingerprint,
            scope_fingerprint=scope_fingerprint(entry, cited),
        )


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


def locate_citation(
    outline: DocumentOutline,
    *,
    scope: str,
    path: str,
    quote: str | None = None,
    entry: int | None = None,
    passage: Span | None = None,
    runs: tuple[Span, ...] | None = None,
    renewing: DocumentLocator | None = None,
) -> DocumentLocator:
    """Build the locator for one citation into one document; its quote must occur exactly once where it is sought.

    ``passage`` seeks it inside a stored passage's UTF-8 byte offsets, on the passage's own ``runs`` when given.
    ``renewing`` seeks it only in the scope another locator was bound under. Otherwise ``entry``, a heading's outline
    ordinal (0 is the whole file), decides when the file holds the quote more than once.
    """
    placing = _Placing(outline, scope, path)
    if passage is not None:
        region = placing.passage(passage, runs)
    elif renewing is not None:
        region = placing.renewed(renewing)
    else:
        region = placing.named(entry or 0)
    return placing.whole(region) if quote is None else placing.quoting(placing.find(quote, region))


def quote_copies(
    outline: DocumentOutline, quote: str, *, entry: int | None, passage: Span | None, runs: tuple[Span, ...] | None,
) -> tuple[Iterator[Span], Span]:
    """Every copy of a quote ``locate_citation`` could not place, and the characters it was sought in: a passage, the
    heading named, or the whole document when that heading holds none."""
    placing = _Placing(outline, '', '')
    region = placing.named(entry or 0) if passage is None else placing.passage(passage, runs)
    if region.narrower is not None and next(placing.matches(quote, region.narrower), None) is not None:
        region = region.narrower
    return placing.matches(quote, region), region.bounds or (0, len(outline.text))


def locate_words(outline: DocumentOutline, words: Span, *, scope: str, path: str) -> DocumentLocator:
    """Build the locator for the words at a character span the caller found."""
    return _Placing(outline, scope, path).quoting(words)


@dataclass(frozen=True, slots=True)
class MappedPlace:
    """Where a stored passage lies in its document, as UTF-8 byte offsets: ``span`` from its first placed run to its
    last, lines its decoder wrote included, and ``own`` its own runs in document order, the only ones a quote binds to."""

    span: Span
    own: tuple[Span, ...]


def mapped_place(outline: DocumentOutline, source_map: str | None) -> MappedPlace | None:
    """A stored passage's place, from the source map the build stored (``documents.source_maps``). None when no run
    has a place, or a run is not whole numbers inside the text."""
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


def mapped_span(outline: DocumentOutline, source_map: str | None) -> Span | None:
    """The UTF-8 byte range a stored passage covers (``mapped_place``); None when it has no place."""
    place = mapped_place(outline, source_map)
    return None if place is None else place.span


def locate_records_file(
    *, scope: str, path: str, input_digest: bytes, quote: str | None,
) -> DocumentLocator:
    """Build the locator for one citation of a JSON, JSON Lines, CSV or log file, which stores no quote position: it is
    cited whole, by the bytes it was parsed from."""
    if quote is not None:
        raise LocatorError(
            'invalid_request',
            'a records file named by id is cited as a whole: omit target_quote, or name the file by target_path to '
            'quote it', field='target_quote',
        )
    return DocumentLocator(
        scope=scope, path=path, heading=None, quote=None, prefix=None, suffix=None,
        span=None, cited='file', file_fingerprint=input_digest, scope_fingerprint=input_digest,
    )


# -- reading -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LocatorReading:
    """What a stored locator finds in its document as indexed now.

    ``heading`` is the title path of the section holding the cited words, None before the first heading or for a whole
    file, and ``entry`` its outline ordinal, which tells headings of one title apart. ``span`` is where quoted words lie.
    None of them is known when the citation is stale or the words' place is unconfirmed.
    """

    status: CitationStatus
    heading: tuple[str, ...] | None = None
    span: Span | None = None
    entry: int | None = None


_GONE = LocatorReading('stale')
_AMBIGUOUS = (-1, -1)


def _context_fits(text: str, span: Span, locator: DocumentLocator) -> bool:
    """Whether a copy of quoted words could be the cited one, to tell copies apart."""
    return (
        (locator.prefix is None or text.endswith(locator.prefix, 0, span[0]))
        and (locator.suffix is None or text.startswith(locator.suffix, span[1]))
    )


class _Reading:
    """One stored locator read against its text document, or against one passage of it."""

    def __init__(self, locator: DocumentLocator, outline: DocumentOutline, passage: Span | None) -> None:
        self._locator, self._outline, self._passage = locator, outline, passage
        self._positions = TextPositions(outline.text)
        self.within = byte_span_chars(self._positions, passage) if passage is not None else ()

    def _cited_entry(self) -> OutlineEntry | None:
        """The section the citation was bound under, None when no heading matches it."""
        heading = self._locator.heading
        return self._outline.entries[0] if heading is None else match_heading(self._outline, heading).entry

    def _entry_chars(self, entry: OutlineEntry) -> Span:
        return char_range(self._positions, entry, subtree=self._locator.cited != 'section')

    def _copies(self) -> Iterator[Span]:
        return written_spans(self._outline, self._locator.quote or '', *self.within)

    def _place(self) -> Span | None:
        """The quoted words' characters now: among several copies the section they were in decides, then the context
        kept beside them. None when they are gone, ``_AMBIGUOUS`` when neither tells the copies apart."""
        copies = self._copies()
        first, second = next(copies, None), next(copies, None)
        if second is None:
            return first
        entry = self._cited_entry()
        bounds = self._entry_chars(entry) if entry is not None else (0, -1)
        inside: list[Span] = []
        fitting: list[Span] = []
        both: list[Span] = []
        # Scan every copy, so a late one whose context fits still wins, but keep only the two each decision needs.
        for span in chain((first, second), copies):
            held = bounds[0] <= span[0] and span[1] <= bounds[1]
            fits = _context_fits(self._outline.text, span, self._locator)
            for kept, wanted in ((inside, held), (fitting, fits), (both, held and fits)):
                if wanted and len(kept) < 2:
                    kept.append(span)
        if len(inside) == 1:
            return inside[0]
        decisive = both if inside else fitting
        return decisive[0] if len(decisive) == 1 else _AMBIGUOUS

    def quote(self) -> LocatorReading:
        """Quoted words are judged by themselves, the context stored beside them and the headings above them."""
        placed = self._place()
        if placed is None:
            return _GONE
        if placed == _AMBIGUOUS:
            return self._unplaced()
        span = self._positions.char_to_byte(placed[0]), self._positions.char_to_byte(placed[1])
        entry, cited = covering(self._outline, *span)
        cited_path = () if self._locator.heading is None else tuple(self._locator.heading.path)
        current = tuple(entry.path) == cited_path and (
            scope_fingerprint(entry, cited) == self._locator.scope_fingerprint or self._unchanged(entry, cited, placed))
        return LocatorReading('current' if current else 'modified', entry.path or None, span, entry.ordinal)

    def _unchanged(self, entry: OutlineEntry, cited: CitedScope, placed: Span) -> bool:
        """Whether the words and their context are exactly as stored. Exact words keep a re-indented quote from
        passing; one stored with other spacing than the document's falls back to its section."""
        scope = char_range(self._positions, entry, subtree=cited != 'section')
        return (self._outline.text[slice(*placed)] == self._locator.quote.replace('\r\n', '\n')
                and quote_context(self._positions, scope, placed) == (self._locator.prefix, self._locator.suffix))

    def _unplaced(self) -> LocatorReading:
        """Words whose copies cannot be told apart stay current only while the cited section is unchanged and holds a
        copy the author wrote: its fingerprint leaves out its heading line, and a renamed heading still matches."""
        entry = self._cited_entry()
        if entry is not None and scope_fingerprint(entry, self._locator.cited) == self._locator.scope_fingerprint:
            start, end = self._entry_chars(entry)
            if any(start <= first and last <= end for first, last in self._copies()):
                return LocatorReading('current', entry.path or None, entry=entry.ordinal)
        return LocatorReading('modified')

    def scope(self) -> LocatorReading:
        """A citation without a quote is judged by its section, its subtree or the whole file."""
        locator = self._locator
        if locator.cited == 'file':
            same = self._outline.entries[0].subtree_fingerprint == locator.file_fingerprint
            return LocatorReading('current' if same else 'modified')
        if self._passage is not None:
            entry = covering(self._outline, *self._passage)[0]
        elif (entry := self._cited_entry()) is None:
            ambiguous = match_heading(self._outline, locator.heading).ambiguous
            return LocatorReading('modified') if ambiguous else _GONE
        same = scope_fingerprint(entry, locator.cited) == locator.scope_fingerprint
        return LocatorReading('current' if same else 'modified', entry.path or None, entry=entry.ordinal)


def read_locator(
    locator: DocumentLocator, outline: DocumentOutline | None, input_digest: bytes,
    *, passage: Span | None = None,
) -> LocatorReading:
    """Judge a stored locator against its document as indexed now.

    ``outline`` is None for a records file, which is judged by the bytes it was parsed from. ``passage`` is where a
    cited imported memory's own words lie now, as UTF-8 byte offsets: the citation is judged only there.
    """
    if outline is None:
        if locator.cited != 'file' or locator.quote is not None:
            return _GONE
        return LocatorReading('current' if input_digest == locator.file_fingerprint else 'modified')
    reading = _Reading(locator, outline, passage)
    if reading.within is None:
        return _GONE
    return reading.scope() if locator.quote is None else reading.quote()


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
    'locate_words',
    'locator_from_binding',
    'mapped_place',
    'mapped_span',
    'quote_copies',
    'quote_spans',
    'read_locator',
]
