"""What can replace a citation refused for its quote: whole citations, each looked up and bound first as the request that
sends it will be.

Only a file's words are offered. A refusal never repeats a memory's.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from functools import cached_property
from itertools import batched, chain, islice

from daecore.documents.identity import heading_id
from daecore.documents.locators import quote_copies
from daecore.documents.quote_repairs import PlacedCopy, WiderQuotes, placed_copies, standing_part
from daecore.documents.source_quotes import whole_spans
from daecore.documents.text import TextPositions
from daecore.memory.citation_resolution import CITATION_FAULTS, CitationTargets, RefusedCitation
from daecore.memory.records.citation_inputs import CITATION_PATH_MAX_CHARS
from daecore.memory.records.citations import (
    CITATION_QUOTE_MAX_CHARS,
    CitationError,
    CitationInput,
    CitationTarget,
    DocumentTarget,
    bind_target,
    quote_span,
)

COPIES_MAX = 1000
"""Words that stand more often than this say too little for a list of places to help."""
WIDENED_MAX = 200
"""Among more copies than this, no lines are sought around each, since each is compared with every other."""
LOOKED_UP_TOGETHER = 8
"""Copies whose citations are looked up in one read, about as many as a reply shows."""

ResolverFor = Callable[[Sequence[CitationInput]], Callable]
"""How the refused request looks its citations up, for others it could send."""


def _quoted_file(refused: RefusedCitation) -> DocumentTarget | None:
    """The file a refused quote was sought in as new words; None for a memory, a renewal or a file kept without text."""
    target = refused.target
    document = None if target is None or target.id.startswith('imp_') else target.document
    if document is None or document.renewing is not None or refused.item.target_quote is None:
        return None
    return document if document.outline is not None or document.source_text is not None else None


def _text(document: DocumentTarget) -> str:
    return document.outline.text if document.outline is not None else document.source_text or ''


def part_found(refused: RefusedCitation, *, until: float) -> str | None:
    """The part of a missing quote that does stand where it was sought, found ``until`` that time on the performance
    clock."""
    document = _quoted_file(refused) if refused.error.code == 'quote_not_found' else None
    if document is None:
        return None
    part = standing_part(_text(document), refused.item.target_quote or '', until=until)
    return part if part is not None and _stands(refused.target, part) else None


def _stands(target: CitationTarget, words: str) -> bool:
    """Whether words stand in a target as the file's own, once or more."""
    try:
        bind_target(target, words)
    except CitationError as exc:
        return exc.code == 'ambiguous_quote'
    return True


def citation_choices(refused: RefusedCitation, resolver_for: ResolverFor, *, until: float) -> Iterator[CitationInput]:
    """A citation for each copy of a repeated quote that something names alone, each once, in the order the file holds
    them, found ``until`` that time on the performance clock."""
    document = _quoted_file(refused)
    copies = [] if document is None else _copies(document, refused.item.target_quote or '')
    if document is None or not 1 < len(copies) <= COPIES_MAX:
        return
    ways, offered = _Ways(_as_sent_again(refused), document, copies), set[CitationInput]()
    for copy, landing in _looked_up(ways, document, copies, resolver_for):
        if time.perf_counter() > until:
            return
        found = next((way for way in ways.to(copy) if way not in offered and landing.on(copy.span, way)), None)
        if found is not None:
            offered.add(found)
            yield found


def _looked_up(
    ways: _Ways, document: DocumentTarget, copies: Sequence[PlacedCopy], resolver_for: ResolverFor,
) -> Iterator[tuple[PlacedCopy, _Landing]]:
    """Each copy with what looks up the citations that may name it, read for a few copies at a time."""
    for few in batched(copies, LOOKED_UP_TOGETHER):
        landing = _Landing(document, resolver_for([ways.item, *chain.from_iterable(map(ways.by_heading, few))]))
        yield from ((copy, landing) for copy in few)


def _as_sent_again(refused: RefusedCitation) -> CitationInput:
    """The citation the request wrote, without a ``source_quote`` its memory does not hold once: a choice that kept it
    would be refused again."""
    if refused.item.source_quote is None:
        return refused.item
    try:
        quote_span(refused.text, refused.item.source_quote, role='source_quote', within="the memory's body")
    except CitationError:
        return replace(refused.item, source_quote=None)
    return refused.item


def _copies(document: DocumentTarget, quote: str) -> list[PlacedCopy]:
    """Where a repeated quote stands, one copy past the most that are told apart at the latest."""
    if document.outline is None:
        text = _text(document)
        return [PlacedCopy(span, (0, len(text))) for span in islice(whole_spans(text, quote), COPIES_MAX + 1)]
    found, bounds = quote_copies(
        document.outline, quote, entry=document.entry, passage=document.passage, runs=document.runs)
    copies = placed_copies(document.outline, list(islice(found, COPIES_MAX + 1)))
    if document.passage is None:
        return copies
    # A heading over a passage also holds words outside it, which were not counted.
    return [PlacedCopy(copy.span, (max(copy.around[0], bounds[0]), min(copy.around[1], bounds[1]))) for copy in copies]


class _Ways:
    """How a request can cite one copy alone: under a heading that holds no other, or by the whole lines around it."""

    def __init__(self, item: CitationInput, document: DocumentTarget, copies: list[PlacedCopy]) -> None:
        self.item, self._document, self._copies = item, document, copies

    def to(self, copy: PlacedCopy) -> Iterator[CitationInput]:
        """The citations that may name one copy, best first. A heading keeps the quote as short as it was sent, but an
        id does not say which heading it names, so a request that named the file by id is shown the lines first."""
        ways = (self.by_heading, self._by_lines) if self.item.target_path is not None else (self._by_lines, self.by_heading)
        return chain.from_iterable(way(copy) for way in ways)

    def by_heading(self, copy: PlacedCopy) -> list[CitationInput]:
        """The headings over a copy that hold no other: each as a path names it, then the nearest by its id. A title such
        as "Step 2" says which place it is, while the slug of a repeated one, such as ``checks-1``, does not."""
        document, by_path = self._document, list[CitationInput]()
        if self.item.target_path is not None:
            file = self.item.target_path.partition('#')[0]
            names = [entry.title for entry in copy.headings] + [entry.slug for entry in copy.headings]
            by_path = [replace(self.item, target_path=path) for name in names
                       if name and len(path := f'{file}#{name}') <= CITATION_PATH_MAX_CHARS]
        return by_path + [replace(self.item, target_path=None, target_id=heading_id(
            document.scope, document.path, heading.path, heading.duplicate)) for heading in copy.headings[:1]]

    def _by_lines(self, copy: PlacedCopy) -> Iterator[CitationInput]:
        if (wider := self._wider and self._wider.around(copy.span, copy.around)) is not None:
            yield replace(self.item, target_quote=wider)

    @cached_property
    def _wider(self) -> WiderQuotes | None:
        return None if len(self._copies) > WIDENED_MAX else WiderQuotes(
            _text(self._document), [copy.span for copy in self._copies], most=CITATION_QUOTE_MAX_CHARS)


class _Landing:
    """Where the citations a request could send would land."""

    def __init__(self, document: DocumentTarget, corpus_resolver: Callable) -> None:
        self._file, self._positions = (document.scope, document.path), TextPositions(_text(document))
        self._targets = CitationTargets(None, corpus_resolver)

    def on(self, copy: tuple[int, int], item: CitationInput) -> bool:
        """Whether a citation is accepted and binds to this copy. A heading's title can also name another place, such as an
        anchor of that name."""
        start, end = self._bound(item) or (0, 0)
        return start <= self._positions.char_to_byte(copy[0]) and self._positions.char_to_byte(copy[1]) <= end

    def _bound(self, item: CitationInput) -> list[int] | None:
        """The bytes of this file that a citation binds; None when it is refused or leads to another file."""
        try:
            target = self._targets.resolve(item)
            _target, span, _quote = bind_target(target, item.target_quote)
        except CitationError as exc:
            if exc.code not in CITATION_FAULTS:
                raise
            return None
        document = target.document
        return span if document is not None and (document.scope, document.path) == self._file else None


__all__ = ['ResolverFor', 'citation_choices', 'part_found']
