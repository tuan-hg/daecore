"""Fit source runs and their optional continuations to an exact token limit."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise

from daecore.chunking.counter import CompositeTotalTokenCounter, DocumentCounter, TokenOffsets
from daecore.chunking.structural import continuation_layout
from daecore.documents.model import DocumentUnit, FencedCodeUnit
from daecore.documents.ranges import DocumentText, Passage
from daecore.input_budget import charge


@dataclass(frozen=True)
class Frame:
    before: Passage
    after: Passage

    def wrap(self, body: Passage) -> Passage:
        return Passage.join(self.before, body, self.after)


class Fit:
    def __init__(self, counter: CompositeTotalTokenCounter | DocumentCounter, limit: int, document: DocumentText,
                 *, parallel: bool = True):
        self.counter = counter
        self.parallel = parallel
        self.name = counter.offset_tokenizer
        self.limit = limit
        self.empty = Passage(document, ())
        self.bare = Frame(self.empty, self.empty)
        self.position = 0

    def measure(self, texts, *, offset_tokenizer=None, search=False):
        """Charge prefix search by input characters. All encodes observe the file deadline."""
        charge(work=sum(map(len, texts)) + len(texts) if search else 0)
        result = self.counter.measure_batch(texts, offset_tokenizer=offset_tokenizer, parallel=self.parallel)
        charge()
        return result

    def count(self, text: str, *, search=False) -> int:
        return self.measure([text], search=search).totals[0]

    def fresh(self, body, frame, overlap=None, *, unit_total=None):
        """Try the whole source on a fresh passage, shedding frame before overlap."""
        with_overlap = Passage.join(overlap, body) if overlap else body
        if frame.before.text or frame.after.text:
            framed = frame.wrap(with_overlap)
            if self.count(framed.text) <= self.limit:
                return framed, overlap is not None
        if overlap and self.count(with_overlap.text) <= self.limit:
            return with_overlap, True
        total = unit_total if unit_total is not None else self.count(body.text)
        if total <= self.limit:
            return body, False
        return None, False

    def frame(self, section, header=None, opening=None, closing=None, label=None) -> Frame:
        # Priority for shortening is independent of where a closing fence is printed.
        parts = [section, header or self.empty, opening or self.empty, closing or self.empty, label or self.empty]
        cap = self.limit // 8

        def text():
            return ''.join(parts[i].text for i in (0, 1, 2, 4, 3))

        generated = text()
        for index, part in enumerate(parts):
            if not generated or self.count(generated) <= cap:
                break
            if not part.text:
                continue
            parts[index] = self.empty
            generated = text()
            rest = self.count(generated) if generated else 0
            if rest >= cap:
                continue
            offsets, = self.measure([part.text], offset_tokenizer=self.name).offsets
            end = offsets.propose_prefix(cap - rest)
            while end:
                shortened = part.slice(0, end)
                if end < len(part.text) and part.text.endswith('\n') and not shortened.text.endswith('\n'):
                    shortened = Passage.join(shortened, part.slice(len(part.text) - 1, len(part.text)))
                parts[index] = shortened
                if self.count(text()) <= cap:
                    break
                end //= 2
            else:
                parts[index] = self.empty
            generated = text()
        return Frame(Passage.join(parts[0], parts[1], parts[2], parts[4]), parts[3])

    def hard_cut(self, text, start, offsets, decorate):
        """Verify a framed offset proposal, then search bare prefixes within the file budget."""
        sample = decorate(start + 1)
        decoration = sample.before.text + sample.after.text
        reserve = max(0, self.count(decoration, search=True) - offsets.special_tokens) if decoration else 0
        budget = max(0, self.limit - reserve)
        while (cut := offsets.propose_prefix(budget, start=start)) is not None:
            wrap = decorate(cut)
            if self.count(wrap.before.text + text[start:cut] + wrap.after.text, search=True) <= self.limit:
                return cut, wrap
            if budget == 0:
                break
            budget //= 2
        raw_end = offsets.propose_prefix(self.limit, start=start)
        if raw_end is not None and self.count(text[start:raw_end], search=True) <= self.limit:
            return raw_end, self.bare
        # One failed prefix says nothing about longer prefixes. Cap the size
        # of each batch as well as the cumulative work admitted by measure().
        first = start + 1
        while first <= len(text):
            width = max(1, min(32, 65536 // (first - start + 31)))
            stop = min(len(text) + 1, first + width)
            totals = self.measure([text[start:i] for i in range(first, stop)], search=True).totals
            for i in range(len(totals) - 1, -1, -1):
                if totals[i] <= self.limit:
                    return first + i, self.bare
            first = stop
        return None, None


def _table_header(body: Passage, unit: DocumentUnit, header_end: int) -> Passage:
    """Repeat the written header and separator. Give each cell's words their own origin."""
    base = unit.span.start
    cuts = [base]
    for cell in unit.cells:
        if cell.span.start >= base + header_end:
            break
        cuts.extend((cell.span.start, cell.span.end))
    cuts.append(base + header_end)
    doc = body.document
    parts = [Passage.generated(doc, doc.text[a:b], 'table header', origin=(a, b))
             for a, b in pairwise(cuts) if a < b]
    return Passage.join(*parts)


def _near(ends, start, guess):
    """Try the nearest structural cut within the proposal, then earlier cuts."""
    first = bisect_right(ends, start)
    stop = bisect_right(ends, guess)
    for index in range(stop - 1, first - 1, -1):
        yield ends[index]


def split_unit(fit: Fit, unit: DocumentUnit, body: Passage, offsets: TokenOffsets,
               section: Passage, suffix: str) -> Iterator[tuple[Passage | None, int]]:
    """Yield verified advancing pieces, or the document position where no bare prefix fits."""
    text = body.text
    size = len(text)
    marker = unit.marker if isinstance(unit, FencedCodeUnit) else ''
    header_row = unit.cells[0].row if unit.cells else None
    body_start = next((c.span.start - unit.span.start for c in unit.cells if c.row > header_row), None)
    layout = continuation_layout(text, unit.kind, suffix, fence_marker=marker,
                                 cell_ends=(c.span.end - unit.span.start for c in unit.cells), body_start=body_start)
    header = _table_header(body, unit, layout.header_end) if layout.header_end else None
    opening = closing = None
    if layout.opening:
        origin = (unit.span.start, unit.span.start + len(layout.opening))
        opening = Passage.generated(body.document, layout.opening + '\n', 'reopened fence', origin=origin)
        closing = Passage.generated(body.document, layout.closer, 'closing fence', origin=origin)

    def next_piece(start, number, continued):
        repeat = header if start >= layout.header_end else None
        reopen = opening if start else None
        label = Passage.generated(body.document, f'segment {number}\n', 'segment label')
        frames = {}

        def frame(end, hard):
            needs_close = closing is not None and (end < size or not layout.closed)
            newline = needs_close and text[end - 1] != '\n'
            key = hard, needs_close, newline
            if key not in frames:
                tail = closing if needs_close else None
                if newline:
                    tail = Passage.join(Passage.generated(body.document, '\n', 'closing fence'), tail)
                frames[key] = fit.frame(section, repeat, reopen, tail, label if hard else None)
            return frames[key]

        def fits(end, wrap):
            return fit.count(wrap.before.text + text[start:end] + wrap.after.text, search=True) <= fit.limit

        def available(hard):
            sample = frame(min(start + 1, size), hard)
            decoration = sample.before.text + sample.after.text
            reserve = max(0, fit.count(decoration) - offsets.special_tokens) if decoration else 0
            return max(0, fit.limit - reserve)

        raw_end = offsets.propose_prefix(fit.limit, start=start)
        # First try the entire remaining unit when the offset estimate reaches it.
        # A label stays with the final continuation of a split line or word.
        if raw_end == size:
            wrap = frame(size, continued)
            if fits(size, wrap):
                return size, wrap, False
        guess = offsets.propose_prefix(available(continued), start=start)
        for boundaries in layout.boundaries:
            for cut in _near(boundaries, start, guess or start):
                wrap = frame(cut, continued)
                if fits(cut, wrap):
                    return cut, wrap, False
            # Keep a whole line even when its frame costs the remaining room.
            for cut in _near(boundaries, start, raw_end or start):
                if fits(cut, fit.bare):
                    return cut, fit.bare, False
        cut, wrap = fit.hard_cut(text, start, offsets, lambda end: frame(end, True))
        return cut, wrap, True

    start, number, continued = 0, 1, False
    while start < size:
        fit.position = unit.span.start + start
        end, wrap, continued = next_piece(start, number, continued)
        if end is None:
            yield None, unit.span.start + start
            return
        yield wrap.wrap(body.slice(start, end)), end
        start = end
        number += 1
