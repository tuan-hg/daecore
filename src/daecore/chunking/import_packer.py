"""Pack a captured memory file into independently matched, byte-located members."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256

from daecore.chunking._packing_fit import Fit, Frame
from daecore.chunking.counter import CompositeTotalTokenCounter
from daecore.chunking.packer import PackingLimit, UnitPacking
from daecore.chunking.structural import continuation_layout
from daecore.documents.import_markdown import BOUNDARY_LEVEL, LONG_HEADING_CHARS, ImportDocument
from daecore.documents.ranges import Passage, TextRange
from daecore.input_budget import DocumentLimitExceeded, charge, parsing_budget


@dataclass(frozen=True, slots=True)
class ImportMember:
    passage: Passage
    index: int
    chunk_hash: str
    section_path: str | None
    header_length: int
    words_start: int
    words_end: int
    total_tokens: int

    @property
    def content(self) -> str:
        return self.passage.text


@dataclass(frozen=True, slots=True)
class PackedImport:
    members: tuple[ImportMember, ...]
    limit: PackingLimit | None = None


class _Members:
    def __init__(self, file, fit):
        self.file, self.fit = file, fit
        doc = file.document
        self.parts = []
        self.gaps = []
        self.breaks = []
        self.headings = {}
        previous = 0
        charge(work=len(file.units))
        for i, unit in enumerate(file.units):
            start, end = unit.span.start, unit.span.end
            written = doc.text[start:end]
            if unit.kind == 'heading':
                self.headings[i] = written.removesuffix('\n')
            # Keep indentation. Restore the exact intervening whitespace only
            # when two source units actually travel together.
            stop = start + len(written.rstrip())
            self.parts.append(Passage.literal(doc, start, stop))
            gap = doc.text[previous:start]
            if gap and not gap.isspace():
                self.breaks.append(i)
                self.gaps.append(fit.empty)
            else:
                self.gaps.append(Passage.literal(doc, previous, start))
            previous = stop
        self.batch = fit.measure([part.text for part in self.parts], offset_tokenizer=fit.name)
        self.packing = UnitPacking(file, fit, self.batch.totals, self.parts.__getitem__, self.gaps.__getitem__,
                                   self.fragments)

    def frame(self, headings):
        doc, fit = self.file.document, self.fit
        parts = []
        for index in headings:
            line = self.headings[index]
            start = self.file.units[index].span.start
            parts.append(Passage.generated(doc, line + '\n\n', 'enclosing heading', origin=(start, start + len(line))))
        # An import can omit a heading, but any heading shown must be as written.
        while parts:
            prefix = Passage.join(*parts)
            if fit.count(prefix.text) <= fit.limit // 8:
                return Frame(prefix, fit.empty)
            parts.pop()
        return fit.bare

    def whole(self, first, stop):
        parts = [self.parts[first]]
        for i in range(first + 1, stop):
            parts.extend((self.gaps[i], self.parts[i]))
        return Passage.join(*parts)

    def sections(self, first, stop, headings=(), floor=0):
        """Always divide task groups. Keep deeper headings as words where the subtree fits."""
        if first >= stop:
            return
        units = self.file.units
        self.fit.position = units[first].span.start
        charge(work=stop - first)
        if all(i in self.headings and len(self.headings[i]) <= LONG_HEADING_CHARS for i in range(first, stop)):
            return
        frame = self.frame(headings)
        breaks = self.breaks[bisect_right(self.breaks, first):bisect_right(self.breaks, stop - 1)]
        inner = [i for i in range(first, stop) if i in self.headings and units[i].level > floor]
        if inner:
            top = min(units[i].level for i in inner)
            if top > BOUNDARY_LEVEL and not breaks:
                together, _ = self.fit.fresh(self.whole(first, stop), frame)
                if together is not None:
                    yield headings, together
                    return
            cuts = [i for i in inner if units[i].level == top]
            yield from self.sections(first, cuts[0], headings, top)
            for i, end in zip(cuts, [*cuts[1:], stop], strict=True):
                if len(self.headings[i]) > LONG_HEADING_CHARS:
                    yield from self.sections(i, end, headings, top)
                else:
                    yield from self.sections(i + 1, end, (*headings, i), top)
            return

        # Each fill gets one contiguous source region. A repeat can include
        # its original whitespace, but it can never cross an omitted block.
        for end in (*breaks, stop):
            for piece in self.packing.fill(first, end, frame):
                if isinstance(piece, PackingLimit):
                    yield headings, piece
                    return
                yield headings, piece.body
            first = end

    def fragments(self, index, body, frame):
        """Prefer written block boundaries; only the optional opening frame can repeat."""
        fit, unit = self.fit, self.file.units[index]
        text = body.text
        offsets = self.batch.offsets[index]
        layout = continuation_layout(text, unit.kind, '.md',
                                     cell_ends=(c.span.end - unit.span.start for c in unit.cells))

        def verified(start, end):
            part = body.slice(start, end)
            texts = [frame.before.text + part.text, part.text] if frame.before.text else [part.text]
            counts = fit.measure(texts, search=True).totals
            if counts[0] <= fit.limit:
                return frame.wrap(part)
            return part if counts[-1] <= fit.limit else None

        start = 0
        while start < len(text):
            fit.position = unit.span.start + start
            guess = offsets.propose_prefix(fit.limit, start=start) or start
            if start and guess == len(text) and (tail := verified(start, guess)) is not None:
                yield tail
                return
            end = None
            for boundaries in layout.boundaries:
                cursor = bisect_right(boundaries, guess)
                while cursor and boundaries[cursor - 1] > start:
                    cut = boundaries[cursor - 1]
                    whole = verified(start, cut)
                    if whole is not None:
                        end = cut
                        break
                    cursor -= 1
                if end is not None:
                    break
            if end is None:
                end, wrap = fit.hard_cut(text, start, offsets, lambda _: frame)
                if end is None:
                    yield PackingLimit(fit.position)
                    return
                whole = wrap.wrap(body.slice(start, end))
            if text[start:end].strip():
                yield whole
            start = end

    def pack(self, member_byte_limit):
        drafts = []
        for headings, body in self.sections(0, len(self.parts)):
            if isinstance(body, PackingLimit):
                return PackedImport((), body)
            path = ' > '.join(self.headings[i] for i in headings) or None
            header = 0
            for run in body.runs:
                if run.kind != 'generated':
                    break
                header += len(run.text)
            words = TextRange('passage', header, len(body.text))
            span = self.file.document.map_range(words, 'locator', passage=body).exact
            if span is None:
                raise AssertionError('imported words must name one literal file interval')
            charge(objects=1)
            drafts.append((body, path, header, span))
        counts = self.fit.measure([body.text for body, *_ in drafts]).totals
        members = []
        for i, ((body, path, header, span), total) in enumerate(zip(drafts, counts, strict=True)):
            if total > self.fit.limit:
                raise AssertionError('finished import member exceeds its verified limit')
            data = body.text.encode('utf-8')
            if len(data) > member_byte_limit:
                position = self.file.document.positions.byte_to_char(span.start)
                reason = f'member {i + 1} exceeds the {member_byte_limit}-byte limit for one memory'
                return PackedImport((), PackingLimit(position, reason=reason))
            members.append(ImportMember(body, i, 'sha256:' + sha256(data).hexdigest(), path, header,
                                        span.start, span.end, total))
        return PackedImport(tuple(members))


def pack_import(file: ImportDocument, *, counter: CompositeTotalTokenCounter,
                max_total_tokens: int, member_byte_limit: int) -> PackedImport:
    """Fit every member to the active tokenizers and the store's supplied memory byte ceiling."""
    if min(max_total_tokens, member_byte_limit) < 1:
        raise ValueError('passage token and stored byte limits must be positive')
    # Tokenizers cache words per worker. Avoid spreading imports across the pool
    # without changing the shared counter or other callers' parallelism.
    fit = Fit(counter, max_total_tokens, file.document, parallel=False)
    with parsing_budget(file.path):
        try:
            charge()
            packed = _Members(file, fit).pack(member_byte_limit)
            charge()
            return packed
        except DocumentLimitExceeded as exc:
            return PackedImport((), PackingLimit(fit.position, exc.cause, exc.reason))
