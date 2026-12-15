"""Pack an ordered text reader result into source-mapped, token-verified passages."""
from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePath

from daecore.chunk_identity import section_passage_id, section_passage_target, sha256_text
from daecore.chunking._packing_fit import Fit, split_unit
from daecore.chunking.counter import CompositeTotalTokenCounter, DocumentCounter
from daecore.documents.model import ReaderResult
from daecore.documents.ranges import Passage
from daecore.input_budget import DocumentLimitExceeded, charge, parsing_budget

# A word for comparing a heading as written with its displayed title: letters and digits, so marks such as `#`,
# `*` and `_` around the words do not count.
_WORDS = re.compile(r'[^\W_]+')


@dataclass(frozen=True, slots=True)
class PackedPassage:
    passage: Passage
    section_path: tuple[str, ...]
    section_occurrence: int
    unit_range: tuple[int, int]  # Half-open reader ordinals, including overlap.
    total_tokens: int
    text_sha256: str
    occurrence: int
    passage_id: str
    relevance_target: str


@dataclass(frozen=True, slots=True)
class PackingLimit:
    position: int  # First unconsumed character in the normalized document.
    cause: str = 'file_limit'
    reason: str = 'no advancing source prefix fits the passage limit'


@dataclass(frozen=True, slots=True)
class PackedFile:
    passages: tuple[PackedPassage, ...]
    limit: PackingLimit | None = None


@dataclass(frozen=True, slots=True)
class _Piece:
    body: Passage
    first: int
    stop: int


class UnitPacking:
    """Fill from located whole units and delegate only the oversized unit to its format."""

    def __init__(self, reader, fit, totals, part, gap, fragments):
        self.reader, self.fit, self.totals = reader, fit, totals
        self.part, self.gap, self.fragments = part, gap, fragments

    def fill(self, first, stop, frame, *, repeat_last=True, max_units=None):
        pending = None
        last_whole = False
        for index in range(first, stop):
            self.fit.position = self.reader.units[index].span.start
            body = self.part(index)
            overlap = None
            if pending is not None:
                if max_units is None or index - pending.first < max_units:
                    joined = Passage.join(pending.body, self.gap(index), body)
                    if self.fit.count(joined.text) <= self.fit.limit:
                        pending = _Piece(joined, pending.first, index + 1)
                        last_whole = True
                        continue
                yield pending
                if repeat_last and max_units != 1 and last_whole and self.totals[index - 1] <= self.fit.limit // 10:
                    overlap = Passage.join(self.part(index - 1), self.gap(index))
            rendered, repeated = self.fit.fresh(body, frame, overlap, unit_total=self.totals[index])
            if rendered is not None:
                pending = _Piece(rendered, index - int(repeated), index + 1)
                last_whole = True
                continue
            pending = None
            for fragment in self.fragments(index, body, frame):
                if isinstance(fragment, PackingLimit):
                    yield fragment
                    return
                if pending is not None:
                    yield pending
                pending = _Piece(fragment, index, index + 1)
            last_whole = False
        if pending is not None:
            yield pending


class _Units:
    def __init__(self, reader: ReaderResult, fit: Fit, suffix: str):
        self.reader = reader
        self.fit = fit
        self.suffix = suffix
        document = reader.document
        self.parts = []
        self.gaps = []
        self.starts = []
        previous = 0
        for unit in reader.units:
            if unit.kind in ('record', 'line'):
                raise ValueError('text packing requires prose units')
            lo, hi = unit.span.start, unit.span.end
            self.starts.append(lo)
            gap = document.text[previous:lo]
            if gap and gap.isspace():
                between = Passage.literal(document, previous, lo)
            elif gap:
                between = Passage.generated(document, '\n', 'separator')
            else:
                between = fit.empty
            self.gaps.append(between)
            self.parts.append(_unit_text(document, unit))
            previous = hi
        # Only a unit that cannot fit on its own needs character positions.
        offsets = None if isinstance(fit.counter, DocumentCounter) else fit.name
        self.batch = fit.measure([p.text for p in self.parts], offset_tokenizer=offsets)
        self.packing = UnitPacking(reader, fit, self.batch.totals, self.parts.__getitem__, self.gaps.__getitem__,
                                   self.fragments)

    def fragments(self, index, body, frame):
        if self.batch.offsets is None:
            offsets, = self.fit.measure([body.text], offset_tokenizer=self.fit.name).offsets
        else:
            offsets = self.batch.offsets[index]
        for fragment, end in split_unit(self.fit, self.reader.units[index], body, offsets, frame.before, self.suffix):
            yield PackingLimit(end) if fragment is None else fragment

    def together(self, first, stop):
        parts = [self.parts[first]]
        for i in range(first + 1, stop):
            parts.extend((self.gaps[i], self.parts[i]))
        return Passage.join(*parts)

    def sections(self):
        """Each section's passages in order, without a passage that holds only a heading its subsections carry."""
        walked = []
        for path, duplicate, piece, parent in self._walk():
            if isinstance(piece, PackingLimit):
                yield path, duplicate, piece
                return
            walked.append((path, duplicate, piece, parent))
        # A frame names each heading above its section by its displayed title and records where the heading is
        # written. A frame can be shortened or shed, so a heading counts as carried only where a kept passage names it
        # whole, and only when its title holds every word written in it: a link target or an explicit anchor is
        # written in the heading but not displayed.
        carried = {(run.origin, run.text) for _, _, piece, parent in walked if parent is None
                   for run in piece.body.runs if run.role == 'heading path'}
        text = self.reader.document.text
        for path, duplicate, piece, parent in walked:
            if (parent is None or (parent.span, parent.title + '\n') not in carried
                    or not set(_WORDS.findall(text[parent.span.start:parent.span.end]))
                    <= set(_WORDS.findall(parent.title))):
                yield path, duplicate, piece

    def _walk(self):
        """Walk the explicit outline in order, skipping descendants only after the subtree fits.

        The last item is the heading of a section whose own text is that heading alone and whose subsections are
        packed separately, and nothing otherwise.
        """
        reader, fit = self.reader, self.fit
        doc, outline = reader.document, reader.outline
        lead = Passage.generated(doc, reader.lead + '\n', 'title lead') if reader.lead else fit.empty
        bounds = [bisect_left(self.starts, s.span.start) for s in outline] + [len(self.parts)]
        if bounds[0]:
            frame = fit.frame(lead)
            whole, _ = fit.fresh(self.together(0, bounds[0]), frame) if bounds[0] > 1 else (None, False)
            if whole is not None:
                yield (), 0, _Piece(whole, 0, bounds[0]), None
            else:
                for piece in self.packing.fill(0, bounds[0], frame):
                    yield (), 0, piece, None
        if not outline:
            return

        # Only a sole shallowest heading at the opening promotes its children.
        levels = [s.level for s in outline]
        shallow = min(levels)
        opening_title = (levels[0] == shallow and levels.count(shallow) == 1 and len(levels) > 1
                         and all(u.kind == 'front matter' for u in reader.units[:bounds[0]]))
        section_starts = [entry.span.start for entry in outline]
        paths = []
        duplicates = Counter()
        occurrences = []
        for entry in outline:
            parent_path = paths[entry.parent] if entry.parent is not None else ()
            path = (*parent_path, entry.title)
            paths.append(path)
            occurrences.append(duplicates[path])
            duplicates[path] += 1

        ordinal = 0
        while ordinal < len(outline):
            entry = outline[ordinal]
            after_subtree = bisect_left(section_starts, entry.subtree_end, lo=ordinal + 1)
            first, stop = bounds[ordinal], bounds[after_subtree]
            ancestors = []
            index = ordinal
            while index is not None:
                heading = outline[index]
                ancestors.append(Passage.generated(doc, heading.title + '\n', 'heading path',
                                                   origin=(heading.span.start, heading.span.end)))
                index = heading.parent
            # A title that is the outermost heading is named once, by the heading path.
            named = fit.empty if reader.lead == heading.title else lead
            frame = fit.frame(Passage.join(named, *reversed(ancestors)))
            path, duplicate = paths[ordinal], occurrences[ordinal]
            if stop - first > 1 and not (ordinal == 0 and opening_title):
                whole, _ = fit.fresh(self.together(first, stop), frame)
                if whole is not None:
                    yield path, duplicate, _Piece(whole, first, stop), None
                    ordinal = after_subtree
                    continue
            own = bounds[ordinal + 1]
            heading_alone = (own - first == 1 and after_subtree > ordinal + 1
                             and reader.units[first].kind == 'heading')
            for piece in self.packing.fill(first, own, frame):
                yield path, duplicate, piece, entry if heading_alone else None
            ordinal += 1


def _unit_text(document, unit) -> Passage:
    """A unit's own text. A table cell copied into the rows its origin spans is generated text pointing to that
    origin, so the passage reads the same while its runs tell the copy from the cell. A line a decoder wrote, such
    as a page heading or a page's links, keeps its place in the document, marked with its role."""
    if unit.generated_role is not None:
        return Passage.literal(document, unit.span.start, unit.span.end, role=unit.generated_role)
    inherited = [cell for cell in unit.cells if cell.inherited]
    if not inherited:
        return Passage.literal(document, unit.span.start, unit.span.end)
    origins = {(cell.row, cell.column): cell.span for cell in unit.cells if not cell.inherited}
    parts, cursor = [], unit.span.start
    for cell in inherited:
        origin = origins[(cell.row, cell.column)]
        if cursor < cell.span.start:
            parts.append(Passage.literal(document, cursor, cell.span.start))
        if cell.span.start < cell.span.end:
            parts.append(Passage.generated(document, document.text[cell.span.start:cell.span.end], 'inherited cell',
                                           origin=(origin.start, origin.end)))
        cursor = cell.span.end
    if cursor < unit.span.end:
        parts.append(Passage.literal(document, cursor, unit.span.end))
    return Passage.join(*parts)


def pack_text(reader: ReaderResult, *, counter: CompositeTotalTokenCounter | DocumentCounter,
              max_total_tokens: int, workspace_id: str, source_path: str) -> PackedFile:
    """Pack a parsed or empty prose capture using the source path spelling from the ledger.

    Section and equal-text occurrences are zero-based. Unit ranges include repeated
    whole units. Use the passage runs to locate the actual characters of a fragment.
    """
    if reader.disposition not in ('parsed', 'empty'):
        raise ValueError('packing requires a parsed or empty reader result')
    if max_total_tokens < 1:
        raise ValueError('passage token limit must be positive')
    fit = Fit(counter, max_total_tokens, reader.document)

    def sections():
        return _Units(reader, fit, PurePath(source_path).suffix.lower()).sections()

    return pack_sections(fit, workspace_id, source_path, sections)


def pack_sections(fit, workspace_id, source_path, sections) -> PackedFile:
    """Finish a file atomically under the current parse budget, or a new budget for a direct call."""
    with parsing_budget(source_path):
        try:
            charge()
            result = _verified_passages(fit, workspace_id, source_path, sections())
            charge()
            return result
        except DocumentLimitExceeded as exc:
            return PackedFile((), PackingLimit(fit.position, exc.cause, exc.reason))


def _verified_passages(fit, workspace_id, source_path, sections):
    drafts = []
    for path, duplicate, piece in sections:
        if isinstance(piece, PackingLimit):
            return PackedFile((), piece)
        drafts.append((path, duplicate, piece))

    totals = fit.measure([piece.body.text for _, _, piece in drafts]).totals
    packed = []
    seen = Counter()
    for (path, duplicate, piece), total in zip(drafts, totals, strict=True):
        if total > fit.limit:
            raise AssertionError('finished passage exceeds its verified limit')
        digest = sha256_text(piece.body.text)
        target = section_passage_target(workspace_id=workspace_id, source_path=source_path, section_path=path,
                                        section_occurrence=duplicate, text_sha256=digest)
        occurrence = seen[target]
        seen[target] += 1
        packed.append(PackedPassage(piece.body, path, duplicate, (piece.first, piece.stop), total, digest,
                                    occurrence, section_passage_id(target, occurrence), target))
    return PackedFile(tuple(packed))
