"""Revision-bound positions for reader facts and rendered passages."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Literal

from daecore.documents._raw_positions import RawPositions
from daecore.documents.text import TextPositions, normalize_document_text
from daecore.text_decoding import decode_text

Space = Literal['raw', 'document', 'passage', 'locator']
RunKind = Literal['literal', 'value', 'generated']


@dataclass(frozen=True, slots=True)
class TextRange:
    """Half-open interval. Raw and locator positions count bytes, the others characters."""

    space: Space
    start: int
    end: int

    def __post_init__(self):
        if self.space not in ('raw', 'document', 'passage', 'locator'):
            raise ValueError('unknown coordinate space')
        if not 0 <= self.start <= self.end:
            raise ValueError('invalid range boundaries')

    def _intersection(self, other: TextRange) -> TextRange | None:
        start, end = max(self.start, other.start), min(self.end, other.end)
        return TextRange(self.space, start, end) if start < end else None

    def _relative_to(self, entire: TextRange, target: TextRange) -> TextRange:
        """Translate a clipped interval across a character-for-character copy."""
        delta = target.start - entire.start
        return TextRange(target.space, self.start + delta, self.end + delta)


@dataclass(frozen=True, slots=True)
class MappedPart:
    source: TextRange
    target: TextRange | None
    kind: RunKind
    role: str | None = None


@dataclass(frozen=True, slots=True)
class RangeMapping:
    query: TextRange
    parts: tuple[MappedPart, ...]

    @property
    def exact(self) -> TextRange | None:
        """A single contiguous copy of the complete query, in order and exactly once."""
        if not self.parts or self.parts[0].target is None:
            return None
        first = self.parts[0].target
        cursor, position = self.query.start, first.start
        for part in self.parts:
            if (part.kind != 'literal' or part.source.start != cursor
                    or part.target is None or part.target.start != position):
                return None
            cursor, position = part.source.end, part.target.end
        return TextRange(first.space, first.start, position) if cursor == self.query.end else None


@dataclass(frozen=True, slots=True)
class DocumentText:
    """One captured revision. Locator offsets always address its normalized text as UTF-8."""

    text: str
    input_digest: bytes
    encoding: str | None = None
    replaced_count: int = 0
    first_replacements: tuple[int, ...] = ()
    # Raw bytes give way to the index on first lookup. Both describe the same capture.
    _capture: bytes | None = field(default=None, repr=False, compare=False)
    _raw: RawPositions | None = field(default=None, init=False, repr=False, compare=False)
    _positions: TextPositions = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if len(self.input_digest) != 32 or '\r' in self.text:
            raise ValueError('a document needs a SHA-256 input digest and normalized line ends')
        object.__setattr__(self, '_positions', TextPositions(self.text))

    @property
    def positions(self) -> TextPositions:
        """The normalized line and UTF-8 positions shared with this revision's outline."""
        return self._positions

    @classmethod
    def from_bytes(cls, raw: bytes, *, strict: bool = False) -> DocumentText:
        raw = bytes(raw)
        decoded = decode_text(raw, strict=strict)
        return cls(normalize_document_text(decoded.text, strip_bom=False), sha256(raw).digest(),
                   decoded.encoding, decoded.replaced_count, decoded.first_replacements, raw)

    @classmethod
    def native(cls, text: str, *, input_digest: bytes) -> DocumentText:
        """Native units supply locations in the container independently of their text."""
        return cls(text, input_digest)

    def _index_raw(self):
        # Keep only the immutable capture until a caller needs byte locations.
        # Publish the complete index before releasing those bytes.
        capture = self._capture
        if capture is not None and self._raw is None:
            positions = RawPositions(capture, decode_text(capture), self.text)
            object.__setattr__(self, '_raw', positions)
            object.__setattr__(self, '_capture', None)

    def _document_range(self, span: TextRange) -> TextRange | None:
        if span.space == 'document':
            if span.end > len(self.text):
                raise ValueError('range exceeds document text')
            return span
        if span.space == 'locator':
            convert = self._positions.byte_to_char
            return TextRange('document', convert(span.start), convert(span.end))
        if span.space != 'raw':
            raise ValueError('expected a document, raw or locator range')
        if self._raw is None:
            return None
        if span.end > self._raw.end:
            raise ValueError('range exceeds captured bytes')
        if span.end < self._raw.start or (span.end == self._raw.start and span.start < span.end):
            return None
        return TextRange('document', self._raw.character(max(span.start, self._raw.start)),
                         self._raw.character(span.end))

    def _external(self, span: TextRange, space: Space) -> TextRange:
        if space == 'document':
            return span
        if space == 'locator':
            convert = self._positions.char_to_byte
        else:
            assert space == 'raw' and self._raw is not None
            convert = self._raw.byte
        return TextRange(space, convert(span.start), convert(span.end))

    def _segments(self, span: TextRange, raw: bool):
        if raw:
            assert self._raw is not None
            for start, end, damaged in self._raw.segments(span.start, span.end):
                yield TextRange('document', start, end), 'value' if damaged else 'literal'
        else:
            yield span, 'literal'

    def map_range(self, span: TextRange, target: Space, *, passage: Passage | None = None) -> RangeMapping:
        """Map between distinct spaces. Parts retain origin-only transforms and roles, a decoder's line included.

        Raw intervals denote complete encoded characters (including a complete CRLF).
        Consumed signatures and absent native byte locations have no document image.
        At a passage boundary an empty selection contains no run. Document/locator
        boundaries, including empty outline ranges, convert directly.
        """
        if target not in ('raw', 'document', 'locator', 'passage') or span.space == target:
            raise ValueError('choose two distinct coordinate spaces')
        if passage is not None and passage.document is not self:
            raise ValueError('passage belongs to another document')
        through_passage = 'passage' in (span.space, target)
        if through_passage and passage is None:
            raise ValueError('a passage coordinate needs its passage')
        if span.space == 'passage' and span.end > len(passage.text):
            raise ValueError('range exceeds passage text')
        raw = 'raw' in (target, span.space)
        if raw:
            self._index_raw()
        query = span if span.space == 'passage' else self._document_range(span)
        if query is None or (raw and self._raw is None):
            return RangeMapping(span, ())
        if through_passage:
            parts = self._passage_parts(query, passage, span.space, target)
        else:
            parts = (MappedPart(self._external(piece, span.space), self._external(piece, target), kind)
                     for piece, kind in self._segments(query, raw))
        return RangeMapping(span, tuple(parts))

    def _passage_parts(self, query, passage, source, target):
        forward = source == 'passage'
        external = target if forward else source
        for selected in passage._select(query):
            local, origin = selected.source, selected.target
            if origin is None:
                yield selected
            elif selected.kind == 'literal':
                for interval, kind in self._segments(origin, external == 'raw'):
                    chars = interval._relative_to(origin, local)
                    other = self._external(interval, external)
                    yield (MappedPart(chars, other, kind, selected.role) if forward
                           else MappedPart(other, chars, kind, selected.role))
            else:
                other = self._external(origin, external)
                left, right = (local, other) if forward else (other, local)
                yield MappedPart(left, right, selected.kind, selected.role)


@dataclass(frozen=True, slots=True)
class PassageRun:
    """A value run is one indivisible transformation, such as a doubled CSV quote. A literal run with a role is a
    line the file's decoder wrote, such as a page heading: it lies in its document, but it is not the file's own
    words."""

    text: str
    kind: RunKind
    origin: TextRange | None
    role: str | None = None


@dataclass(frozen=True, slots=True)
class Passage:
    document: DocumentText
    runs: tuple[PassageRun, ...]
    text: str = field(init=False, repr=False)

    def __post_init__(self):
        for run in self.runs:
            origin = run.origin
            if origin is not None and (origin.space != 'document' or origin.end > len(self.document.text)):
                raise ValueError('a run origin must be in its document')
            if run.kind == 'generated':
                if not run.role:
                    raise ValueError('generated text needs a role')
            elif (run.kind not in ('literal', 'value') or origin is None or run.role == ''
                  or (run.kind == 'value' and run.role is not None)):
                raise ValueError('a source run needs its document spelling')
            elif run.kind == 'literal' and run.text != self.document.text[origin.start:origin.end]:
                raise ValueError('a literal run must equal its source text')
        object.__setattr__(self, 'text', ''.join(run.text for run in self.runs))

    @classmethod
    def literal(cls, document: DocumentText, start: int, end: int, *, role: str | None = None) -> Passage:
        origin = TextRange('document', start, end)
        return cls(document, (PassageRun(document.text[start:end], 'literal', origin, role),))

    @classmethod
    def value(cls, document: DocumentText, text: str, start: int, end: int) -> Passage:
        return cls(document, (PassageRun(text, 'value', TextRange('document', start, end)),))

    @classmethod
    def generated(cls, document: DocumentText, text: str, role: str, *, origin: tuple[int, int] | None = None):
        span = None if origin is None else TextRange('document', *origin)
        return cls(document, (PassageRun(text, 'generated', span, role),))

    @classmethod
    def join(cls, first: Passage, *rest: Passage) -> Passage:
        if any(part.document is not first.document for part in rest):
            raise ValueError('cannot join passages from different documents')
        return cls(first.document, tuple(run for part in (first, *rest) for run in part.runs))

    def _select(self, query: TextRange):
        """Intersect runs on either side. Yield pairs oriented from passage to document."""
        offset = 0
        for run in self.runs:
            local = TextRange('passage', offset, offset + len(run.text))
            offset = local.end
            origin = run.origin
            if query.space == 'passage':
                clipped = local._intersection(query)
                if clipped is None:
                    continue
                if run.kind == 'literal':
                    origin = clipped._relative_to(local, origin)
                local = clipped
            else:
                clipped = origin._intersection(query) if origin is not None else None
                if clipped is None:
                    continue
                if run.kind == 'literal':
                    local = clipped._relative_to(origin, local)
                origin = clipped
            yield MappedPart(local, origin, run.kind, run.role)

    def slice(self, start: int, end: int) -> Passage:
        selection = TextRange('passage', start, end)
        if end > len(self.text):
            raise ValueError('slice exceeds passage text')
        return Passage(self.document, tuple(
            PassageRun(self.text[p.source.start:p.source.end], p.kind, p.target, p.role)
            for p in self._select(selection)))
