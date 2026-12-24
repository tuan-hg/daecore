"""The facts a reader takes from one captured document, before search passages are cut."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from daecore.documents.link_targets import TargetKind
from daecore.documents.links import LinkForm, LinkKind, WrittenLink
from daecore.documents.ranges import DocumentText, Passage, PassageRun, TextRange
from daecore.documents.text import TextPositions

AnchorKind = Literal['heading', 'html', 'attribute']


@dataclass(frozen=True, slots=True)
class SourceLocation:
    """Coordinates in the original source. Lines are zero-based and half-open."""

    lines: tuple[int, int] | None = None
    page: int | None = None
    slide: int | None = None
    part: str | None = None
    block: int | None = None
    record_ordinal: int | None = None
    pointer: str | None = None
    occurrences: tuple[int, ...] = ()
    # Zero-based pointer steps through arrays. Object keys can also be numeric.
    array_steps: tuple[int, ...] = ()

    @property
    def pointer_tokens(self) -> tuple[str | int, ...] | None:
        """Decoded object keys and integer array indices, in traversal order."""
        if self.pointer is None:
            return None
        return tuple(int(token) if i in self.array_steps else token.replace('~1', '/').replace('~0', '~')
                     for i, token in enumerate(self.pointer.split('/')[1:]))


@dataclass(frozen=True, slots=True)
class TableCell:
    """A cell's text, and the grid row and column it starts at. An inherited cell is the written copy of a cell that
    spans rows, in a later row it covers, so its row and column are its origin's."""

    span: TextRange
    row: int
    column: int
    row_span: int = 1
    column_span: int = 1
    inherited: bool = False

    def __post_init__(self):
        if min(self.row, self.column) < 0 or min(self.row_span, self.column_span) < 1:
            raise ValueError('invalid table cell position or extent')


@dataclass(frozen=True, slots=True)
class ValueSubstitution:
    """One source spelling that contributes different text to a decoded value."""

    spelling: TextRange
    text: str


@dataclass(frozen=True, slots=True)
class RecordValue:
    """A value in its captured document. Only transformations need extra storage."""

    kind: Literal['string', 'number', 'boolean', 'null', 'array', 'object']
    spelling: TextRange
    document: DocumentText = field(repr=False)  # The enclosing result already prints the complete capture.
    location: SourceLocation
    key: TextRange | None = None
    quoted: bool = False
    substitutions: tuple[ValueSubstitution, ...] = ()

    def __post_init__(self):
        start, end = self.spelling.start, self.spelling.end
        source = self.document.text
        if self.spelling.space != 'document' or end > len(source):
            raise ValueError('value spelling must be in its document')
        if self.quoted:
            if end - start < 2 or source[start] != '"' or source[end - 1] != '"':
                raise ValueError('quoted value needs its opening and closing quotes')
            start += 1
            end -= 1
        for change in self.substitutions:
            span = change.spelling
            if span.space != 'document' or not start <= span.start < span.end <= end:
                raise ValueError('value substitutions must be ordered inside its content')
            start = span.end

    @property
    def rendered(self) -> Passage:
        """Build runs for this request. Other values keep just their source coordinates."""
        start = self.spelling.start + int(self.quoted)
        end = self.spelling.end - int(self.quoted)
        if not self.substitutions:
            return Passage.literal(self.document, start, end)
        runs = []
        for change in self.substitutions:
            before = change.spelling.start
            if start < before:
                runs.append(PassageRun(self.document.text[start:before], 'literal', TextRange('document', start, before)))
            runs.append(PassageRun(change.text, 'value', change.spelling))
            start = change.spelling.end
        if start < end:
            runs.append(PassageRun(self.document.text[start:end], 'literal', TextRange('document', start, end)))
        return Passage(self.document, tuple(runs))


@dataclass(frozen=True, slots=True)
class DocumentUnit:
    kind: Literal['heading', 'paragraph', 'list item', 'code', 'table', 'record', 'note', 'front matter', 'line']
    span: TextRange
    location: SourceLocation
    level: int | None = None
    generated_role: str | None = None
    cells: tuple[TableCell, ...] = ()
    values: tuple[RecordValue, ...] = ()


@dataclass(frozen=True, slots=True)
class FencedCodeUnit(DocumentUnit):
    """A CommonMark fence, distinguished by the block parser from literal indented code."""

    kind: Literal['code'] = field(default='code', init=False)
    marker: str = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class Section:
    """Ordinal is the index in the outline. Parent indexes that outline, or is None at the root."""

    span: TextRange
    title: str
    level: int
    parent: int | None
    own_end: int
    subtree_end: int


@dataclass(frozen=True, slots=True)
class ReaderAnchor:
    """A named destination in document characters. Section indexes the outline, or is the root."""

    name: str
    offset: int
    section: int | None
    kind: AnchorKind = 'heading'


@dataclass(frozen=True, slots=True)
class ReaderLink:
    """A written link in document characters. The owner of stored byte spans is WrittenLink."""

    span: TextRange
    form: LinkForm
    kind: LinkKind
    target_kind: TargetKind
    target: str
    fragment: str | None = None
    section: str | None = None

    @classmethod
    def from_written(cls, link: WrittenLink, positions: TextPositions) -> ReaderLink:
        char = positions.byte_to_char
        return cls(TextRange('document', char(link.start), char(link.end)), link.form, link.kind,
                   link.target_kind, link.target, link.fragment, link.section)


@dataclass(frozen=True, slots=True)
class ReaderNote:
    """A located recovery or omission. Extent counts the named measure, or is unknown."""

    kind: Literal['recovered', 'omission']
    reason: str
    location: SourceLocation
    extent: int | None
    measure: str
    span: TextRange | None = None


@dataclass(frozen=True, slots=True)
class ReaderResult:
    # Includes header and continuation lines when the complete input is a table.
    tabular = False
    document: DocumentText
    storage_kind: Literal['text', 'markdown', 'records']
    # A reader can keep compact offsets and supply rows on demand. Validation
    # and subsequent consumers each iterate the same ordered, repeatable sequence.
    units: Sequence[DocumentUnit] = ()
    outline: tuple[Section, ...] = ()
    links: tuple[ReaderLink, ...] = ()
    notes: tuple[ReaderNote, ...] = ()
    disposition: Literal['parsed', 'empty', 'unreadable', 'malformed', 'unsupported', 'limit'] = 'parsed'
    reason: str | None = None
    title: str | None = None
    lead: str | None = None
    anchors: tuple[ReaderAnchor, ...] = ()
    retained_units: Sequence[str] = ()  # canonical texts in record order, possibly supplied on demand
    cause: str | None = None  # Preserve the limit producer's file or time classification.

    def __post_init__(self):
        def check(span, within=None):
            if span.space != 'document' or span.end > len(self.document.text):
                raise ValueError('reader ranges must address the normalized document')
            if within is not None and not within.start <= span.start <= span.end <= within.end:
                raise ValueError('range outside its owning unit or value')

        if self.storage_kind not in ('text', 'markdown', 'records'):
            raise ValueError('unknown document storage kind')
        if not isinstance(self.units, Sequence):
            raise ValueError('reader units must be a repeatable sequence')
        previous_start = 0
        for unit in self.units:
            check(unit.span)
            if unit.span.start < previous_start:
                raise ValueError('units must be in document order')
            previous_start = unit.span.start
            if unit.kind == 'heading' and (unit.level is None or unit.level < 1):
                raise ValueError('heading unit needs a positive level')
            for cell in unit.cells:
                check(cell.span, unit.span)
            for value in unit.values:
                check(value.spelling, unit.span)
                if value.key is not None:
                    check(value.key, unit.span)
                if value.document is not self.document:
                    raise ValueError('record value belongs to another document')
        for ordinal, entry in enumerate(self.outline):
            check(entry.span)
            if entry.level < 1 or not entry.span.end <= entry.own_end <= entry.subtree_end <= len(self.document.text):
                raise ValueError('invalid heading bounds or level')
            if entry.parent is not None and not 0 <= entry.parent < ordinal:
                raise ValueError('heading parent must precede its child')
        for link in self.links:
            check(link.span)
        for anchor in self.anchors:
            if not 0 <= anchor.offset <= len(self.document.text):
                raise ValueError('anchor outside document')
            if anchor.section is not None and not 0 <= anchor.section < len(self.outline):
                raise ValueError('anchor section outside outline')
        for note in self.notes:
            if note.span is not None:
                check(note.span)
