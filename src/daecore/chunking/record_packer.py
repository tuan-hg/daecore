"""Pack complete retained records, carrying their reader's field spellings through each cut."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import accumulate
from pathlib import PurePath

from daecore.chunking._packing_fit import Fit
from daecore.chunking.counter import CompositeTotalTokenCounter, DocumentCounter
from daecore.chunking.packer import PackedFile, PackingLimit, UnitPacking, pack_sections
from daecore.documents.csv_records import csv_row_limit
from daecore.documents.model import ReaderResult
from daecore.documents.ranges import Passage


def _label(doc, text, role, span):
    return Passage.generated(doc, text, role, origin=(span.start, span.end))


@dataclass
class _Field:
    label: Passage
    value: Passage
    separator: Passage

    @property
    def line(self):
        return Passage.join(self.label, self.value)


class _Records:
    def __init__(self, reader, fit, suffix):
        self.reader, self.fit, self.suffix = reader, fit, suffix
        self.doc = reader.document
        self.header = []
        self.newline = Passage.generated(self.doc, '\n', 'separator')
        self.between = Passage.generated(self.doc, '\n\n', 'separator')
        self.columns = fit.empty
        # The written keys already packed as text of their own, by their spelling's place in the source.
        self.keys_packed = set()
        if getattr(reader, 'header', ()):
            names = [Passage.generated(self.doc, 'columns: ', 'record label')]
            for i, cell in enumerate(reader.header):
                if i:
                    names.append(Passage.generated(self.doc, ', ', 'record label'))
                name = cell.rendered.text.strip()
                self.header.append(_label(self.doc, name + ': ', 'field label', cell.spelling))
                names.append(_label(self.doc, name, 'column header', cell.spelling))
            self.columns = Passage.join(*names, Passage.generated(self.doc, '\n', 'record label'))

    def fields(self, unit):
        """Use the reader's coordinates even for repeated keys and equal values."""
        previous = None
        for i, value in enumerate(unit.values):
            span = value.spelling
            body = value.rendered
            separator = self.newline
            if self.header:
                label = self.header[i]
                if previous is not None:
                    separator = Passage.value(self.doc, '\n', previous.end, span.start)
            else:
                pointer = value.location.pointer
                label = _label(self.doc, pointer + ': ', 'field label', value.key or span) if pointer else self.fit.empty
                if value.kind in ('object', 'array') and len(body.text) > 2:
                    # The canonical empty container keeps the two written delimiters.
                    body = Passage.join(body.slice(0, 1), body.slice(len(body.text) - 1, len(body.text)))
            if not body.text and value.quoted:
                body = Passage.value(self.doc, '', span.start, span.end)
            yield _Field(label, body, separator)
            previous = span

    def record_label(self, unit):
        if self.suffix == '.csv':
            prefix = f'row: {unit.location.record_ordinal + 1}\n'
        elif self.suffix in ('.jsonl', '.ndjson', '.log'):
            name = 'line' if self.suffix == '.log' else 'record'
            prefix = f'{name}: {unit.location.lines[0] + 1}\n'
        else:
            prefix = f'record: {unit.location.record_ordinal + 1}\n'
        return _label(self.doc, prefix, 'record label', unit.span)

    def whole(self, index):
        unit = self.reader.units[index]
        retained = self.reader.retained_units[unit.location.record_ordinal]
        if not unit.values:
            body = Passage.literal(self.doc, unit.span.start, unit.span.start + len(retained))
        else:
            parts = [self.record_label(unit)] if self.header else [self.fit.empty]
            for i, field in enumerate(self.fields(unit)):
                if i:
                    parts.append(field.separator)
                parts.extend((field.label, field.value))
            body = Passage.join(*parts)
        if body.text != retained:
            raise ValueError('located record disagrees with its retained text')
        return body

    def gap(self, index):
        if self.suffix == '.log':
            previous = self.reader.units[index - 1]
            start = previous.span.start + len(self.reader.retained_units[previous.location.record_ordinal])
            return Passage.literal(self.doc, start, self.reader.units[index].span.start)
        return self.between

    def sections(self, repeat_last, max_units):
        fit, reader = self.fit, self.reader
        # Ordinary JSON's retained ordinals follow collection order. Fill in source order.
        totals = fit.measure(reader.retained_units).totals
        if self.suffix == '.json':
            totals = [totals[unit.location.record_ordinal] for unit in reader.units]
        lead = Passage.generated(self.doc, reader.lead + '\n', 'title lead') if reader.lead else fit.empty
        packing = UnitPacking(reader, fit, totals, self.whole, self.gap, self.fragments)
        for piece in packing.fill(0, len(totals), fit.frame(lead), repeat_last=repeat_last, max_units=max_units):
            yield (), 0, piece

    def fragments(self, index, body, frame):
        fit = self.fit
        unit = self.reader.units[index]
        identity = Passage.join(frame.before, self.record_label(unit))
        if not unit.values:
            name = 'line' if self.suffix == '.log' else 'row'
            yield from self.segments(body, fit.empty, identity, name, unit.span)
            return

        identity = Passage.join(identity, self.columns)
        field_frame = fit.frame(identity)
        # Keep complete fields together. Only a field that cannot fit on a
        # fresh passage gets a local continuation, regardless of its neighbours.
        pending = None
        for field, comma in self.continuation_fields(unit):
            line = field.line
            if pending is not None:
                joined = Passage.join(pending, field.separator, line)
                if fit.count(joined.text) <= fit.limit:
                    pending = joined
                    continue
                yield pending
            if comma is not None:
                # A detached empty cell advances past a delimiter. Keep that
                # elided separator separate from the cell's exact spelling.
                line = Passage.join(Passage.value(self.doc, '', comma, comma + 1), line)
            pending, _ = fit.fresh(line, field_frame)
            if pending is None:
                value = field.value
                if comma is not None:
                    value = Passage.literal(self.doc, comma, comma + 1)
                elif not value.text:
                    # Show the actual empty spelling when its label alone is too long.
                    span = value.runs[0].origin
                    value = Passage.literal(self.doc, span.start, span.end)
                origin = unit.span
                name = 'field'
                cuts = []
                if len(field.label.runs) == 1:
                    origin = field.label.runs[0].origin
                    if self.frames_whole(field.label, identity):
                        name += ' ' + field.label.text.removesuffix(': ')
                    elif (origin.start, origin.end) not in self.keys_packed:
                        # A frame would cut this key short and lose its end, so the key as written is packed once,
                        # as source text of its own, ahead of its value.
                        self.keys_packed.add((origin.start, origin.end))
                        written = Passage.literal(self.doc, origin.start, origin.end)
                        cuts.append((self.segments(written, fit.empty, identity, 'field key', origin), False))
                cuts.append((self.segments(value, field.label, identity, name, origin), comma is not None))
                for segments, detached in cuts:
                    for piece in segments:
                        if isinstance(piece, PackingLimit):
                            yield piece
                            return
                        if pending is not None:
                            yield pending
                        pending = Passage.join(piece, field.value) if detached else piece
        if pending is not None:
            yield pending

    def frames_whole(self, label, identity):
        """Whether a segment's frame, which keeps at most an eighth of a passage, holds this field's whole key.

        The frame is built as ``segments`` builds it, with the widest counter, so a key that passes here stays whole
        in every segment.
        """
        key = label.text.removesuffix(': ')
        marker = Passage.generated(self.doc, f'field {key} segment 99999/99999\n', 'segment label')
        return key in self.fit.frame(identity, label=Passage.join(marker, label)).before.text

    def continuation_fields(self, unit):
        """Give a standalone empty CSV field a written delimiter that it can advance past."""
        fields = self.fields(unit)
        leading_empty = True
        all_empty = self.header and all(v.spelling.start == v.spelling.end for v in unit.values)
        first_field = None
        for i, (field, value) in enumerate(zip(fields, unit.values, strict=True)):
            span = value.spelling
            comma = None
            if span.start != span.end:
                leading_empty = False
            elif self.header:
                if all_empty and i == 0:
                    # N unquoted empty cells have N-1 written commas. The first
                    # pair must travel together when each field would stand alone.
                    first_field = field
                    continue
                right = leading_empty and not all_empty
                comma = span.start if right else span.start - 1
                if first_field is not None:
                    label = Passage.join(first_field.label, self.newline, field.label)
                    field = _Field(label, Passage.join(first_field.value, field.value), field.separator)
                    first_field = None
            yield field, comma

    def segments(self, value, label, identity, name, origin):
        """Locate advancing cuts before numbering them, then verify each actual label."""
        fit = self.fit
        batch = fit.measure([value.text], offset_tokenizer=fit.name)
        offsets, = batch.offsets
        ends = tuple(accumulate(len(run.text) for run in value.runs))

        def portion(start, end):
            # An escaped field can have thousands of runs. Visit just the runs
            # touched by this cut; Passage.slice owns their range translation.
            if len(ends) == 1:
                return value.slice(start, end)
            first = bisect_right(ends, start)
            stop = bisect_left(ends, end) + 1
            base = ends[first - 1] if first else 0
            window = Passage(self.doc, value.runs[first:stop])
            return window.slice(start - base, end - base)

        cuts = []
        start = 0
        while start < len(value.text):
            fit.position = portion(start, start + 1).runs[0].origin.start
            if not start and batch.totals[0] <= fit.limit:
                end = len(value.text)
            else:
                # Leave the maximum allowed frame as headroom. Offsets are
                # proposals, so check the bare fallback on its exact bytes too.
                end = offsets.propose_prefix(fit.limit - fit.limit // 8, start=start)
                if end is None or fit.count(value.text[start:end], search=True) > fit.limit:
                    end, _ = fit.hard_cut(value.text, start, offsets, lambda _: fit.bare)
                if end is None:
                    yield PackingLimit(fit.position)
                    return
            cuts.append((start, end))
            start = end
        for number, (start, end) in enumerate(cuts, 1):
            marker = _label(self.doc, f'{name} segment {number}/{len(cuts)}\n', 'segment label', origin)
            context = fit.frame(identity, label=Passage.join(marker, label))
            body = portion(start, end)
            framed = context.wrap(body)
            yield framed if fit.count(framed.text) <= fit.limit else body


def pack_records(reader: ReaderResult, *, counter: CompositeTotalTokenCounter | DocumentCounter,
                 max_total_tokens: int, workspace_id: str, source_path: str, record_overlap: bool = False,
                 csv_rows_per_chunk: int | None = None) -> PackedFile:
    """Pack CSV, JSON, JSON Lines or logs. Unit ranges index the source-ordered reader units."""
    suffix = PurePath(source_path).suffix.lower()
    if suffix not in ('.csv', '.json', '.jsonl', '.ndjson', '.log') or reader.storage_kind != 'records':
        raise ValueError('record packing requires a CSV, JSON, JSON Lines or log reader result')
    if reader.disposition not in ('parsed', 'empty') or max_total_tokens < 1:
        raise ValueError('packing requires a parsed or empty reader result and a positive passage limit')
    fit = Fit(counter, max_total_tokens, reader.document)

    def sections():
        records = _Records(reader, fit, suffix)
        return records.sections(record_overlap and suffix != '.log',
                                csv_row_limit(csv_rows_per_chunk) if suffix == '.csv' else None)

    return pack_sections(fit, workspace_id, source_path, sections)
