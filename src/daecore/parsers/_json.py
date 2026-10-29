"""Bounded JSON records and deterministic JSON-pointer document units."""
from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path
from typing import Any

from daecore.chunking.structural import (
    MAX_SECTION_CHARS,
)
from daecore.chunking.structural import (
    split_labeled_value as _split_labeled_value,
)
from daecore.chunking.structural import (
    split_plain_value as _split_plain_value,
)
from daecore.file_read import open_checked_regular
from daecore.input_budget import JSON_MAX_INPUT_BYTES, admit_json, bounded_parse, charge
from daecore.json_records import iter_json_record_fields

from ._chunks import RecordFrame, mark_split_group, pack_lines, to_chunk, written_date
from ._source import (
    ChunkDict,
    ExtractionOutcome,
    open_source_text,
    relpath,
    resolve_source_path,
)

_JSONL_DATE_KEYS = ('date', 'ts', 'created_at', 'timestamp', 'event_date')


_JSONL_TITLE_KEYS = ('title', 'summary', 'name', 'subject')


_JSONL_TYPE_KEYS = ('type', 'severity', 'category', 'kind', 'event_type', 'event')


_JSON_DOCUMENT_TITLE_KEYS = ('title', 'name', 'subject', 'summary')


def _jsonl_extract(record: dict, keys: tuple[str, ...]) -> str | None:
    """First non-None value in `record` whose key is in `keys`, stringified."""
    for k in keys:
        v = record.get(k)
        if v is not None:
            return v if isinstance(v, str) else str(v)
    return None




def _render_oversized_jsonl_record(
    lines: list[str],
    record_number: int,
) -> list[str]:
    """Bound one record while repeating record and field identity."""
    prefix = f'record: {record_number}\n'
    frame = RecordFrame(prefix, MAX_SECTION_CHARS, 'JSONL')
    payload_budget = frame.payload_budget
    if payload_budget < 1:
        return []

    units: list[str] = []
    for field_number, line in enumerate(lines, start=1):
        if len(line) <= payload_budget:
            units.append(line)
            continue
        key, separator, value = line.partition(': ')
        if not separator:
            key = f'line {field_number}'
            value = line
        local_label = f'field {key}'
        value_budget = payload_budget - len(key) - len(local_label) - 16
        if value_budget < 1:
            units.extend(
                _split_labeled_value(line, payload_budget, f'field {field_number}')
            )
            continue
        parts = _split_plain_value(value, value_budget)
        units.extend(
            f'{local_label} segment {index}/{len(parts)}\n{key}: {part}'
            for index, part in enumerate(parts, start=1)
        )

    return frame.render(units)


class _JsonlRead:
    """One streamed JSONL population, with separate malformed and skipped counts."""

    def __init__(self, source, source_path):
        self.source, self.source_path = source, source_path
        self.chunks: list[ChunkDict] = []
        self.seen = self.emitted = self.skipped = self.malformed = 0

    def _append(self, record, line_number):
        rendered_lines = list(iter_json_record_fields(record))
        rendered = '\n'.join(rendered_lines)
        if not rendered.strip():
            return False
        metadata = dict(date=written_date(_jsonl_extract(record, _JSONL_DATE_KEYS)),
                        title=_jsonl_extract(record, _JSONL_TITLE_KEYS),
                        type=_jsonl_extract(record, _JSONL_TYPE_KEYS))
        if len(rendered) <= MAX_SECTION_CHARS:
            self.chunks.append(to_chunk(
                source=self.source, source_path=self.source_path, content=rendered,
                section_path=f'record_{line_number}', **metadata,
            ))
            return True
        parts = _render_oversized_jsonl_record(rendered_lines, line_number)
        for index, content in enumerate(parts, start=1):
            self.chunks.append(to_chunk(
                source=self.source, source_path=self.source_path, content=content,
                section_path=f'record_{line_number} (segment {index}/{len(parts)})', **metadata,
            ))
        return bool(parts)

    def consume(self, line_number, line):
        stripped = line.strip()
        if not stripped:
            return
        self.seen += 1
        # Admission limits remain fatal to the document; malformed JSON alone
        # contributes a count and permits the next row.
        admit_json(stripped)
        try:
            record = json.loads(stripped)
        except (ValueError, RecursionError):
            self.malformed += 1
            return
        if not isinstance(record, dict) or not self._append(record, line_number):
            self.skipped += 1
            return
        self.emitted += 1

    def finish(self):
        counts = dict(records_seen=self.seen, records_emitted=self.emitted,
                      skipped_records=self.skipped, malformed_records=self.malformed)
        if self.chunks:
            reason = 'jsonl_parsed_with_issues' if self.malformed or self.skipped else 'chunks_emitted'
            return ExtractionOutcome(self.chunks, 'parsed', reason, **counts)
        if not self.seen:
            return ExtractionOutcome([], 'empty', 'jsonl_empty', **counts)
        if self.malformed:
            return ExtractionOutcome([], 'malformed', 'jsonl_no_valid_records', **counts)
        return ExtractionOutcome([], 'unsupported', 'jsonl_no_object_records', **counts)



@bounded_parse
def parse_jsonl_records_outcome(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> ExtractionOutcome:
    """Stream one chunkable unit per JSONL row with file-level diagnostics.

    The embedder sees a flattened `key: value` text rendering of each record,
    NOT raw JSON, so similarity matches natural prose rather than JSON syntax.
    Nested objects flatten via dot-notation keys.

    Typed metadata extracted opportunistically (first non-None wins, see
    `_JSONL_*_KEYS` tuples).

    A malformed JSON row and a valid non-object row are both excluded, but they
    remain distinguishable in the returned counts. Short object records retain
    their row identity rather than disappearing under a prose-oriented floor.
    """
    del options
    read = _JsonlRead(source_name, relpath(filepath, repo_root))
    try:
        with open_source_text(filepath, newline='') as handle:
            for line_number, line in enumerate(handle, start=1):
                read.consume(line_number, line)
    except OSError:
        return ExtractionOutcome([], 'unreadable', 'input_unreadable')
    return read.finish()


def _json_pointer_token(value: object) -> str:
    return str(value).replace('~', '~0').replace('/', '~1')


class _JsonPointerTooLong(ValueError):
    pass


def _json_child_pointer(pointer: str, token: object) -> str:
    charge(allocation=256 + (len(pointer) + len(str(token)) * 2 + 1) * 4, objects=1)
    return f'{pointer.rstrip("/")}/{_json_pointer_token(token)}'


def _json_scalar_lines(pointer: str, value: Any) -> list[str]:
    """Render a scalar with its exact pointer repeated on every continuation."""
    rendered = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, sort_keys=True)
    )
    prefix = f'{pointer}: '
    if len(prefix) >= MAX_SECTION_CHARS:
        raise _JsonPointerTooLong(pointer)
    if len(prefix) + len(rendered) <= MAX_SECTION_CHARS:
        return [prefix + rendered]

    value_budget = MAX_SECTION_CHARS - len(prefix) - 32
    if value_budget < 1:
        raise _JsonPointerTooLong(pointer)
    count = (len(rendered) + value_budget - 1) // value_budget
    charge(allocation=4 * (len(rendered) + count * (len(prefix) + 96)), objects=count)
    parts = _split_plain_value(rendered, value_budget)
    return [
        prefix + part + f'\nsegment: {index}/{len(parts)}'
        for index, part in enumerate(parts, start=1)
    ]


def _json_unit_fields(unit_pointer, unit_value):
    """Keep scalar siblings together and defer nested record collections."""
    stack = [(unit_pointer, unit_value)]
    lines: list[str] = []
    child_units: list[tuple[str, Any]] = []
    while stack:
        pointer, value = stack.pop()
        if isinstance(value, dict) and value:
            children = [(_json_child_pointer(pointer, key), value[key]) for key in sorted(value, key=str)]
            stack.extend(reversed(children))
        elif isinstance(value, list) and value:
            children = [(_json_child_pointer(pointer, index), item) for index, item in enumerate(value)]
            if any(isinstance(item, dict | list) for item in value):
                child_units.extend(children)
            else:
                stack.extend(reversed(children))
        else:
            # Empty containers are values in their own right.
            lines.extend(_json_scalar_lines(pointer, value))
    return lines, child_units


def _json_semantic_units(document: dict | list) -> list[tuple[str, Any, list[str]]]:
    """Flatten JSON without merging independent array records.

    Top-level array items always remain independent. Nested arrays containing
    objects/arrays are also record collections; scalar-only nested arrays stay
    with their owning object so small semantic siblings can share one chunk.
    Traversal is iterative, avoiding a second Python recursion limit after the
    decoder accepts a deeply nested document.
    """
    pending: deque[tuple[str, Any]] = deque()
    if isinstance(document, list):
        pending.extend((f'/{index}', item) for index, item in enumerate(document))
    else:
        pending.append(('/', document))
    units = []
    while pending:
        pointer, value = pending.popleft()
        lines, child_units = _json_unit_fields(pointer, value)
        if lines:
            units.append((pointer, value, lines))
        pending.extend(child_units)
    return units


def _pack_json_lines(lines: list[str]) -> list[str]:
    """Pack already-bounded pointer lines without splitting any line."""
    for line in lines:
        if len(line) > MAX_SECTION_CHARS:
            raise ValueError('JSON pointer line exceeds rendered-unit cap')
    return pack_lines(lines, MAX_SECTION_CHARS)


@bounded_parse
def parse_json_document_outcome(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> ExtractionOutcome:
    """Parse ordinary JSON into deterministic JSON-pointer record units.

    Object scalar siblings stay within their semantic record. Array records do
    not merge merely to meet a character floor. Every scalar continuation
    repeats its RFC-6901 pointer, and both input and rendered units are bounded.
    """
    del options
    try:
        with open_checked_regular(resolve_source_path(filepath)) as fd:
            size = os.fstat(fd).st_size
            if size > JSON_MAX_INPUT_BYTES:
                return ExtractionOutcome([], 'unsupported', 'json_input_too_large')
            charge(allocation=size * 12)
            with os.fdopen(os.dup(fd), 'rb') as handle:
                raw = handle.read(size + 1)
    except OSError:
        return ExtractionOutcome([], 'unreadable', 'input_unreadable')
    if len(raw) > JSON_MAX_INPUT_BYTES:
        return ExtractionOutcome([], 'unsupported', 'json_input_too_large')
    content = raw.decode('utf-8', errors='replace')
    if not content.strip():
        return ExtractionOutcome([], 'empty', 'empty_input')
    admit_json(content)
    try:
        document = json.loads(content)
    except (ValueError, UnicodeError, RecursionError):
        return ExtractionOutcome([], 'malformed', 'json_malformed', malformed_records=1)
    if not isinstance(document, dict | list):
        return ExtractionOutcome([], 'unsupported', 'json_scalar_root')
    if not document:
        return ExtractionOutcome([], 'empty', 'json_empty_document')

    rel = relpath(filepath, repo_root)
    chunks: list[ChunkDict] = []
    records_emitted = 0
    try:
        units = _json_semantic_units(document)
    except _JsonPointerTooLong:
        return ExtractionOutcome([], 'unsupported', 'json_pointer_too_long')
    for pointer, value, lines in units:
        parts = _pack_json_lines(lines)
        if not parts:
            continue
        record = value if isinstance(value, dict) else {}
        date = written_date(_jsonl_extract(record, _JSONL_DATE_KEYS))
        title = _jsonl_extract(record, _JSON_DOCUMENT_TITLE_KEYS) or Path(filepath).stem
        entry_type = _jsonl_extract(record, _JSONL_TYPE_KEYS)
        start = len(chunks)
        for index, rendered in enumerate(parts, start=1):
            section_path = f'json {pointer}'
            if len(parts) > 1:
                section_path += f' (part {index}/{len(parts)})'
            chunks.append(to_chunk(
                source=source_name,
                source_path=rel,
                content=rendered,
                section_path=section_path,
                date=date,
                title=title,
                type=entry_type,
            ))
        mark_split_group(chunks, start)
        records_emitted += 1
    if not chunks:
        return ExtractionOutcome([], 'empty', 'json_no_renderable_values')
    return ExtractionOutcome(
        chunks,
        'parsed',
        'chunks_emitted',
        records_seen=records_emitted,
        records_emitted=records_emitted,
    )
