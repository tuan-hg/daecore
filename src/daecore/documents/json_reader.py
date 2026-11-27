"""Read JSON documents and JSON Lines into located records before passage packing."""
from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

from daecore.documents._json_syntax import Node, parse_syntax
from daecore.documents._line_units import LineUnits
from daecore.documents.model import (
    DocumentUnit,
    ReaderNote,
    ReaderResult,
    RecordValue,
    SourceLocation,
)
from daecore.documents.ranges import DocumentText, TextRange
from daecore.input_budget import (
    JSON_MAX_INPUT_BYTES,
    DocumentLimitExceeded,
    admit_json,
    charge,
    parsing_budget,
)


def _fields(root: Node, *, separate_collections: bool):
    """Find this record's leaves, child records and repeated object keys."""
    fields, children, repeats = [], [], []
    pending = [root]
    while pending:
        node = pending.pop()
        if node.key and node.address.occurrences[-1] > 1:
            repeats.append(node)
        if not node.children:
            fields.append(node)
        elif (separate_collections and node.kind == 'array'
              and any(child.kind in ('object', 'array') for child in node.children)):
            children.extend(node.children)
        elif separate_collections and node.kind == 'object':
            # The existing parser assigns child record ordinals in sorted key order.
            pending.extend(reversed(sorted(node.children, key=lambda child: child.token)))
        else:
            pending.extend(reversed(node.children))
    if separate_collections:
        fields.sort(key=lambda field: field.span.start)
    return fields, children, repeats


def _unit(document, root, fields, ordinal):
    values = tuple(RecordValue(field.kind, field.span, document, field.address.locate(document, field.span, ordinal),
                               field.key, field.kind == 'string', field.substitutions) for field in fields)
    return DocumentUnit('record', root.span, root.address.locate(document, root.span, ordinal), values=values)


def _canonical(document, fields):
    lines = []
    for field in fields:
        if field.kind == 'string':
            value = field.decoded
        elif field.kind in ('object', 'array'):
            value = '{}' if field.kind == 'object' else '[]'
        else:
            value = document.text[field.span.start:field.span.end]
        pointer = field.address.pointer
        size = len(value.encode('utf-8'))
        if pointer:
            size += len(pointer.encode('utf-8')) + 2
        charge(output=size + bool(lines), allocation=8 * size)
        lines.append(f'{pointer}: {value}' if pointer else value)
    return '\n'.join(lines)


def _duplicates(document, repeats, ordinal):
    return [ReaderNote('recovered', 'duplicate key', node.address.locate(document, node.key, ordinal),
                       1, 'keys', node.key) for node in repeats]


def _ordinary(document):
    if not document.text.strip():
        return ReaderResult(document, 'records', disposition='empty', reason='empty_input')
    admit_json(document.text)
    try:
        root = parse_syntax(document, 0, len(document.text), account=True)
    except ValueError:
        return ReaderResult(document, 'records', disposition='malformed', reason='json_malformed')
    if root.kind not in ('array', 'object'):
        return ReaderResult(document, 'records', disposition='unsupported', reason='json_scalar_root')
    if not root.children:
        return ReaderResult(document, 'records', disposition='empty', reason='json_empty_document')

    pending = deque(root.children if root.kind == 'array' else (root,))
    units, texts, notes = [], [], []
    while pending:
        record = pending.popleft()
        fields, children, repeats = _fields(record, separate_collections=True)
        ordinal = len(units) if fields else None
        notes.extend(_duplicates(document, repeats, ordinal))
        if fields:
            units.append(_unit(document, record, fields, ordinal))
            texts.append(_canonical(document, fields))
        pending.extend(children)
    # Reader units are in source order. Their ordinal addresses the retained
    # sequence, which preserves breadth-first numbering across nested records.
    units.sort(key=lambda unit: unit.span.start)
    notes.sort(key=lambda note: note.span.start)
    return ReaderResult(document, 'records', tuple(units), notes=tuple(notes), retained_units=tuple(texts))


def _json_lines(document):
    char = document.positions.line_char
    lines = array('Q')
    texts, notes = [], []
    malformed = False
    for line in range(document.positions.line_count):
        start, end = char(line), char(line + 1)
        text = document.text[start:end]
        if not text.strip():
            continue
        admit_json(text)
        try:
            root = parse_syntax(document, start, end, account=True)
        except ValueError:
            malformed = True
            reason = 'malformed JSON line'
        else:
            if root.kind == 'object':
                fields, _, repeats = _fields(root, separate_collections=False)
                notes.extend(_duplicates(document, repeats, len(lines)))
                texts.append(_canonical(document, fields))
                lines.append(line)
                continue
            reason = 'non-object JSON line'
        charge(allocation=384, objects=1)
        notes.append(ReaderNote('omission', reason, SourceLocation((line, line + 1)), 1, 'records',
                                TextRange('document', start, end)))

    def unit_at(ordinal, line):
        root = parse_syntax(document, char(line), char(line + 1), account=False)
        fields, _, _ = _fields(root, separate_collections=False)
        return _unit(document, root, fields, ordinal)

    if lines:
        reason = 'jsonl_parsed_with_issues' if any(note.kind == 'omission' for note in notes) else None
        return ReaderResult(document, 'records', LineUnits(lines, unit_at), notes=tuple(notes),
                            reason=reason, retained_units=tuple(texts))
    if malformed:
        disposition, reason = 'malformed', 'jsonl_no_valid_records'
    elif notes:
        disposition, reason = 'unsupported', 'jsonl_no_object_records'
    else:
        disposition, reason = 'empty', 'jsonl_empty'
    return ReaderResult(document, 'records', notes=tuple(notes), disposition=disposition, reason=reason)


def read_json(raw: bytes, filename: str | Path, options: Mapping[str, object] | None = None) -> ReaderResult:
    """Read one captured .json, .jsonl or .ndjson file. Packing options do not affect its records."""
    path = Path(filename)
    suffix = path.suffix.lower()
    if suffix not in {'.json', '.jsonl', '.ndjson'}:
        raise ValueError(f'unsupported JSON suffix: {suffix}')
    document = None
    with parsing_budget(path):
        try:
            if suffix == '.json' and len(raw) > JSON_MAX_INPUT_BYTES:
                raise DocumentLimitExceeded(path, 'json_input_too_large')
            charge(allocation=len(raw) * 12 + (raw.count(b'\r') + raw.count(b'\n')) * 40, work=len(raw))
            document = DocumentText.from_bytes(raw)
            result = _ordinary(document) if suffix == '.json' else _json_lines(document)
            charge()  # Include validation of the located units in the file's deadline.
            return result
        except DocumentLimitExceeded as exc:
            # A pre-decode refusal still identifies the captured revision.
            if document is None:
                document = DocumentText('', sha256(raw).digest())
            return ReaderResult(document, 'records', disposition='limit', reason=exc.reason, cause=exc.cause)
