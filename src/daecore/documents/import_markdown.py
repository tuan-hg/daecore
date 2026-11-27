"""Read an exact agent-memory capture with one Markdown outline and located blocks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePath

from daecore.documents._markdown import front_matter, front_matter_scalars
from daecore.documents.markdown_reader import _sections, _units
from daecore.documents.model import DocumentUnit
from daecore.documents.outline import DocumentOutline, parse_markdown_outline
from daecore.documents.ranges import DocumentText
from daecore.input_budget import (
    MAX_NATIVE_MEMORY_BYTES,
    DocumentLimitExceeded,
    charge,
    parsing_budget,
)
from daecore.text_decoding import require_import_text

# Top-level task groups and their sections always start new memories. A heading
# over the written character ceiling stays in the author's words.
BOUNDARY_LEVEL = 2
LONG_HEADING_CHARS = 500


@dataclass(frozen=True, slots=True)
class ImportDocument:
    path: PurePath
    document: DocumentText
    outline: DocumentOutline
    title: str
    description: str | None
    units: tuple[DocumentUnit, ...]


def import_file_metadata(block, outline, path):
    """Only a unique, nonempty text field can name or describe the file."""
    fields = {}
    if block is not None:
        for key, value in front_matter_scalars(block.group(2), block.group(1)) or ():
            fields[key] = None if key in fields or value is None else value.strip()
    first = next((entry.title for entry in outline.headings if entry.level == 1), None)
    return fields.get('title') or fields.get('name') or first or path.stem, fields.get('description') or None


def read_import_markdown(raw: bytes, path: str | PurePath) -> ImportDocument:
    """Read bytes captured by the importer. Bad encoding or a decoded NUL refuses the file."""
    path = PurePath(path)
    with parsing_budget(path):
        if len(raw) > MAX_NATIVE_MEMORY_BYTES:
            raise DocumentLimitExceeded(path, f'over the {MAX_NATIVE_MEMORY_BYTES}-byte limit for one file')
        document = DocumentText.from_bytes(raw, strict=True)
        text = require_import_text(document.text)
        charge(allocation=len(text.encode('utf-8')) * 12)
        outline, tokens = parse_markdown_outline(document.positions)
        block = front_matter(text)
        title, description = import_file_metadata(block, outline, path)
        sections = _sections(outline, document.positions)
        units, _ = _units(tokens, document.positions, sections, block)
        if units and units[0].kind == 'front matter':
            units = units[1:]
        charge()
        return ImportDocument(path, document, outline, title, description, units)
