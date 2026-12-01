"""Parser registry.

`auto` (parsers/auto.py) is the sole registered parser. It reads native documents:
a decoder gives a PDF, HTML, Word or PowerPoint file's text, and the parser cuts
that text at its headings. Text and record files are read by the document readers
in `daecore.documents`. A parser is a callable taking (path, source_name, options,
repo_root) and returning a parse outcome whose chunks follow the contract
`storage.index.chunk_projection.insert_chunk` expects: `source` (str),
`source_path` (str, repo-relative posix), `content` (str), and optional `title`,
`section_path`, `metadata`.
"""
from __future__ import annotations

from ._registry import get, names, register
from ._sections import parse_sections
from ._source import (
    ChunkDict,
    ParseDisposition,
    Parser,
    captured_source_path,
    extract_source_document,
    held_source_text,
    parser_input_copy,
    read_source_text,
    relpath,
    resolve_source_path,
    source_text_overrides,
)

# Also names the document readers: version 12 reads text and record files with them; only native documents,
# such as PDF and HTML, keep the parser.
PARSER_CONTRACT_VERSION = 12


# Import side-effect: auto registers itself through the independent registry.
from daecore.parsers import auto  # noqa: E402,F401

__all__ = [
    'ChunkDict', 'ParseDisposition', 'Parser', 'captured_source_path', 'source_text_overrides',
    'extract_source_document',
    'resolve_source_path', 'held_source_text', 'read_source_text',
    'parser_input_copy', 'relpath', 'register', 'get', 'names', 'PARSER_CONTRACT_VERSION',
    'auto', 'parse_sections',
]
