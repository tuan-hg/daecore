"""Parser registry.

`auto` (parsers/auto.py) is the sole registered parser: it detects each
file's shape and dispatches to a per-shape extractor in `builtin.py`. A parser
is a callable taking (path, source_name, options, repo_root) and returning a
parse outcome whose chunks follow the contract
`storage.index.chunk_projection.insert_chunk` expects: `source` (str),
`source_path` (str, repo-relative posix), `content` (str), and optional `date`,
`type`, `title`, `section_path`, `metadata`.

To support a new shape: add an extractor in `builtin.py`, an extension rule or
detection signal plus dispatch branch in `auto.py`, and representative contract
coverage. Markdown shape changes additionally require a labelled parser corpus
fixture because they alter confidence scoring.
"""
from __future__ import annotations

from ._registry import get, names, register
from ._source import (
    ChunkDict,
    ExtractionOutcome,
    ParseDisposition,
    Parser,
    captured_source_path,
    extract_source_document,
    held_source_text,
    open_source_text,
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
# builtin owns shape dispatch; format providers do not register parser keys.
from daecore.parsers import (  # noqa: E402
    auto,  # noqa: E402,F401
    builtin,  # noqa: E402,F401
)

__all__ = [
    'ChunkDict', 'ParseDisposition', 'Parser', 'captured_source_path', 'source_text_overrides',
    'extract_source_document',
    'ExtractionOutcome', 'resolve_source_path', 'held_source_text', 'read_source_text',
    'open_source_text', 'parser_input_copy', 'relpath', 'register', 'get', 'names', 'PARSER_CONTRACT_VERSION',
    'auto', 'builtin',
]
