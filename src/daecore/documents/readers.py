"""Which reader reads an eligible file, chosen by its format and by whether a source declares it."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

from daecore.document_formats import (
    MARKDOWN_DOCUMENT_SUFFIXES,
    PARSER_DOCUMENT_SUFFIXES,
)
from daecore.documents.csv_reader import read_csv
from daecore.documents.json_reader import read_json
from daecore.documents.markdown_reader import read_declared_prose, read_markdown
from daecore.documents.markup_reader import read_markup
from daecore.documents.model import ReaderResult
from daecore.documents.plaintext_reader import read_plaintext


@dataclass(frozen=True, slots=True)
class FileReader:
    """A format's reader, whether its file is packed record by record rather than section by section, and whether
    the reader charges the parse budget for the input it reads and the records it makes."""

    name: str
    read: Callable[[bytes, str, Mapping[str, object] | None], ReaderResult]
    records: bool = False
    charges_input: bool = False


_MARKDOWN = FileReader('markdown', read_markdown)
_MARKUP = FileReader('markup', read_markup)
_PLAINTEXT = FileReader('plaintext', read_plaintext)
_LOG = FileReader('plaintext', read_plaintext, records=True)
_CSV = FileReader('csv', read_csv, records=True, charges_input=True)
_JSON = FileReader('json', read_json, records=True, charges_input=True)
_DECLARED_PROSE = FileReader('declared_prose', read_declared_prose)

_BY_SUFFIX = {
    **dict.fromkeys(MARKDOWN_DOCUMENT_SUFFIXES, _MARKDOWN),
    **dict.fromkeys(('.rst', '.adoc', '.org'), _MARKUP),
    '.txt': _PLAINTEXT,
    '.log': _LOG,
    '.csv': _CSV,
    **dict.fromkeys(('.json', '.jsonl', '.ndjson'), _JSON),
}


def file_reader(source_path: str, *, declared: bool) -> FileReader | None:
    """The reader for one eligible file, or None while its format keeps the parser path.

    A declared file in no format of its own is read as prose; discovery admits only listed formats.
    """
    suffix = PurePosixPath(source_path).suffix.lower()
    if reader := _BY_SUFFIX.get(suffix):
        return reader
    if declared and suffix not in PARSER_DOCUMENT_SUFFIXES:
        return _DECLARED_PROSE
    return None


__all__ = ['FileReader', 'file_reader']
