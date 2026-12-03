"""Which reader reads an eligible file, chosen by its format and by whether a source declares it."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

from daecore.document_formats import (
    DOCUMENT_EXTRACTION_SUFFIXES,
    MARKDOWN_DOCUMENT_SUFFIXES,
    PARSER_DOCUMENT_SUFFIXES,
)
from daecore.documents.csv_reader import read_csv
from daecore.documents.json_reader import read_json
from daecore.documents.markdown_reader import read_declared_prose, read_markdown
from daecore.documents.markup_reader import read_markup
from daecore.documents.model import ReaderResult
from daecore.documents.plaintext_reader import read_plaintext

# The readers' contract. Version 12 reads every format with its own reader, so no file is read by a parser that
# guesses its shape. Version 13 measures unspaced words and table rows and records unit fingerprints in
# reader order. A change re-reads every file so a build cannot copy evidence measured under earlier rules.
READER_CONTRACT_VERSION = 13


@dataclass(frozen=True, slots=True)
class FileReader:
    """A format's reader, whether its file is packed record by record rather than section by section, whether the
    reader charges the parse budget for the input it reads and the records it makes, and whether a decoder reads the
    file in a process of its own, in which case ``read`` is None and the decoder's result is checked instead."""

    name: str
    read: Callable[[bytes, str, Mapping[str, object] | None], ReaderResult] | None
    records: bool = False
    charges_input: bool = False
    decoded: bool = False
    # Whether the reader takes a leading YAML or TOML block as the file's front matter.
    front_matter: bool = False

    def charge_input_bytes(self, size):
        """Reserve the input before reading. Readers that budget their own decoded text only need the raw bytes
        here. For other readers, allow four bytes per input byte for the in-memory text representation."""
        from daecore.input_budget import charge

        if self.charges_input:
            charge(allocation=size)
        else:
            charge(allocation=4 * size, output=size)


_MARKDOWN = FileReader('markdown', read_markdown, front_matter=True)
_MARKUP = FileReader('markup', read_markup)
_PLAINTEXT = FileReader('plaintext', read_plaintext)
_LOG = FileReader('plaintext', read_plaintext, records=True)
_CSV = FileReader('csv', read_csv, records=True, charges_input=True)
_JSON = FileReader('json', read_json, records=True, charges_input=True)
_DECLARED_PROSE = FileReader('declared_prose', read_declared_prose, front_matter=True)
_NATIVE = FileReader('native', None, decoded=True)

_BY_SUFFIX = {
    **dict.fromkeys(MARKDOWN_DOCUMENT_SUFFIXES, _MARKDOWN),
    **dict.fromkeys(('.rst', '.adoc', '.org'), _MARKUP),
    '.txt': _PLAINTEXT,
    '.log': _LOG,
    '.csv': _CSV,
    **dict.fromkeys(('.json', '.jsonl', '.ndjson'), _JSON),
    **dict.fromkeys(DOCUMENT_EXTRACTION_SUFFIXES, _NATIVE),
}


def file_reader(source_path: str, *, declared: bool) -> FileReader:
    """The reader for one eligible file.

    A declared file in no format of its own is read as prose. Discovery admits only listed formats, so an undeclared
    file in no listed format has no reader.
    """
    suffix = PurePosixPath(source_path).suffix.lower()
    if reader := _BY_SUFFIX.get(suffix):
        return reader
    if declared and suffix not in PARSER_DOCUMENT_SUFFIXES:
        return _DECLARED_PROSE
    raise ValueError(f'no reader reads an undeclared {suffix or "suffixless"} file: {source_path}')


__all__ = ['READER_CONTRACT_VERSION', 'FileReader', 'file_reader']
