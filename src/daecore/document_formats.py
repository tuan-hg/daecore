"""Shared document-format policy for discovery, parsing, and evaluation."""

from __future__ import annotations

from pathlib import PurePosixPath

TEXT_HEAD_BYTES = 32 * 1024


def text_format_refusal(head: str) -> str | None:
    """The existing text-format check on the decoded capture head."""
    if '\x00' in head or head.lstrip().startswith(('%PDF-', 'PK\x03\x04')):
        return 'binary_or_mismatched_document_format'
    return None


MARKDOWN_DOCUMENT_SUFFIXES: frozenset[str] = frozenset({
    ".md",
    ".markdown",
    ".mdx",
})

PLAINTEXT_DOCUMENT_SUFFIXES: frozenset[str] = frozenset({
    ".adoc",
    ".org",
    ".rst",
    ".txt",
})

DOCUMENT_EXTRACTION_SUFFIXES: frozenset[str] = frozenset({
    ".pdf", ".html", ".htm", ".docx", ".pptx",
})

# Formats the index keeps as text, so a citation quotes them there. Any other file is quoted as it stands on disk.
TEXT_DOCUMENT_SUFFIXES: frozenset[str] = frozenset(
    MARKDOWN_DOCUMENT_SUFFIXES | PLAINTEXT_DOCUMENT_SUFFIXES | DOCUMENT_EXTRACTION_SUFFIXES
)

# Each format's installed distributions and the import directories shipped by each wheel.
# Reader identity uses distribution names: with the decoder's class and contract they name the decoder, so a
# new version of one re-reads that format's documents and nothing else. A private decoder installation copies
# their import roots.
READER_PACKAGES = {
    'pdf': {'pypdfium2': ('pypdfium2', 'pypdfium2_raw', 'pypdfium2_cfg')},
    'html': {'lxml': ('lxml',)},
    'docx': {'python-docx': ('docx',), 'lxml': ('lxml',)},
    'pptx': {'python-pptx': ('pptx',), 'lxml': ('lxml',)},
}

# Structured data and logs: the index keeps their records without a text to quote from.
RECORDS_DOCUMENT_SUFFIXES: frozenset[str] = frozenset({".log", ".jsonl", ".ndjson", ".csv", ".json"})

# Formats with an explicit parser dispatch contract. Parser support does not imply
# automatic discovery: plain `.txt`, `.log`, HTML and structured records are
# declared-source only.
PARSER_DOCUMENT_SUFFIXES: frozenset[str] = frozenset(TEXT_DOCUMENT_SUFFIXES | RECORDS_DOCUMENT_SUFFIXES)

# Automatic discovery takes formats people write documents in, everywhere,
# including evaluation folders. Bulk machine output (copied corpora, generated
# text, run logs) usually arrives as `.txt` or `.log`, so both need a declared
# source; text markup (`.rst`, `.adoc`, `.org`) stays automatic.
CONVENTION_DOCUMENT_SUFFIXES: frozenset[str] = frozenset(
    MARKDOWN_DOCUMENT_SUFFIXES
    | (PLAINTEXT_DOCUMENT_SUFFIXES - {".txt"})
    | (DOCUMENT_EXTRACTION_SUFFIXES - {".html", ".htm"})
)


def document_format(suffix: str) -> str:
    """The decoder format of a native document's file suffix."""
    return 'html' if suffix.lower() == '.htm' else suffix.lower().removeprefix('.')


def is_text_document(path: str) -> bool:
    """Whether a path has the format of a document the index keeps as text."""
    return PurePosixPath(path).suffix.lower() in TEXT_DOCUMENT_SUFFIXES


__all__ = [
    "CONVENTION_DOCUMENT_SUFFIXES",
    "MARKDOWN_DOCUMENT_SUFFIXES",
    "DOCUMENT_EXTRACTION_SUFFIXES",
    "PARSER_DOCUMENT_SUFFIXES",
    "PLAINTEXT_DOCUMENT_SUFFIXES",
    "READER_PACKAGES",
    "RECORDS_DOCUMENT_SUFFIXES",
    "TEXT_DOCUMENT_SUFFIXES",
    "TEXT_HEAD_BYTES",
    "document_format",
    "is_text_document",
    "text_format_refusal",
]
