"""Shared document-format policy for discovery, parsing, and evaluation."""

from __future__ import annotations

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

# Formats with an explicit parser dispatch contract. Parser support does not imply
# automatic discovery: plain `.txt`, `.log`, HTML and structured records are
# declared-source only.
PARSER_DOCUMENT_SUFFIXES: frozenset[str] = frozenset(
    MARKDOWN_DOCUMENT_SUFFIXES
    | PLAINTEXT_DOCUMENT_SUFFIXES
    | DOCUMENT_EXTRACTION_SUFFIXES
    | {".log", ".jsonl", ".ndjson", ".csv", ".json"}
)

# Automatic discovery takes formats people write documents in, everywhere,
# including evaluation folders. Bulk machine output (copied corpora, generated
# text, run logs) usually arrives as `.txt` or `.log`, so both need a declared
# source; text markup (`.rst`, `.adoc`, `.org`) stays automatic.
CONVENTION_DOCUMENT_SUFFIXES: frozenset[str] = frozenset(
    MARKDOWN_DOCUMENT_SUFFIXES
    | (PLAINTEXT_DOCUMENT_SUFFIXES - {".txt"})
    | (DOCUMENT_EXTRACTION_SUFFIXES - {".html", ".htm"})
)

__all__ = [
    "CONVENTION_DOCUMENT_SUFFIXES",
    "MARKDOWN_DOCUMENT_SUFFIXES",
    "DOCUMENT_EXTRACTION_SUFFIXES",
    "PARSER_DOCUMENT_SUFFIXES",
    "PLAINTEXT_DOCUMENT_SUFFIXES",
    "TEXT_HEAD_BYTES",
    "text_format_refusal",
]
