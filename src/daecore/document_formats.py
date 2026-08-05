"""Shared document-format policy for discovery, parsing, and evaluation."""

from __future__ import annotations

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

CONVENTION_DOCUMENT_SUFFIXES: frozenset[str] = frozenset(
    MARKDOWN_DOCUMENT_SUFFIXES
    | PLAINTEXT_DOCUMENT_SUFFIXES
    | {".jsonl"}
)

# Evaluation discovery deliberately adds human-readable logs while retaining
# the protected-subtree policy for raw inputs, labels, private data, and model
# artifacts.
EVALUATION_REPORT_SUFFIXES: frozenset[str] = frozenset(
    MARKDOWN_DOCUMENT_SUFFIXES | PLAINTEXT_DOCUMENT_SUFFIXES | {".log"}
)

ADMISSION_ELIGIBLE_SUFFIXES: frozenset[str] = frozenset(
    CONVENTION_DOCUMENT_SUFFIXES | EVALUATION_REPORT_SUFFIXES
)

__all__ = [
    "ADMISSION_ELIGIBLE_SUFFIXES",
    "CONVENTION_DOCUMENT_SUFFIXES",
    "EVALUATION_REPORT_SUFFIXES",
    "MARKDOWN_DOCUMENT_SUFFIXES",
    "PLAINTEXT_DOCUMENT_SUFFIXES",
]
