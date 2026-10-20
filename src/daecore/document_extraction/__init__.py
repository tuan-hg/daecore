"""Extract documents in a bounded child, retaining original byte identity.

The result is a Markdown projection for the sole text parser. It is never a
replacement source file. Provider identity, omissions and original locations
travel separately from its text and cannot affect retrieval scores.
"""
from __future__ import annotations

from pathlib import Path

from daecore.document_extraction.result import (
    EXTRACTION_CONTRACT_VERSION,
    DocumentExtractionError,
    ExtractedDocument,
)


def extract_document(path: Path, *, suffix: str, sha256: str) -> ExtractedDocument:
    """Decode a captured regular file; deadline or resource failure aborts indexing."""
    from daecore.document_extraction.session import ExtractionSession

    with ExtractionSession() as session:
        return session.extract(path, suffix=suffix, sha256=sha256)


__all__ = ['EXTRACTION_CONTRACT_VERSION', 'DocumentExtractionError', 'ExtractedDocument', 'extract_document']
