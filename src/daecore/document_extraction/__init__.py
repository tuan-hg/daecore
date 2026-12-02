"""Decode native documents in a bounded child process, retaining original byte identity.

The decoder returns a document in the native form of ``daecore.documents.native``: units, links, anchors and
notes over literal text. The parent checks that form before any of it is used. Provider identity, omissions and
original locations travel beside the text and cannot affect retrieval scores.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path

from daecore.document_extraction.result import (
    DecoderReplyRefused,
    DocumentExtractionError,
    ExtractedDocument,
)

# Only the reader of the current capture borrows this session. A new run chooses its own explicitly.
_SESSION: ContextVar = ContextVar('daecore_extraction_session', default=None)


def extract_document(path: Path, *, suffix: str, sha256: str) -> ExtractedDocument:
    """Decode a captured regular file; deadline or resource failure aborts indexing."""
    from daecore.document_extraction.session import ExtractionSession

    with ExtractionSession() as session:
        return session.extract(path, suffix=suffix, sha256=sha256)


@contextmanager
def decoder_copy(session=None):
    """Bind the capture to its run's decoder, or own a one-file session for an isolated read."""
    from daecore.document_extraction.session import ExtractionSession

    owns_session = session is None
    if owns_session:
        session = ExtractionSession()
    with session.source_snapshot() as copy, (session if owns_session else nullcontext()):
        token = _SESSION.set(session)
        try:
            yield copy
        finally:
            _SESSION.reset(token)


def decode(copy: Path, *, suffix: str, sha256: str, reader_identity=None, validate=None):
    """Read the capture and, when supplied, apply the caller's native-unit check to the reply."""
    from daecore.document_extraction.session import ExtractionSession

    session = _SESSION.get()
    with (nullcontext(session) if session is not None else ExtractionSession()) as owner:
        return owner.extract(copy, suffix=suffix, sha256=sha256, reader_identity=reader_identity, validate=validate)


def refused_reply(message: str, *, sha256: str) -> DecoderReplyRefused:
    """Retire the current stream when the parent's native-unit check refuses its reply."""
    session = _SESSION.get()
    if session is not None:
        session.stop_worker()
    return DecoderReplyRefused(message, input_sha256=sha256)


__all__ = ['DocumentExtractionError', 'ExtractedDocument', 'decode', 'decoder_copy', 'extract_document', 'refused_reply']
