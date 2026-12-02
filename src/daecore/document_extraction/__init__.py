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
from daecore.stage_timings import stage

# The session the documents of this operation share, set while one document's copy is held.
_SESSION: ContextVar = ContextVar('daecore_extraction_session', default=None)


def extract_document(path: Path, *, suffix: str, sha256: str) -> ExtractedDocument:
    """Decode a captured regular file; deadline or resource failure aborts indexing."""
    from daecore.document_extraction.session import ExtractionSession

    with ExtractionSession() as session:
        return session.extract(path, suffix=suffix, sha256=sha256)


@contextmanager
def decoder_copy():
    """A private copy for one native document, kept until the decoder that reads it has stopped."""
    from daecore.document_extraction.session import ExtractionSession

    inherited = _SESSION.get()
    session = inherited or ExtractionSession()
    with session.source_snapshot() as copy, (session if inherited is None else nullcontext()):
        token = _SESSION.set(session)
        try:
            yield copy
        finally:
            _SESSION.reset(token)


def decode(copy: Path, *, suffix: str, sha256: str) -> ExtractedDocument:
    """Decode a captured copy in the session that holds it, or in a decoder of its own."""
    session = _SESSION.get()
    with stage('decode'):
        if session is None:
            return extract_document(copy, suffix=suffix, sha256=sha256)
        return session.extract(copy, suffix=suffix, sha256=sha256)


def refused_reply(message: str, *, sha256: str) -> DecoderReplyRefused:
    """Retire the current stream when the parent's native-unit check refuses its reply."""
    session = _SESSION.get()
    if session is not None:
        session.stop_worker()
    return DecoderReplyRefused(message, input_sha256=sha256)


__all__ = ['DocumentExtractionError', 'ExtractedDocument', 'decode', 'decoder_copy', 'extract_document', 'refused_reply']
