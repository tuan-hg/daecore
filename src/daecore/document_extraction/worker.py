"""One bounded document extraction, launched only through the public provider."""
from __future__ import annotations

import json
import logging
import sys
import zlib
from zipfile import BadZipFile

from daecore.document_extraction import frames, limits
from daecore.document_extraction.limits import (
    WORKER_BYTES,
    ExtractionLimit,
    ExtractionRefused,
)
from daecore.documents.native.builder import NativeLimit
from daecore.input_budget import limit_size

# Keep this answer available even when the worker cannot allocate its input or serialize the document.
_MEMORY_REPLY = json.dumps({'document': None, 'disposition': 'limit', 'cause': 'memory',
                            'reason': f'document extraction memory limit exceeded ({limit_size(WORKER_BYTES)})'}
                           ).encode('utf-8')


def extract(data: bytes, suffix: str) -> bytes:
    # Damaged compressed data and an unknown compression method are malformed input, not decoder faults.
    damage = (ValueError, KeyError, IndexError, TypeError, RecursionError, OSError, BadZipFile, zlib.error,
              NotImplementedError)
    # Typed outcomes and coverage notes carry diagnostics. Decoder warning
    # loops must not fill a parent's diagnostic file with document content.
    logging.disable(logging.CRITICAL)
    payload = {'document': None, 'disposition': 'malformed', 'reason': 'malformed_document'}
    try:
        # A reader that cannot be imported is answered below, never left to end the process.
        read, library_errors = _reader(suffix)
        damage += library_errors
        builder = read(data)
        document = builder.finish()
        omitted = any(note['kind'] == 'omission' for note in document['notes'])
        payload.update(document=document, disposition='parsed' if builder.has_text else 'empty',
                       reason=('extracted_with_omissions' if omitted else 'native_text_extracted')
                       if builder.has_text else 'no_indexable_content')
    except ExtractionRefused as exc:
        payload.update(disposition=exc.disposition, reason=exc.reason)
    except (ExtractionLimit, NativeLimit) as exc:
        payload.update(disposition='limit', reason=str(exc))
    except MemoryError:
        return _MEMORY_REPLY
    except ImportError:
        # An installation fault, never a malformed document: the decoder cannot read this format at all.
        payload.update(disposition='unavailable', reason='document decoder unavailable')
    except damage:
        payload.update(disposition='malformed', reason='malformed_document')
    try:
        return _encode(payload)
    except MemoryError:
        return _MEMORY_REPLY


def _reader(suffix: str):
    """The format's reader and what its library raises for damaged input. Only that format's library is loaded."""
    if suffix == '.pdf':
        from daecore.document_extraction.readers import pdf

        return pdf.read, (pdf.pdfium().PdfiumError,)
    from lxml.etree import XMLSyntaxError

    if suffix == '.docx':
        from daecore.document_extraction.readers.word import read
    elif suffix == '.pptx':
        from daecore.document_extraction.readers.powerpoint import read
    else:
        from daecore.document_extraction.readers.web_page import read
    return read, (XMLSyntaxError,)


def _encode(payload):
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    if len(encoded) > limits.RESULT_BYTES:
        return json.dumps({'document': None, 'disposition': 'limit',
                           'reason': f'document result byte limit exceeded ({limit_size(limits.RESULT_BYTES)})'}
                          ).encode('utf-8')
    return encoded


def main(*, before_ready=None) -> None:
    """Serve numbered byte requests until the parent closes the pipe."""
    from contextlib import redirect_stdout
    from io import DEFAULT_BUFFER_SIZE

    from daecore.document_extraction.readers.pdf import pdfium

    source, replies = sys.stdin.buffer, sys.stdout.buffer
    discard = bytearray(DEFAULT_BUFFER_SIZE)
    try:
        pdfium()
    except ImportError:
        pass  # extract reports an unavailable PDF reader. Other formats can still answer.
    if before_ready is not None:
        before_ready()
    frames.send(replies, frames.READY, 0)
    number = 1
    with redirect_stdout(sys.stderr):
        while True:
            try:
                suffix, data = frames.request(source, number)
            except EOFError:
                return
            except MemoryError:
                # The parent may still be writing the body. Let that write finish so it can read the limit.
                # This stream ends here. Consume through EOF without interpreting another request.
                frames.send(replies, frames.RESULT, number, _MEMORY_REPLY)
                while source.readinto(discard):
                    pass
                return
            reply = extract(data, suffix)
            frames.send(replies, frames.RESULT, number, reply)
            del data, reply
            number += 1
