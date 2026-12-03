"""One bounded document extraction, launched only through the public provider."""
from __future__ import annotations

import json
import logging
import os
import sys
import zlib
from zipfile import BadZipFile

from daecore.document_extraction import frames, limits
from daecore.document_extraction.limits import (
    WORKER_BYTES,
    ExtractionLimit,
    ExtractionRefused,
)
from daecore.documents.native import NativeLimit
from daecore.input_budget import limit_size

# Keep this answer available even when the worker cannot allocate its input or serialize the document.
_MEMORY_REPLY = json.dumps({'document': None, 'disposition': 'limit', 'cause': 'memory',
                            'reason': f'document extraction memory limit exceeded ({limit_size(WORKER_BYTES)})'}
                           ).encode('utf-8')


def limit_memory():
    """Apply an OS allocation limit before loading any document decoder."""
    if os.name == 'nt':
        import win32api
        import win32job

        job = win32job.CreateJobObject(None, '')
        settings = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        settings['BasicLimitInformation']['LimitFlags'] = win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY
        settings['ProcessMemoryLimit'] = WORKER_BYTES
        win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, settings)
        win32job.AssignProcessToJobObject(job, win32api.GetCurrentProcess())
        return job  # Retain the handle until extraction has ended.
    import resource

    limit = WORKER_BYTES
    if sys.platform == 'darwin':
        import psutil

        # macOS refuses an address-space limit below what a process already
        # maps, and its shared system libraries alone map more than the cap. The
        # cap therefore counts what the worker maps after it starts, while Linux
        # counts the interpreter too. A process whose reported size understates
        # its mappings has this limit refused, so no decoder runs uncapped.
        limit += psutil.Process().memory_info().vms
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    resource.setrlimit(resource.RLIMIT_FSIZE, (limits.RESULT_BYTES, limits.RESULT_BYTES))
    return None


def extract(data: bytes, suffix: str) -> bytes:
    # Damaged compressed data and an unknown compression method are malformed input, not decoder faults.
    decoder_errors = (ValueError, KeyError, IndexError, TypeError, RecursionError, OSError, BadZipFile,
                      zlib.error, NotImplementedError)
    # Strict parsing and explicit coverage carry diagnostics. Decoder warning
    # loops must not fill a parent's diagnostic file with document content.
    logging.disable(logging.CRITICAL)
    payload = {'document': None, 'disposition': 'malformed', 'reason': 'malformed_document'}
    try:
        # A reader that cannot be imported is answered below, never left to end the process.
        if suffix == '.pdf':
            from pypdf.errors import PdfReadError

            decoder_errors += (PdfReadError,)
        else:
            from lxml.etree import XMLSyntaxError

            decoder_errors += (XMLSyntaxError,)
        from daecore.document_extraction.providers import html, pdf

        if suffix == '.pdf':
            builder = pdf(data)
        elif suffix in {'.html', '.htm'}:
            builder = html(data)
        else:
            from daecore.document_extraction.office import office

            builder = office(data, suffix)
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
    except decoder_errors:
        payload.update(disposition='malformed', reason='malformed_document')
    try:
        return _encode(payload)
    except MemoryError:
        return _MEMORY_REPLY


def _encode(payload):
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    if len(encoded) > limits.RESULT_BYTES:
        return json.dumps({'document': None, 'disposition': 'limit',
                           'reason': f'document result byte limit exceeded ({limit_size(limits.RESULT_BYTES)})'}
                          ).encode('utf-8')
    return encoded


def main(*, parent_job: bool = False) -> None:
    """Serve numbered byte requests until the parent closes the pipe."""
    from contextlib import redirect_stdout
    from io import DEFAULT_BUFFER_SIZE

    _memory_owner = None if parent_job else limit_memory()
    source, replies = sys.stdin.buffer, sys.stdout.buffer
    discard = bytearray(DEFAULT_BUFFER_SIZE)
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
