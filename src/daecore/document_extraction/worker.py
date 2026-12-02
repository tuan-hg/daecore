"""One bounded document extraction, launched only through the public provider."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import zlib
from zipfile import BadZipFile

from daecore.document_extraction.limits import (
    RESULT_BYTES,
    WORKER_BYTES,
    ExtractionLimit,
    ExtractionRefused,
)
from daecore.documents.native import NativeLimit
from daecore.input_budget import document_input_limit, limit_size


def limit_memory():
    """Apply an OS allocation limit before loading any document decoder."""
    if os.name == 'nt':
        import win32api
        import win32job

        job = win32job.CreateJobObject(None, '')
        limits = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        limits['BasicLimitInformation']['LimitFlags'] = win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY
        limits['ProcessMemoryLimit'] = WORKER_BYTES
        win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limits)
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
    resource.setrlimit(resource.RLIMIT_FSIZE, (RESULT_BYTES, RESULT_BYTES))
    return None


def extract(path, suffix, expected, output) -> None:
    # Damaged compressed data and an unknown compression method are malformed input, not decoder faults.
    decoder_errors = (ValueError, KeyError, IndexError, TypeError, RecursionError, OSError, BadZipFile,
                      zlib.error, NotImplementedError)
    # Strict parsing and explicit coverage carry diagnostics. Decoder warning
    # loops must not fill a parent's diagnostic file with document content.
    logging.disable(logging.CRITICAL)
    payload = {'input_sha256': expected, 'document': None, 'disposition': 'malformed', 'reason': 'malformed_document'}
    try:
        # A reader that cannot be imported is answered below, never left to end the process.
        if suffix == '.pdf':
            from pypdf.errors import PdfReadError

            decoder_errors += (PdfReadError,)
        else:
            from lxml.etree import XMLSyntaxError

            decoder_errors += (XMLSyntaxError,)
        from daecore.file_read import open_checked_regular

        with open_checked_regular(path) as fd:
            size = os.fstat(fd).st_size
            if size > document_input_limit(suffix):
                raise ExtractionLimit(f'input byte limit exceeded ({limit_size(document_input_limit(suffix))})')
            with os.fdopen(os.dup(fd), 'rb') as source:
                data = source.read(size + 1)
        if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
            # Reported as today, with the cause that says it was the moment and not the document.
            payload['cause'] = 'input_changed'
            raise ExtractionRefused('source_changed', 'malformed')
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
        payload.update(disposition='limit', cause='memory',
                       reason=f'document extraction memory limit exceeded ({WORKER_BYTES >> 20} MiB)')
    except ImportError:
        # An installation fault, never a malformed document: the decoder cannot read this format at all.
        payload.update(disposition='unavailable', reason='document decoder unavailable')
    except decoder_errors:
        payload.update(disposition='malformed', reason='malformed_document')
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    if len(encoded.encode('utf-8')) > RESULT_BYTES:
        encoded = json.dumps({**payload, 'document': None,
                              'disposition': 'limit',
                              'reason': f'document result byte limit exceeded ({RESULT_BYTES >> 20} MiB)'})
    with open(output, 'x', encoding='utf-8', newline='\n') as result:
        result.write(encoded)


def main() -> None:
    """Serve one session's requests: a ``.`` on stdin announces each one."""
    _memory_owner = limit_memory()
    from contextlib import redirect_stdout
    from pathlib import Path

    request = Path(sys.argv[1])
    with open(os.devnull, 'w') as quiet:
        while sys.stdin.buffer.read(1) == b'.':
            with request.open('rb') as source:
                data = source.read(128 * 1024 + 1)
            if len(data) > 128 * 1024:
                raise ValueError('extraction request exceeds its limit')
            with redirect_stdout(quiet):
                extract(*json.loads(data))
            sys.stdout.buffer.write(b'.')
            sys.stdout.buffer.flush()


if __name__ == '__main__':
    main()
