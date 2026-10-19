"""Extract documents in a bounded child, retaining original byte identity.

The result is a Markdown projection for the sole text parser. It is never a
replacement source file. Provider identity, omissions and original locations
travel separately from its text and cannot affect retrieval scores.
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from daecore.document_extraction.limits import RESULT_BYTES, WORKER_SECONDS
from daecore.file_read import open_checked_regular
from daecore.input_budget import InputBudgetExceeded, charge
from daecore.paths import home
from daecore.subprocesses import python_module_command, run_captured
from daecore.work import WorkArea

# File snapshots may be captured concurrently, but decoder heaps must not
# multiply with the admission reader pool in one process.
_EXTRACTION_LOCK = Lock()
EXTRACTION_CONTRACT_VERSION = 1


@dataclass(frozen=True)
class ExtractedDocument:
    text: str
    extraction: dict
    disposition: str
    reason: str


class DocumentExtractionError(RuntimeError):
    """Decoder infrastructure failed; source membership must not be replaced."""


def extract_document(path: Path, *, suffix: str, sha256: str) -> ExtractedDocument:
    """Decode a captured regular file; deadline or resource failure aborts indexing."""
    try:
        return _extract_document(path, suffix=suffix, sha256=sha256)
    except (InputBudgetExceeded, DocumentExtractionError):
        raise
    except Exception as exc:
        # A helper or decoder fault cannot become a rejected source or a
        # declared-only discovery fallback. Keep its cause for diagnostics.
        raise DocumentExtractionError(f'{path}: document extraction failed') from exc


def _extract_document(path: Path, *, suffix: str, sha256: str) -> ExtractedDocument:
    with _EXTRACTION_LOCK, WorkArea(home()).allocate(
        'document-extraction', reason='document text projection has been consumed',
    ) as work:
        command = python_module_command(
            'daecore.document_extraction.worker', str(path), suffix.lower(), sha256, str(work.payload),
        )
        try:
            result = run_captured(command, timeout=WORKER_SECONDS, max_output=8192)
        except subprocess.TimeoutExpired:
            raise InputBudgetExceeded(f'{path}: document extraction time limit exceeded') from None
        if result.returncode:
            raise DocumentExtractionError(f'{path}: document extraction worker failed ({result.returncode}); '
                                          'check provider installation and worker resource limits')
        with open_checked_regular(work.payload) as fd:
            size = os.fstat(fd).st_size
            if size > RESULT_BYTES:
                raise InputBudgetExceeded(f'{path}: document result byte limit exceeded')
            charge(allocation=size * 8, work=size)
            with os.fdopen(os.dup(fd), 'rb') as result_file:
                encoded = result_file.read(size + 1)
        if len(encoded) != size:
            raise DocumentExtractionError(f'{path}: document result changed during its read')
    try:
        payload = json.loads(encoded)
        if payload['input_sha256'] != sha256 or payload['contract'] != EXTRACTION_CONTRACT_VERSION:
            raise ValueError('worker input or contract changed')
        if payload['disposition'] == 'limit':
            raise InputBudgetExceeded(f'{path}: {payload["reason"]}')
        if (
            payload['disposition'] not in {'parsed', 'empty', 'malformed', 'unsupported'}
            or not isinstance(payload['text'], str)
            or not isinstance(payload['extraction'], dict)
            or not isinstance(payload['reason'], str)
        ):
            raise ValueError('invalid worker result')
    except (KeyError, TypeError, ValueError) as exc:
        raise DocumentExtractionError(f'{path}: invalid document extraction result') from exc
    return ExtractedDocument(payload['text'], payload['extraction'], payload['disposition'], payload['reason'])


__all__ = ['EXTRACTION_CONTRACT_VERSION', 'DocumentExtractionError', 'ExtractedDocument', 'extract_document']
