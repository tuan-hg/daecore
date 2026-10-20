"""The decoder result contract, shared by one-shot and session extraction."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from daecore.document_extraction.limits import RESULT_BYTES
from daecore.file_read import open_checked_regular
from daecore.input_budget import DocumentLimitExceeded, charge, limit_size

EXTRACTION_CONTRACT_VERSION = 1


@dataclass(frozen=True)
class ExtractedDocument:
    text: str
    extraction: dict
    disposition: str
    reason: str


class DocumentExtractionError(RuntimeError):
    """Decoder infrastructure failed; source membership must not be replaced."""


def read_result(result_path: Path, *, source: Path, sha256: str) -> ExtractedDocument:
    with open_checked_regular(result_path) as fd:
        size = os.fstat(fd).st_size
        if size > RESULT_BYTES:
            raise DocumentLimitExceeded(source, f'document result byte limit exceeded ({limit_size(RESULT_BYTES)})')
        charge(allocation=size * 8, work=size)
        with os.fdopen(os.dup(fd), 'rb') as result_file:
            encoded = result_file.read(size + 1)
    if len(encoded) != size:
        raise DocumentExtractionError(f'{source}: document result changed during its read')
    try:
        payload = json.loads(encoded)
        if payload['input_sha256'] != sha256 or payload['contract'] != EXTRACTION_CONTRACT_VERSION:
            raise ValueError('worker input or contract changed')
        if payload['disposition'] == 'limit':
            raise DocumentLimitExceeded(source, payload['reason'])
        if (
            payload['disposition'] not in {'parsed', 'empty', 'malformed', 'unsupported'}
            or not isinstance(payload['text'], str)
            or not isinstance(payload['extraction'], dict)
            or not isinstance(payload['reason'], str)
        ):
            raise ValueError('invalid worker result')
    except (KeyError, TypeError, ValueError) as exc:
        raise DocumentExtractionError(f'{source}: invalid document extraction result') from exc
    return ExtractedDocument(payload['text'], payload['extraction'], payload['disposition'], payload['reason'])
