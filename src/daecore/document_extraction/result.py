"""The decoder result contract, shared by one-shot and session extraction."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from daecore.document_extraction.limits import RESULT_BYTES
from daecore.file_read import open_checked_regular
from daecore.input_budget import DocumentLimitExceeded, MemoryLimitExceeded, charge, limit_size


@dataclass(frozen=True)
class ExtractedDocument:
    # The native form the decoder returned, unchecked until ``daecore.documents.native.read_native`` reads it; None
    # unless the decoder read the document.
    document: dict | None
    disposition: str
    reason: str
    # Set when the result says nothing about the document itself: its bytes changed while it was decoded.
    cause: str | None = None


class DocumentExtractionError(RuntimeError):
    """Decoder infrastructure failed; source membership must not be replaced."""

    cause = 'decoder_failure'

    def __init__(self, *args, input_sha256: str | None = None):
        super().__init__(*args)
        # The digest of the bytes one document's request carried, so a failure counts against those bytes.
        self.input_sha256 = input_sha256


class DecoderCrashed(DocumentExtractionError):
    """The decoder process ended without answering its request."""

    cause = 'decoder_crash'


class DecoderReplyRefused(DocumentExtractionError):
    """The decoder answered with a result the parent will not use."""

    cause = 'decoder_reply'


class DecoderStartFailed(DocumentExtractionError):
    """The decoder could not start, or could not load the reader the document needs."""

    cause = 'decoder_start'


# Each outcome a decoder may answer: whether its reply holds the document read, and the causes it may name.
_OUTCOMES = {
    'parsed': (True, {None}),
    'empty': (True, {None}),
    'malformed': (False, {None, 'input_changed'}),
    'unsupported': (False, {None}),
    'limit': (False, {None, 'memory'}),
    'unavailable': (False, {None}),
}


def read_result(result_path: Path, *, source: Path, sha256: str) -> ExtractedDocument:
    """A decoder's reply, used only once every field fits its outcome; anything else is refused as an answer the
    parent will not use. A limit or an unavailable reader raises here."""
    with open_checked_regular(result_path) as fd:
        size = os.fstat(fd).st_size
        if size > RESULT_BYTES:
            raise DocumentLimitExceeded(source, f'document result byte limit exceeded ({limit_size(RESULT_BYTES)})')
        charge(allocation=size * 8, work=size)
        with os.fdopen(os.dup(fd), 'rb') as result_file:
            encoded = result_file.read(size + 1)
    if len(encoded) != size:
        raise DecoderReplyRefused(f'{source}: document result changed during its read', input_sha256=sha256)
    try:
        payload = json.loads(encoded)
        if payload['input_sha256'] != sha256:
            raise ValueError('worker input changed')
        read, causes = _OUTCOMES[payload['disposition']]
        if (
            not set(payload) <= {'input_sha256', 'document', 'disposition', 'reason', 'cause'}
            or not (isinstance(payload['document'], dict) if read else payload['document'] is None)
            or not isinstance(payload['reason'], str)
            or payload.get('cause') not in causes
        ):
            raise ValueError('invalid worker result')
    except (KeyError, TypeError, ValueError) as exc:
        raise DecoderReplyRefused(f'{source}: invalid document extraction result', input_sha256=sha256) from exc
    if payload['disposition'] == 'limit':
        if payload.get('cause') == 'memory':
            raise MemoryLimitExceeded(source, payload['reason'])
        raise DocumentLimitExceeded(source, payload['reason'])
    if payload['disposition'] == 'unavailable':
        raise DecoderStartFailed(f'{source}: {payload["reason"]}', input_sha256=sha256)
    return ExtractedDocument(payload['document'], payload['disposition'], payload['reason'], payload.get('cause'))
