"""The decoder result contract, shared by one-shot and session extraction."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from daecore.input_budget import DocumentLimitExceeded, MemoryLimitExceeded, charge


@dataclass(frozen=True)
class ExtractedDocument:
    # The native form the decoder returned, unchecked until ``daecore.documents.native.read_native`` reads it; None
    # unless the decoder read the document.
    document: dict | None
    disposition: str
    reason: str
    # Set by the parent if the checked input differed from the capture.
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
    'malformed': (False, {None}),
    'unsupported': (False, {None}),
    'limit': (False, {None, 'memory'}),
    'unavailable': (False, {None}),
}


def read_result(encoded: bytes, *, source: Path, sha256: str) -> ExtractedDocument:
    """A decoder's reply, used only once every field fits its outcome; anything else is refused as an answer the
    parent will not use. A limit or an unavailable reader raises here."""
    charge(allocation=len(encoded) * 8, work=len(encoded))
    try:
        payload = json.loads(encoded)
        read, causes = _OUTCOMES[payload['disposition']]
        if (
            not set(payload) <= {'document', 'disposition', 'reason', 'cause'}
            or not (isinstance(payload['document'], dict) if read else payload['document'] is None)
            or not isinstance(payload['reason'], str)
            or payload.get('cause') not in causes
        ):
            raise ValueError('invalid worker result')
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        raise DecoderReplyRefused(f'{source}: invalid document extraction result', input_sha256=sha256) from exc
    if payload['disposition'] == 'limit':
        if payload.get('cause') == 'memory':
            raise MemoryLimitExceeded(source, payload['reason'])
        raise DocumentLimitExceeded(source, payload['reason'])
    if payload['disposition'] == 'unavailable':
        raise DecoderStartFailed(f'{source}: {payload["reason"]}', input_sha256=sha256)
    return ExtractedDocument(payload['document'], payload['disposition'], payload['reason'], payload.get('cause'))
