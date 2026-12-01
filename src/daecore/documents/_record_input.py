"""Decode a captured record document under its file budget and preserve typed limits."""
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

from daecore.documents._text_input import inspect_text
from daecore.documents.model import ReaderResult
from daecore.documents.ranges import DocumentText
from daecore.input_budget import DocumentLimitExceeded, charge, parsing_budget


def read_record_input(raw: bytes, path: Path, reader: Callable[[DocumentText], ReaderResult],
                      *, refusal_reason: str | None = None) -> ReaderResult:
    document = None
    with parsing_budget(path):
        try:
            if refusal_reason:
                raise DocumentLimitExceeded(path, refusal_reason)
            charge(allocation=len(raw) * 12 + (raw.count(b'\r') + raw.count(b'\n')) * 40, work=len(raw))
            document, refusal = inspect_text(raw)
            if refusal:
                return ReaderResult(document, 'records', disposition='unsupported', reason=refusal)
            result = reader(document)
            charge()  # Include validation of the located units in the file's deadline.
            return result
        except DocumentLimitExceeded as exc:
            # A pre-decode refusal still identifies the captured revision.
            if document is None:
                document = DocumentText('', sha256(raw).digest())
            return ReaderResult(document, 'records', disposition='limit', reason=exc.reason, cause=exc.cause)
