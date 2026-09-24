"""Permanent memory-origin and correction-rights policies."""

from __future__ import annotations

import re

from daecore.memory.coordinates import Origin, normalize_origin_subtype

SOURCE_ID_PREFIX = 'src_'
_SOURCE_ID = re.compile(r'src_[0-9a-f]{32}\Z')

IMPORTED_SOURCE_UID_KEY = '_daecore_source_uid'
"""Metadata key carrying the source preimage of an ``imp_`` identity."""

IMPORTED_AT_KEY = '_daecore_imported_at'
"""Metadata key stamped with the instant the sync stored a mirrored record.

Provenance of the import itself: it moves on every re-import, including a
re-chunk that rewrites a file's records without a word of the file changing."""

SOURCE_WRITTEN_AT_KEY = '_daecore_source_written_at'
"""Metadata key carrying the mirrored source file's modification time.

The instant the file's content was last written, so it is the write time
recency browsing orders mirrored memory on: a re-import, a re-chunk, a
classifier re-stamp, or a delivery credit never moves it."""


SOURCE_ID_KEY = '_daecore_source_id'
"""The permanent local identity of that source, independent of its provider key."""


HEADER_LENGTH_KEY = '_daecore_header_length'
"""Metadata key carrying the length of the title and heading frame the parser
prepended to a mirrored passage; absent when there is none."""


def is_native_source_id(value: object) -> bool:
    """Whether a persisted value has the shape of a local source identity."""
    return isinstance(value, str) and _SOURCE_ID.fullmatch(value) is not None


def mirrored_header_length(record) -> int:
    """How many leading characters of a mirrored passage are the title and
    heading frame its parser prepended; 0 for any other record."""
    if record.origin is not Origin.IMPORTED:
        return 0
    frame = (record.metadata or {}).get(HEADER_LENGTH_KEY)
    return frame if type(frame) is int and 0 < frame <= len(record.content) else 0


def authored_origin(producer: str | None) -> tuple[str, str]:
    """Stamp one ordinary ``remember`` write as Daecore-owned memory.

    Source-owned imports use the native-import writer because their identity
    derives from source provenance, not from content. Corpus evidence has its
    own index writer. Keeping those channels out of ``remember`` prevents a
    caller from selecting ownership with a string flag.
    """
    if not str(producer or "").strip():
        raise ValueError("authored memory requires a trusted producer identity")
    try:
        subtype = normalize_origin_subtype(
            Origin.AUTHORED,
            producer,
            allow_reserved=True,
        )
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    assert subtype is not None
    return Origin.AUTHORED.value, subtype


def correction_rights(*, origin: str) -> tuple[bool, bool, bool]:
    """Return (supersede, merge, annotate) without conflating deny sets."""

    resolved = Origin(origin)
    if resolved is Origin.IMPORTED:
        return False, False, True
    if resolved is Origin.AUTHORED:
        return True, True, True
    return False, False, False


__all__ = [
    "HEADER_LENGTH_KEY",
    "mirrored_header_length",
    "IMPORTED_SOURCE_UID_KEY",
    "SOURCE_ID_KEY",
    "SOURCE_ID_PREFIX",
    "authored_origin",
    "correction_rights",
    "is_native_source_id",
]
