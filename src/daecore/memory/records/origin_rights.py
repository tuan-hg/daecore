"""Permanent memory-origin and correction-rights policies."""

from __future__ import annotations

from datetime import datetime

from daecore.evidence_dates import ContentDate
from daecore.memory.records.coordinates import Origin, normalize_origin_subtype

IMPORTED_SOURCE_UID_KEY = '_daecore_source_uid'
"""Metadata key carrying the source preimage of an ``imp_`` identity."""

IMPORTED_AT_KEY = '_daecore_imported_at'
"""Metadata key stamped with the instant the sync stored a mirrored record.

Provenance of the import itself: it moves on every re-import, including a
re-chunk that rewrites a file's records without a word of the file changing."""

SOURCE_WRITTEN_AT_KEY = '_daecore_source_written_at'
"""Metadata key carrying the source write time of the mirrored section's text.

It is the file's modification time when sync first sees these section bytes.
An unchanged section keeps it even when another section changes. Local import
and annotation clocks remain separate from this source-owned time."""

SOURCE_ID_KEY = '_daecore_source_id'
"""The permanent local identity of that source, independent of its provider key."""

SOURCE_RELATIVE_PATH_KEY = '_daecore_source_relative_path'
"""Metadata key carrying the mirrored file's path within its consent unit."""

HEADER_LENGTH_KEY = '_daecore_header_length'
"""Metadata key carrying the length of the title and heading frame the parser
prepended to a mirrored passage; absent when there is none."""

PARSER_SECTION_PATH_KEY = '_daecore_parser_section_path'
"""Metadata key carrying the heading path the parser gave a mirrored passage."""

SOURCE_PATH_KEY = '_daecore_source_path'
"""Metadata key carrying the host path of the file a mirrored record came from."""

CONTENT_HASH_KEY = '_daecore_content_hash'
"""Metadata key carrying ``sha256:`` and the digest of the whole file's bytes
at the sync that stored the record."""

CHUNK_HASH_KEY = '_daecore_chunk_hash'
"""Metadata key carrying ``sha256:`` and the digest of the mirrored passage's own words."""

CHUNK_INDEX_KEY = '_daecore_chunk_index'
"""Metadata key carrying a mirrored passage's 0-based position among the pieces its file was cut into."""

CHUNK_COUNT_KEY = '_daecore_chunk_count'
"""Metadata key carrying how many pieces that file was cut into."""

SOURCE_CONSENT_KEY = '_daecore_source_consent_key'
"""Metadata key carrying the consent unit the mirrored file belongs to."""

SOURCE_KIND_KEY = '_daecore_source_kind'
"""Metadata key carrying the tool a mirrored record came from, which is also its origin subtype."""

PROVENANCE_KEY = '_daecore_provenance'
"""Metadata key carrying ``imported:`` and the tool a mirrored record came from."""

MIRRORED_EVIDENCE_KEYS = {'source_path': SOURCE_PATH_KEY, 'content_hash': CONTENT_HASH_KEY,
                          'chunk_hash': CHUNK_HASH_KEY, 'provenance': PROVENANCE_KEY}
"""The metadata key each entry of a mirrored record's evidence copies."""


def recorded_time(origin, created_at, metadata) -> tuple[str | None, str]:
    """The date a memory is searched by and its basis, in UTC.

    Source-written time dates imported text; creation still records its first
    local import. Without a source stamp only that local date is known, and
    is labeled recorded. A present malformed stamp is never relabeled.
    """
    from daecore.time_utils import format_time, utc_instant

    written = (metadata or {}).get(SOURCE_WRITTEN_AT_KEY) if Origin(origin) is Origin.IMPORTED else None
    if written is not None:
        instant = utc_instant(written)
        if instant is None:
            raise ValueError('imported source write time must name a valid timestamp with a UTC offset')
        return instant, 'source_written'
    return (format_time(created_at) if isinstance(created_at, datetime) else utc_instant(created_at)), 'recorded'


def memory_date(origin, created_at, metadata) -> ContentDate:
    """Use the memory owner's source-written or local-save date, never its activity clock."""
    recorded_at, basis = recorded_time(origin, created_at, metadata)
    return {'recorded_at': recorded_at, 'time_basis': basis}


def mirrored_file(metadata: dict | None) -> tuple[str, str] | None:
    """The mirrored file a record's passage came from: its local source identity and path.

    A consent unit plays a workspace's part for its files, so one mirrored
    file is named the way an indexed document is: a scope and a path within it.
    """
    metadata = metadata or {}
    scope = metadata.get(SOURCE_ID_KEY)
    path = metadata.get(SOURCE_RELATIVE_PATH_KEY)
    if not isinstance(scope, str) or not scope or not isinstance(path, str) or not path:
        return None
    return scope, path


def mirrored_location(metadata: dict | None) -> dict[str, str]:
    """Where a mirrored passage sits: its file's path within its source and its heading path.

    Recall and inspection name an imported passage's place with these same
    fields; a record that names no mirrored file has none.
    """
    found = mirrored_file(metadata)
    if found is None:
        return {}
    location = {'source_path': found[1]}
    section = (metadata or {}).get(PARSER_SECTION_PATH_KEY)
    if isinstance(section, str) and section:
        location['section_path'] = section
    return location


def mirrored_position(metadata: dict | None) -> tuple[int, int] | None:
    """A mirrored passage's 0-based index among the pieces its file was cut into, and their count."""
    metadata = metadata or {}
    index, count = metadata.get(CHUNK_INDEX_KEY), metadata.get(CHUNK_COUNT_KEY)
    if type(index) is not int or type(count) is not int or not 0 <= index < count:
        return None
    return index, count


def mirrored_header_length(record) -> int:
    """How many leading characters of a mirrored passage are the title and
    heading frame its parser prepended; 0 for an owned record or a mirror
    without an added frame. A present malformed boundary is never guessed."""
    return frame_length(record.origin, record.content, record.metadata.get(HEADER_LENGTH_KEY, 0))


def frame_length(origin: Origin | str, content: str, stored: object = 0) -> int:
    """:func:`mirrored_header_length` from a record's stored fields, for a
    reader that has its origin, content and stored frame value but no record."""
    if Origin(origin) is not Origin.IMPORTED:
        return 0
    from daecore.chunking.structural import validate_header_length

    return validate_header_length(content, stored)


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


def is_source_anchored(record) -> bool:
    """Whether the record's source owns it, so no correction may replace or retire it."""
    supersede, _merge, _annotate = correction_rights(origin=record.origin.value)
    return not supersede


def is_annotate_denied(record) -> bool:
    """Whether the record's origin refuses even an additive note."""
    _supersede, _merge, annotate = correction_rights(origin=record.origin.value)
    return not annotate


__all__ = [
    "CHUNK_COUNT_KEY",
    "CHUNK_HASH_KEY",
    "CHUNK_INDEX_KEY",
    "CONTENT_HASH_KEY",
    "HEADER_LENGTH_KEY",
    "IMPORTED_SOURCE_UID_KEY",
    "MIRRORED_EVIDENCE_KEYS",
    "PARSER_SECTION_PATH_KEY",
    "PROVENANCE_KEY",
    "SOURCE_CONSENT_KEY",
    "SOURCE_ID_KEY",
    "SOURCE_KIND_KEY",
    "SOURCE_PATH_KEY",
    "SOURCE_RELATIVE_PATH_KEY",
    "authored_origin",
    "correction_rights",
    "frame_length",
    "is_annotate_denied",
    "is_source_anchored",
    "memory_date",
    "mirrored_file",
    "mirrored_header_length",
    "mirrored_location",
    "mirrored_position",
    "recorded_time",
]
