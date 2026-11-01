"""Mirrored note files as documents of the derived index.

An imported memory record mirrors one passage of a host note file. The index
keeps one document per mirrored file, read from the file itself -- its
normalized text, outline and written links -- under the consent unit it was
imported by and its path inside that unit. The canonical store keeps no copy of
the file. A file is read as a document only while it still holds exactly the
bytes its records were imported from, which their content hash proves, so a
file changed since the last sync has no document until the sync catches up.

Citation locators into mirrored memory read the file through the same rule, so
a citation never waits for the index to project a record.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from daecore.document_formats import MARKDOWN_DOCUMENT_SUFFIXES
from daecore.documents.identity import document_id
from daecore.documents.outline import DocumentOutline, outline_document
from daecore.documents.text import normalize_document_text
from daecore.file_read import lexical_path, read_bounded_regular
from daecore.memory.records.origin_rights import (
    CONTENT_HASH_KEY,
    IMPORTED_AT_KEY,
    SOURCE_PATH_KEY,
    mirrored_file,
)
from daecore.storage.index.document_state import document_input_digest
from daecore.storage.index.document_writers import (
    IndexedDocument,
    clear_document_members,
    set_document_member,
    write_document,
)

_DIGEST_PREFIX = 'sha256:'
_HEX = frozenset('0123456789abcdef')
MAX_CACHED_FILES = 8
# Source-file resource cap: the most one host note file may hold for Daecore to
# read it whole. A file is mirrored as passages, each bounded separately by the
# per-record ceiling, so a file above that ceiling still imports; only a passage
# above it is refused.
MAX_NATIVE_MEMORY_BYTES = 16 * 1024 * 1024
# The captured bytes the cache below keeps across its files.
MAX_CACHED_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class MirroredFile:
    """A host note file as read now."""

    scope: str
    path: str
    digest: str
    outline: DocumentOutline

    @property
    def document_id(self) -> str:
        return document_id(self.scope, self.path)

    def document(self, record=None) -> IndexedDocument:
        from daecore.time_utils import utc_instant

        # A matching import receipt witnesses these whole-file bytes locally;
        # section source-written times cannot date the whole file.
        metadata = (record.metadata or {}) if record is not None else {}
        at = (utc_instant(metadata.get(IMPORTED_AT_KEY))
              if record is not None and mirrored_digest(record) == self.digest else None)
        return IndexedDocument(
            workspace_id=self.scope,
            source_path=self.path,
            corpus_state='live',
            input_sha256=self.digest,
            outline=self.outline,
            origin='imported',
            recorded_at=at,
            time_basis='recorded',
        )


def mirrored_digest(record: Any) -> str | None:
    """The SHA-256 of the file bytes a mirrored record was imported from."""
    value = (record.metadata or {}).get(CONTENT_HASH_KEY)
    if not isinstance(value, str) or not value.startswith(_DIGEST_PREFIX):
        return None
    digest = value[len(_DIGEST_PREFIX):]
    return digest if len(digest) == 64 and set(digest) <= _HEX else None


def _host_bytes(record: Any) -> bytes | None:
    """The host file's bytes, read no further than the importer ever mirrors.

    A citation reads this under the canonical writer lock, and a larger file
    cannot hold the bytes a record was imported from.
    """
    source = (record.metadata or {}).get(SOURCE_PATH_KEY)
    if not isinstance(source, str) or not source:
        return None
    try:
        from daecore.memory.consent import consent_state

        metadata = record.metadata or {}
        consent = consent_state().get(metadata.get('_daecore_source_consent_key'))
        if (not consent or consent.get('enabled') is not True
                or consent.get('source_id') != metadata.get('_daecore_source_id')):
            return None
        path = lexical_path(source)
        roots = [lexical_path(root) for root in consent.get('source_paths', ())
                 if path.is_relative_to(lexical_path(root))]
        if not roots:
            return None
        root = max(roots, key=lambda value: len(value.parts))
        return read_bounded_regular(path, max_bytes=MAX_NATIVE_MEMORY_BYTES, root=root)
    except OSError:
        return None


def _mirrored(scope: str, path: str, raw: bytes, digest: str) -> MirroredFile | None:
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        return None
    markdown = PurePosixPath(path).suffix.lower() in MARKDOWN_DOCUMENT_SUFFIXES
    return MirroredFile(
        scope, path, digest,
        outline_document(normalize_document_text(text), markdown=markdown),
    )


def read_mirrored_file(record: Any) -> MirroredFile | None:
    """The file a mirrored record came from, read now; None unless it still
    holds exactly the bytes the record was imported from."""
    return MirroredFiles().of(record)


def project_mirrored_record(conn, record: Any) -> None:
    """Keep one projected mirrored record in its file's document.

    Runs in the caller's transaction, after the record's own index row. A
    document rebuilt from newer bytes drops the records imported from the old
    ones; each rejoins when its next sync projects it again.
    """
    located = mirrored_file(record.metadata)
    digest = mirrored_digest(record)
    if located is None or digest is None:
        set_document_member(conn, record.id, None)
        return
    doc_id = document_id(*located)
    if document_input_digest(conn, doc_id) != digest:
        mirrored = read_mirrored_file(record)
        if mirrored is None:
            set_document_member(conn, record.id, None)
            return
        write_document(conn, mirrored.document(record))
        clear_document_members(conn, doc_id)
    set_document_member(conn, record.id, doc_id)


def forget_mirrored_record(conn, memory_id: str) -> None:
    """Take a record whose index row is gone out of its file's document."""
    set_document_member(conn, memory_id, None)


class MirroredFiles:
    """A bounded cache of recently captured host note files.

    ``of`` gives a record's file only while it still holds exactly the bytes
    that record was imported from.
    """

    def __init__(self) -> None:
        self._read: OrderedDict[tuple[str, str], MirroredFile | tuple[str, bytes] | None] = OrderedDict()
        self._sizes: dict[tuple[str, str], int] = {}

    def of(self, record: Any) -> MirroredFile | None:
        located = mirrored_file(record.metadata)
        digest = mirrored_digest(record)
        if located is None or digest is None:
            return None
        if located not in self._read:
            raw = _host_bytes(record)
            self._read[located] = (hashlib.sha256(raw).hexdigest(), raw) if raw is not None else None
            self._sizes[located] = len(raw) if raw is not None else 0
            # The newest capture always stays; older ones leave by count or bytes.
            while len(self._read) > 1 and (
                len(self._read) > MAX_CACHED_FILES or sum(self._sizes.values()) > MAX_CACHED_BYTES
            ):
                evicted, _ = self._read.popitem(last=False)
                self._sizes.pop(evicted, None)
        self._read.move_to_end(located)
        mirrored = self._read[located]
        if isinstance(mirrored, tuple):
            actual, raw = mirrored
            if actual != digest:
                # A later record may match these bytes. Keep the capture but
                # do not parse an unrelated revision under the writer lock.
                return None
            mirrored = self._read[located] = _mirrored(*located, raw, actual)
        return mirrored if mirrored is not None and mirrored.digest == digest else None


class MirroredDocumentPass:
    """The mirrored documents of one full memory projection.

    A document is written when the first record imported from its captured
    bytes arrives. Later members reuse that published fingerprint without
    retaining the file's text or reading it again. Unmatched captures use the
    bounded cache and may be reread after eviction.
    """

    def __init__(self) -> None:
        self._files = MirroredFiles()
        self._written: dict[str, str] = {}

    def add(self, conn, record: Any) -> None:
        located, digest = mirrored_file(record.metadata), mirrored_digest(record)
        if located is None or digest is None:
            return
        doc_id = document_id(*located)
        if doc_id in self._written:
            if self._written[doc_id] == digest:
                set_document_member(conn, record.id, doc_id)
            return
        mirrored = self._files.of(record)
        if mirrored is None:
            return
        write_document(conn, mirrored.document(record))
        self._written[mirrored.document_id] = mirrored.digest
        set_document_member(conn, record.id, mirrored.document_id)


__all__ = [
    'MAX_CACHED_BYTES',
    'MAX_NATIVE_MEMORY_BYTES',
    'MirroredDocumentPass',
    'MirroredFile',
    'MirroredFiles',
    'forget_mirrored_record',
    'mirrored_digest',
    'project_mirrored_record',
    'read_mirrored_file',
]
