"""Mirrored note files as documents of the derived index.

An imported memory record mirrors one passage of a host note file. The index
keeps one document per mirrored file, read from the file itself -- its
normalized text, outline and written links -- under the consent unit it was
imported by and its path inside that unit. The canonical store keeps no copy of
the file. A file is published whole from its canonical record, with one of four
outcomes. It publishes as a document while it holds exactly the bytes of its
accepted version, with that version's placed memories whose current text search
holds as its members. It has no document without such a member, or once its
bytes were read and differ, including a file grown past the most Daecore reads.
It waits while a placed memory's own search update is still queued. And while
it cannot be read, as when another program holds it open, its document stays
and the publication is tried again later.

Citation locators into mirrored memory read the file through the same rule, so
a citation never waits for the index to project a record.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from daecore.document_formats import MARKDOWN_DOCUMENT_SUFFIXES
from daecore.documents.identity import document_id
from daecore.documents.outline import DocumentOutline, outline_document
from daecore.documents.ranges import DocumentText
from daecore.file_read import FileTooLargeError, lexical_path, read_bounded_regular
from daecore.input_budget import MAX_NATIVE_MEMORY_BYTES
from daecore.memory.records.origin_rights import SOURCE_PATH_KEY, mirrored_file
from daecore.storage.index.document_writers import (
    IndexedDocument,
    delete_document_by_id,
    write_mirrored_document,
)
from daecore.text_decoding import require_import_text

if TYPE_CHECKING:
    from daecore.memory.canonical.imported_file_schema import FileMember

MAX_CACHED_FILES = 8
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

    def document(self, imported_at: float) -> IndexedDocument:
        from datetime import UTC, datetime

        from daecore.time_utils import format_time

        return IndexedDocument(
            workspace_id=self.scope,
            source_path=self.path,
            corpus_state='live',
            input_sha256=self.digest,
            outline=self.outline,
            origin='imported',
            # The accepted version's import time witnesses these whole-file
            # bytes locally; section source-written times cannot date the file.
            recorded_at=format_time(datetime.fromtimestamp(imported_at, tz=UTC)),
            time_basis='recorded',
        )


def _host_location(record: Any):
    """The host file a mirrored record names and the consented folder holding it; None while its source is not
    consented, or the file lies outside every folder its consent names."""
    from daecore.memory.consent import consent_state

    source = (record.metadata or {}).get(SOURCE_PATH_KEY)
    if not isinstance(source, str) or not source:
        return None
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
    return path, max(roots, key=lambda value: len(value.parts))


def _host_bytes(record: Any) -> bytes | None:
    """The host file's bytes, read no further than the importer ever mirrors; None when they cannot be read now.

    A citation reads this under the canonical writer lock, and a larger file
    cannot hold the bytes a record was imported from.
    """
    located = _host_location(record)
    if located is None:
        return None
    try:
        return read_bounded_regular(located[0], max_bytes=MAX_NATIVE_MEMORY_BYTES, root=located[1])
    except OSError:
        return None


def _accepted_bytes(record: Any, path: str) -> bytes | None:
    """The host file's bytes for a publication; None for a file larger than any version Daecore accepts.

    A file that cannot be read now raises FilePublicationUnreadable: that says nothing about what it holds.
    """
    from daecore.memory.projection_outbox import FilePublicationUnreadable

    located = _host_location(record)
    if located is None:
        raise FilePublicationUnreadable(f'{path} is outside the folders its source is connected through')
    try:
        return read_bounded_regular(located[0], max_bytes=MAX_NATIVE_MEMORY_BYTES, root=located[1])
    except FileTooLargeError:
        return None
    except OSError as exc:
        from daecore import exception_text

        raise FilePublicationUnreadable(f'{path} could not be read: {exception_text.reason(exc)}') from exc


def _mirrored(scope: str, path: str, raw: bytes, digest: str) -> MirroredFile | None:
    try:
        text = require_import_text(DocumentText.from_bytes(raw, strict=True).text)
    except ValueError:
        return None
    markdown = PurePosixPath(path).suffix.lower() in MARKDOWN_DOCUMENT_SUFFIXES
    return MirroredFile(
        scope, path, digest,
        outline_document(text, markdown=markdown),
    )


@dataclass(frozen=True, slots=True)
class _PreparedFile:
    """One imported file as its canonical record says, read before the index lease is taken."""

    source_id: str
    path: str
    imported_at: float
    digest: str | None
    # The accepted version's placed memories that are current and consented.
    members: tuple[FileMember, ...]
    # A member whose stored path locates the host file.
    locator: Any = None


def _prepare(database: Any, source_id: str, path: str) -> _PreparedFile:
    """Read one file's record and its placed members. Reading a damaged member holds it, which takes the store's
    writer lock, so this runs before the index lease is taken."""
    from daecore.memory.consent import consent_state, imported_record_is_eligible

    imported = database.read_imported_file(source_id, path)
    if imported is None or imported.digest is None:
        return _PreparedFile(source_id, path, 0.0, None, ())
    consent = consent_state()
    records = {record.id: record for record in database.read_records_by_id(
        [member.record_id for member in imported.members])}
    members = tuple(member for member in imported.members
                    if (record := records.get(member.record_id)) is not None and record.is_current
                    and imported_record_is_eligible(record, consent))
    return _PreparedFile(source_id, path, imported.imported_at, imported.digest, members,
                         records[members[0].record_id] if members else None)


def _accepted_file(prepared: _PreparedFile) -> MirroredFile | None:
    """The host file while it holds the bytes its record accepted. Bytes that differ withdraw the document even while
    a passage waits: no update can make them the accepted ones."""
    if not prepared.members:
        return None
    raw = _accepted_bytes(prepared.locator, prepared.path)
    if raw is None or hashlib.sha256(raw).hexdigest() != prepared.digest:
        return None
    return _mirrored(prepared.source_id, prepared.path, raw, prepared.digest)


def _write(conn, database: Any, prepared: _PreparedFile, *, wait: bool) -> None:
    """Make the file's document what its record and its host bytes say now, in the caller's index transaction.

    A member whose search row still holds other text than its place in the file waits for its own search update
    when ``wait`` is on (FilePublicationWaiting), so a file never publishes without a passage about to arrive; a
    full rebuild, which has just put every memory in, publishes without it. The host file is read here, under the
    caller's lease, so the bytes it publishes or withdraws are the ones the file holds at the write; one that
    cannot be read raises FilePublicationUnreadable before anything is written.
    """
    from daecore.memory.projection_outbox import FilePublicationWaiting

    doc_id = document_id(prepared.source_id, prepared.path)
    mirrored = _accepted_file(prepared)
    if mirrored is None:
        delete_document_by_id(conn, doc_id)
        return
    current = _current_text(conn, {member.record_id: member.passage_digest for member in prepared.members})
    absent = [member.record_id for member in prepared.members if member.record_id not in current]
    if wait and absent and database.projection_pending_for(absent):
        raise FilePublicationWaiting(f'{prepared.path}: a memory of this file waits for its search update')
    members = [(member.record_id, member.words_start, member.words_end)
               for member in prepared.members if member.record_id in current]
    if not members:
        delete_document_by_id(conn, doc_id)
        return
    write_mirrored_document(conn, mirrored.document(prepared.imported_at), members)


def _current_text(conn, digests: dict[str, str]) -> set[str]:
    """The memories among ``digests`` whose search row holds the passage text, by its digest, their file places."""
    found: set[str] = set()
    record_ids = list(digests)
    for offset in range(0, len(record_ids), 400):
        batch = record_ids[offset:offset + 400]
        found.update(str(row[0]) for row in conn.execute(
            f'SELECT memory_id, content_ref FROM chunks WHERE memory_id IN ({",".join("?" * len(batch))})', batch)
            if row[1] == digests[str(row[0])])
    return found


def publish_imported_files(conn, database: Any) -> None:
    """Publish every imported file the store records, in the caller's index transaction, as a full rebuild does once
    every memory is in search. A file that cannot be read now gets no document: the rebuild has none to keep."""
    from daecore.memory.projection_outbox import FilePublicationUnreadable

    for source_id, path in database.imported_file_keys():
        try:
            _write(conn, database, _prepare(database, source_id, path), wait=False)
        except FilePublicationUnreadable:
            continue


@contextmanager
def _index_writes(index_path):
    """One index transaction under the generation lease, committed only when the caller's block ends without error."""
    from daecore.memory.projection_outbox import ProjectionDeferred
    from daecore.storage.index import connections, pointer
    from daecore.storage.index.generations import lease

    with lease.generation_lease(index_path):
        if not pointer.index_exists(index_path):
            # A first build may already have read the store; acknowledging now could lose this file when it publishes.
            raise ProjectionDeferred('no serving index exists yet')
        conn = connections.open_db(str(index_path))
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


def publish_queued_file(index_path, database: Any, publication: Any) -> None:
    """Publish one queued file, unless a newer change to the file replaced it.

    ``database`` is the queue worker's own connection, which sees only committed work. The file's record is read
    first; the index generation lease is then held from the check that ``publication`` is still its file's newest,
    through the host file's read, to the index write, so a slower publication never replaces a newer one, and one
    already replaced leaves the work to the newer.
    """
    prepared = _prepare(database, publication.source_id, publication.path)
    with _index_writes(index_path) as conn:
        if database.file_publication_current(publication.seq):
            _write(conn, database, prepared, wait=True)


def publish_queued_files(index_path, database: Any, publications) -> dict[int, bool]:
    """Publish several queued files in one index save, by :func:`publish_queued_file`'s rules.

    Returns the sequence numbers now settled, each with whether search changed. A file that must wait or cannot be
    read is left out, so publishing it alone reports why; any other error saves none of them.
    """
    from daecore.memory.projection_outbox import FilePublicationUnreadable, FilePublicationWaiting

    prepared = [(item.seq, _prepare(database, item.source_id, item.path)) for item in publications]
    settled = {}
    with _index_writes(index_path) as conn:
        for seq, file in prepared:
            before = conn.total_changes
            try:
                if database.file_publication_current(seq):
                    _write(conn, database, file, wait=True)
            except (FilePublicationUnreadable, FilePublicationWaiting):
                continue
            settled[seq] = conn.total_changes != before
    return settled


class MirroredFiles:
    """A bounded cache of recently captured host note files.

    ``of`` gives a record's file only while it still holds exactly the bytes
    of its file's accepted version.
    """

    def __init__(self) -> None:
        self._read: OrderedDict[tuple[str, str], MirroredFile | tuple[str, bytes] | None] = OrderedDict()
        self._sizes: dict[tuple[str, str], int] = {}

    def of(self, record: Any, digest: str) -> MirroredFile | None:
        """The file ``record`` came from, read now; None unless it holds exactly the bytes ``digest`` names, the
        SHA-256 of the accepted version that places the record."""
        located = mirrored_file(record.metadata)
        if located is None:
            return None
        if located not in self._read:
            self._capture(located, _host_bytes(record))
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

    def _capture(self, located: tuple[str, str], raw: bytes | None) -> None:
        self._read[located] = (hashlib.sha256(raw).hexdigest(), raw) if raw is not None else None
        self._sizes[located] = len(raw) if raw is not None else 0
        # The newest capture always stays; older ones leave by count or bytes.
        while len(self._read) > 1 and self._over_budget():
            evicted, _ = self._read.popitem(last=False)
            self._sizes.pop(evicted, None)

    def _over_budget(self) -> bool:
        return len(self._read) > MAX_CACHED_FILES or sum(self._sizes.values()) > MAX_CACHED_BYTES


__all__ = [
    'MAX_CACHED_BYTES',
    'MirroredFile',
    'MirroredFiles',
    'publish_imported_files',
    'publish_queued_file',
    'publish_queued_files',
]
