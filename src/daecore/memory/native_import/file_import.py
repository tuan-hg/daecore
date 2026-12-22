"""Import one agent-memory file as one unit: its passages and its accepted version, or nothing of it."""
from __future__ import annotations

import hashlib
import os
import time
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from daecore import exception_text, file_read
from daecore.chunking import import_packer
from daecore.documents import import_markdown
from daecore.input_budget import MAX_NATIVE_MEMORY_BYTES, DocumentLimitExceeded, InputBudgetExceeded
from daecore.memory.canonical.imported_file_schema import FileMember, ImportedFile
from daecore.memory.consent import utc_timestamp
from daecore.memory.native_import.contracts import (
    FileTarget,
    NativeImportReport,
    NativeMemoryChunk,
    SkippedItem,
)
from daecore.memory.native_import.mapping import assign_native_identities
from daecore.memory.native_import.packing import packing_input, packing_receipt, verified_chunks
from daecore.memory.records.contracts import (
    ANNOTATIONS_KEY,
    MAX_MEMORY_CONTENT_BYTES,
    MemoryEventType,
)
from daecore.memory.records.coordinates import Origin
from daecore.memory.records.origin_rights import (
    CHUNK_HASH_KEY,
    HEADER_LENGTH_KEY,
    IMPORTED_AT_KEY,
    IMPORTED_SOURCE_UID_KEY,
    PARSER_SECTION_PATH_KEY,
    PROVENANCE_KEY,
    SOURCE_CONSENT_KEY,
    SOURCE_ID_KEY,
    SOURCE_KIND_KEY,
    SOURCE_PATH_KEY,
    SOURCE_RELATIVE_PATH_KEY,
    SOURCE_WRITTEN_AT_KEY,
    mirrored_header_length,
)
from daecore.memory.records.schema import MemoryEvent, MemoryRecord, validate_memory_content
from daecore.memory.store import MemoryStore
from daecore.time_utils import utc_now


@dataclass(frozen=True, slots=True)
class FileImportOptions:
    """What one source's pass asks of every file it reads."""

    geometry: Any
    reproject_unchanged: bool
    touch_unchanged: bool


class _Stopped(Exception):
    """Why a file was not imported. With ``until_changed`` its own content is refused, so the same bytes would be
    refused again; otherwise another pass may import it."""

    def __init__(self, reason: str, *, until_changed: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.until_changed = until_changed


@dataclass(frozen=True, slots=True)
class _Reading:
    """One file as read: its bytes and the passages they hold."""

    raw: bytes
    digest: str
    written_at: str
    # What the parse depended on, or None when that cannot be proved.
    inputs: str | None
    chunks: list[NativeMemoryChunk]
    # The passages came from the store, which proved them the exact result of these bytes.
    reused: bool


@dataclass(frozen=True, slots=True)
class _Planned:
    """One passage as a refresh found it: the memory it is, and the record to write unless the stored one holds."""

    chunk: NativeMemoryChunk
    record_id: str
    prior: MemoryRecord | None
    record: MemoryRecord | None
    incarnation_id: str


@dataclass(frozen=True, slots=True)
class _FilePlan:
    """What accepting one file's version changes in the store."""

    target: FileTarget
    reading: _Reading
    imported: ImportedFile | None
    planned: list[_Planned]
    members: list[FileMember]

    @property
    def changed(self) -> list[_Planned]:
        return [passage for passage in self.planned if passage.record is not None]

    @property
    def held(self) -> bool:
        """Nothing to write: every passage is stored as read and the accepted version already says so, or a file
        with no passage has no record either."""
        if self.changed:
            return False
        if self.imported is None:
            return not self.members
        return (self.imported.digest, self.imported.members) == (self.reading.digest, tuple(self.members))

    def receipt(self) -> str | None:
        return packing_receipt(self.reading.inputs, self.members, self.reading.chunks)

    def leaving(self) -> tuple[list[str], list[str]]:
        """The memories this version drops, and all that then await withdrawal."""
        if self.imported is None:
            return [], []
        listed = {member.record_id for member in self.members}
        departing = [member.record_id for member in self.imported.members if member.record_id not in listed]
        return departing, sorted({*departing, *(held for held in self.imported.awaiting if held not in listed)})


def import_file(
    store: MemoryStore, target: FileTarget, report: NativeImportReport, options: FileImportOptions,
) -> tuple[set[str], bool]:
    """Import one file as one unit: the passages it holds and its accepted version, or nothing of it.

    Returns the memories the file holds now and whether it was read whole. A
    file that could not be read, or whose version could not be written, keeps
    everything stored for it.
    """
    try:
        plan = _plan_file(store, target, report, options)
    except _Stopped as stopped:
        if stopped.until_changed:
            report.skipped.append(SkippedItem(target.item.path, stopped.reason))
        else:
            report.file_error(target.item.path, stopped.reason)
        return set(), False
    held = plan.held
    if not held:
        started = time.perf_counter()
        try:
            _write_file(store, plan)
            report.files_written += 1
        finally:
            report.add_stage_ms('write', (time.perf_counter() - started) * 1000.0)
    elif plan.members:
        _confirm_file(store, plan, options)
    _count_passages(report, plan)
    if options.reproject_unchanged:
        _requeue(store, [passage.record_id for passage in plan.planned if passage.record is None])
    if plan.reading.chunks and held:
        # A verified replay and a full parse can both confirm the same version.
        report.unchanged_replays += 1
    return {passage.record_id for passage in plan.planned}, True


def _plan_file(
    store: MemoryStore, target: FileTarget, report: NativeImportReport, options: FileImportOptions,
) -> _FilePlan:
    reading = _read_passages(store, target, report, options)
    # Import mode bounds every member to the token and stored-byte ceilings.
    # Anything that still fails memory validation refuses its file before
    # anything is written; content is never truncated to fit, and a member over
    # the ceiling stays refused until the file changes.
    for chunk in reading.chunks:
        _require_storable(chunk)
    # Accepting a version replaces the file's passages, so it counts only for bytes still there, an empty file's too.
    _require_unchanged(target, reading.raw)
    with report.stage('compare'):
        return _compare(store, target, reading)


def _read_passages(
    store: MemoryStore, target: FileTarget, report: NativeImportReport, options: FileImportOptions,
) -> _Reading:
    source = target.source
    with report.stage('read'):
        raw, mtime = _read_whole(target)
        written_at = _source_written_at(mtime)
        digest = hashlib.sha256(raw).hexdigest()
    with report.stage('verify'):
        inputs = packing_input(source, target.source_id, target.path, target.relative_path, digest,
                               options.geometry, MAX_MEMORY_CONTENT_BYTES)
        chunks = None
        if not options.reproject_unchanged and inputs is not None:
            chunks = verified_chunks(store.database, source, target.source_id, target.path, target.relative_path,
                                     digest, inputs)
    if chunks is not None:
        report.add_stage_ms('parse', 0.0)
        return _Reading(raw, digest, written_at, inputs, chunks, True)
    with report.stage('parse'):
        packed = _pack(_read_document(raw, target), options.geometry)
    return _Reading(raw, digest, written_at, inputs, _chunks(packed), False)


def _read_whole(target: FileTarget) -> tuple[bytes, float]:
    """The file's bytes and modification time; never reads past the limit for one file."""
    with file_read.open_checked_regular(target.item.path, root=target.source.path) as fd:
        info = os.fstat(fd)
        if info.st_size > MAX_NATIVE_MEMORY_BYTES:
            raise _Stopped(f'over the {MAX_NATIVE_MEMORY_BYTES}-byte limit for one file', until_changed=True)
        with os.fdopen(os.dup(fd), 'rb') as handle:
            raw = handle.read(info.st_size + 1)
        if len(raw) != info.st_size:
            raise OSError('native source changed during capture')
    return raw, info.st_mtime


def _source_written_at(mtime: float) -> str:
    """The file's modification time, in the shape the import stamp uses."""
    written = datetime.fromtimestamp(mtime, tz=UTC)
    return written.isoformat(timespec='seconds').replace('+00:00', 'Z')


def _read_document(raw: bytes, target: FileTarget) -> import_markdown.ImportDocument:
    try:
        return import_markdown.read_import_markdown(raw, target.item.path)
    except ValueError as exc:
        # Text the reader refuses, such as bytes that are not UTF-8 or a NUL, is refused again until the file changes.
        raise _Stopped(_refused_text(exc), until_changed=True) from exc
    except InputBudgetExceeded:
        raise
    except DocumentLimitExceeded as exc:
        if exc.cause == 'file_limit':
            raise _over_limit(exc) from exc
        raise _unreadable(exc.reason) from exc
    except Exception as exc:  # noqa: BLE001 - a file the parser cannot read keeps its previous passages
        raise _unreadable(exception_text.reason(exc)) from exc


def _pack(document: import_markdown.ImportDocument, geometry: Any):
    try:
        return import_packer.pack_import(
            document,
            counter=geometry.counter,
            max_total_tokens=geometry.max_total_tokens,
            member_byte_limit=MAX_MEMORY_CONTENT_BYTES,
        )
    except InputBudgetExceeded:
        raise
    except Exception as exc:  # noqa: BLE001 - a file the packer cannot read keeps its previous passages
        raise _unreadable(exception_text.reason(exc)) from exc


def _chunks(packed) -> list[NativeMemoryChunk]:
    if packed.limit is not None:
        raise _over_limit(packed.limit)
    return [
        NativeMemoryChunk(
            content=member.content,
            index=member.index,
            chunk_hash=member.chunk_hash,
            section_path=member.section_path,
            header_length=member.header_length,
            words_start=member.words_start,
            words_end=member.words_end,
        )
        for member in packed.members
    ]


def _unreadable(reason: str) -> _Stopped:
    return _Stopped(f'could not be read into passages: {reason}')


def _over_limit(limit: DocumentLimitExceeded) -> _Stopped:
    """A limit of the file itself holds until it changes; a time or memory limit says nothing about the file."""
    return _Stopped(limit.reason, until_changed=limit.cause == 'file_limit')


def _refused_text(exc: ValueError) -> str:
    """Why the reader refused a file's text, saying what to change where it can."""
    if not isinstance(exc, UnicodeDecodeError):
        return exception_text.reason(exc)
    data = bytes(exc.object)
    bad = data[exc.start:exc.start + 1]
    # The text before the bad byte decodes, and its line is the one an editor shows, byte-order mark or not.
    line = data[:exc.start].decode(exc.encoding, 'replace').count('\n') + 1
    where = f'byte 0x{bad.hex().upper()} on line {line}' if bad else f'line {line}'
    if exc.encoding.lower().replace('_', '-') in {'utf-8', 'utf8'}:
        return f'not saved as UTF-8 text ({where}); save it as UTF-8'
    encoding = exc.encoding.upper().removesuffix('-LE').removesuffix('-BE')
    return f'damaged {encoding} text ({where}); save it again as UTF-8'


def _require_storable(chunk: NativeMemoryChunk) -> None:
    try:
        validate_memory_content(chunk.content)
    except (TypeError, ValueError) as exc:
        size = len(chunk.content.encode('utf-8')) if isinstance(chunk.content, str) else 0
        if size > MAX_MEMORY_CONTENT_BYTES:
            raise _Stopped(f'passage {chunk.index + 1} ({size} bytes) is over the '
                           f'{MAX_MEMORY_CONTENT_BYTES}-byte limit for one memory', until_changed=True) from exc
        if isinstance(exc, ValueError):
            # Content a memory may not hold is refused the same way until the file changes.
            raise _Stopped(f'passage {chunk.index + 1} cannot be saved: {exception_text.reason(exc)}',
                           until_changed=True) from exc
        raise _Stopped(exception_text.reason(exc)) from exc


def _require_unchanged(target: FileTarget, raw: bytes) -> None:
    try:
        now = file_read.read_bounded_regular(
            target.item.path, max_bytes=MAX_NATIVE_MEMORY_BYTES, root=target.source.path)
    except OSError as exc:
        raise _Stopped(exception_text.reason(exc)) from exc
    if now != raw:
        raise _Stopped('source changed while it was being parsed; retrying later')


def _compare(store: MemoryStore, target: FileTarget, reading: _Reading) -> _FilePlan:
    # Identity is decided for the WHOLE file before a single passage is written:
    # matching one passage at a time cannot tell "this heading was renamed" from
    # "this passage was deleted and another appeared".
    imported = store.database.read_imported_file(target.source_id, target.relative_path)
    member_ids = [*(member.record_id for member in imported.members), *imported.awaiting] if imported else []
    # The file's members, wherever they were recorded from, as after their folder moved.
    prior_mirrors = store.database.read_native_records(member_ids)
    if any(record.metadata.get(SOURCE_ID_KEY) != target.source_id for record in prior_mirrors):
        raise ValueError('stored native records belong to a different source identity')
    identities = assign_native_identities(target, reading.chunks, prior_mirrors, imported)
    stored = {record.id: record for record in prior_mirrors}
    planned = [
        _plan_passage(target, reading, chunk, (identities[chunk.index], stored.get(identities[chunk.index][0])))
        for chunk in reading.chunks
    ]
    members = [FileMember(passage.record_id, passage.incarnation_id,
                          passage.chunk.chunk_hash.removeprefix('sha256:'),
                          passage.chunk.words_start, passage.chunk.words_end) for passage in planned]
    return _FilePlan(target, reading, imported, planned, members)


def _plan_passage(
    target: FileTarget, reading: _Reading, chunk: NativeMemoryChunk,
    known: tuple[tuple[str, str], MemoryRecord | None],
) -> _Planned:
    """The record one passage needs written, or none while its stored mirror already holds it exactly.

    ``known`` is the passage's record id and source uid, with the mirror stored under them. Only the passage's own
    facts decide: an edit elsewhere in its file leaves it as stored, since where it sits in the file and which
    version of the file holds it belong to the file's record.
    """
    (record_id, source_uid), prior = known
    # Identity and passage bytes prove whether the stored mirror still holds:
    # a periodic sync of stable native memories must stay cheap.
    same_bytes = prior is not None and _same_bytes(prior, chunk)
    if same_bytes and _same_place(prior, target, chunk):
        return _Planned(chunk, record_id, prior, None, prior.incarnation_id)
    now = utc_now()
    # Imported records are mirrored projections: the external source owns
    # their content and liveness. An unchanged passage may still need a new
    # path, heading frame or workspace attribution, as after its folder moved;
    # it keeps its incarnation while that provenance updates.
    record = MemoryRecord(
        id=record_id,
        content=chunk.content,
        origin=Origin.IMPORTED,
        origin_subtype=target.source.kind,
        workspace_id=target.source.workspace_id,
        **({'incarnation_id': prior.incarnation_id} if same_bytes else {}),
        evidence={
            'source_path': target.path,
            'chunk_hash': chunk.chunk_hash,
            'provenance': target.source.provenance,
        },
        metadata=_provenance(target, chunk, source_uid=source_uid, written_at=reading.written_at),
        created_at=prior.created_at if prior else now,
        updated_at=now,
    )
    return _Planned(chunk, record_id, prior, record, record.incarnation_id)


def _same_bytes(prior: MemoryRecord, chunk: NativeMemoryChunk) -> bool:
    return prior.metadata.get(CHUNK_HASH_KEY) == chunk.chunk_hash and prior.content == chunk.content


def _same_place(prior: MemoryRecord, target: FileTarget, chunk: NativeMemoryChunk) -> bool:
    """Whether the stored mirror names the same file, heading lines and workspace, and a file time."""
    stored = prior.metadata
    named = (stored.get(SOURCE_PATH_KEY), stored.get(SOURCE_RELATIVE_PATH_KEY),
             stored.get(HEADER_LENGTH_KEY, 0), prior.workspace_id)
    return (named == (target.path, target.relative_path, chunk.header_length, target.source.workspace_id)
            and stored.get(SOURCE_WRITTEN_AT_KEY) is not None)


def _provenance(target: FileTarget, chunk: NativeMemoryChunk, *, source_uid: str, written_at: str) -> dict[str, Any]:
    metadata = {
        PROVENANCE_KEY: target.source.provenance,
        SOURCE_PATH_KEY: target.path,
        IMPORTED_AT_KEY: utc_timestamp(),
        SOURCE_WRITTEN_AT_KEY: written_at,
        CHUNK_HASH_KEY: chunk.chunk_hash,
        SOURCE_KIND_KEY: target.source.kind,
        SOURCE_CONSENT_KEY: target.source.consent_key,
        SOURCE_ID_KEY: target.source_id,
        SOURCE_RELATIVE_PATH_KEY: target.relative_path,
        IMPORTED_SOURCE_UID_KEY: source_uid,
    }
    if chunk.section_path:
        metadata[PARSER_SECTION_PATH_KEY] = chunk.section_path
    if chunk.header_length:
        metadata[HEADER_LENGTH_KEY] = chunk.header_length
    return metadata


def _confirm_file(store: MemoryStore, plan: _FilePlan, options: FileImportOptions) -> None:
    # An unattended setup rerun must leave an unchanged store alone.
    settled = plan.reading.reused or plan.imported.awaiting or options.reproject_unchanged
    backfill = options.touch_unchanged and not settled
    with store._locked():
        store.database.confirm_native_file(
            plan.target.source_id, plan.target.relative_path, plan.imported,
            packing_receipt=plan.receipt() if backfill else None,
        )


def _write_file(store: MemoryStore, plan: _FilePlan) -> None:
    """Write one file's changed passages, their entries, its accepted version and the memories awaiting withdrawal
    in one canonical transaction.

    The priors are read again under the writer lock, so notes added meanwhile
    stay while the words they describe do. A held or unreadable prior, a stored
    memory the file does not hold, or a stored time after this commit's clock on
    a passage written or on one leaving the version, refuses the whole file.
    """
    departing, awaiting = plan.leaving()
    receipt = plan.receipt()
    with store._locked():
        # Use the commit clock after all unlocked preparation. Notes
        # added in between must precede this correction chronologically.
        now = utc_now()
        records = [planned.record for planned in plan.changed]
        priors = {record.id: _prior_under_lock(store, record.id) for record in records}
        events = [_refresh(record, priors[record.id], now) for record in records]
        refreshed = [record_id for record_id, prior in priors.items() if prior is not None]
        if refreshed or departing:
            store.database.require_write_time([*refreshed, *departing], now)
        store.database.commit_native_file(
            records, events, source_id=plan.target.source_id, path=plan.target.relative_path,
            digest=plan.reading.digest, imported_at=now.timestamp(), members=plan.members, awaiting=awaiting,
            packing_receipt=receipt)


def _prior_under_lock(store: MemoryStore, record_id: str) -> MemoryRecord | None:
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError

    prior = store.get(record_id)
    if prior is None and store.database.record_exists(record_id):
        raise MemoryStoreIntegrityError(f'native refresh cannot replace unreadable record {record_id}')
    return prior


def _refresh(record: MemoryRecord, prior: MemoryRecord | None, now: datetime) -> MemoryEvent:
    """Date a record for this commit, carry what its stored version keeps, and return its entry."""
    from daecore.memory.records.validation import validate_record

    record.updated_at = now
    if prior is None:
        record.created_at = now
    else:
        # The file clock belongs to these passage bytes, not to a
        # later edit elsewhere in the file. Use the fresh record.
        written = prior.metadata.get(SOURCE_WRITTEN_AT_KEY)
        if prior.content == record.content and written is not None:
            record.metadata[SOURCE_WRITTEN_AT_KEY] = written
        _preserve_native_notes(record, prior)
    # Imports build records without MemoryWriter, so they check the same rules here.
    validate_record(record)
    return MemoryEvent(
        record_id=record.id,
        event_type=MemoryEventType.CREATED,
        created_at=now,
        reason='native external memory imported' if prior is None else 'native external memory refreshed',
    )


def _preserve_native_notes(record: MemoryRecord, prior: MemoryRecord) -> None:
    """Carry current authorship, and the notes while the passage's own words stand.

    A note describes its passage's words: a change to the headings above them
    keeps it, and any change to the words deletes it, keeping nothing of it.
    """
    from daecore.memory.records.authorship import AUTHORS_KEY

    stored = prior.metadata or {}
    if authors := deepcopy(stored.get(AUTHORS_KEY)):
        record.metadata[AUTHORS_KEY] = authors
    notes = deepcopy(stored.get(ANNOTATIONS_KEY) or [])
    same_words = prior.content[mirrored_header_length(prior):] == record.content[mirrored_header_length(record):]
    if notes and same_words:
        record.metadata[ANNOTATIONS_KEY] = notes


def _count_passages(report: NativeImportReport, plan: _FilePlan) -> None:
    changed = plan.changed
    new = sum(1 for passage in changed if passage.prior is None)
    report.records_imported += new
    report.records_updated += len(changed) - new
    report.skipped_unchanged += len(plan.planned) - len(changed)


def _requeue(store: MemoryStore, record_ids: list[str]) -> None:
    """Pending consent carries unfinished publication as well as import: publish the same bytes again without
    rewriting history."""
    if record_ids:
        with store._locked():
            for record_id in record_ids:
                store.database.enqueue_projection(record_id)
