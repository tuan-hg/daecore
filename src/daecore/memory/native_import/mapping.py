"""Native file parsing and memory-record creation for imports."""
from __future__ import annotations

import hashlib
import os
import time
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from daecore import exception_text, file_read
from daecore.chunking import import_packer
from daecore.documents import import_markdown
from daecore.evidence_identity import EvidenceKind, derive
from daecore.input_budget import MAX_NATIVE_MEMORY_BYTES, DocumentLimitExceeded, InputBudgetExceeded
from daecore.memory.canonical.imported_file_schema import FileMember, ImportedFile
from daecore.memory.consent import utc_timestamp
from daecore.memory.native_import.contracts import (
    NativeImportReport,
    NativeMemoryChunk,
    NativeMemoryFile,
    NativeMemorySource,
    SkippedItem,
)
from daecore.memory.native_import.packing import packing_input, packing_receipt, verified_chunks
from daecore.memory.records.contracts import (
    ANNOTATIONS_KEY,
    MAX_MEMORY_CONTENT_BYTES,
    MemoryEventType,
)
from daecore.memory.records.coordinates import (
    Origin,
)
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
)
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
    validate_memory_content,
)
from daecore.memory.store import MemoryStore
from daecore.time_utils import utc_now


def _read_whole(item: NativeMemoryFile, source: NativeMemorySource) -> tuple[bytes | None, float]:
    """The file's bytes, or None when it holds more than one file may; never reads past the limit."""
    with file_read.open_checked_regular(item.path, root=source.path) as fd:
        info = os.fstat(fd)
        if info.st_size > MAX_NATIVE_MEMORY_BYTES:
            return None, info.st_mtime
        with os.fdopen(os.dup(fd), 'rb') as handle:
            raw = handle.read(info.st_size + 1)
        if len(raw) != info.st_size:
            raise OSError('native source changed during capture')
    return raw, info.st_mtime


def _source_written_at(mtime: float) -> str:
    """The file's modification time, in the shape the import stamp uses."""
    written = datetime.fromtimestamp(mtime, tz=UTC)
    return written.isoformat(timespec='seconds').replace('+00:00', 'Z')


def _refused_text(exc: ValueError) -> str:
    """Why the reader refused a file's text, saying what to change where it can."""
    if isinstance(exc, UnicodeDecodeError):
        data = bytes(exc.object)
        bad = data[exc.start:exc.start + 1]
        # The text before the bad byte decodes, and its line is the one an editor shows, byte-order mark or not.
        line = data[:exc.start].decode(exc.encoding, 'replace').count('\n') + 1
        where = f'byte 0x{bad.hex().upper()} on line {line}' if bad else f'line {line}'
        if exc.encoding.lower().replace('_', '-') in {'utf-8', 'utf8'}:
            return f'not saved as UTF-8 text ({where}); save it as UTF-8'
        encoding = exc.encoding.upper().removesuffix('-LE').removesuffix('-BE')
        return f'damaged {encoding} text ({where}); save it again as UTF-8'
    return exception_text.reason(exc)


def _parse_chunks(raw: bytes, item: NativeMemoryFile, geometry: Any,
                  report: NativeImportReport) -> list[NativeMemoryChunk] | None:
    t_parse = time.perf_counter()
    try:
        document = import_markdown.read_import_markdown(raw, item.path)
    except ValueError as exc:
        # Text the reader refuses, such as bytes that are not UTF-8 or a NUL, is refused again until the file changes.
        report.skipped.append(SkippedItem(item.path, _refused_text(exc)))
        return None
    except InputBudgetExceeded:
        raise
    except DocumentLimitExceeded as exc:
        # A limit of the file itself holds until it changes; a time or memory limit says nothing about the file.
        if exc.cause == 'file_limit':
            report.skipped.append(SkippedItem(item.path, exc.reason))
        else:
            report.file_error(item.path, f'could not be read into passages: {exc.reason}')
        return None
    except Exception as exc:  # noqa: BLE001 - a file the parser cannot read keeps its previous passages
        report.file_error(item.path, f'could not be read into passages: {exception_text.reason(exc)}')
        return None
    try:
        packed = import_packer.pack_import(
            document,
            counter=geometry.counter,
            max_total_tokens=geometry.max_total_tokens,
            member_byte_limit=MAX_MEMORY_CONTENT_BYTES,
        )
    except InputBudgetExceeded:
        raise
    except Exception as exc:  # noqa: BLE001 - a file the packer cannot read keeps its previous passages
        report.file_error(item.path, f'could not be read into passages: {exception_text.reason(exc)}')
        return None
    report.add_stage_ms('parse', (time.perf_counter() - t_parse) * 1000.0)
    if packed.limit is not None:
        if packed.limit.cause == 'file_limit':
            report.skipped.append(SkippedItem(item.path, packed.limit.reason))
        else:
            report.file_error(item.path, packed.limit.reason)
        return None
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


def _import_file(
    store: MemoryStore,
    source: NativeMemorySource,
    item: NativeMemoryFile,
    report: NativeImportReport,
    *,
    source_id: str,
    reproject_unchanged: bool,
    touch_unchanged: bool,
    geometry: Any,
) -> tuple[set[str], bool]:
    """Import one file as one unit: the passages it holds and its accepted version, or nothing of it.

    Returns the memories the file holds now and whether it was read whole. A
    file that could not be read, or whose version could not be written, keeps
    everything stored for it.
    """
    t_read = time.perf_counter()
    raw, mtime = _read_whole(item, source)
    written_at = _source_written_at(mtime)
    if raw is None:
        report.skipped.append(SkippedItem(
            item.path, f'over the {MAX_NATIVE_MEMORY_BYTES}-byte limit for one file',
        ))
        return set(), False
    digest = hashlib.sha256(raw).hexdigest()
    report.add_stage_ms('read', (time.perf_counter() - t_read) * 1000.0)
    source_path = str(item.path)
    relative_path = _source_relative_key(source, item)

    t_verify = time.perf_counter()
    inputs = packing_input(source, source_id, source_path, relative_path, digest, geometry, MAX_MEMORY_CONTENT_BYTES)
    chunks = None
    if not reproject_unchanged and inputs is not None:
        chunks = verified_chunks(store.database, source, source_id, source_path, relative_path, digest, inputs)
    report.add_stage_ms('verify', (time.perf_counter() - t_verify) * 1000.0)
    reused = chunks is not None
    if chunks is None:
        chunks = _parse_chunks(raw, item, geometry, report)
        if chunks is None:
            return set(), False
    else:
        report.add_stage_ms('parse', 0.0)
    # Import mode bounds every member to the token and stored-byte ceilings.
    # Anything that still fails memory validation refuses its file before
    # anything is written; content is never truncated to fit, and a member over
    # the ceiling stays refused until the file changes.
    for chunk in chunks:
        try:
            validate_memory_content(chunk.content)
        except (TypeError, ValueError) as exc:
            size = len(chunk.content.encode('utf-8')) if isinstance(chunk.content, str) else 0
            if size > MAX_MEMORY_CONTENT_BYTES:
                report.skipped.append(SkippedItem(
                    item.path,
                    f'passage {chunk.index + 1} ({size} bytes) is over the '
                    f'{MAX_MEMORY_CONTENT_BYTES}-byte limit for one memory',
                ))
            elif isinstance(exc, ValueError):
                # Content a memory may not hold is refused the same way until the file changes.
                report.skipped.append(SkippedItem(
                    item.path, f'passage {chunk.index + 1} cannot be saved: {exception_text.reason(exc)}'))
            else:
                report.file_error(item.path, exception_text.reason(exc))
            return set(), False
    # Accepting a version replaces the file's passages, so it counts only for bytes still there, an empty file's too.
    try:
        if file_read.read_bounded_regular(item.path, max_bytes=MAX_NATIVE_MEMORY_BYTES, root=source.path) != raw:
            report.file_error(item.path, 'source changed while it was being parsed; retrying later')
            return set(), False
    except OSError as exc:
        report.file_error(item.path, exception_text.reason(exc))
        return set(), False
    t_compare = time.perf_counter()
    # Identity is decided for the WHOLE file before a single passage is written:
    # matching one passage at a time cannot tell "this heading was renamed" from
    # "this passage was deleted and another appeared".
    imported = store.database.read_imported_file(source_id, relative_path)
    member_ids = [*(member.record_id for member in imported.members), *imported.awaiting] if imported else []
    # The file's members, wherever they were recorded from, as after their folder moved.
    prior_mirrors = store.database.read_native_records(member_ids)
    if any(record.metadata.get(SOURCE_ID_KEY) != source_id for record in prior_mirrors):
        raise ValueError('stored native records belong to a different source identity')
    identities = assign_native_identities(source, item, chunks, prior_mirrors, imported)
    stored = {record.id: record for record in prior_mirrors}
    planned = [
        _plan_passage(
            source, chunk, stored.get(identities[chunk.index][0]),
            record_id=identities[chunk.index][0], source_uid=identities[chunk.index][1], source_id=source_id,
            source_path=source_path, relative_path=relative_path, written_at=written_at,
        )
        for chunk in chunks
    ]
    members = [FileMember(passage.record_id, passage.incarnation_id,
                          passage.chunk.chunk_hash.removeprefix('sha256:'),
                          passage.chunk.words_start, passage.chunk.words_end) for passage in planned]
    changed = [passage for passage in planned if passage.record is not None]
    report.add_stage_ms('compare', (time.perf_counter() - t_compare) * 1000.0)
    # Nothing to write while every passage is stored as read and the accepted version already says so, or while a
    # file with no passage has no record either.
    held = not changed and ((imported.digest, imported.members) == (digest, tuple(members)) if imported is not None
                            else not members)
    if held:
        if members:
            # An unattended setup rerun must leave an unchanged store alone.
            backfill = touch_unchanged and not (reused or imported.awaiting or reproject_unchanged)
            with store._locked():
                store.database.confirm_native_file(
                    source_id, relative_path, imported,
                    packing_receipt=packing_receipt(inputs, members, chunks) if backfill else None,
                )
    else:
        listed = {member.record_id for member in members}
        departing = [member.record_id for member in (imported.members if imported else ())
                     if member.record_id not in listed]
        awaiting = sorted({*departing, *(record_id for record_id in (imported.awaiting if imported else ())
                                         if record_id not in listed)})
        t_write = time.perf_counter()
        try:
            _write_file(store, changed, departing, source_id=source_id, path=relative_path, digest=digest,
                        members=members, awaiting=awaiting, receipt=packing_receipt(inputs, members, chunks))
            report.files_written += 1
        finally:
            report.add_stage_ms('write', (time.perf_counter() - t_write) * 1000.0)
    for passage in planned:
        if passage.record is None:
            report.skipped_unchanged += 1
        elif passage.prior is None:
            report.records_imported += 1
        else:
            report.records_updated += 1
    if reproject_unchanged and (kept := [passage.record_id for passage in planned if passage.record is None]):
        # Pending consent carries unfinished publication as well as import.
        # Requeue the same bytes without rewriting history.
        with store._locked():
            for record_id in kept:
                store.database.enqueue_projection(record_id)
    if chunks and held:
        # A verified replay and a full parse can both confirm the same version.
        report.unchanged_replays += 1
    return {passage.record_id for passage in planned}, True


@dataclass(frozen=True, slots=True)
class _Planned:
    """One passage as a refresh found it: the memory it is, and the record to write unless the stored one holds."""

    chunk: NativeMemoryChunk
    record_id: str
    prior: MemoryRecord | None
    record: MemoryRecord | None
    incarnation_id: str


def _plan_passage(
    source: NativeMemorySource,
    chunk: NativeMemoryChunk,
    prior: MemoryRecord | None,
    *,
    record_id: str,
    source_uid: str,
    source_id: str,
    source_path: str,
    relative_path: str,
    written_at: str,
) -> _Planned:
    """The record one passage needs written, or none while its stored mirror already holds it exactly.

    Only the passage's own facts decide: an edit elsewhere in its file leaves it as stored, since where it sits
    in the file and which version of the file holds it belong to the file's record.
    """
    # Identity and passage bytes prove whether the stored mirror still holds:
    # a periodic sync of stable native memories must stay cheap.
    same_bytes = bool(
        prior
        and prior.metadata.get(CHUNK_HASH_KEY) == chunk.chunk_hash
        and prior.content == chunk.content
    )
    if (
        same_bytes
        and prior.metadata.get(SOURCE_PATH_KEY) == source_path
        and prior.metadata.get(SOURCE_RELATIVE_PATH_KEY) == relative_path
        and prior.metadata.get(HEADER_LENGTH_KEY, 0) == chunk.header_length
        and prior.workspace_id == source.workspace_id
        and prior.metadata.get(SOURCE_WRITTEN_AT_KEY) is not None
    ):
        return _Planned(chunk, record_id, prior, None, prior.incarnation_id)
    # An unchanged passage may still need a new path, heading frame or workspace
    # attribution, as after its folder moved; it keeps its incarnation while
    # that provenance updates.
    metadata = {
        PROVENANCE_KEY: source.provenance,
        SOURCE_PATH_KEY: source_path,
        IMPORTED_AT_KEY: utc_timestamp(),
        SOURCE_WRITTEN_AT_KEY: written_at,
        CHUNK_HASH_KEY: chunk.chunk_hash,
        SOURCE_KIND_KEY: source.kind,
        SOURCE_CONSENT_KEY: source.consent_key,
        SOURCE_ID_KEY: source_id,
        SOURCE_RELATIVE_PATH_KEY: relative_path,
        IMPORTED_SOURCE_UID_KEY: source_uid,
    }
    if chunk.section_path:
        metadata[PARSER_SECTION_PATH_KEY] = chunk.section_path
    if chunk.header_length:
        metadata[HEADER_LENGTH_KEY] = chunk.header_length
    now = utc_now()
    # Imported records are mirrored projections: the external source owns
    # their content and liveness.
    identity = {'incarnation_id': prior.incarnation_id} if same_bytes else {}
    record = MemoryRecord(
        id=record_id,
        content=chunk.content,
        origin=Origin.IMPORTED,
        origin_subtype=source.kind,
        workspace_id=source.workspace_id,
        **identity,
        evidence={
            'source_path': source_path,
            'chunk_hash': chunk.chunk_hash,
            'provenance': source.provenance,
        },
        metadata=metadata,
        created_at=prior.created_at if prior else now,
        updated_at=now,
    )
    return _Planned(chunk, record_id, prior, record, record.incarnation_id)


def _native_source_uid(
    source: NativeMemorySource,
    item: NativeMemoryFile,
    chunk: NativeMemoryChunk,
    *,
    occurrence: int = 0,
) -> str:
    """Mint one mirror's source identity from the words it holds.

    Position used to decide this -- the heading above the chunk, or its ordinal
    when the file has no headings -- so renaming a heading or inserting a
    paragraph minted a NEW identity for text that had not changed, and
    everything aimed at the old one was orphaned. ``occurrence`` separates the
    rare file that repeats a passage verbatim.

    This mints; it does not re-derive. Once a mirror exists, re-sync decides
    its identity by matching the file against stored state (see
    :func:`assign_native_identities`), and the minted key is kept on the record
    so its identity stays provable.
    """
    key = (
        f'{source.consent_key}\n{_source_relative_key(source, item)}\n'
        f'{chunk.chunk_hash}\n{occurrence}'
    )
    return 'native:' + hashlib.sha256(key.encode('utf-8')).hexdigest()[:32]


def _native_record_id(
    source: NativeMemorySource,
    item: NativeMemoryFile,
    chunk: NativeMemoryChunk,
    *,
    occurrence: int = 0,
) -> str:
    key = _native_source_uid(source, item, chunk, occurrence=occurrence)
    return derive(EvidenceKind.IMPORTED, key)


def assign_native_identities(
    source: NativeMemorySource,
    item: NativeMemoryFile,
    chunks: list[NativeMemoryChunk],
    prior: list[Any],
    imported: ImportedFile | None = None,
) -> dict[int, tuple[str, str]]:
    """Decide which stored mirror each parsed passage IS, for the whole file before anything writes.

    The stored mirrors are the file's members: its accepted version's passages
    in file order, and the mirrors without a place, which left the file or lost
    their places when the version stopped holding, and await withdrawal. A file
    never read has none. A passage is its heading lines (the headings above it)
    and its own words. Strongest evidence first:

    * the same heading lines and words as a member: the passage stood still, or moved with its section; copies of one
      passage keep their identities in file order, as many as both versions hold;
    * the same heading lines and words as one mirror awaiting withdrawal, and found once among the passages left:
      the passage returned before its removal was confirmed;
    * the same own heading and words as a member, found once in each whole version: a heading above it was renamed;
    * the same words, found once in each whole version: the passage moved, or its own heading was renamed;
    * the same heading lines, holding one unclaimed member and one unclaimed passage: its words were edited in place;
      a passage without a heading has no such evidence, short of a file that holds one passage in both versions.

    Where nothing decides, a fresh identity beats moving a note by guesswork: anything left mints one, and anything
    stored and unclaimed falls to the ordinary withdrawal path. A withdrawn mirror is deleted, so the same words
    returning mint the identity they had; the notes and history of the deleted mirror do not come back with it.
    """
    from daecore.memory.records.origin_rights import mirrored_header_length

    stored = {record.id: record for record in prior}
    members = [stored[member.record_id] for member in imported.members] if imported else []
    pending = sorted((stored[record_id] for record_id in imported.awaiting), key=lambda record: record.id) if (
        imported) else []

    def key(record):
        return _passage_key(record.content, mirrored_header_length(record))

    new = [_passage_key(chunk.content, chunk.header_length) for chunk in chunks]
    from_members, returned = _match_passages([key(record) for record in members], new,
                                             [key(record) for record in pending])
    matched = {index: members[held] for index, held in from_members.items()}
    matched.update((index, pending[held]) for index, held in returned.items())

    taken = {record.id for record in prior}
    assigned: dict[int, tuple[str, str]] = {}
    for index, record in matched.items():
        assigned[chunks[index].index] = record.id, str((record.metadata or {}).get(IMPORTED_SOURCE_UID_KEY) or '')
    minted: dict[str, int] = {}
    for index, chunk in enumerate(chunks):
        if index in matched:
            continue
        occurrence = minted.get(chunk.chunk_hash, 0)
        record_id = _native_record_id(source, item, chunk, occurrence=occurrence)
        while record_id in taken:
            occurrence += 1
            record_id = _native_record_id(source, item, chunk, occurrence=occurrence)
        minted[chunk.chunk_hash] = occurrence + 1
        taken.add(record_id)
        assigned[chunk.index] = record_id, _native_source_uid(source, item, chunk, occurrence=occurrence)
    return assigned


def _match_passages(
    old: list[tuple[str, str]], new: list[tuple[str, str]], pending: list[tuple[str, str]] = (),
) -> tuple[dict[int, int], dict[int, int]]:
    """Which member each new passage is, and which mirror awaiting withdrawal returned, all by position in their
    lists, as :func:`assign_native_identities` orders the evidence."""
    matched: dict[int, int] = {}
    returned: dict[int, int] = {}
    claimed: set[int] = set()

    def free(index: int) -> bool:
        return index not in matched and index not in returned

    def pair(index: int, held: int) -> None:
        matched[index] = held
        claimed.add(held)

    copies: dict[tuple[str, str], deque[int]] = {}
    for held, passage in enumerate(old):
        copies.setdefault(passage, deque()).append(held)
    for index, passage in enumerate(new):
        if held_copies := copies.get(passage):
            pair(index, held_copies.popleft())
    waiting = Counter(pending)
    left = Counter(passage for index, passage in enumerate(new) if free(index))
    at = {passage: held for held, passage in enumerate(pending)}
    for index, passage in enumerate(new):
        if free(index) and waiting[passage] == 1 and left[passage] == 1:
            returned[index] = at[passage]
    # Unique in each whole version, not merely among what is left: a key two stored passages share proves neither.
    for key_of in (_own_heading_and_words, _words):
        stored_keys = Counter(key_of(passage) for passage in old)
        new_keys = Counter(key_of(passage) for passage in new)
        unique = {key_of(passage): held for held, passage in enumerate(old) if stored_keys[key_of(passage)] == 1}
        for index, passage in enumerate(new):
            held = unique.get(key_of(passage))
            if free(index) and held is not None and held not in claimed and new_keys[key_of(passage)] == 1:
                pair(index, held)
    stored_frames: dict[str, list[int]] = {}
    new_frames: dict[str, list[int]] = {}
    for held, (frame, _) in enumerate(old):
        if frame and held not in claimed:
            stored_frames.setdefault(frame, []).append(held)
    for index, (frame, _) in enumerate(new):
        if frame and free(index):
            new_frames.setdefault(frame, []).append(index)
    for frame, found in new_frames.items():
        if len(found) == 1 and len(stored_frames.get(frame, ())) == 1:
            pair(found[0], stored_frames[frame][0])
    if len(old) == len(new) == 1 and not matched and not returned:
        pair(0, 0)
    return matched, returned


def _own_heading_and_words(passage: tuple[str, str]) -> tuple[str, str]:
    return passage[0].rpartition('\n\n')[2], passage[1]


def _words(passage: tuple[str, str]) -> str:
    return passage[1]


def _passage_key(content: str, header_length: int) -> tuple[str, str]:
    """A stored or parsed passage as its heading path and its own words, from the boundary the parser recorded."""
    return content[:max(header_length - 2, 0)], content[header_length:]


def _source_relative_key(
    source: NativeMemorySource,
    item: NativeMemoryFile,
) -> str:
    try:
        relative = item.path.relative_to(source.path).as_posix()
    except ValueError:
        relative = item.basename
    return f'{source.segment_key}/{relative}' if source.segment_key else relative


def _write_file(
    store: MemoryStore,
    changed: list[_Planned],
    departing: list[str],
    *,
    source_id: str,
    path: str,
    digest: str,
    members: list[FileMember],
    awaiting: list[str],
    receipt: str | None,
) -> None:
    """Write one file's changed passages, their entries, its accepted version and the memories awaiting withdrawal
    in one canonical transaction.

    The priors are read again under the writer lock, so notes added meanwhile
    stay while the words they describe do. A held or unreadable prior, a stored
    memory the file does not hold, or a stored time after this commit's clock on
    a passage written or on one leaving the version, refuses the whole file.
    """
    # Cross-field schema validation belongs on every persistence path, not just
    # the canonical MemoryWriter.remember() write. Native imports construct
    # ``MemoryRecord`` directly without going through ``MemoryWriter.remember``, so
    # call ``validate_record`` here to keep enum-membership + temporal-ordering
    # invariants enforced consistently across all write entrypoints.
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.records.validation import validate_record

    with store._locked():
        # Use the commit clock after all unlocked preparation. Notes
        # added in between must precede this correction chronologically.
        now = utc_now()
        records, events, refreshed = [], [], []
        for planned in changed:
            record = planned.record
            prior = store.get(record.id)
            if prior is None and store.database.record_exists(record.id):
                raise MemoryStoreIntegrityError(f'native refresh cannot replace unreadable record {record.id}')
            record.updated_at = now
            if prior is None:
                record.created_at = now
            else:
                refreshed.append(record.id)
                # The file clock belongs to these passage bytes, not to a
                # later edit elsewhere in the file. Use the fresh record.
                if prior.content == record.content:
                    written = prior.metadata.get(SOURCE_WRITTEN_AT_KEY)
                    if written is not None:
                        record.metadata[SOURCE_WRITTEN_AT_KEY] = written
                _preserve_native_notes(record, prior)
            validate_record(record)
            records.append(record)
            events.append(MemoryEvent(
                record_id=record.id,
                event_type=MemoryEventType.CREATED,
                created_at=now,
                reason='native external memory imported' if prior is None else 'native external memory refreshed',
            ))
        if refreshed or departing:
            store.database.require_write_time([*refreshed, *departing], now)
        store.database.commit_native_file(records, events, source_id=source_id, path=path, digest=digest,
                                          imported_at=now.timestamp(), members=members, awaiting=awaiting,
                                          packing_receipt=receipt)


def native_source_identities(store: MemoryStore, consent_key: str, *, held: bool = False) -> frozenset[str]:
    """The source identities one consent unit's readable mirrors carry, or with ``held`` its held ones."""
    return store.database.native_source_identities(consent_key, held=held)


def native_paths_outside(store: MemoryStore, consent_key: str, folders) -> tuple[str, ...]:
    """The stored files of one consent unit's readable mirrors that lie in none of ``folders``, sorted."""
    from daecore.memory.native_import.reconcile import _path_within_or_equal

    folders = tuple(folders)
    return tuple(sorted({
        path for record in store.database.read_native_source_records(consent_key).values()
        if isinstance(path := record.metadata.get(SOURCE_PATH_KEY), str)
        and not any(_path_within_or_equal(path, folder) for folder in folders)
    }))


def move_native_source(store: MemoryStore, consent_key: str, from_id: str, to_id: str) -> int:
    """Move a consent unit's mirrors recorded under ``from_id``, and their files, to ``to_id``; return how many.

    Each memory keeps its id, incarnation, words and notes; only the identity it names changes. A file both
    identities hold keeps its later version, and the other version's memories wait for withdrawal.
    """
    from daecore.memory.records.validation import validate_record

    with store._locked():
        now = utc_now()
        records = [record for record in store.database.read_native_source_records(consent_key).values()
                   if record.metadata.get(SOURCE_ID_KEY) == from_id]
        if not records:
            return 0  # A file record always lists a memory, so none is left to move either.
        for record in records:
            record.metadata[SOURCE_ID_KEY] = to_id
            record.updated_at = now
            validate_record(record)
        store.database.require_write_time([record.id for record in records], now)
        events = [MemoryEvent(record_id=record.id, event_type=MemoryEventType.CREATED, created_at=now,
                              reason='native external memory moved to its source identity') for record in records]
        store.database.commit_native_source_move(records, events, from_id=from_id, to_id=to_id)
    return len(records)


def _preserve_native_notes(record: MemoryRecord, prior: MemoryRecord) -> None:
    """Carry current authorship, and the notes while the passage's own words stand.

    A note describes its passage's words: a change to the headings above them
    keeps it, and any change to the words deletes it, keeping nothing of it.
    """
    from daecore.memory.records.authorship import AUTHORS_KEY

    metadata = record.metadata
    authors = deepcopy((prior.metadata or {}).get(AUTHORS_KEY))
    if authors:
        metadata[AUTHORS_KEY] = authors
    from daecore.memory.records.origin_rights import mirrored_header_length

    notes = deepcopy((prior.metadata or {}).get(ANNOTATIONS_KEY) or [])
    same_words = prior.content[mirrored_header_length(prior):] == record.content[mirrored_header_length(record):]
    if notes and same_words:
        metadata[ANNOTATIONS_KEY] = notes
