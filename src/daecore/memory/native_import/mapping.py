"""Native file parsing and memory-record creation for imports."""
from __future__ import annotations

import hashlib
import os
import time
from collections import Counter, deque
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

from daecore import exception_text, file_read
from daecore.evidence_identity import EvidenceKind, derive
from daecore.input_budget import InputBudgetExceeded
from daecore.memory.consent import utc_timestamp
from daecore.memory.mirrored_documents import MAX_NATIVE_MEMORY_BYTES
from daecore.memory.native_import.contracts import (
    NativeImportReport,
    NativeMemoryChunk,
    NativeMemoryFile,
    NativeMemorySource,
    SkippedItem,
)
from daecore.memory.records.contracts import (
    ANNOTATIONS_KEY,
    MAX_MEMORY_CONTENT_BYTES,
    MemoryEventType,
)
from daecore.memory.records.coordinates import (
    Origin,
)
from daecore.memory.records.origin_rights import (
    CHUNK_COUNT_KEY,
    CHUNK_HASH_KEY,
    CHUNK_INDEX_KEY,
    CONTENT_HASH_KEY,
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


def _import_file(
    store: MemoryStore,
    source: NativeMemorySource,
    item: NativeMemoryFile,
    report: NativeImportReport,
    *,
    source_id: str,
    reproject_unchanged: bool,
) -> tuple[set[str], bool]:
    t_read = time.perf_counter()
    raw, mtime = _read_whole(item, source)
    written_at = _source_written_at(mtime)
    if raw is None:
        report.skipped.append(SkippedItem(
            item.path, f'over the {MAX_NATIVE_MEMORY_BYTES}-byte limit for one file',
        ))
        return set(), False
    if b'\0' in raw:
        report.errors.append(f'{item.path}: NUL bytes are not supported')
        return set(), False
    try:
        content = raw.decode('utf-8')
    except UnicodeDecodeError as exc:
        report.errors.append(f'{item.path}: invalid UTF-8: {exc}')
        return set(), False
    if not content.strip():
        return set(), True

    content_hash = 'sha256:' + hashlib.sha256(raw).hexdigest()
    report.add_stage_ms('read', (time.perf_counter() - t_read) * 1000.0)
    source_path = str(item.path)
    seen: set[str] = set()
    from daecore.parsers.native import native_file

    t_parse = time.perf_counter()
    try:
        passages = native_file(content, item.path).passages
    except InputBudgetExceeded:
        raise
    except Exception as exc:  # noqa: BLE001 - a file the parser cannot read keeps its previous passages
        report.errors.append(f'{item.path}: could not be read into passages: {exception_text.reason(exc)}')
        return set(), False
    chunks = [NativeMemoryChunk(content=passage.body, index=index, count=len(passages),
                                chunk_hash='sha256:' + hashlib.sha256(passage.body.encode('utf-8')).hexdigest(),
                                section_path=' > '.join(passage.headings) or None,
                                header_length=passage.header_length)
              for index, passage in enumerate(passages)]
    report.add_stage_ms('parse', (time.perf_counter() - t_parse) * 1000.0)
    try:
        if file_read.read_bounded_regular(item.path, max_bytes=MAX_NATIVE_MEMORY_BYTES, root=source.path) != raw:
            report.errors.append(
                f'{item.path}: source changed while it was being parsed; retrying later'
            )
            return set(), False
    except OSError as exc:
        report.errors.append(f'{item.path}: {exception_text.reason(exc)}')
        return set(), False
    complete = True
    unchanged_before = report.skipped_unchanged
    # Identity is decided for the WHOLE file before a single chunk is written:
    # matching one chunk at a time cannot tell "this heading was renamed" from
    # "this passage was deleted and another appeared".
    prior_mirrors = _prior_mirrors_for_file(store, source, source_path)
    if any(record.metadata.get(SOURCE_ID_KEY) != source_id for record in prior_mirrors):
        raise ValueError('stored native records belong to a different source identity')
    identities = assign_native_identities(source, item, chunks, prior_mirrors)

    for chunk in chunks:
        record_id, source_uid = identities[chunk.index]
        accepted = _import_chunk(
            store,
            source,
            item,
            chunk,
            content_hash,
            source_path,
            written_at,
            report,
            record_id=record_id,
            source_uid=source_uid,
            source_id=source_id,
            reproject_unchanged=reproject_unchanged,
        )
        if accepted:
            seen.add(record_id)
        else:
            complete = False
    if chunks and report.skipped_unchanged - unchanged_before == len(chunks):
        # Every chunk of this replayed file was byte-unchanged: the sync paid
        # read, parse, and compare for nothing new. Telemetry only.
        report.unchanged_replays += 1
    return seen, complete


def _prior_mirrors_for_file(
    store: MemoryStore,
    source: NativeMemorySource,
    source_path: str,
) -> list[Any]:
    """The mirrors stored for one source file."""
    return store.database.read_native_file_records(source.consent_key, source_path)


def _import_chunk(
    store: MemoryStore,
    source: NativeMemorySource,
    item: NativeMemoryFile,
    chunk: NativeMemoryChunk,
    content_hash: str,
    source_path: str,
    written_at: str,
    report: NativeImportReport,
    *,
    record_id: str,
    source_uid: str,
    source_id: str,
    reproject_unchanged: bool,
) -> bool:
    # Parser output is already bounded and must remain exact. Intake admits a
    # source by FILE size, but a section parser may prepend the document title
    # to every chunk it emits, so an admitted file can still produce a chunk
    # above the per-record ceiling. Refuse those chunks here, before any store
    # mutation: the ceiling is a hard bound and content is never truncated to fit.
    try:
        stored_content = validate_memory_content(chunk.content)
    except (TypeError, ValueError) as exc:
        size = len(chunk.content.encode('utf-8')) if isinstance(chunk.content, str) else 0
        if size > MAX_MEMORY_CONTENT_BYTES:
            report.skipped.append(SkippedItem(
                item.path,
                f'passage {chunk.index + 1} ({size} bytes) is over the '
                f'{MAX_MEMORY_CONTENT_BYTES}-byte limit for one memory',
            ))
        else:
            report.errors.append(f'{item.path}: {exception_text.reason(exc)}')
        return False
    t_compare = time.perf_counter()
    relative_path = _source_relative_key(source, item)
    existing = store.get(record_id)
    prior = existing
    # Identity and passage bytes prove whether the stored mirror still holds:
    # a periodic sync of stable native memories must stay cheap.
    bytes_unchanged = bool(
        existing
        and existing.metadata.get(CHUNK_HASH_KEY) == chunk.chunk_hash
        and existing.content == stored_content
    )
    if (
        bytes_unchanged
        and existing.metadata.get(CONTENT_HASH_KEY) == content_hash
        and existing.metadata.get(SOURCE_PATH_KEY) == source_path
        and existing.metadata.get(SOURCE_RELATIVE_PATH_KEY) == relative_path
        and existing.metadata.get(HEADER_LENGTH_KEY, 0) == chunk.header_length
        and existing.workspace_id == source.workspace_id
        and existing.metadata.get(SOURCE_WRITTEN_AT_KEY) is not None
    ):
        if reproject_unchanged:
            # Pending consent carries unfinished publication as well as import.
            # Requeue the same bytes without rewriting history.
            with store._locked():
                store.database.enqueue_projection(record_id)
        report.skipped_unchanged += 1
        report.add_stage_ms('compare', (time.perf_counter() - t_compare) * 1000.0)
        return True
    report.add_stage_ms('compare', (time.perf_counter() - t_compare) * 1000.0)
    # An unchanged passage may still need a new file hash, anchor or workspace
    # attribution; it keeps its incarnation while that provenance updates.
    metadata = {
        PROVENANCE_KEY: source.provenance,
        SOURCE_PATH_KEY: source_path,
        IMPORTED_AT_KEY: utc_timestamp(),
        SOURCE_WRITTEN_AT_KEY: written_at,
        '_daecore_imported_prefix': item.prefix,
        CONTENT_HASH_KEY: content_hash,
        CHUNK_HASH_KEY: chunk.chunk_hash,
        SOURCE_KIND_KEY: source.kind,
        SOURCE_CONSENT_KEY: source.consent_key,
        SOURCE_ID_KEY: source_id,
        SOURCE_RELATIVE_PATH_KEY: relative_path,
        IMPORTED_SOURCE_UID_KEY: source_uid,
        CHUNK_INDEX_KEY: chunk.index,
        CHUNK_COUNT_KEY: chunk.count,
    }
    if chunk.section_path:
        metadata[PARSER_SECTION_PATH_KEY] = chunk.section_path
    if chunk.header_length:
        metadata[HEADER_LENGTH_KEY] = chunk.header_length
    now = datetime.now(tz=UTC)
    # Imported records are mirrored projections: the external source owns
    # their content and liveness, so they carry no Daecore tier, attention,
    # or lifecycle deadline. The schema layer enforces that; nothing is
    # stamped here.
    identity = {'incarnation_id': prior.incarnation_id} if bytes_unchanged else {}
    record = MemoryRecord(
        id=record_id,
        content=stored_content,
        origin=Origin.IMPORTED,
        origin_subtype=source.kind,
        workspace_id=source.workspace_id,
        **identity,
        evidence={
            'source_path': source_path,
            'content_hash': content_hash,
            'chunk_hash': chunk.chunk_hash,
            'provenance': source.provenance,
        },
        metadata=metadata,
        created_at=prior.created_at if prior else now,
        updated_at=now,
    )
    t_write = time.perf_counter()
    try:
        _save_native_record(
            store,
            record,
            event_type=MemoryEventType.CREATED,
            reason=(
                'native external memory imported'
                if prior is None
                else 'native external memory refreshed'
            ),
        )
    finally:
        report.add_stage_ms('write', (time.perf_counter() - t_write) * 1000.0)
    if prior is None:
        report.records_imported += 1
    else:
        report.records_updated += 1
    return True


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
) -> dict[int, tuple[str, str]]:
    """Decide which stored mirror each parsed passage IS, for the whole file before anything writes.

    A passage is its heading lines (the headings above it) and its own words. Strongest evidence first:

    * the same heading lines and words: the passage stood still, or moved with its section; copies of one passage
      keep their identities in file order, as many as both versions hold;
    * the same own heading and words, found once in each whole version: a heading above it was renamed;
    * the same words, found once in each whole version: the passage moved, or its own heading was renamed;
    * the same heading lines, holding one unclaimed passage in both versions: its words were edited in place; a
      passage without a heading has no such evidence, short of a file that holds one passage in both versions.

    Where nothing decides, a fresh identity beats moving a note by guesswork: anything left mints one, and anything
    stored and unclaimed falls to the ordinary withdrawal path. A withdrawn mirror is deleted, so the same words
    returning mint the identity they had; the notes and history of the deleted mirror do not come back with it.
    """
    from daecore.memory.records.origin_rights import mirrored_header_length

    positions = {}
    for record in prior:
        position = (record.metadata or {}).get(CHUNK_INDEX_KEY)
        positions[record.id] = position if type(position) is int and position >= 0 else len(prior)
    stored = sorted(prior, key=lambda record: (positions[record.id], record.id))
    old = [_passage_key(record.content, mirrored_header_length(record)) for record in stored]
    new = [_passage_key(chunk.content, chunk.header_length) for chunk in chunks]
    matched = _match_passages(old, new)

    taken = {record.id for record in prior}
    assigned: dict[int, tuple[str, str]] = {}
    for index, held in matched.items():
        record = stored[held]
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


def _match_passages(old: list[tuple[str, str]], new: list[tuple[str, str]]) -> dict[int, int]:
    """Which stored passage each new passage is, both by position in their lists, as
    :func:`assign_native_identities` orders the evidence."""
    matched: dict[int, int] = {}
    claimed: set[int] = set()

    def pair(index: int, held: int) -> None:
        matched[index] = held
        claimed.add(held)

    copies: dict[tuple[str, str], deque[int]] = {}
    for held, passage in enumerate(old):
        copies.setdefault(passage, deque()).append(held)
    for index, passage in enumerate(new):
        if held_copies := copies.get(passage):
            pair(index, held_copies.popleft())
    # Unique in each whole version, not merely among what is left: a key two stored passages share proves neither.
    for key_of in (_own_heading_and_words, _words):
        stored_keys = Counter(key_of(passage) for passage in old)
        new_keys = Counter(key_of(passage) for passage in new)
        unique = {key_of(passage): held for held, passage in enumerate(old) if stored_keys[key_of(passage)] == 1}
        for index, passage in enumerate(new):
            held = unique.get(key_of(passage))
            if index not in matched and held is not None and held not in claimed and new_keys[key_of(passage)] == 1:
                pair(index, held)
    stored_frames: dict[str, list[int]] = {}
    new_frames: dict[str, list[int]] = {}
    for held, (frame, _) in enumerate(old):
        if frame and held not in claimed:
            stored_frames.setdefault(frame, []).append(held)
    for index, (frame, _) in enumerate(new):
        if frame and index not in matched:
            new_frames.setdefault(frame, []).append(index)
    for frame, found in new_frames.items():
        if len(found) == 1 and len(stored_frames.get(frame, ())) == 1:
            pair(found[0], stored_frames[frame][0])
    if len(old) == len(new) == 1 and not matched:
        pair(0, 0)
    return matched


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


def _save_native_record(
    store: MemoryStore,
    record: MemoryRecord,
    *,
    event_type: MemoryEventType,
    reason: str,
) -> None:
    # Cross-field schema validation belongs on every persistence path, not just
    # the canonical MemoryWriter.remember() write. Native imports construct
    # ``MemoryRecord`` directly without going through ``MemoryWriter.remember``, so
    # call ``validate_record`` here to keep enum-membership + temporal-ordering
    # invariants enforced consistently across all write entrypoints.
    from daecore.memory.records.validation import validate_record

    with store._locked():
        # Source preparation runs outside this lock; the notes carried are
        # the ones current at commit.
        prior = store.get(record.id)
        if prior is None and store.database.record_exists(record.id):
            from daecore.memory.canonical.errors import MemoryStoreIntegrityError

            raise MemoryStoreIntegrityError(
                f'native refresh cannot replace unreadable record {record.id}'
            )
        # Use the commit clock after all unlocked preparation. Notes
        # added in between must precede this correction chronologically.
        record.updated_at = datetime.now(tz=UTC)
        if prior is None:
            record.created_at = record.updated_at
        else:
            store.database.require_write_time([record.id], record.updated_at)
            # The file clock belongs to these section bytes, not to a
            # later edit elsewhere in the file. Use the fresh record.
            if prior.content == record.content:
                written = prior.metadata.get(SOURCE_WRITTEN_AT_KEY)
                if written is not None:
                    record.metadata[SOURCE_WRITTEN_AT_KEY] = written
            _preserve_native_notes(record, prior)
        validate_record(record)
        store._database.commit_correction([record], [MemoryEvent(
            record_id=record.id,
            event_type=event_type,
            created_at=record.updated_at,
            reason=reason,
        )])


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
