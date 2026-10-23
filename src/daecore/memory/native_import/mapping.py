"""Native file parsing and memory-record creation for imports."""
from __future__ import annotations

import hashlib
import os
import re
import time
from collections.abc import Callable
from copy import deepcopy
from datetime import UTC, datetime
from functools import cache, partial
from typing import TYPE_CHECKING, Any

from daecore import exception_text, file_read
from daecore.chunking.structural import validate_header_length
from daecore.classifier_inputs import memory_input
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
    ANNOTATIONS_CAP,
    ANNOTATIONS_KEY,
    ANNOTATIONS_STALE_KEY,
    MAX_MEMORY_CONTENT_BYTES,
    MemoryEventType,
)
from daecore.memory.records.coordinates import (
    ContentType,
    Origin,
    has_complete_facet_stamp,
    primary_content_type,
)
from daecore.memory.records.origin_rights import (
    HEADER_LENGTH_KEY,
    IMPORTED_AT_KEY,
    IMPORTED_SOURCE_UID_KEY,
    SOURCE_ID_KEY,
    SOURCE_RELATIVE_PATH_KEY,
    SOURCE_WRITTEN_AT_KEY,
)
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
    validate_memory_content,
)
from daecore.memory.store import MemoryStore

if TYPE_CHECKING:
    from daecore.documents.outline import DocumentOutline
    from daecore.inference.roles.classifier import FacetClassifier


# Mirrored memory chunks are read back as recall excerpts, so each one opens
# with the file's title and its frontmatter description and starts at a
# paragraph. Corpus documents keep the default windowed geometry; changing it
# there would re-embed every indexed chunk.
NATIVE_PARSER_OPTIONS: dict[str, object] = {
    'chunking': 'paragraph',
    'lead_field': 'description',
}


def _str_or_none(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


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
    classifier: FacetClassifier | None,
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
    t_parse = time.perf_counter()
    chunks = _parse_native_chunks(source, item, raw, content)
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

    @cache
    def source_outline() -> DocumentOutline:
        # Only notes quoting their changed passage need this parse. Share it
        # across the file, using the exact capture checked against the parser.
        from daecore.document_formats import MARKDOWN_DOCUMENT_SUFFIXES
        from daecore.documents.outline import outline_document
        from daecore.documents.text import normalize_document_text

        return outline_document(normalize_document_text(content),
                                markdown=item.path.suffix.lower() in MARKDOWN_DOCUMENT_SUFFIXES)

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
            classifier,
            record_id=record_id,
            source_uid=source_uid,
            source_id=source_id,
            reproject_unchanged=reproject_unchanged,
            source_words=partial(_source_passage, source_outline, chunk),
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
    """Current matches and reserved withdrawn identities for one source file."""
    return store.backend.read_native_file_records(source.consent_key, source_path)


def _parse_native_chunks(
    source: NativeMemorySource,
    item: NativeMemoryFile,
    raw: bytes,
    content: str,
) -> list[NativeMemoryChunk]:
    try:
        from daecore.parsers.auto import parse_auto_capture

        # Parse the bounded capture itself: the file may have grown since.
        raw_chunks = parse_auto_capture(
            item.path,
            raw,
            source.provenance,
            NATIVE_PARSER_OPTIONS,
            source.path,
        ).chunks
    except InputBudgetExceeded:
        raise
    except Exception:  # noqa: BLE001 - parser failure must not drop import
        raw_chunks = []

    chunks: list[NativeMemoryChunk] = []
    if not raw_chunks:
        stripped = content.strip()
        if stripped:
            chunks.append(_native_chunk_from_content(stripped, index=0, count=1))
        return chunks

    usable = [
        chunk for chunk in raw_chunks
        if str(chunk.get('content') or '').strip()
    ]
    if not usable:
        stripped = content.strip()
        if stripped:
            chunks.append(_native_chunk_from_content(stripped, index=0, count=1))
        return chunks
    count = len(usable)
    for index, raw_chunk in enumerate(usable):
        raw_content = str(raw_chunk.get('content') or '')
        chunk_content = raw_content.strip()
        # Apply the same whitespace removal to the recorded character boundary.
        leading = len(raw_content) - len(raw_content.lstrip())
        frame = validate_header_length(raw_content, raw_chunk.get('header_length', 0))
        header_length = min(max(frame - leading, 0), len(chunk_content))
        chunks.append(NativeMemoryChunk(
            content=chunk_content,
            index=index,
            count=count,
            chunk_hash='sha256:' + hashlib.sha256(
                chunk_content.encode('utf-8')
            ).hexdigest(),
            section_path=_str_or_none(raw_chunk.get('section_path')),
            title=_str_or_none(raw_chunk.get('title')),
            date=_str_or_none(raw_chunk.get('date')),
            parser_type=_str_or_none(raw_chunk.get('type')),
            parser_source_path=_str_or_none(raw_chunk.get('source_path')),
            header_length=header_length,
        ))
    return chunks


def _native_chunk_from_content(content: str, *, index: int, count: int) -> NativeMemoryChunk:
    return NativeMemoryChunk(
        content=content,
        index=index,
        count=count,
        chunk_hash='sha256:' + hashlib.sha256(content.encode('utf-8')).hexdigest(),
    )


def _classify_import(
    content: str,
    classifier: FacetClassifier | None,
) -> tuple[list[str], dict[str, float] | None, str | None, str | None]:
    """Classify imported content into routing facets (classify-only).

    Returns ``(types, facet_posteriors, classifier_version, tau_version)``. With
    no staged classifier — or on a classify error — degrades to the observation
    residual with no posteriors, identical to a no-model write.
    Never raises; an import must not be blocked by classifier availability."""
    if classifier is None:
        return (['observation'], None, None, None)
    try:
        stamps = classifier.classify(content)
    except Exception:  # noqa: BLE001 — classify must never block an import
        return (['observation'], None, None, None)
    return (
        list(stamps.content_types),
        dict(stamps.posteriors),
        stamps.classifier_version,
        stamps.tau_version,
    )


def _import_chunk(
    store: MemoryStore,
    source: NativeMemorySource,
    item: NativeMemoryFile,
    chunk: NativeMemoryChunk,
    content_hash: str,
    source_path: str,
    written_at: str,
    report: NativeImportReport,
    classifier: FacetClassifier | None,
    *,
    record_id: str,
    source_uid: str,
    source_id: str,
    reproject_unchanged: bool,
    source_words: Callable[[], tuple[str, ...]],
) -> bool:
    # Classify-only: the classifier is the sole source of an
    # imported record's routing facets — and therefore of its lifecycle tier,
    # not its canonical bytes. Parser output is already bounded and must remain
    # exact. The declared type survives as provenance (declared_types +
    # metadata['type']); fail-soft to the observation residual when no
    # classifier is staged.
    #
    # Intake admits a source by FILE size, but a section parser may prepend the
    # document title to every chunk it emits, so an admitted file can still
    # produce a chunk above the per-record ceiling. Refuse those chunks here,
    # before classification and before any store mutation: the ceiling is a hard
    # bound and content is never truncated to fit.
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
    # Identity and passage bytes prove whether classification can be reused.
    # Check them before model inference: a periodic sync
    # of stable native memories must be cheap and must not exercise an
    # accelerator merely to discard the result below.
    bytes_unchanged = bool(
        existing
        and existing.is_current
        and existing.metadata.get('_daecore_chunk_hash') == chunk.chunk_hash
        and existing.content == stored_content
    )
    if (
        bytes_unchanged
        and existing.metadata.get('_daecore_content_hash') == content_hash
        and existing.metadata.get('_daecore_source_path') == source_path
        and existing.metadata.get(SOURCE_RELATIVE_PATH_KEY) == relative_path
        and existing.metadata.get(HEADER_LENGTH_KEY, 0) == chunk.header_length
        and existing.workspace_id == source.workspace_id
        and existing.metadata.get(SOURCE_WRITTEN_AT_KEY) is not None
    ):
        if reproject_unchanged:
            # Pending consent carries unfinished publication as well as import.
            # Requeue the same bytes without rewriting history or classification.
            with store._locked():
                store.backend.enqueue_projection(record_id)
        elif classifier is not None and not _stamped(existing):
            # An earlier inference failed: give the unchanged passage the
            # durable background stage instead of rewriting it. A replay
            # restores publication first; a later ordinary pass queues this.
            with store._locked():
                if store.backend.queue_classification(record_id):
                    report.classification_deferred += 1
        report.skipped_unchanged += 1
        report.add_stage_ms('compare', (time.perf_counter() - t_compare) * 1000.0)
        return True
    report.add_stage_ms('compare', (time.perf_counter() - t_compare) * 1000.0)
    if bytes_unchanged:
        # An unchanged passage may need a new file hash, anchor or workspace
        # attribution. Preserve its incarnation and classification while
        # updating that provenance; only changed passages need inference.
        routing_types = list(existing.content_types)
        facet_posteriors = dict(existing.facet_posteriors or {})
        classifier_version = existing.classifier_version
        tau_version = existing.tau_version
    else:
        t_classify = time.perf_counter()
        routing_types, facet_posteriors, classifier_version, tau_version = _classify_import(
            memory_input(stored_content), classifier,
        )
        report.add_stage_ms('classify', (time.perf_counter() - t_classify) * 1000.0)
    # A classifier that could not stamp the passage, such as one waiting on a
    # busy accelerator, hands it to the durable background stage, which
    # retries; with no classifier at all it stays for reclassification.
    defer_classification = classifier is not None and not has_complete_facet_stamp(
        routing_types, facet_posteriors or None, classifier_version, tau_version,
    )
    metadata = {
        'type': item.memory_type,
        '_daecore_provenance': source.provenance,
        '_daecore_source_path': source_path,
        IMPORTED_AT_KEY: utc_timestamp(),
        SOURCE_WRITTEN_AT_KEY: written_at,
        '_daecore_imported_prefix': item.prefix,
        '_daecore_content_hash': content_hash,
        '_daecore_chunk_hash': chunk.chunk_hash,
        '_daecore_source_kind': source.kind,
        '_daecore_source_consent_key': source.consent_key,
        SOURCE_ID_KEY: source_id,
        SOURCE_RELATIVE_PATH_KEY: relative_path,
        IMPORTED_SOURCE_UID_KEY: source_uid,
        '_daecore_parser': 'auto',
        '_daecore_parser_source_path': chunk.parser_source_path,
        '_daecore_chunk_index': chunk.index,
        '_daecore_chunk_count': chunk.count,
    }
    if chunk.section_path:
        metadata['_daecore_parser_section_path'] = chunk.section_path
    if chunk.title:
        metadata['_daecore_parser_title'] = chunk.title
    if chunk.date:
        metadata['_daecore_parser_date'] = chunk.date
    if chunk.parser_type:
        metadata['_daecore_parser_type'] = chunk.parser_type
    if chunk.header_length:
        metadata[HEADER_LENGTH_KEY] = chunk.header_length
    primary = primary_content_type(routing_types) or ContentType.OBSERVATION.value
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
        content_types=routing_types,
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
        content_type=primary,
        facet_posteriors=facet_posteriors,
        classifier_version=classifier_version,
        tau_version=tau_version,
        declared_types=[item.memory_type],
    )
    t_write = time.perf_counter()
    try:
        _save_native_record(
            store,
            record,
            source_words=source_words,
            event_type=MemoryEventType.CREATED,
            reason=(
                'native external memory imported'
                if prior is None
                else 'native external memory refreshed'
            ),
            classify=defer_classification,
        )
    finally:
        report.add_stage_ms('write', (time.perf_counter() - t_write) * 1000.0)
    if prior is None:
        report.records_imported += 1
    else:
        report.records_updated += 1
    if defer_classification:
        report.classification_deferred += 1
    return True


def _stamped(record: MemoryRecord) -> bool:
    return has_complete_facet_stamp(
        record.content_types, record.facet_posteriors, record.classifier_version, record.tau_version,
    )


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


def body_signal(content: str, *, title: str | None = None) -> str:
    """One passage's words with its own heading removed.

    A section parser emits the heading as part of the body it produces, so
    renaming a heading changes the chunk's words as well as its position --
    every positional and content signal at once. What is left underneath is
    what recognises "same passage, new heading", which is the edit that used to
    orphan a mirror and everything attached to it.
    """
    text = (content or '').replace('\r\n', '\n')
    # Paragraph chunks prepend the title, optionally followed by the source
    # description. Ignore the title frame, but retain the description as body
    # evidence: changing that field is more than renaming a heading.
    description = ''
    if title and text.startswith(title + '\n\n'):
        text = text[len(title) + 2:]
    elif title and text.startswith(title + ' — '):
        lead, separator, body = text.partition('\n\n')
        if separator:
            description = lead[len(title) + 3:]
            text = body
    first, _, rest = text.partition('\n')
    # Match the parser's actual heading shape; hashtags and seven-hash lines
    # are ordinary body text and cannot disappear from this comparison.
    if re.fullmatch(r'#{1,6} .+', first):
        text = rest
    return hashlib.sha256((description + '\0' + text.strip()).encode('utf-8')).hexdigest()


def assign_native_identities(
    source: NativeMemorySource,
    item: NativeMemoryFile,
    chunks: list[NativeMemoryChunk],
    prior: list[Any],
) -> dict[int, tuple[str, str]]:
    """Decide which stored mirror each parsed chunk IS, before anything writes.

    Four matches, strongest first:

    * same heading -- the passage was edited where it stands;
    * same words -- the passage moved, heading and all;
    * same words with its heading removed -- the heading was renamed, which a
      section parser expresses by changing the body it emits, so every other
      signal moves at once;
    * same position in a file whose shape did not change -- a parser that
      emits one chunk per FILE has no heading and no stable words to match on,
      and its single chunk is the file.

    Anything left over is genuinely new and mints a fresh identity; anything
    stored and unclaimed falls to the ordinary withdrawal path.

    Only current mirrors are matched. Withdrawn identities are reserved, so
    a restored passage cannot reactivate the deleted passage's attachments.

    Ties break on the nearest stored position, so a file that repeats a
    passage keeps its copies in the order they were already in.
    """
    claimed: set[str] = set()
    assigned: dict[int, tuple[str, str]] = {}
    reserved = {record.id for record in prior}
    current = [record for record in prior if record.is_current]
    positions = {record.id: (record.metadata or {}).get('_daecore_chunk_index') for record in current}
    positions = {key: value for key, value in positions.items() if type(value) is int and value >= 0}

    def _identity(record: Any) -> tuple[str, str]:
        claimed.add(record.id)
        return record.id, str((record.metadata or {}).get(IMPORTED_SOURCE_UID_KEY) or '')

    def _nearest(candidates: list[Any], index: int) -> Any | None:
        open_ones = [record for record in candidates if record.id not in claimed]
        if not open_ones:
            return None
        return min(
            open_ones,
            key=lambda record: (
                abs(positions[record.id] - index) if record.id in positions else float('inf'),
                record.id,
            ),
        )

    by_section: dict[str, list[Any]] = {}
    by_words: dict[str, list[Any]] = {}
    by_body: dict[str, list[Any]] = {}
    for record in current:
        metadata = record.metadata or {}
        section = metadata.get('_daecore_parser_section_path')
        if isinstance(section, str) and section:
            by_section.setdefault(section, []).append(record)
        words = metadata.get('_daecore_chunk_hash')
        if isinstance(words, str) and words:
            by_words.setdefault(words, []).append(record)
        by_body.setdefault(body_signal(
            record.content, title=metadata.get('_daecore_parser_title'),
        ), []).append(record)

    for lookup, key_of in (
        (by_section, lambda chunk: chunk.section_path),
        (by_words, lambda chunk: chunk.chunk_hash),
        (by_body, lambda chunk: body_signal(chunk.content, title=chunk.title)),
    ):
        for chunk in chunks:
            if chunk.index in assigned:
                continue
            key = key_of(chunk)
            if not key:
                continue
            match = _nearest(lookup.get(key, []), chunk.index)
            if match is not None:
                assigned[chunk.index] = _identity(match)

    if len(current) == len(chunks):
        # The file still has the shape it had. A whole-file parser's chunk
        # carries no heading and its words change with any edit, so position
        # is the only thing tying the new version to the old -- and while the
        # count holds, position is exactly what it used to mean.
        by_position = {
            positions[record.id]: record for record in current if record.id in positions
        }
        for chunk in chunks:
            if chunk.index in assigned:
                continue
            match = by_position.get(chunk.index)
            if match is not None and match.id not in claimed:
                assigned[chunk.index] = _identity(match)

    minted: dict[str, int] = {}
    for chunk in chunks:
        if chunk.index in assigned:
            continue
        occurrence = minted.get(chunk.chunk_hash, 0)
        record_id = _native_record_id(source, item, chunk, occurrence=occurrence)
        while record_id in reserved:
            occurrence += 1
            record_id = _native_record_id(source, item, chunk, occurrence=occurrence)
        minted[chunk.chunk_hash] = occurrence + 1
        reserved.add(record_id)
        assigned[chunk.index] = (
            record_id,
            _native_source_uid(source, item, chunk, occurrence=occurrence),
        )
    return assigned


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
    source_words: Callable[[], tuple[str, ...]],
    classify: bool = False,
) -> None:
    # Cross-field schema validation belongs on every persistence path, not just
    # the canonical Engine.remember() write. Native imports construct
    # ``MemoryRecord`` directly without going through ``Engine.remember``, so
    # call ``validate_record`` here to keep enum-membership + temporal-ordering
    # invariants enforced consistently across all write entrypoints.
    from daecore.memory.records.validation import validate_record
    captured = cache(source_words)
    checked_quotes: dict[str, bool] = {}
    while True:
        with store._locked():
            # Classification and source preparation run outside this lock.
            # Read the latest notes on every attempt; a concurrent annotation
            # can introduce a quote that still needs checking against capture.
            prior = store.get(record.id)
            if prior is None and store.backend.record_exists(record.id):
                from daecore.memory.canonical.errors import MemoryStoreIntegrityError

                raise MemoryStoreIntegrityError(
                    f'native refresh cannot replace unreadable record {record.id}'
                )
            needed = {
                quote for note in (prior.metadata or {}).get(ANNOTATIONS_KEY) or []
                for quote in _note_self_quotes(note, record.id) if quote is not None
            } if prior is not None and prior.content != record.content else set()
            if needed <= checked_quotes.keys():
                # Use the commit clock after all unlocked preparation. Notes
                # added in between must precede this correction chronologically.
                record.updated_at = datetime.now(tz=UTC)
                if prior is None:
                    record.created_at = record.updated_at
                else:
                    store.backend.require_write_time([record.id], record.updated_at)
                    # The file clock belongs to these section bytes, not to a
                    # later edit elsewhere in the file. Use the fresh record.
                    if prior.is_current and prior.content == record.content:
                        written = prior.metadata.get(SOURCE_WRITTEN_AT_KEY)
                        if written is not None:
                            record.metadata[SOURCE_WRITTEN_AT_KEY] = written
                    _preserve_native_notes(record, prior, checked_quotes=checked_quotes)
                validate_record(record)
                store._backend.commit_correction([record], [MemoryEvent(
                    record_id=record.id,
                    event_type=event_type,
                    created_at=record.updated_at,
                    reason=reason,
                )], classify=classify)
                return
        # The outline, passage location and quote scans use immutable captured
        # source bytes. Retain only the current notes' checks, so concurrent
        # note edits cannot grow this preparation cache without bound.
        checked_quotes = {
            quote: checked_quotes[quote] if quote in checked_quotes else _source_quote_holds(captured(), quote)
            for quote in needed
        }


def _preserve_native_notes(record: MemoryRecord, prior: MemoryRecord, *, checked_quotes: dict[str, bool]) -> None:
    """Carry current authorship and keep notes tied to the text they describe."""
    from daecore.memory.records.authorship import AUTHORS_KEY

    metadata = record.metadata
    authors = deepcopy((prior.metadata or {}).get(AUTHORS_KEY))
    if authors:
        metadata[AUTHORS_KEY] = authors
    stale = deepcopy((prior.metadata or {}).get(ANNOTATIONS_STALE_KEY) or [])
    active = []
    unchanged = prior.content == record.content
    same_body = body_signal(
        prior.content, title=(prior.metadata or {}).get('_daecore_parser_title'),
    ) == body_signal(record.content, title=metadata.get('_daecore_parser_title'))
    for note in deepcopy((prior.metadata or {}).get(ANNOTATIONS_KEY) or []):
        words_hold, anchored = (True, False) if unchanged else _quoted_words(note, record.id, checked_quotes)
        if unchanged or (words_hold and (same_body or anchored)):
            active.append(note)
        else:
            stale.append(note)
    if active:
        metadata[ANNOTATIONS_KEY] = active
    if stale:
        metadata[ANNOTATIONS_STALE_KEY] = stale[-ANNOTATIONS_CAP:]


def _source_passage(source_outline: Callable[[], DocumentOutline], chunk: NativeMemoryChunk) -> tuple[str, ...]:
    """The captured passage and its real enclosing headings, each counted once.

    Headings outside the passage are separate regions: intervening paragraphs
    do not become evidence for this note. An unplaceable passage provides no
    evidence for keeping a quote anchored through an edit.
    """
    from daecore.documents.locators import passage_span

    outline = source_outline()
    raw = outline.text.encode('utf-8')
    words = chunk.content[chunk.header_length:]
    span = passage_span(outline, words)
    if span is None and chunk.section_path:
        # A repeated body is still placeable when the parser's actual heading
        # path identifies one section. Part labels are parser framing, not
        # headings; require the remaining breadcrumb to match source headings.
        sections = {chunk.section_path, re.sub(r' \(part \d+/\d+\)$', '', chunk.section_path)}
        breadcrumbs: dict[int, tuple[str, ...]] = {0: ()}

        @cache
        def matches(path: tuple[str, ...], section: str) -> bool:
            if not path:
                return False
            title = path[-1]
            if section == title:
                return True
            suffix = ' > ' + title
            return section.endswith(suffix) and matches(path[:-1], section[:-len(suffix)])

        candidates = []
        for heading in outline.entries[1:]:
            title = raw[heading.start:heading.heading_end].decode('utf-8').strip()
            # The passage parser trims ATX padding but keeps inline Markdown
            # and closing hashes. The outline's rendered title loses those,
            # so match its source heading using the parser's whitespace rule.
            if title.startswith('#'):
                title = '#' * heading.level + ' ' + title.lstrip('#').strip()
            parent = breadcrumbs[heading.parent or 0]
            breadcrumb = (*parent, title)
            breadcrumbs[heading.ordinal] = breadcrumb
            if any(matches(breadcrumb, section) for section in sections):
                candidates.append(heading)
                if len(candidates) == 2:
                    break
        if len(candidates) == 1:
            span = passage_span(outline, words, within=candidates[0])
    if span is None:
        return ()
    first, last = span
    regions = [(first, last)]
    entry = next(entry for entry in reversed(outline.entries) if entry.start <= first)
    while entry.ordinal:
        if entry.heading_end <= first:
            if not raw[entry.heading_end:regions[0][0]].strip():
                regions[0] = entry.start, regions[0][1]
            else:
                regions.insert(0, (entry.start, entry.heading_end))
        entry = outline.entries[entry.parent or 0]
    return tuple(raw[start:end].decode('utf-8') for start, end in regions)


def _note_self_quotes(note: dict[str, Any], record_id: str) -> list[str | None]:
    return [citation['target_quote'] for citation in note.get('citations') or []
            if citation['target_id'] == record_id]


def _source_quote_holds(source_words: tuple[str, ...], quote: str) -> bool:
    """Exactly one captured region contains the quote exactly once."""
    from daecore.memory.records.citations import CitationError, quote_span

    matches = 0
    for words in source_words:
        try:
            quote_span(words, quote, role='target_quote', within='the note file')
        except CitationError as exc:
            if exc.code != 'quote_not_found':
                return False
        else:
            matches += 1
    return matches == 1


def _quoted_words(
    note: dict[str, Any], record_id: str, checked_quotes: dict[str, bool],
) -> tuple[bool, bool]:
    """Whether a note's quotes of its own passage all still hold, and whether
    those quotes alone anchor it.

    A note describes the words of its passage. One that quotes every word it
    cites from the passage is anchored to them: it stays through edits
    elsewhere and goes when any quoted word is gone or no longer unique.
    Otherwise it follows the passage's words, so a heading-only edit keeps it.
    A citation's locator is never rewritten; reads judge what changed around
    the words.
    """
    quotes = _note_self_quotes(note, record_id)
    words_hold = all(quote is None or checked_quotes[quote] for quote in quotes)
    return words_hold, words_hold and bool(quotes) and None not in quotes
