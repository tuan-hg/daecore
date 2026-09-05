"""Native file parsing and memory-record creation for imports."""
from __future__ import annotations

import hashlib
import time
from copy import deepcopy
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from daecore.evidence_identity import EvidenceKind, derive
from daecore.memory.coordinate_runtime import (
    IMPORTED_AT_KEY,
    IMPORTED_SOURCE_UID_KEY,
    SOURCE_WRITTEN_AT_KEY,
)
from daecore.memory.coordinates import (
    ContentType,
    Origin,
    primary_content_type,
)
from daecore.memory.native_import.consent import _utc_now
from daecore.memory.schema import (
    ANNOTATIONS_CAP,
    ANNOTATIONS_KEY,
    ANNOTATIONS_STALE_KEY,
    MAX_MEMORY_CONTENT_BYTES,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    validate_memory_content,
)
from daecore.memory.store import MemoryStore

if TYPE_CHECKING:
    from daecore.inference.classifier import FacetClassifier
    from daecore.memory.native_import import (
        NativeImportReport,
        NativeMemoryChunk,
        NativeMemoryFile,
        NativeMemorySource,
    )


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


def _source_written_at(item: NativeMemoryFile) -> str:
    """The file's modification time, in the shape the import stamp uses."""
    written = datetime.fromtimestamp(item.path.stat().st_mtime, tz=UTC)
    return written.isoformat(timespec='seconds').replace('+00:00', 'Z')


def _import_file(
    store: MemoryStore,
    source: NativeMemorySource,
    item: NativeMemoryFile,
    report: NativeImportReport,
    classifier: FacetClassifier | None,
) -> tuple[set[str], bool]:
    import daecore.memory.native_import as _pkg
    t_read = time.perf_counter()
    raw = item.path.read_bytes()
    written_at = _source_written_at(item)
    if len(raw) > _pkg.MAX_NATIVE_MEMORY_BYTES:
        report.skipped_oversize += 1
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
    chunks = _parse_native_chunks(source, item, content)
    report.add_stage_ms('parse', (time.perf_counter() - t_parse) * 1000.0)
    try:
        if item.path.read_bytes() != raw:
            report.errors.append(
                f'{item.path}: source changed while it was being parsed; retrying later'
            )
            return set(), False
    except OSError as exc:
        report.errors.append(f'{item.path}: {type(exc).__name__}: {exc}')
        return set(), False
    complete = True
    unchanged_before = report.skipped_unchanged
    for chunk in chunks:
        record_id = _native_record_id(source, item, chunk)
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


def _parse_native_chunks(
    source: NativeMemorySource,
    item: NativeMemoryFile,
    content: str,
) -> list[NativeMemoryChunk]:
    import daecore.memory.native_import as _pkg
    try:
        from daecore.parsers.auto import parse_auto
        raw_chunks = parse_auto(
            item.path,
            source.provenance,
            NATIVE_PARSER_OPTIONS,
            source.path,
        )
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
        chunk_content = str(raw_chunk.get('content') or '').strip()
        chunks.append(_pkg.NativeMemoryChunk(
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
        ))
    return chunks


def _native_chunk_from_content(content: str, *, index: int, count: int) -> NativeMemoryChunk:
    import daecore.memory.native_import as _pkg
    return _pkg.NativeMemoryChunk(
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
        if (
            isinstance(chunk.content, str)
            and len(chunk.content.encode('utf-8')) > MAX_MEMORY_CONTENT_BYTES
        ):
            report.skipped_oversize += 1
        else:
            report.errors.append(f'{item.path}: {type(exc).__name__}: {exc}')
        return False
    record_id = _native_record_id(source, item, chunk)
    t_compare = time.perf_counter()
    existing = store.get(record_id)
    prior = existing
    # Identity and source bytes are sufficient to prove that this mirrored
    # record is unchanged. Check them before model inference: a periodic sync
    # of stable native memories must be cheap and must not exercise an
    # accelerator merely to discard the result below.
    bytes_unchanged = bool(
        existing
        and existing.is_current
        and existing.metadata.get('_daecore_content_hash') == content_hash
        and existing.metadata.get('_daecore_chunk_hash') == chunk.chunk_hash
        and existing.content == stored_content
    )
    if (
        bytes_unchanged
        and existing.metadata.get('_daecore_source_path') == source_path
        and existing.workspace_id == source.workspace_id
    ):
        report.skipped_unchanged += 1
        report.add_stage_ms('compare', (time.perf_counter() - t_compare) * 1000.0)
        return True
    report.add_stage_ms('compare', (time.perf_counter() - t_compare) * 1000.0)
    if bytes_unchanged:
        # Same bytes under a different local anchor or workspace attribution:
        # one already-consented local source moved without changing content.
        # Re-anchor its own mirror in place — same identity, same incarnation,
        # and the classification it already carries — without touching the
        # model. Transferred historical families never enter this import path.
        routing_types = list(existing.content_types)
        facet_posteriors = dict(existing.facet_posteriors or {})
        classifier_version = existing.classifier_version
        tau_version = existing.tau_version
    else:
        t_classify = time.perf_counter()
        routing_types, facet_posteriors, classifier_version, tau_version = _classify_import(
            chunk.content, classifier,
        )
        report.add_stage_ms('classify', (time.perf_counter() - t_classify) * 1000.0)
    source_uid = _native_source_uid(source, item, chunk)
    metadata = {
        'type': item.memory_type,
        '_daecore_provenance': source.provenance,
        '_daecore_source_path': source_path,
        IMPORTED_AT_KEY: _utc_now(),
        SOURCE_WRITTEN_AT_KEY: written_at,
        '_daecore_imported_prefix': item.prefix,
        '_daecore_content_hash': content_hash,
        '_daecore_chunk_hash': chunk.chunk_hash,
        '_daecore_source_kind': source.kind,
        '_daecore_source_consent_key': source.consent_key,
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
    # Preserve operator-authored signal across a re-sync, bound to what each
    # signal actually describes. The authorship chain binds to the record
    # identity (who acted on this record), so it always carries forward.
    # Annotations add context to a specific BODY, so they stay live only while
    # that body is unchanged. When re-sync rewrites the content they move to
    # the stale archive instead of silently qualifying text the caller never
    # annotated, and instead of being dropped, so the note stays auditable.
    if prior is not None:
        from daecore.memory.correction import AUTHORS_KEY
        prior_meta = prior.metadata or {}
        _authors = deepcopy(prior_meta.get(AUTHORS_KEY))
        if _authors:
            metadata[AUTHORS_KEY] = _authors
        _annotations = deepcopy(prior_meta.get(ANNOTATIONS_KEY) or [])
        _stale = deepcopy(prior_meta.get(ANNOTATIONS_STALE_KEY) or [])
        if prior.content == stored_content:
            # ``prior`` came through the current record validator, so its live
            # list already obeys the cap. Only the changed-body path combines
            # two lists and therefore needs to take the newest capped tail.
            if _annotations:
                metadata[ANNOTATIONS_KEY] = _annotations
        elif _annotations:
            _stale.extend(_annotations)
        if _stale:
            metadata[ANNOTATIONS_STALE_KEY] = _stale[-ANNOTATIONS_CAP:]

    primary = primary_content_type(routing_types) or ContentType.OBSERVATION.value
    now = datetime.now(tz=UTC)
    observed_at = prior.observed_at if prior and prior.observed_at else now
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
        tags=['imported', source.kind, item.prefix],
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
        observed_at=observed_at,
    )
    t_write = time.perf_counter()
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
) -> str:
    chunk_key = chunk.section_path or f'chunk:{chunk.index}'
    key = f'{source.consent_key}\n{_source_relative_key(source, item)}\n{chunk_key}'
    return 'native:' + hashlib.sha256(key.encode('utf-8')).hexdigest()[:32]


def _native_record_id(
    source: NativeMemorySource,
    item: NativeMemoryFile,
    chunk: NativeMemoryChunk,
) -> str:
    key = _native_source_uid(source, item, chunk)
    return derive(EvidenceKind.IMPORTED, key)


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
    # the canonical Engine.remember() write. Native imports construct
    # ``MemoryRecord`` directly without going through ``Engine.remember``, so
    # call ``validate_record`` here to keep enum-membership + temporal-ordering
    # invariants enforced consistently across all write entrypoints.
    from daecore.memory.validation import validate_record
    validate_record(record)
    with store._locked():
        store._backend.commit_correction([record], [MemoryEvent(
            record_id=record.id,
            event_type=event_type,
            created_at=record.updated_at,
            reason=reason,
        )])
