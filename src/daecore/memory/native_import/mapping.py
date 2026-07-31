"""Native file parsing and memory-record creation for imports.

Module of the :mod:`daecore.memory.native_import` package. The facade
re-exports every function defined here, and bodies resolve the patched
collaborator seams back through ``daecore.memory.native_import`` at call
time, so patches applied to the facade keep intercepting.
"""
from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from daecore.memory.coordinates import (
    Attention,
    ContentType,
    Origin,
    primary_content_type,
)
from daecore.memory.import_safety import (
    scan_imported_content,
    stamp_import_scan_metadata,
)
from daecore.memory.schema import (
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    tier_for_content_types,
    validate_memory_content,
)
from daecore.memory.store import MemoryStore

if TYPE_CHECKING:
    from daecore.inference.comprehension_classifier import ComprehensionClassifier
    from daecore.memory.native_import import (
        NativeImportReport,
        NativeMemoryChunk,
        NativeMemoryFile,
        NativeMemorySource,
    )


def _import_file(
    store: MemoryStore,
    source: NativeMemorySource,
    item: NativeMemoryFile,
    report: NativeImportReport,
    classifier: ComprehensionClassifier | None,
) -> set[str] | None:
    import daecore.memory.native_import as _pkg
    raw = item.path.read_bytes()
    if len(raw) > _pkg.MAX_NATIVE_MEMORY_BYTES:
        return None
    if b'\0' in raw:
        return None
    try:
        content = raw.decode('utf-8')
    except UnicodeDecodeError:
        return None
    if not content.strip():
        return set()

    content_hash = 'sha256:' + hashlib.sha256(raw).hexdigest()
    source_path = str(item.path)
    if _pkg.is_import_tombstoned(source_path, content_hash):
        report.skipped_tombstoned += 1
        return set()

    seen: set[str] = set()
    chunks = _parse_native_chunks(source, item, content)
    for chunk in chunks:
        record_id = _native_record_id(source, item, chunk)
        seen.add(record_id)
        _import_chunk(
            store,
            source,
            item,
            chunk,
            content_hash,
            source_path,
            report,
            classifier,
        )
    return seen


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
            {},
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
            section_path=_pkg._str_or_none(raw_chunk.get('section_path')),
            title=_pkg._str_or_none(raw_chunk.get('title')),
            date=_pkg._str_or_none(raw_chunk.get('date')),
            parser_type=_pkg._str_or_none(raw_chunk.get('type')),
            parser_source_path=_pkg._str_or_none(raw_chunk.get('source_path')),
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
    classifier: ComprehensionClassifier | None,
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
    report: NativeImportReport,
    classifier: ComprehensionClassifier | None,
) -> None:
    # Classify-only: the comprehension classifier is the sole source of an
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
    import daecore.memory.native_import as _pkg
    try:
        stored_content = validate_memory_content(chunk.content)
    except ValueError:
        report.skipped_oversize += 1
        return
    routing_types, facet_posteriors, classifier_version, tau_version = _classify_import(
        chunk.content, classifier,
    )
    memory_tier = tier_for_content_types(routing_types)
    scan = scan_imported_content(stored_content)
    source_uid = _native_source_uid(source, item, chunk)
    metadata = {
        'type': item.memory_type,
        '_daecore_provenance': source.provenance,
        '_daecore_source_path': source_path,
        '_daecore_imported_at': _pkg._utc_now(),
        '_daecore_imported_prefix': item.prefix,
        '_daecore_content_hash': content_hash,
        '_daecore_chunk_hash': chunk.chunk_hash,
        '_daecore_source_kind': source.kind,
        '_daecore_source_consent_key': source.consent_key,
        '_daecore_source_uid': source_uid,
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
    metadata, flagged, unavailable = stamp_import_scan_metadata(metadata, scan)
    if flagged:
        report.scanner_flagged += 1
    if unavailable:
        report.scanner_unavailable += 1

    record_id = _native_record_id(source, item, chunk)
    existing = store.get(record_id)
    prior = existing
    # A DORMANT record is deliberately not "unchanged": seeing its chunk again
    # is positive proof the source is present, and a mirror's liveness follows
    # its source. Skipping here on hash equality alone traps such a record
    # forever — nothing else clears dormancy, and an unchanged file never takes
    # the rebuild path below that would re-stamp attention. Guard on "not
    # dormant" rather than "is established": imports legitimately sit in
    # `candidate`, and demanding ESTABLISHED here would rewrite them every sync.
    if (
        existing
        and existing.is_current
        and existing.attention is not Attention.DORMANT
        and existing.metadata.get('_daecore_content_hash') == content_hash
        and existing.metadata.get('_daecore_chunk_hash') == chunk.chunk_hash
        and existing.workspace_id == source.workspace_id
        and existing.content == stored_content
        and bool(existing.metadata.get('scanner_flagged')) == flagged
    ):
        report.skipped_unchanged += 1
        return

    # Preserve operator-authored signal across a re-sync, bound to what each
    # signal actually describes. The authorship chain binds to the record
    # identity (who acted on this record), so it always carries forward.
    # Annotations are judgments about a specific BODY — confirmed/rejected/
    # corrected describe the text they were attached to — so they stay live
    # only while the body is unchanged; when the re-sync rewrites the content
    # they move to the stale-archive key instead of silently re-attaching to
    # text the operator never judged (a carried 'confirmed' on new content
    # would misstate its trust), and instead of being dropped, so the signal
    # stays auditable.
    if prior is not None:
        from daecore.memory.correction import (
            _ANNOTATIONS_CAP,
            ANNOTATIONS_KEY,
            ANNOTATIONS_STALE_KEY,
            AUTHORS_KEY,
        )
        prior_meta = prior.metadata or {}
        _authors = prior_meta.get(AUTHORS_KEY)
        if _authors:
            metadata[AUTHORS_KEY] = _authors
        _annotations = prior_meta.get(ANNOTATIONS_KEY)
        _stale = list(prior_meta.get(ANNOTATIONS_STALE_KEY) or [])
        if prior.content == stored_content:
            if _annotations:
                metadata[ANNOTATIONS_KEY] = _annotations
        elif _annotations:
            _stale.extend(_annotations)
        if _stale:
            metadata[ANNOTATIONS_STALE_KEY] = _stale[-_ANNOTATIONS_CAP:]

    primary = primary_content_type(routing_types) or ContentType.OBSERVATION.value
    now = datetime.now(tz=UTC)
    observed_at = prior.observed_at if prior and prior.observed_at else now
    record = MemoryRecord(
        id=record_id,
        content=stored_content,
        tier=memory_tier,
        attention=Attention.ESTABLISHED,
        origin=Origin.IMPORTED,
        origin_subtype=source.kind,
        content_types=routing_types,
        workspace_id=source.workspace_id,
        recall_count=prior.recall_count if prior else 0,
        successful_use_count=prior.successful_use_count if prior else 0,
        validated_use_count=prior.validated_use_count if prior else 0,
        conflict_count=prior.conflict_count if prior else 0,
        activation_count=prior.activation_count if prior else 0,
        distinct_recall_queries=list(prior.distinct_recall_queries) if prior else [],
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
        last_activated_at=prior.last_activated_at if prior else None,
        content_type=primary,
        facet_posteriors=facet_posteriors,
        classifier_version=classifier_version,
        tau_version=tau_version,
        declared_types=[item.memory_type],
        observed_at=observed_at,
    )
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
    if prior is None:
        report.records_imported += 1
    else:
        report.records_updated += 1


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
    return 'import_' + hashlib.sha256(key.encode('utf-8')).hexdigest()[:20]


def _source_relative_key(
    source: NativeMemorySource,
    item: NativeMemoryFile,
) -> str:
    try:
        return item.path.relative_to(source.path).as_posix()
    except ValueError:
        return item.basename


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
