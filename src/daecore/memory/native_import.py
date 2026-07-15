"""Import native Claude Code / Codex memory files into Daecore memory.

This is the cross-runtime import path. It intentionally reads only
the dedicated host memory directories:

* ``~/.claude/projects/<encoded-project>/memory/``
* ``~/.codex/memories/`` or ``$CODEX_HOME/memories/``

It does not scan rule files, instructions, skills, rollout summaries, or
arbitrary project docs.

Imports land as Daecore generated-memory records. They are normalized through
the universal parser so large or structured native files become stable memory
chunks, but they are not embedded into the canonical corpus SQLite index
during import; recall consumes them through the generated-memory store.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from daecore import envconf
from daecore.memory.coordinates import (
    DEFAULT_ACTION_VECTOR,
    DEFAULT_MEMORY_KIND,
    ContentType,
    EpistemicClass,
    LifecycleState,
    ValidationStatus,
    primary_content_type,
)
from daecore.memory.schema import (
    TIER_CONTENT_BYTE_LIMITS,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    MemoryState,
    tier_for_types,
)
from daecore.memory.store import MemoryStore, _constrain_content
from daecore.observability.rotate import append_with_rotation as _rotate_append
from daecore.observability.semconv import validate_event_record
from daecore.paths import home

if TYPE_CHECKING:
    from daecore.inference.comprehension_classifier import ComprehensionClassifier

SOURCE_CLAUDE = 'claude-code'
SOURCE_CODEX = 'codex'
CONSENT_FILENAME = 'external_imports.json'
IMPORT_TOMBSTONES_FILENAME = 'import_tombstones.jsonl'
MAX_NATIVE_MEMORY_BYTES = 200 * 1024
NATIVE_ARCHIVE_RETENTION_DAYS = 3
NATIVE_ARCHIVE_REASON = 'native source file or parser chunk no longer present'

_SKIP_DIR_NAMES = {'.git', 'rollout_summaries', 'skills', 'extensions', '__pycache__'}
_TEXT_SUFFIXES = {'.md', '.txt', '.json', '.jsonl'}

# Default for `import_native_memory_sources(classifier=...)`: resolve via
# `load_default()`. An explicit instance (seam tests inject a deterministic one)
# or `None` (force the observation-residual degraded path) is used verbatim.
_AUTO_CLASSIFIER: Any = object()
_CONSENT_WRITE_LOCK = threading.RLock()
_CONSENT_LOCK_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True)
class NativeMemoryFile:
    """One importable native-memory file."""

    path: Path
    basename: str
    prefix: str
    memory_type: str


@dataclass(frozen=True)
class NativeMemoryChunk:
    """One parser-normalized chunk from a native-memory file."""

    content: str
    index: int
    count: int
    chunk_hash: str
    section_path: str | None = None
    title: str | None = None
    date: str | None = None
    parser_type: str | None = None
    parser_source_path: str | None = None


@dataclass(frozen=True)
class NativeMemorySource:
    """A consent unit for one host memory directory."""

    kind: str
    path: Path
    files: tuple[NativeMemoryFile, ...]
    consent_key: str
    scope: str | None = None

    @property
    def provenance(self) -> str:
        return f'imported:{self.kind}'

    @property
    def prefix_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.files:
            counts[item.prefix] = counts.get(item.prefix, 0) + 1
        return counts


@dataclass
class NativeImportReport:
    """Aggregate result of one native-memory import pass."""

    sources_detected: int = 0
    sources_selected: int = 0
    files_seen: int = 0
    records_imported: int = 0
    records_updated: int = 0
    skipped_unchanged: int = 0
    skipped_tombstoned: int = 0
    scanner_flagged: int = 0
    scanner_unavailable: int = 0
    records_archived: int = 0
    records_pruned: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def changed_records(self) -> int:
        return (
            self.records_imported
            + self.records_updated
            + self.records_archived
            + self.records_pruned
        )


def discover_native_memory_sources(
    home_dir: Path | None = None,
    *,
    project_root: Path | None = None,
    include_empty: bool = False,
) -> list[NativeMemorySource]:
    """Discover importable Claude Code and Codex native-memory directories."""
    root = home_dir or Path.home()
    sources: list[NativeMemorySource] = []
    sources.extend(_discover_claude_sources(
        root,
        project_root=project_root,
        include_empty=include_empty,
    ))
    codex = _discover_codex_source(root, include_empty=include_empty)
    if codex is not None:
        sources.append(codex)
    if include_empty:
        return sources
    return [source for source in sources if source.files]


def sync_native_memory_sources(
    config_or_root: Any,
    *,
    home_dir: Path | None = None,
    project_root: Path | None = None,
    confirm_detected: bool = False,
) -> NativeImportReport:
    """Synchronize consented native Claude/Codex memory sources.

    This is the non-interactive path used by ``daecore memory sync-native``
    and the daemon watcher. It imports only sources that already have consent
    unless ``confirm_detected`` is true, in which case newly detected sources
    are consented and imported as the operator's explicit CLI action.
    """
    cfg = _memory_store_config(config_or_root)
    root = project_root or getattr(cfg, 'repo_root', None)
    sources = discover_native_memory_sources(
        home_dir,
        project_root=Path(root) if root is not None else None,
        include_empty=True,
    )
    state = consent_state()
    selected: list[NativeMemorySource] = []
    for source in sources:
        if has_consent(source, state):
            selected.append(source)
            continue
        if confirm_detected and source.files:
            record_consent(source, enabled=True)
            selected.append(source)
    if not selected:
        return NativeImportReport(
            sources_detected=len(sources),
            sources_selected=0,
            files_seen=sum(len(source.files) for source in sources),
        )
    report = import_native_memory_sources(cfg, selected)
    report.sources_detected = len(sources)
    return report


def import_native_memory_sources(
    config_or_root: Any,
    sources: list[NativeMemorySource] | tuple[NativeMemorySource, ...],
    *,
    classifier: Any = _AUTO_CLASSIFIER,
    touch_unchanged: bool = True,
) -> NativeImportReport:
    """Import selected native-memory sources into the generated-memory store.

    This path is fail-open per file: unreadable files or scanner
    failures are recorded in the report and do not abort the install flow.

    ``touch_unchanged=False`` preserves an existing successful scan receipt
    byte-for-byte when every selected source is unchanged. Install uses that
    mode so an already-ready rerun remains non-mutating; explicit sync keeps
    the default timestamped scan receipt.

    Classify-only: `classifier` defaults to the resolved comprehension
    classifier (``load_default()``), threaded down so every imported record's
    routing facets come from the classifier, not the declared `memory_type`.
    Pass an explicit instance (seam tests inject a deterministic one) or ``None``
    to force the observation-residual degraded path.
    """
    store = MemoryStore(_memory_store_config(config_or_root))
    if classifier is _AUTO_CLASSIFIER:
        # Resolve ONCE per run. None (no staged bundle / missing inference deps)
        # degrades imports to the observation residual — the same posture as a
        # free-form write with no model. Resolution is offline (never downloads).
        from daecore.inference import comprehension_classifier as _cc
        try:
            classifier = _cc.load_default()
        except Exception:  # noqa: BLE001 — classifier load must never block import
            classifier = None
    report = NativeImportReport(
        sources_detected=len(sources),
        sources_selected=len(sources),
        files_seen=sum(len(source.files) for source in sources),
    )
    consent_before = consent_state()
    for source in sources:
        changed_before = report.changed_records
        seen_record_ids: set[str] = set()
        archive_safe = True
        for item in source.files:
            try:
                imported = _import_file(store, source, item, report, classifier)
                if imported is None:
                    archive_safe = False
                else:
                    seen_record_ids.update(imported)
            except Exception as exc:  # noqa: BLE001 - fail-open import surface
                report.errors.append(f'{item.path}: {type(exc).__name__}: {exc}')
                archive_safe = False
        if archive_safe:
            _archive_missing_native_records(store, source, seen_record_ids, report)
            _prune_expired_native_archives(store, source, report)
        prior_receipt = consent_before.get(source.consent_key, {})
        if (
            touch_unchanged
            or report.changed_records > changed_before
            or not prior_receipt.get('last_indexed_at')
        ):
            record_import_complete(source)
    return report


def consent_state() -> dict[str, dict[str, Any]]:
    """Return consent entries keyed by consent_key."""
    path = _consent_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {}
    entries = data.get('sources') if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        key = entry.get('consent_key') or _legacy_consent_key(entry)
        if key:
            out[str(key)] = entry
    return out


def has_consent(source: NativeMemorySource, state: dict[str, dict[str, Any]] | None = None) -> bool:
    entry = (state or consent_state()).get(source.consent_key)
    return bool(entry and entry.get('enabled') is True)


def record_consent(source: NativeMemorySource, *, enabled: bool = True) -> None:
    """Persist user consent for one native-memory source."""
    with _consent_write_guard():
        entries = consent_state()
        now = _utc_now()
        previous = entries.get(source.consent_key, {})
        entries[source.consent_key] = {
            **previous,
            'kind': source.kind,
            'enabled': bool(enabled),
            'source_path': str(source.path),
            'scope': source.scope,
            'consent_key': source.consent_key,
            'consented_at': previous.get('consented_at') or now,
            'updated_at': now,
        }
        _save_consent_entries(entries)


def record_import_complete(source: NativeMemorySource) -> None:
    """Update last_indexed_at after an import pass."""
    with _consent_write_guard():
        entries = consent_state()
        entry = entries.get(source.consent_key)
        if not entry:
            return
        entry = dict(entry)
        entry['last_indexed_at'] = _utc_now()
        entries[source.consent_key] = entry
        _save_consent_entries(entries)


def read_import_tombstones() -> list[dict[str, Any]]:
    """Read import tombstones from ``~/.daecore/import_tombstones.jsonl``."""
    path = _import_tombstone_path()
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                records.append(payload)
    except OSError:
        pass
    return records


def write_import_tombstone(
    *,
    source_path: str,
    content_hash: str,
    provenance: str,
    reason: str,
) -> None:
    """Append an import tombstone for future decay/drop-imports integration."""
    entry = {
        'source_path': source_path,
        'source_basename': Path(source_path).name,
        'content_hash': content_hash,
        'decayed_at': _utc_now(),
        'hash_algo': 'sha256',
        'provenance': provenance,
        'reason': reason,
    }
    _import_tombstone_path().parent.mkdir(parents=True, exist_ok=True)
    _rotate_append(_import_tombstone_path(), json.dumps(entry, sort_keys=True) + '\n')


def is_import_tombstoned(source_path: str, content_hash: str) -> bool:
    """Return True when the same source path and content hash were tombstoned."""
    for entry in read_import_tombstones():
        if entry.get('source_path') == source_path and entry.get('content_hash') == content_hash:
            return True
    return False


def _discover_claude_sources(
    root: Path,
    *,
    project_root: Path | None,
    include_empty: bool,
) -> list[NativeMemorySource]:
    projects_root = root / '.claude' / 'projects'
    if not projects_root.is_dir():
        return []
    expected_project_dir = (
        _encode_claude_project_dir(project_root) if project_root is not None else None
    )
    sources: list[NativeMemorySource] = []
    for project_dir in sorted(p for p in projects_root.iterdir() if p.is_dir()):
        if (
            expected_project_dir is not None
            and project_dir.name.lower() != expected_project_dir.lower()
        ):
            continue
        memory_dir = project_dir / 'memory'
        if not memory_dir.is_dir():
            continue
        files = tuple(_iter_importable_files(memory_dir, SOURCE_CLAUDE))
        if files or include_empty:
            encoded_project = project_dir.name
            scope = (
                _detect_project_scope(project_root)
                if project_root is not None
                else _decode_claude_project_scope(encoded_project)
            )
            sources.append(NativeMemorySource(
                kind=SOURCE_CLAUDE,
                path=memory_dir,
                files=files,
                scope=scope,
                consent_key=f'imported:{SOURCE_CLAUDE}:{encoded_project}',
            ))
    return sources


def _discover_codex_source(root: Path, *, include_empty: bool) -> NativeMemorySource | None:
    override = os.environ.get('CODEX_HOME')
    codex_home = Path(override).expanduser() if override else root / '.codex'
    memory_dir = codex_home / 'memories'
    if not memory_dir.is_dir():
        return None
    files = tuple(_iter_importable_files(memory_dir, SOURCE_CODEX))
    if not files and not include_empty:
        return None
    return NativeMemorySource(
        kind=SOURCE_CODEX,
        path=memory_dir,
        files=files,
        scope=None,
        consent_key=f'imported:{SOURCE_CODEX}',
    )


def is_importable_native_memory_file(kind: str, path: Path | str) -> bool:
    """Return true if ``path`` is a known native-memory file for ``kind``."""
    candidate = Path(path)
    if candidate.name == 'MEMORY.md':
        return False
    if candidate.suffix.lower() not in _TEXT_SUFFIXES:
        return False
    return _map_native_file(kind, candidate.name) is not None


def _iter_importable_files(memory_dir: Path, kind: str) -> list[NativeMemoryFile]:
    root = _safe_resolve(memory_dir)
    if root is None:
        return []
    items: list[NativeMemoryFile] = []
    for path in sorted(memory_dir.rglob('*')):
        if not path.is_file():
            continue
        resolved = _safe_resolve(path)
        if resolved is None or not _is_within(resolved, root):
            continue
        rel_parts = resolved.relative_to(root).parts
        if any(part in _SKIP_DIR_NAMES for part in rel_parts[:-1]):
            continue
        if not is_importable_native_memory_file(kind, resolved):
            continue
        mapped = _map_native_file(kind, resolved.name)
        assert mapped is not None
        try:
            stat = resolved.stat()
        except OSError:
            continue
        if stat.st_size > MAX_NATIVE_MEMORY_BYTES:
            continue
        items.append(NativeMemoryFile(
            path=resolved,
            basename=resolved.name,
            prefix=mapped[0],
            memory_type=mapped[1],
        ))
    return items


def _map_native_file(kind: str, filename: str) -> tuple[str, str] | None:
    if kind == SOURCE_CLAUDE:
        for prefix in ('feedback', 'user', 'reference', 'project'):
            if filename.startswith(f'{prefix}_') and filename.endswith('.md'):
                return prefix, 'constraint' if prefix != 'project' else 'observation'
        return None
    if kind == SOURCE_CODEX:
        if filename == 'memory_summary.md':
            return 'memory_summary', 'constraint'
        if filename == 'raw_memories.md':
            return 'raw_memories', 'observation'
    return None


def _import_file(
    store: MemoryStore,
    source: NativeMemorySource,
    item: NativeMemoryFile,
    report: NativeImportReport,
    classifier: ComprehensionClassifier | None,
) -> set[str] | None:
    raw = item.path.read_bytes()
    if len(raw) > MAX_NATIVE_MEMORY_BYTES:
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
    if is_import_tombstoned(source_path, content_hash):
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
    # imported record's routing facets — and therefore of its tier and byte
    # budget, so retention and truncation track the classified facets, not the
    # legacy declared `memory_type`. Classify the raw chunk first, derive the
    # tier from the result, then constrain to that tier's budget. The declared
    # type survives as provenance (declared_types + metadata['type']); fail-soft
    # to the observation residual when no classifier is staged.
    routing_types, facet_posteriors, classifier_version, tau_version = _classify_import(
        chunk.content, classifier,
    )
    memory_tier = tier_for_types(routing_types)
    stored_content, content_budget = _constrain_content(
        chunk.content,
        TIER_CONTENT_BYTE_LIMITS[memory_tier],
    )
    scan = _scan_imported_content(stored_content)
    source_uid = _native_source_uid(source, item, chunk)
    metadata = {
        'type': item.memory_type,
        '_daecore_provenance': source.provenance,
        '_daecore_source_path': source_path,
        '_daecore_imported_at': _utc_now(),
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
    if content_budget:
        metadata['content_budget'] = content_budget
    if scan['flagged']:
        metadata['scanner_flagged'] = True
        metadata['scanner_matched_patterns'] = scan['matched_patterns']
        report.scanner_flagged += 1
    if scan['scanner_unavailable']:
        metadata['scanner_unavailable'] = True
        report.scanner_unavailable += 1

    record_id = _native_record_id(source, item, chunk)
    existing = store.get(record_id)
    prior = existing or _find_native_record_by_source_path(
        store,
        record_id=record_id,
        source_path=source_path,
        provenance=source.provenance,
        allow_legacy_prior=chunk.count == 1,
    )
    if (
        existing
        and existing.state == MemoryState.ACTIVE
        and existing.metadata.get('_daecore_content_hash') == content_hash
        and existing.metadata.get('_daecore_chunk_hash') == chunk.chunk_hash
        and existing.scope == source.scope
        and existing.content == stored_content
        and bool(existing.metadata.get('scanner_flagged')) == bool(scan['flagged'])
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
    primary_enum = ContentType(primary)
    now = datetime.now(tz=UTC)
    observed_at = prior.observed_at if prior and prior.observed_at else now
    record = MemoryRecord(
        id=record_id,
        content=stored_content,
        tier=memory_tier,
        state=MemoryState.ACTIVE,
        source=source.provenance,
        source_origin='imported',
        types=routing_types,
        scope=source.scope,
        confidence=0.55,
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
        epistemic_class=EpistemicClass.IMPORTED.value,
        lifecycle_state=LifecycleState.ACTIVE.value,
        validation_status=ValidationStatus.UNVERIFIED.value,
        action_vector=DEFAULT_ACTION_VECTOR[primary_enum].value,
        memory_kind=DEFAULT_MEMORY_KIND[primary_enum].value,
        facet_posteriors=facet_posteriors,
        classifier_version=classifier_version,
        tau_version=tau_version,
        declared_types=[item.memory_type],
        observed_at=observed_at,
    )
    _save_native_record(
        store,
        record,
        stale_record_id=prior.id if prior and prior.id != record.id else None,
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


def _scan_imported_content(content: str) -> dict[str, Any]:
    try:
        from daecore.security.scanner import scan_content
    except ImportError:
        return {'flagged': False, 'matched_patterns': [], 'scanner_unavailable': True}
    try:
        result = scan_content(content)
    except Exception as exc:  # noqa: BLE001 - safer to flag than silently trust
        return {
            'flagged': True,
            'matched_patterns': [f'scanner_exception:{type(exc).__name__}'],
            'scanner_unavailable': False,
        }
    return {
        'flagged': bool(result.flagged),
        'matched_patterns': list(getattr(result, 'matched_patterns', []) or []),
        'scanner_unavailable': False,
    }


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


def _find_native_record_by_source_path(
    store: MemoryStore,
    *,
    record_id: str,
    source_path: str,
    provenance: str,
    allow_legacy_prior: bool,
) -> MemoryRecord | None:
    if not allow_legacy_prior:
        return None
    with store._locked():
        records = store._backend._read_records()
    for record in records.values():
        if record.id == record_id:
            continue
        metadata = record.metadata or {}
        if metadata.get('_daecore_source_path') != source_path:
            continue
        if metadata.get('_daecore_provenance') != provenance:
            continue
        return record
    return None


def _archive_missing_native_records(
    store: MemoryStore,
    source: NativeMemorySource,
    seen_record_ids: set[str],
    report: NativeImportReport,
) -> None:
    """Archive generated records whose native source file/chunk disappeared."""
    now = datetime.now(tz=UTC)
    archived = 0
    terminal_states = {
        MemoryState.ARCHIVED,
        MemoryState.EXPIRED,
        MemoryState.QUARANTINED,
        MemoryState.SUPERSEDED,
    }
    archive_events: list[MemoryEvent] = []
    with store._locked():
        records = store._backend._read_records()
        for record in list(records.values()):
            if record.id in seen_record_ids:
                continue
            if record.state in terminal_states:
                continue
            if not _record_belongs_to_native_source(record, source):
                continue
            metadata = dict(record.metadata or {})
            metadata['_daecore_archived_at'] = _utc_now()
            metadata['_daecore_archive_reason'] = NATIVE_ARCHIVE_REASON
            record.state = MemoryState.ARCHIVED
            record.lifecycle_state = LifecycleState.ARCHIVED.value
            record.updated_at = now
            record.metadata = metadata
            records[record.id] = record
            archive_events.append(MemoryEvent(
                record_id=record.id,
                event_type=MemoryEventType.ARCHIVED,
                created_at=now,
                reason='native external memory source disappeared',
                metadata={
                    'source_path': metadata.get('_daecore_source_path'),
                    'source_consent_key': source.consent_key,
                    'provenance': source.provenance,
                },
            ))
            archived += 1
        if archived:
            store._backend._write_records(records)
            for event in archive_events:
                store._backend._append_event_unlocked(event)
    report.records_archived += archived


def _prune_expired_native_archives(
    store: MemoryStore,
    source: NativeMemorySource,
    report: NativeImportReport,
) -> None:
    """Hard-delete native-import archives after the retention window."""
    now = datetime.now(tz=UTC)
    cutoff = now - timedelta(days=NATIVE_ARCHIVE_RETENTION_DAYS)
    pruned_ids: set[str] = set()
    with store._locked():
        records = store._backend._read_records()
        for record_id, record in list(records.items()):
            if record.state != MemoryState.ARCHIVED:
                continue
            if not _record_belongs_to_native_source(record, source):
                continue
            metadata = record.metadata or {}
            if metadata.get('_daecore_archive_reason') != NATIVE_ARCHIVE_REASON:
                continue
            archived_at = _parse_native_archive_time(
                metadata.get('_daecore_archived_at')
            )
            if archived_at is None or archived_at > cutoff:
                continue
            records.pop(record_id, None)
            pruned_ids.add(record_id)
        if not pruned_ids:
            return
        edges = {
            edge_id: edge
            for edge_id, edge in store._backend._read_edges().items()
            if edge.source_id not in pruned_ids and edge.target_id not in pruned_ids
        }
        store._backend._write_records(records)
        store._backend._write_edges(edges)
    report.records_pruned += len(pruned_ids)
    try:
        _append_native_prune_audit(
            store,
            source,
            record_ids=sorted(pruned_ids),
            pruned_at=now,
        )
    except Exception:  # noqa: BLE001 - pruning already succeeded
        pass


def _parse_native_archive_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _append_native_prune_audit(
    store: MemoryStore,
    source: NativeMemorySource,
    *,
    record_ids: list[str],
    pruned_at: datetime,
) -> None:
    log_path = Path(store.memory_dir).parent / 'archon.jsonl'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = pruned_at.isoformat(timespec='seconds').replace('+00:00', 'Z')
    event = {
        'schema_version': 1,
        'kind': 'native_memory_pruned',
        'level': 'info',
        'timestamp': timestamp,
        'created_at': timestamp,
        'source_kind': source.kind,
        'source_path': str(source.path),
        'source_consent_key': source.consent_key,
        'record_count': len(record_ids),
        'record_ids': record_ids,
        'retention_days': NATIVE_ARCHIVE_RETENTION_DAYS,
    }
    if validate_event_record('archon', event, file=log_path.name):
        return
    with log_path.open('a', encoding='utf-8', newline='\n') as fh:
        fh.write(json.dumps(event, sort_keys=True) + '\n')
        fh.flush()
        os.fsync(fh.fileno())


def _record_belongs_to_native_source(
    record: MemoryRecord,
    source: NativeMemorySource,
) -> bool:
    metadata = record.metadata or {}
    if metadata.get('_daecore_source_consent_key') == source.consent_key:
        return True
    if metadata.get('_daecore_source_uid') == source.consent_key:
        return True
    if metadata.get('_daecore_provenance') != source.provenance:
        return False
    source_path = metadata.get('_daecore_source_path')
    return bool(source_path and _path_within_or_equal(source_path, source.path))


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
    stale_record_id: str | None,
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
        records = store._backend._read_records()
        if stale_record_id:
            records.pop(stale_record_id, None)
        records[record.id] = record
        store._backend._write_records(records)
        store._backend._append_event_unlocked(MemoryEvent(
            record_id=record.id,
            event_type=event_type,
            created_at=record.updated_at,
            reason=reason,
        ))


def _memory_store_config(config_or_root: Any) -> Any:
    memory_root = getattr(config_or_root, 'memory_root', None)
    repo_root = getattr(config_or_root, 'repo_root', None)
    if memory_root is not None or repo_root is not None:
        return config_or_root
    root = Path(config_or_root)
    memory_home = envconf.get('DAECORE_MEMORY_HOME')
    return SimpleNamespace(
        repo_root=root,
        memory_root=Path(memory_home).expanduser() if memory_home else home() / 'memory',
    )


def _encode_claude_project_dir(project_root: Path) -> str:
    text = str(Path(project_root).expanduser().resolve())
    return ''.join('-' if char in {':', '\\', '/', ' '} else char for char in text)


def _detect_project_scope(project_root: Path) -> str:
    base = Path(project_root).expanduser().resolve()
    git_dir = base / '.git'
    if git_dir.is_file():
        try:
            text = git_dir.read_text(encoding='utf-8', errors='ignore')
            prefix = 'gitdir:'
            if text.lower().startswith(prefix):
                git_dir = (base / text[len(prefix):].strip()).resolve()
        except OSError:
            git_dir = base / '.git'
    config_path = git_dir / 'config'
    try:
        import configparser
        parser = configparser.ConfigParser()
        parser.read(config_path, encoding='utf-8')
        if parser.has_section('remote "origin"'):
            url = parser.get('remote "origin"', 'url', fallback='').strip()
            if url:
                return url
    except (OSError, configparser.Error):
        pass
    return str(base)


def _decode_claude_project_scope(encoded: str) -> str:
    """Best-effort decode for Claude's project-dir path encoding."""
    if len(encoded) >= 3 and encoded[1:3] == '--' and encoded[0].isalpha():
        rest = encoded[3:].replace('-', '\\')
        return f'{encoded[0]}:\\{rest}'
    if encoded.startswith('-'):
        return '/' + encoded[1:].replace('-', '/')
    return encoded


def _legacy_consent_key(entry: dict[str, Any]) -> str | None:
    kind = entry.get('kind')
    source_path = entry.get('source_path')
    if kind == SOURCE_CODEX:
        return f'imported:{SOURCE_CODEX}'
    if kind == SOURCE_CLAUDE and source_path:
        project_dir = Path(str(source_path)).parent.name
        return f'imported:{SOURCE_CLAUDE}:{project_dir}'
    return None


def _save_consent_entries(entries: dict[str, dict[str, Any]]) -> None:
    from daecore._atomic_file import atomic_write_bytes

    path = _consent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'schema_version': 1,
        'sources': sorted(entries.values(), key=lambda item: str(item.get('consent_key', ''))),
    }
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + '\n').encode('utf-8')
    if not atomic_write_bytes(path, encoded):
        raise OSError(f'could not atomically publish native-memory consent at {path}')


@contextmanager
def _consent_write_guard():
    """Serialize consent read/modify/write across threads and processes."""
    from daecore.daemon.filelock import acquire_held_lock

    with _CONSENT_WRITE_LOCK:
        lock_path = _consent_path().with_suffix('.lock')
        deadline = time.monotonic() + _CONSENT_LOCK_TIMEOUT_SECONDS
        held = acquire_held_lock(lock_path)
        while held is None and time.monotonic() < deadline:
            time.sleep(0.01)
            held = acquire_held_lock(lock_path)
        if held is None:
            raise TimeoutError(
                f'timed out waiting for native-memory consent lock {lock_path}'
            )
        with held:
            yield


def _consent_path() -> Path:
    return home() / CONSENT_FILENAME


def _import_tombstone_path() -> Path:
    return home() / IMPORT_TOMBSTONES_FILENAME


def _safe_resolve(path: Path) -> Path | None:
    try:
        return path.resolve(strict=True)
    except OSError:
        return None


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _path_within_or_equal(path: str | Path, root: str | Path) -> bool:
    path_text = os.path.normcase(os.path.abspath(os.fspath(path)))
    root_text = os.path.normcase(os.path.abspath(os.fspath(root)))
    return path_text == root_text or path_text.startswith(root_text + os.sep)


def _str_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec='seconds').replace('+00:00', 'Z')


__all__ = [
    'CONSENT_FILENAME',
    'IMPORT_TOMBSTONES_FILENAME',
    'MAX_NATIVE_MEMORY_BYTES',
    'NativeImportReport',
    'NativeMemoryChunk',
    'NativeMemoryFile',
    'NativeMemorySource',
    'SOURCE_CLAUDE',
    'SOURCE_CODEX',
    'consent_state',
    'discover_native_memory_sources',
    'has_consent',
    'import_native_memory_sources',
    'is_importable_native_memory_file',
    'is_import_tombstoned',
    'read_import_tombstones',
    'record_consent',
    'record_import_complete',
    'sync_native_memory_sources',
    'write_import_tombstone',
]
