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
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from daecore import envconf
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
from daecore.memory.mirror_reconcile import MirrorObservation, observe_mirror_presence
from daecore.memory.schema import (
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    tier_for_content_types,
    validate_memory_content,
)
from daecore.memory.store import MemoryStore, StoreNotProvisionedError
from daecore.observability.rotate import read_rotated_lines, serialized_path
from daecore.paths import home

if TYPE_CHECKING:
    from daecore.inference.comprehension_classifier import ComprehensionClassifier

SOURCE_CLAUDE = 'claude-code'
SOURCE_CODEX = 'codex'
CONSENT_FILENAME = 'external_imports.json'
CONSENT_SCHEMA_VERSION = 1
IMPORT_TOMBSTONES_FILENAME = 'import_tombstones.jsonl'
# Source-FILE intake ceiling. A separate policy from the per-record content
# ceiling, bounded by it: admitting a file larger than one record could hold
# would guarantee refused chunks. Section parsing can still amplify an admitted
# file past the record ceiling (the title is prepended to every chunk), so
# `_import_chunk` validates each chunk independently.
MAX_NATIVE_MEMORY_BYTES = 200 * 1024
DEFAULT_MIRROR_EPOCH_SEPARATION = timedelta(seconds=10)

_SKIP_DIR_NAMES = {'.git', 'rollout_summaries', 'skills', 'extensions', '__pycache__'}
_TEXT_SUFFIXES = {'.md', '.txt', '.json', '.jsonl'}

# Default for `import_native_memory_sources(classifier=...)`: resolve via
# `load_default()`. An explicit instance (seam tests inject a deterministic one)
# or `None` (force the observation-residual degraded path) is used verbatim.
_AUTO_CLASSIFIER: Any = object()
_CONSENT_WRITE_LOCK = threading.RLock()
_TOMBSTONE_WRITE_LOCK = threading.RLock()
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
    # Origin-workspace attribution for imported records: the registered
    # workspace containing the source's project root, or None when the root
    # is unknown or unregistered (never an invented identity).
    workspace_id: str | None = None
    readable: bool = True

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
    skipped_oversize: int = 0
    scanner_flagged: int = 0
    scanner_unavailable: int = 0
    records_withdrawn: int = 0
    records_pending_removal: int = 0
    transient_unavailable_sources: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def changed_records(self) -> int:
        return (
            self.records_imported
            + self.records_updated
            + self.records_withdrawn
        )


@dataclass(frozen=True)
class NativeReconciliation:
    """Identity and timing evidence for one native-mirror observation pass."""

    epoch_id: str
    observed_at: datetime
    minimum_epoch_separation: timedelta = DEFAULT_MIRROR_EPOCH_SEPARATION
    positive_removed_paths: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        if not self.epoch_id.strip():
            raise ValueError('native reconciliation epoch id must not be empty')
        if self.observed_at.tzinfo is None:
            raise ValueError('native reconciliation observed_at must be timezone-aware')
        if self.minimum_epoch_separation.total_seconds() < 0:
            raise ValueError('native reconciliation separation must not be negative')


@dataclass(frozen=True)
class NativeImportFamily:
    family: str
    kind: str
    record_count: int
    source_paths: tuple[str, ...]
    last_sync_at: str | None
    consent_enabled: bool
    transient_unavailable_records: int


@dataclass(frozen=True)
class NativeDetachPlan:
    family: str
    record_ids: tuple[str, ...]
    source_paths: tuple[str, ...]
    consent_enabled: bool


def _record_import_family(record: MemoryRecord) -> str | None:
    if record.origin is not Origin.IMPORTED:
        return None
    metadata = record.metadata or {}
    family = metadata.get('_daecore_source_consent_key')
    return str(family) if family else None


def _native_import_inventory(
    config_or_root: Any,
) -> tuple[list[NativeImportFamily], dict[str, tuple[str, ...]]]:
    """One-pass family inventory plus per-family record ids (one store open)."""

    cfg = _memory_store_config(config_or_root)
    consent = consent_state()
    records_by_family: dict[str, list[MemoryRecord]] = {}
    states: dict[str, Any] = {}
    try:
        store = MemoryStore(cfg, create=False)
    except StoreNotProvisionedError:
        store = None
    if store is not None:
        try:
            for record in store.list_records(include_inactive=True):
                family = _record_import_family(record)
                if family:
                    records_by_family.setdefault(family, []).append(record)
            states = store.backend.read_mirror_presence_states()
        finally:
            store.close()
    families = set(consent) | set(records_by_family)
    out: list[NativeImportFamily] = []
    for family in sorted(families):
        entry = consent.get(family, {})
        records = records_by_family.get(family, [])
        source_paths = {
            str((record.metadata or {}).get('_daecore_source_path'))
            for record in records
            if (record.metadata or {}).get('_daecore_source_path')
        }
        if entry.get('source_path'):
            source_paths.add(str(entry['source_path']))
        kind = str(entry.get('kind') or '')
        if not kind and records:
            kind = str((records[0].metadata or {}).get('_daecore_source_kind') or '')
        out.append(NativeImportFamily(
            family=family,
            kind=kind,
            record_count=len(records),
            source_paths=tuple(sorted(source_paths)),
            last_sync_at=(
                str(entry['last_indexed_at'])
                if entry.get('last_indexed_at')
                else None
            ),
            consent_enabled=entry.get('enabled') is True,
            transient_unavailable_records=sum(
                1
                for record in records
                if states.get(record.id) is not None
                and states[record.id].transient_unavailable
            ),
        ))
    record_ids_by_family = {
        family: tuple(sorted(record.id for record in records))
        for family, records in records_by_family.items()
    }
    return out, record_ids_by_family


def list_native_import_families(config_or_root: Any) -> list[NativeImportFamily]:
    """Inventory native import families across consent and encrypted records."""

    return _native_import_inventory(config_or_root)[0]


def _resolve_import_family(
    families: list[NativeImportFamily], token: str,
) -> NativeImportFamily:
    value = token.strip()
    if not value:
        raise ValueError('native import family must not be empty')
    exact = [family for family in families if family.family == value]
    if exact:
        return exact[0]
    matches = [
        family
        for family in families
        if family.kind == value or family.family.removeprefix('imported:') == value
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f'unknown native import family {value!r}')
    raise ValueError(f'native import family {value!r} is ambiguous; use its full id')


def plan_native_import_detach(
    config_or_root: Any,
    family: str,
) -> NativeDetachPlan:
    # One inventory pass supplies both the resolved family and its record ids
    # — the encrypted store is opened and scanned exactly once per plan.
    families, record_ids_by_family = _native_import_inventory(config_or_root)
    resolved = _resolve_import_family(families, family)
    return NativeDetachPlan(
        family=resolved.family,
        record_ids=record_ids_by_family.get(resolved.family, ()),
        source_paths=resolved.source_paths,
        consent_enabled=resolved.consent_enabled,
    )


def _set_family_consent(family: str, *, enabled: bool) -> None:
    with _consent_write_guard():
        entries = consent_state()
        entry = entries.get(family)
        if entry is None:
            return
        updated = dict(entry)
        updated['enabled'] = enabled
        updated['updated_at'] = _utc_now()
        if enabled:
            updated.pop('detached_at', None)
        else:
            updated['detached_at'] = updated['updated_at']
        entries[family] = updated
        _save_consent_entries(entries)


def detach_native_import_family(
    config_or_root: Any,
    plan: NativeDetachPlan,
) -> int:
    """Revoke consent and delete exactly the operator-reviewed family set."""

    cfg = _memory_store_config(config_or_root)
    _set_family_consent(plan.family, enabled=False)
    try:
        try:
            store = MemoryStore(cfg, create=False)
        except StoreNotProvisionedError:
            if plan.record_ids:
                raise ValueError(
                    'native import store changed after detach planning; re-run the plan'
                ) from None
            return 0
        try:
            with store._locked():
                current_ids = {
                    record.id
                    for record in store.backend._read_records().values()
                    if _record_import_family(record) == plan.family
                }
                if current_ids != set(plan.record_ids):
                    raise ValueError(
                        'native import family changed after detach planning; '
                        're-run the plan'
                    )
                return store.backend.commit_import_detach(current_ids)
        finally:
            store.close()
    except Exception:
        if plan.consent_enabled:
            _set_family_consent(plan.family, enabled=True)
        raise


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


def consented_native_memory_sources(
    home_dir: Path | None = None,
    *,
    project_root: Path | None = None,
) -> list[NativeMemorySource]:
    """Return enabled sources, retaining missing directories as unavailable."""

    discovered = discover_native_memory_sources(
        home_dir,
        project_root=project_root,
        include_empty=True,
    )
    by_key = {source.consent_key: source for source in discovered}
    state = consent_state()
    allowed_keys = {f'imported:{SOURCE_CODEX}'}
    if project_root is None:
        allowed_keys.update(
            key for key in state if key.startswith(f'imported:{SOURCE_CLAUDE}:')
        )
    else:
        allowed_keys.add(
            f'imported:{SOURCE_CLAUDE}:{_encode_claude_project_dir(project_root)}'
        )
    out: list[NativeMemorySource] = []
    for consent_key in sorted(allowed_keys):
        entry = state.get(consent_key)
        if not entry or entry.get('enabled') is not True:
            continue
        source = by_key.get(consent_key)
        if source is not None:
            # Registry attribution is best-effort. A transient read failure (or
            # an temporarily absent registration) must not turn a successfully
            # resolved, consented source into unattributed data on the next
            # automatic sync. Keep the last durable provenance until a newer
            # non-null resolution supersedes it.
            prior_workspace = entry.get('workspace_id')
            if source.workspace_id is None and prior_workspace:
                source = replace(
                    source,
                    workspace_id=str(prior_workspace),
                )
            out.append(source)
            continue
        source_path = entry.get('source_path')
        kind = str(entry.get('kind') or '')
        if not source_path or kind not in {SOURCE_CLAUDE, SOURCE_CODEX}:
            continue
        out.append(NativeMemorySource(
            kind=kind,
            path=Path(str(source_path)),
            files=(),
            consent_key=consent_key,
            workspace_id=(
                str(entry['workspace_id']) if entry.get('workspace_id') else None
            ),
            readable=False,
        ))
    return out


def consented_native_memory_routes() -> list[NativeMemorySource]:
    """Return enabled source roots from consent without source discovery.

    File-event routing needs only the consent unit's kind and root path. Full
    discovery recursively scans every native source and consults the workspace
    registry, so doing it for each filesystem notification is needlessly
    expensive. These intentionally file-empty descriptors must be refreshed
    immediately before import.
    """

    routes: list[NativeMemorySource] = []
    for consent_key, entry in sorted(consent_state().items()):
        if entry.get('enabled') is not True:
            continue
        kind = str(entry.get('kind') or '')
        source_path = entry.get('source_path')
        if kind not in {SOURCE_CLAUDE, SOURCE_CODEX} or not source_path:
            continue
        path = Path(str(source_path)).expanduser()
        try:
            readable = path.is_dir()
        except OSError:
            readable = False
        routes.append(NativeMemorySource(
            kind=kind,
            path=path,
            files=(),
            consent_key=consent_key,
            workspace_id=(
                str(entry['workspace_id']) if entry.get('workspace_id') else None
            ),
            readable=readable,
        ))
    return routes


def refresh_native_memory_source(
    source: NativeMemorySource,
) -> NativeMemorySource:
    """Refresh one consent route's current files immediately before import."""

    files, readable = _scan_importable_files(source.path, source.kind)
    return replace(source, files=tuple(files), readable=readable)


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
    # Reconciliation is global by default. Generated and imported memory is
    # installation-global — `workspace_id` is provenance, not a scope — so
    # every already-consented source remains synchronized regardless of cwd.
    # Explicit consent is narrower: `--confirm-detected` authorizes newly
    # discovered Claude memory only for the calling repo. Conflating those
    # scopes made one project command consent every Claude source on the host.
    root = Path(project_root) if project_root is not None else None
    discovered = discover_native_memory_sources(
        home_dir,
        project_root=root,
        include_empty=True,
    )
    selected = consented_native_memory_sources(
        home_dir,
        project_root=root,
    )
    if confirm_detected:
        consent_root = root or Path(cfg.repo_root)
        confirmable = (
            discovered
            if root is not None
            else discover_native_memory_sources(
                home_dir,
                project_root=consent_root,
                include_empty=True,
            )
        )
        # "Newly detected" is decided against the FULL consent ledger, not the
        # enabled subset. A detached family is absent from `selected` but is
        # emphatically not undecided — reading `selected` made every detached
        # source look new, so one `--confirm-detected` sync re-consented and
        # reimported exactly what an operator had detached. Re-attaching is a
        # deliberate act with its own verb; it is never a side effect of sync.
        known_keys = set(consent_state())
        for source in confirmable:
            if source.consent_key in known_keys or not source.files:
                continue
            record_consent(source, enabled=True)
            selected.append(source)
            known_keys.add(source.consent_key)
    if not selected:
        return NativeImportReport(
            sources_detected=len(discovered),
            sources_selected=0,
            files_seen=sum(len(source.files) for source in discovered),
        )
    report = import_native_memory_sources(cfg, selected)
    report.sources_detected = len(discovered)
    return report


def import_native_memory_sources(
    config_or_root: Any,
    sources: list[NativeMemorySource] | tuple[NativeMemorySource, ...],
    *,
    classifier: Any = _AUTO_CLASSIFIER,
    touch_unchanged: bool = True,
    store: Any = None,
    reconciliation: NativeReconciliation | None = None,
) -> NativeImportReport:
    """Import selected native-memory sources into the generated-memory store.

    This path is fail-open per file: unreadable files or scanner
    failures are recorded in the report and do not abort the install flow.

    ``store``: reuse a caller-owned store instead of opening a fresh one. The
    daemon passes its singleton so imported records enqueue their projection
    obligations on the instance the drainer reads; a throwaway store's
    obligations are discarded with it, leaving imports unrecallable until the
    next refresh.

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
    cfg = _memory_store_config(config_or_root)
    owned_store = store is None
    store = store or MemoryStore(cfg)
    try:
        reconciliation = reconciliation or _new_reconciliation(cfg)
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
            reconciliation_readable = source.readable
            for item in source.files:
                try:
                    imported = _import_file(store, source, item, report, classifier)
                    if imported is None:
                        reconciliation_readable = False
                    else:
                        seen_record_ids.update(imported)
                except Exception as exc:  # noqa: BLE001 - fail-open import surface
                    report.errors.append(f'{item.path}: {type(exc).__name__}: {exc}')
                    reconciliation_readable = False
            _reconcile_native_records(
                store,
                source,
                seen_record_ids,
                report,
                reconciliation=reconciliation,
                readable=reconciliation_readable,
            )
            prior_receipt = consent_before.get(source.consent_key, {})
            if (
                touch_unchanged
                or report.changed_records > changed_before
                or not prior_receipt.get('last_indexed_at')
            ):
                record_import_complete(source)
        return report
    finally:
        if owned_store:
            store.close()


def _new_reconciliation(config: Any) -> NativeReconciliation:
    live_reindex = getattr(config, 'live_reindex', None)
    quiet_ms = int(getattr(live_reindex, 'quiet_window_ms', 10_000))
    return NativeReconciliation(
        epoch_id=f'native-sync:{uuid.uuid4().hex}',
        observed_at=datetime.now(tz=UTC),
        minimum_epoch_separation=timedelta(milliseconds=max(0, quiet_ms)),
    )


def consent_state() -> dict[str, dict[str, Any]]:
    """Return consent entries keyed by consent_key."""
    path = _consent_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {}
    if (
        not isinstance(data, dict)
        or type(data.get('schema_version')) is not int
        or data['schema_version'] != CONSENT_SCHEMA_VERSION
    ):
        return {}
    entries = data.get('sources') if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        key = entry.get('consent_key')
        if isinstance(key, str) and key:
            out[key] = entry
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
            'workspace_id': source.workspace_id,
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
        entry['source_path'] = str(source.path)
        if source.workspace_id is not None:
            entry['workspace_id'] = source.workspace_id
        entries[source.consent_key] = entry
        _save_consent_entries(entries)


def read_import_tombstones() -> list[dict[str, Any]]:
    """Read import tombstones from ``~/.daecore/import_tombstones.jsonl``."""
    path = _import_tombstone_path()
    records: list[dict[str, Any]] = []
    try:
        for _segment, _line_number, line in read_rotated_lines(path):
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
) -> bool:
    """Persist one operator-delete tombstone unless it already exists."""

    return bool(_append_import_tombstones([{
        'source_path': source_path,
        'source_basename': Path(source_path).name,
        'content_hash': content_hash,
        'deleted_at': _utc_now(),
        'hash_algo': 'sha256',
        'provenance': provenance,
        'reason': reason,
    }]))


def write_import_tombstones_for_records(
    records: list[MemoryRecord],
    *,
    reason: str,
) -> int:
    """Tombstone imported records removed by an explicit operator forget."""

    entries: list[dict[str, Any]] = []
    identities: set[tuple[str, str]] = set()
    for record in records:
        if record.origin is not Origin.IMPORTED:
            continue
        metadata = record.metadata or {}
        source_path = str(metadata.get('_daecore_source_path') or '')
        content_hash = str(metadata.get('_daecore_content_hash') or '')
        identity = (source_path, content_hash)
        if not source_path or not content_hash or identity in identities:
            continue
        identities.add(identity)
        entries.append({
            'source_path': source_path,
            'source_basename': Path(source_path).name,
            'content_hash': content_hash,
            'deleted_at': _utc_now(),
            'hash_algo': 'sha256',
            'provenance': str(
                metadata.get('_daecore_provenance')
                or f'imported:{record.origin_subtype or "unknown"}'
            ),
            'reason': reason,
        })
    return _append_import_tombstones(entries)


def _append_import_tombstones(entries: list[dict[str, Any]]) -> int:
    if not entries:
        return 0
    path = _import_tombstone_path()
    with _state_write_guard(path, _TOMBSTONE_WRITE_LOCK):
        existing = {
            (str(item.get('source_path') or ''), str(item.get('content_hash') or ''))
            for item in read_import_tombstones()
        }
        additions = [
            entry
            for entry in entries
            if (entry['source_path'], entry['content_hash']) not in existing
        ]
        if not additions:
            return 0
        path.parent.mkdir(parents=True, exist_ok=True)
        # These are authoritative deletion fences, not disposable telemetry:
        # rotating old rows away would allow forgotten imported content to
        # reappear. Preserve any historical rolls on reads, but append the
        # durable active ledger without retention loss going forward.
        with serialized_path(path):
            with path.open('a', encoding='utf-8') as handle:
                handle.write(
                    ''.join(
                        json.dumps(entry, sort_keys=True) + '\n'
                        for entry in additions
                    ),
                )
        return len(additions)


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
    # Only needed for the global sweep; skip the registry read when one root
    # was named, since that root resolves directly below.
    registered_workspaces = (
        () if project_root is not None else _claude_project_workspaces()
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
        files, readable = _scan_importable_files(memory_dir, SOURCE_CLAUDE)
        if files or include_empty:
            encoded_project = project_dir.name
            sources.append(NativeMemorySource(
                kind=SOURCE_CLAUDE,
                path=memory_dir,
                files=tuple(files),
                workspace_id=(
                    _workspace_id_for_root(project_root)
                    if project_root is not None
                    else _workspace_id_for_claude_project(
                        encoded_project,
                        registered_workspaces,
                    )
                ),
                consent_key=f'imported:{SOURCE_CLAUDE}:{encoded_project}',
                readable=readable,
            ))
    return sources


def _discover_codex_source(root: Path, *, include_empty: bool) -> NativeMemorySource | None:
    override = os.environ.get('CODEX_HOME')
    codex_home = Path(override).expanduser() if override else root / '.codex'
    memory_dir = codex_home / 'memories'
    if not memory_dir.is_dir():
        return None
    files, readable = _scan_importable_files(memory_dir, SOURCE_CODEX)
    if not files and not include_empty:
        return None
    return NativeMemorySource(
        kind=SOURCE_CODEX,
        path=memory_dir,
        files=tuple(files),
        workspace_id=None,
        consent_key=f'imported:{SOURCE_CODEX}',
        readable=readable,
    )


def is_importable_native_memory_file(kind: str, path: Path | str) -> bool:
    """Return true if ``path`` is a known native-memory file for ``kind``."""
    candidate = Path(path)
    if candidate.name == 'MEMORY.md':
        return False
    if candidate.suffix.lower() not in _TEXT_SUFFIXES:
        return False
    return _map_native_file(kind, candidate.name) is not None


def _scan_importable_files(
    memory_dir: Path,
    kind: str,
) -> tuple[list[NativeMemoryFile], bool]:
    root = _safe_resolve(memory_dir)
    if root is None:
        return [], False
    items: list[NativeMemoryFile] = []
    readable = True
    try:
        paths = sorted(memory_dir.rglob('*'))
    except OSError:
        return [], False
    for path in paths:
        try:
            is_file = path.is_file()
        except OSError:
            readable = False
            continue
        if not is_file:
            continue
        resolved = _safe_resolve(path)
        if resolved is None:
            readable = False
            continue
        if not _is_within(resolved, root):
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
            readable = False
            continue
        if stat.st_size > MAX_NATIVE_MEMORY_BYTES:
            continue
        items.append(NativeMemoryFile(
            path=resolved,
            basename=resolved.name,
            prefix=mapped[0],
            memory_type=mapped[1],
        ))
    return items, readable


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


def _path_identity(path: str | Path) -> str:
    return os.path.normcase(str(Path(path).resolve(strict=False)))


def _reconcile_native_records(
    store: MemoryStore,
    source: NativeMemorySource,
    seen_record_ids: set[str],
    report: NativeImportReport,
    *,
    reconciliation: NativeReconciliation,
    readable: bool,
) -> None:
    """Apply fail-open per-record mirror evidence in one store transaction."""

    from daecore.memory.validation import validate_record

    positive_paths = {
        _path_identity(path) for path in reconciliation.positive_removed_paths
    }
    if not readable:
        report.transient_unavailable_sources += 1
    changed_records: list[MemoryRecord] = []
    withdrawal_events: list[MemoryEvent] = []
    state_updates: dict[str, Any | None] = {}
    with store._locked():
        records = store._backend._read_records()
        prior_states = store._backend.read_mirror_presence_states()
        for record in records.values():
            if not _record_belongs_to_native_source(record, source):
                continue
            metadata = record.metadata or {}
            source_path = metadata.get('_daecore_source_path')
            present = record.id in seen_record_ids
            positive_removal = bool(
                readable
                and not present
                and source_path
                and _path_identity(str(source_path)) in positive_paths
            )
            state = observe_mirror_presence(
                prior_states.get(record.id),
                MirrorObservation(
                    epoch_id=reconciliation.epoch_id,
                    observed_at=reconciliation.observed_at,
                    readable=readable,
                    record_present=present if readable else None,
                    positive_record_removal=positive_removal,
                ),
                minimum_epoch_separation=reconciliation.minimum_epoch_separation,
            )
            state_updates[record.id] = None if present else state
            should_withdraw = state.disposition in {
                'withdraw_positive_removal',
                'withdraw_confirmed_missing',
            }
            if (
                state.disposition == 'retain_pending_confirmation'
                and record.is_current
                and not present
            ):
                report.records_pending_removal += 1
            if not should_withdraw or not record.is_current:
                continue
            record.invalid_at = reconciliation.observed_at
            record.updated_at = reconciliation.observed_at
            validate_record(record)
            changed_records.append(record)
            withdrawal_events.append(MemoryEvent(
                record_id=record.id,
                event_type=MemoryEventType.SOURCE_WITHDRAWN,
                created_at=reconciliation.observed_at,
                reason='native external memory source record withdrawn',
                metadata={
                    'source_path': source_path,
                    'source_consent_key': source.consent_key,
                    'provenance': source.provenance,
                    'reconciliation_epoch_id': reconciliation.epoch_id,
                    'evidence': (
                        'positive_record_removal'
                        if positive_removal
                        else 'two_readable_epochs'
                    ),
                },
            ))
        if state_updates or changed_records:
            store._backend.commit_mirror_reconciliation(
                records=changed_records,
                events=withdrawal_events,
                states=state_updates,
            )
    report.records_withdrawn += len(changed_records)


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


def _claude_project_workspaces() -> tuple[tuple[str, Path, str], ...]:
    """Registered roots prepared for Claude project-dir attribution.

    A global sweep visits every consented project dir at once, so attribution
    has to follow the dir being scanned rather than one caller-supplied root —
    resolving against a single root would stamp every project with that root's
    workspace, or with None when there is no root at all.

    The encoded root is kept beside the real root. Exact matches are cheap;
    nested projects are verified against real descendants before inheriting a
    workspace, because Claude's encoding is lossy and a string-prefix match
    alone can confuse a sibling path with a child path.
    """
    try:
        from daecore.workspace.registry import load_registry

        entries = [
            (
                _encode_claude_project_dir(Path(entry.root_path)).lower(),
                Path(entry.root_path).expanduser().resolve(),
                entry.workspace_id,
            )
            for entry in load_registry().workspaces
            if entry.root_path
        ]
        return tuple(sorted(entries, key=lambda item: len(item[0]), reverse=True))
    except Exception:  # noqa: BLE001 — attribution is best-effort provenance
        return ()


def _workspace_id_for_claude_project(
    encoded_project: str,
    workspaces: tuple[tuple[str, Path, str], ...],
) -> str | None:
    """Resolve one encoded Claude project without inventing containment."""
    target = encoded_project.lower()
    for encoded_root, root, workspace_id in workspaces:
        if target == encoded_root:
            return workspace_id
        if (
            target.startswith(f'{encoded_root}-')
            and _encoded_descendant_exists(root, target)
        ):
            return workspace_id
    return None


def _encoded_descendant_exists(root: Path, target: str) -> bool:
    """Return whether a real descendant of ``root`` has ``target`` encoding.

    Only branches whose encoded path is a prefix of the target are visited, so
    this does not turn native-memory discovery into a recursive workspace scan.
    """
    try:
        resolved_root = root.resolve()
    except OSError:
        return False
    pending = [resolved_root]
    seen = {resolved_root}
    while pending:
        current = pending.pop()
        try:
            children = current.iterdir()
        except OSError:
            continue
        for child in children:
            try:
                if not child.is_dir():
                    continue
                resolved = child.resolve()
                resolved.relative_to(resolved_root)
            except (OSError, ValueError):
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            encoded = _encode_claude_project_dir(resolved).lower()
            if encoded == target:
                return True
            if target.startswith(f'{encoded}-'):
                pending.append(resolved)
    return False


def _workspace_id_for_root(project_root: Path | None) -> str | None:
    """The registered workspace containing ``project_root``, or None.

    Attribution never invents identity: an unknown or unregistered root
    imports unattributed rather than under a synthesized label.
    """
    if project_root is None:
        return None
    try:
        from daecore.workspace.registry import load_registry

        entry = load_registry().workspace_for_path(
            str(Path(project_root).expanduser().resolve())
        )
        return entry.workspace_id if entry is not None else None
    except Exception:  # noqa: BLE001 — attribution is best-effort provenance
        return None


def _save_consent_entries(entries: dict[str, dict[str, Any]]) -> None:
    from daecore._atomic_file import atomic_write_bytes

    path = _consent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'schema_version': CONSENT_SCHEMA_VERSION,
        'sources': sorted(entries.values(), key=lambda item: str(item.get('consent_key', ''))),
    }
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + '\n').encode('utf-8')
    if not atomic_write_bytes(path, encoded):
        raise OSError(f'could not atomically publish native-memory consent at {path}')


@contextmanager
def _consent_write_guard():
    """Serialize consent read/modify/write across threads and processes."""

    with _state_write_guard(_consent_path(), _CONSENT_WRITE_LOCK):
        yield


@contextmanager
def _state_write_guard(path: Path, thread_lock: threading.RLock):
    """Serialize one native-import sidecar across threads and processes."""

    from daecore.daemon.filelock import acquire_held_lock

    with thread_lock:
        lock_path = path.with_suffix('.lock')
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
    'CONSENT_SCHEMA_VERSION',
    'IMPORT_TOMBSTONES_FILENAME',
    'MAX_NATIVE_MEMORY_BYTES',
    'NativeDetachPlan',
    'NativeImportFamily',
    'NativeImportReport',
    'NativeMemoryChunk',
    'NativeMemoryFile',
    'NativeMemorySource',
    'NativeReconciliation',
    'SOURCE_CLAUDE',
    'SOURCE_CODEX',
    'consent_state',
    'consented_native_memory_routes',
    'consented_native_memory_sources',
    'detach_native_import_family',
    'discover_native_memory_sources',
    'has_consent',
    'import_native_memory_sources',
    'is_importable_native_memory_file',
    'is_import_tombstoned',
    'list_native_import_families',
    'plan_native_import_detach',
    'read_import_tombstones',
    'record_consent',
    'record_import_complete',
    'refresh_native_memory_source',
    'sync_native_memory_sources',
    'write_import_tombstone',
    'write_import_tombstones_for_records',
]
