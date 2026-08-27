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

The implementation lives in this package's modules — `intake` (source
discovery, scanning, workspace mapping), `consent` (consent and tombstone
state), `mapping` (file parsing and record creation), and `reconcile`
(record reconciliation) — while this `__init__` remains the sole import
and patch surface: it re-exports every function those modules define, and
their bodies resolve the patched collaborator seams back through
`daecore.memory.native_import` at call time, so patches on those names
keep intercepting. Helpers outside that seam roster bind module-locally;
patch the owning module to intercept them.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from daecore.memory.coordinates import Origin
from daecore.memory.native_import.consent import (  # noqa: F401
    _append_import_tombstones,
    _consent_path,
    _consent_write_guard,
    _import_tombstone_path,
    _save_consent_entries,
    _state_write_guard,
    consent_state,
    has_consent,
    is_import_tombstoned,
    read_import_tombstones,
    record_consent,
    record_import_complete,
    write_import_tombstone,
    write_import_tombstones_for_records,
)
from daecore.memory.native_import.intake import (  # noqa: F401
    _claude_project_workspaces,
    _discover_claude_sources,
    _discover_codex_source,
    _encode_claude_project_dir,
    _encoded_descendant_exists,
    _is_within,
    _map_native_file,
    _safe_resolve,
    _scan_importable_files,
    _workspace_id_for_claude_project,
    _workspace_id_for_root,
    consented_native_memory_routes,
    consented_native_memory_sources,
    discover_native_memory_sources,
    is_importable_native_memory_file,
    refresh_native_memory_source,
)
from daecore.memory.native_import.mapping import (  # noqa: F401
    _classify_import,
    _import_chunk,
    _import_file,
    _native_chunk_from_content,
    _native_record_id,
    _native_source_uid,
    _parse_native_chunks,
    _save_native_record,
    _source_relative_key,
)
from daecore.memory.native_import.reconcile import (  # noqa: F401
    _new_reconciliation,
    _path_identity,
    _path_within_or_equal,
    _reconcile_native_records,
    _record_belongs_to_native_source,
)
from daecore.memory.schema import MemoryRecord
from daecore.memory.store import MemoryStore, StoreNotProvisionedError
from daecore.paths import home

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
    mutation_scope: (
        Callable[
            [NativeMemorySource, NativeMemoryFile | None],
            AbstractContextManager[None],
        ]
        | None
    ) = None,
) -> NativeImportReport:
    """Import selected native-memory sources into the generated-memory store.

    This path is fail-open per file: unreadable files are recorded in the
    report and do not abort the install flow.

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

    ``mutation_scope`` lets a daemon caller admit each source file as one
    externally coordinated mutation unit. It is entered once per file and
    once more with ``item=None`` for that source's reconciliation and receipt.
    The default keeps direct import behavior unchanged.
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
            from daecore.inference import classifier as _cc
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
                unit = (
                    mutation_scope(source, item)
                    if mutation_scope is not None
                    else nullcontext()
                )
                with unit:
                    try:
                        imported = _import_file(store, source, item, report, classifier)
                        if imported is None:
                            reconciliation_readable = False
                        else:
                            seen_record_ids.update(imported)
                    except Exception as exc:  # noqa: BLE001 - fail-open import surface
                        report.errors.append(f'{item.path}: {type(exc).__name__}: {exc}')
                        reconciliation_readable = False
            final_unit = (
                mutation_scope(source, None)
                if mutation_scope is not None
                else nullcontext()
            )
            with final_unit:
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


def _memory_store_config(config_or_root: Any) -> Any:
    memory_root = getattr(config_or_root, 'memory_root', None)
    repo_root = getattr(config_or_root, 'repo_root', None)
    if memory_root is not None or repo_root is not None:
        return config_or_root
    root = Path(config_or_root)
    return SimpleNamespace(
        repo_root=root,
        memory_root=home() / 'memory',
    )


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
