"""File-system event pipeline for live index updates.

Watchdog monitors source directories resolved from the configuration authority. Each
file-system event routes into a bounded coalescing change queue
(``server.change_queue``) that collapses repeat edits behind a quiet window,
retries transient failures with bounded attempts, escalates overload to an
authoritative workspace rescan, and defers fenced work without consuming its
retry budget. Applied events reach the SQLite index via
``delta_update_for_file`` and are emitted to a JSONL log for downstream
consumers.

WatcherService owns both observers and queues within one serving lifetime.
It reports observer failures, reconciles coverage on maintenance ticks, and
drains accepted work before releasing its resources at shutdown.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from daecore import envconf
from daecore.config import Config
from daecore.document_formats import ADMISSION_ELIGIBLE_SUFFIXES
from daecore.filesystem_walk import logical_relative_path
from daecore.observability import query_log
from daecore.observability.semconv import validate_event_record

NATIVE_DISCOVERY_RETRY_SECONDS = 5 * 60

CORPUS_CHANGE_QUEUE_LIMIT = 2048

NATIVE_CHANGE_QUEUE_LIMIT = 256


def _pause_retains_corpus_work(pause) -> bool:
    """Retain events only when repairing policy will not rescan the corpus.

    Configuration pauses can clear after a byte-only repair, so events seen
    while they hold must remain queued. Other pause owners require an
    authoritative sync or refresh that inventories the workspace and already
    covers those paths; retaining them would create a pointless retry loop.
    """
    return str(getattr(pause, 'reason', '')).startswith('global_config_')


def _automatic_sync_state() -> tuple[bool | None, str | None]:
    """Resolve the installation policy without hiding an unreadable state."""
    from daecore.daemon.sync_policy import SyncPolicyError, read_sync_policy

    try:
        return read_sync_policy().automatic, None
    except SyncPolicyError as exc:
        return None, str(exc)


def _automatic_sync_enabled() -> bool:
    """Fail closed at mutation gates; health uses ``_automatic_sync_state``."""
    enabled, _error = _automatic_sync_state()
    return enabled is True


@dataclass(frozen=True)
class _CorpusRecoveryRequest:
    """A narrowed retry after one authoritative workspace inventory.

    ``retried`` is the subset of ``paths`` that already failed in the
    previous authoritative pass. The give-up rule keys on it: a path is
    dropped only after failing TWO consecutive passes, so a concurrent
    event merged into ``paths`` mid-recovery (which has failed at most
    once) is never discarded on its first transient failure — and a busy
    workspace's merged-path progress cannot postpone giving up on a
    genuinely bad file until the scope's bounded attempts exhaust.
    """

    config: Config
    paths: tuple[Path, ...]
    inventory_count: int
    retried: tuple[Path, ...] = ()


def _append_watcher_failed(error: str) -> None:
    """Record that this process's watcher boot did not produce a live watcher."""
    _append_reindex_event({
        'kind': 'watcher_failed',
        'inserted': 0, 'deleted': 0, 'unchanged': 0, 'chunk_count': 0,
        'error': error,
        'pid': os.getpid(),
    })


def _append_native_watcher_failed(error: str) -> None:
    """Record failure of the independent native-memory filesystem observer."""
    _append_reindex_event({
        'kind': 'native_watcher_failed',
        'error': error,
        'pid': os.getpid(),
    })


def _append_reindex_event(event: dict) -> None:
    """Append one event line to reindex_events.jsonl. Best-effort.

    Schema (v1) includes ordinary delta outcomes plus explicit watcher
    lifecycle, overload-recovery, durable-pause, and native-sync records.
    Common delta fields are:
        {
          "ts": "<ISO8601 UTC>",
          "kind": "created" | "modified" | "deleted" | "no_match"
                | "no_chunks" | "error",
          "source_path": "<repo-relative posix>" (omitted on watcher_failed),
          "inserted": <int>, "deleted": <int>, "unchanged": <int>,
          "chunk_count": <int>,
          "duration_ms": <int> (apply latency; omitted on watcher_failed),
          "error": "<msg>" (only on watcher_failed)
        }
    """
    import json as _json
    from datetime import UTC as _UTC
    from datetime import datetime as _dt

    from daecore.observability.rotate import append_with_rotation as _rotate_append
    try:
        path = query_log.reindex_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        full = {'ts': _dt.now(_UTC).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z', **event}
        issues = validate_event_record('reindex_events', full, file=path.name)
        if issues:
            print(
                f"daecore reindex_log: dropped invalid event ({issues[0].message})",
                file=sys.stderr,
            )
            return
        line = _json.dumps(full, ensure_ascii=False, separators=(',', ':')) + '\n'
        _rotate_append(path, line)
    except OSError as e:
        print(
            f"daecore reindex_log: append failed "
            f"({type(e).__name__}: {e})",
            file=sys.stderr,
        )


def _stat_identity(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


class _ModificationGate:
    """Admit a modified event only when the file's identity moved.

    Windows raises a "modified" notification for a last-access or attribute
    update, so with NTFS access times enabled every first read of a source
    file in an hour arrives as an edit. A modified event is admitted only when
    the file's ``(mtime_ns, size)`` moved since the last admitted event for
    that path; the first event after boot always passes, and the bytes check
    behind the gate answers a true repeat for one hash. Each observer handler
    owns one gate, so two observers watching the same file each see their own
    transition, and a handler consults it only for paths it accepts, so the
    map holds source files and nothing else.
    """

    # FAT, exFAT, and some SMB shares round mtime to whole seconds, so two
    # same-size saves inside one tick share an identity. A file written within
    # this window is admitted regardless; the bytes check settles it.
    SETTLE_SECONDS = 2.0

    def __init__(self) -> None:
        self._seen: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(path: Path) -> str:
        return os.path.normcase(str(path))

    def observable(self, path: Path) -> bool:
        """True when ``path`` changed size or mtime since its last admitted event."""
        identity = _stat_identity(path)
        if identity is None:
            return True  # vanished between the event and the stat: the delta decides
        key = self._key(path)
        with self._lock:
            previous = self._seen.get(key)
            self._seen[key] = identity
        if previous != identity:
            return True
        return time.time() - identity[0] / 1e9 < self.SETTLE_SECONDS

    def forget(self, path: Path) -> None:
        with self._lock:
            self._seen.pop(self._key(path), None)

    def forget_tree(self, root: Path) -> None:
        """Drop every entry under a deleted or renamed directory."""
        prefix = self._key(root).rstrip(os.sep) + os.sep
        with self._lock:
            for key in [key for key in self._seen if key.startswith(prefix)]:
                del self._seen[key]


# watchdog's default Windows mask also reports last-access, attribute, and
# security changes as modifications; an ACL change on a workspace root then
# arrives as an edit of every file under it. The mask is a module global read
# at every directory read, so narrowing it before an observer starts covers
# every watch of every observer in this process, including the build's
# hint-capture observer, which wants the same edits and nothing more.
_WINDOWS_EDIT_NOTIFY_FLAGS = (
    'FILE_NOTIFY_CHANGE_FILE_NAME',
    'FILE_NOTIFY_CHANGE_DIR_NAME',
    'FILE_NOTIFY_CHANGE_SIZE',
    'FILE_NOTIFY_CHANGE_LAST_WRITE',
    'FILE_NOTIFY_CHANGE_CREATION',
)


def _narrow_windows_notify_flags() -> None:
    """Subscribe Windows observers to edits, creations, and renames only."""
    if sys.platform != 'win32':
        return
    try:
        from watchdog.observers import winapi

        mask = 0
        for name in _WINDOWS_EDIT_NOTIFY_FLAGS:
            mask |= int(getattr(winapi, name))
    except Exception:  # noqa: BLE001 - an unknown backend keeps its own mask
        return
    winapi.WATCHDOG_FILE_NOTIFY_FLAGS = mask


def _report_discovery_owns_path(config: Config, rel_path: str) -> bool:
    """Return whether the current discovery receipt owns an existing path."""

    report = getattr(config, "admission_report", None)
    if report is None:
        return False
    if any(
        getattr(item, "rel_path", None) == rel_path
        for item in (*report.admitted, *report.rejected)
    ):
        return True
    return any(
        getattr(item, "rel_path", None) == rel_path
        and getattr(item, "reason", "") != "covered by declared source"
        for item in report.walker_excluded
    )


def _stored_corpus_route(config: Config, rel_path: str) -> str | None:
    """Recover ownership for a deleted path from the sealed ingestion report."""

    workspace_id = str(getattr(config, "workspace_id", "") or "")
    if not workspace_id:
        return None
    from daecore.storage.index import connections, ingestion_reports
    from daecore.storage.index.generations import index_exists

    if not index_exists(Path(config.index_path)):
        return None

    conn = None
    try:
        conn = connections.open_db_readonly(config.index_path, allow_wal=True)
        entries = ingestion_reports.read_ingestion_report_entries(
            conn,
            workspace_id=workspace_id,
            entry_kind="parser",
            source_path=rel_path,
        )
    except Exception:  # noqa: BLE001 - delete routing falls back to policy evidence
        return None
    finally:
        if conn is not None:
            conn.close()
    origins = {entry.origin for entry in entries}
    if "declared" in origins:
        return "declared"
    if "discovered" in origins:
        return "discovered"
    return None


def _config_ignore_rules(config: Config) -> tuple[tuple[bool, str], ...]:
    """The served config's composed ignore policy, compiled and memoized.

    Repository-local policy files are inert; the only ignore policy is the
    authority-composed pattern tuple carried on the resolved config.
    """
    from daecore.admission.ignore_policy import compiled_patterns_cached

    return compiled_patterns_cached(tuple(getattr(config, 'ignore_patterns', ())))


def _corpus_event_route(config: Config, abs_path: Path) -> str | None:
    """Choose declared or discovery ownership for one filesystem event.

    Declared ownership is checked before ignore policy: declared sources
    are authoritative allowlists and index THROUGH ignore patterns; the
    policy governs only discovery candidacy.
    """

    from daecore.retrieval.build.source import normalize_source_path
    from daecore.retrieval.delta import matching_source

    try:
        rel_path = normalize_source_path(abs_path, Path(config.repo_root))
    except (OSError, ValueError):
        return None

    if abs_path.is_file():
        match = matching_source(config, abs_path)
        if match is not None:
            source, _source_path = match
            return "discovered" if source.origin == "discovered" else "declared"

    import daecore.admission.ignore_policy as admission

    ignore_rules = _config_ignore_rules(config)
    if ignore_rules and admission.is_ignored(rel_path, list(ignore_rules)):
        return None
    if _report_discovery_owns_path(config, rel_path):
        return "discovered"
    stored_route = _stored_corpus_route(config, rel_path)
    if stored_route is not None:
        return stored_route
    if getattr(config, "admission_report", None) is None or not abs_path.is_file():
        return None

    from daecore.admission.discovery import consider_discovery_file

    candidate, _exclusion = consider_discovery_file(
        Path(config.repo_root), abs_path, ignore_rules=ignore_rules,
    )
    return "discovered" if candidate is not None else None


def _corpus_event_is_ignored(config: Config, abs_path: Path) -> bool:
    """Distinguish an ignored deleted path from the legacy delete fallback."""

    import daecore.admission.ignore_policy as admission

    try:
        rel_path = logical_relative_path(abs_path, config.repo_root)
    except (OSError, ValueError):
        return False
    ignore_rules = _config_ignore_rules(config)
    return bool(ignore_rules and admission.is_ignored(rel_path, list(ignore_rules)))


def _latch_corpus_pause_guarded(
    *, scope: str, reason: str, detail: str, required_action: str,
) -> bool | None:
    """Latch a durable pause; ``None`` means the latch itself failed.

    The latch performs a strict state read plus an atomic write, and either
    raises ``OSError`` (unreadable state file, full disk). That failure must
    surface as a bounded queue retry with a visible receipt, never as an
    exception escaping the drain path.
    """
    from daecore.server.watcher_state import latch_corpus_pause

    try:
        return latch_corpus_pause(
            scope=scope,
            reason=reason,
            detail=detail,
            required_action=required_action,
        )
    except OSError as exc:
        print(
            f"daecore live-reindex: could not persist watcher pause ({exc})",
            file=sys.stderr,
        )
        _append_reindex_event({
            'kind': 'error',
            'source_path': scope,
            'inserted': 0,
            'deleted': 0,
            'unchanged': 0,
            'chunk_count': 0,
            'error': f'corpus pause latch failed: {type(exc).__name__}: {exc}',
        })
        return None


def _automatic_corpus_config(config: Config, registry) -> Config | None:
    """Resolve the latest corpus plane while preserving staged runtime planes.

    The daemon singleton is intentionally process-stable.  Automatic policy
    builds still need the newest corpus-policy signature, but must never
    adopt a hard geometry edit or unrelated process settings.  Synthetic test
    configs carry no authority identity and retain their supplied behavior.
    """
    if getattr(config, 'authority_geometry_hash', None) is None:
        return config

    from daecore.config import (
        config_from_authority,
        hard_refresh_required,
        load_authority_document,
        validate_authority_document,
    )

    doc = load_authority_document()
    validate_authority_document(doc, registry)
    requested = config_from_authority(doc, registry=registry)
    served_hard_pending = hard_refresh_required(requested)
    daemon_reload_pending = (
        requested.authority_geometry_hash != config.authority_geometry_hash
    )
    if served_hard_pending or daemon_reload_pending:
        _append_reindex_event({
            'kind': 'config_rebuild_staged',
            'scope': '*',
            'required_action': (
                'daecore refresh' if served_hard_pending else 'daecore restart'
            ),
        })
        return None

    from daecore.config import project_corpus_plane

    return project_corpus_plane(config, requested)


def _native_sync_event(report, source_path: str, duration_ms: int) -> dict:
    """One native_memory_sync event, shaped to the reindex_events schema."""
    errors = list(report.errors)
    if report.skipped_oversize:
        errors.append(f'{report.skipped_oversize} native memory file(s) exceeded the size limit')
    return {
        'kind': 'native_memory_sync',
        'source_path': source_path,
        'inserted': report.records_imported,
        'updated': report.records_updated,
        'deleted': report.records_withdrawn,
        'withdrawn': report.records_withdrawn,
        'pending_removal': report.records_pending_removal,
        'transient_unavailable_sources': report.transient_unavailable_sources,
        'unchanged': report.skipped_unchanged,
        'chunk_count': report.records_imported + report.records_updated,
        'duration_ms': duration_ms,
        'errors': errors,
        'substages': {
            stage: round(elapsed, 3) for stage, elapsed in sorted(report.stage_ms.items())
        },
        'unchanged_replays': report.unchanged_replays,
    }


def _queue_error(kind: str, identity: str, exc: BaseException) -> None:
    _append_reindex_event({
        'kind': 'error',
        'source_path': identity,
        'inserted': 0,
        'deleted': 0,
        'unchanged': 0,
        'chunk_count': 0,
        'error': f'{kind} queue callback failed: {type(exc).__name__}: {exc}',
    })


def _queue_exhausted(
    scope: str,
    attempts: int,
    reason: str,
    *,
    required_action: str,
) -> None:
    """Persist a visible terminal receipt after bounded recovery attempts."""
    # attempts == 0 means the work never got a recovery attempt at all — a
    # shutdown drain retained it (e.g. admission fenced while the daemon was
    # stopping); "blocked after 0 recovery attempts" would misread as a
    # failure count.
    detail = (
        f'watcher scope blocked after {attempts} recovery attempts: {reason}'
        if attempts > 0
        else f'watcher scope retained unapplied work at shutdown: {reason}'
    )
    _append_reindex_event({
        'kind': 'error',
        'source_path': scope,
        'inserted': 0,
        'deleted': 0,
        'unchanged': 0,
        'chunk_count': 0,
        'error': f'{detail}; run `{required_action}`',
    })


def _native_queue_exhausted(scope: str, attempts: int, reason: str) -> None:
    # Maintenance-fence refusals DEFER (never exhaust), so reaching here means
    # the native sync itself failed repeatedly. Nothing outside this process
    # can re-arm the in-memory queue, so the honest remedy is a daemon
    # restart: startup reconciliation then resynchronizes the whole source.
    _queue_exhausted(
        scope,
        attempts,
        reason,
        required_action='daecore restart',
    )


def _on_corpus_queue_overflow(scope: str, dropped: int) -> None:
    _append_reindex_event({
        'kind': 'watcher_overflow',
        'scope': scope,
        'dropped_paths': dropped,
        'recovery': 'workspace-inventory-rescan',
    })


def _on_native_queue_overflow(scope: str, dropped: int) -> None:
    _append_reindex_event({
        'kind': 'native_watcher_overflow',
        'scope': scope,
        'dropped_paths': dropped,
        'recovery': 'native-source-reconciliation',
    })


def _merge_corpus_scope_retry(retry_payload, concurrent, dirty_payload):
    """Fold concurrent edits into a narrowed corpus recovery retry.

    A concurrent full-scope dirty payload supersedes narrowing — the whole
    workspace must rescan anyway. Otherwise the retried set is the narrowed
    failed paths plus every path that changed while the recovery ran outside
    the queue lock: keeping only the narrowed set would lose those edits
    (they were consumed from the pending map), and keeping only the newest
    event's plain Config would repeat a full inventory rescan on every retry.
    """
    if dirty_payload is not None:
        return dirty_payload
    if not isinstance(retry_payload, _CorpusRecoveryRequest):
        # A plain Config retry already means a full rescan, which covers the
        # concurrent paths; the default newest-payload behavior is correct.
        return None
    merged = dict.fromkeys(retry_payload.paths)
    for key, _payload in concurrent:
        merged.setdefault(Path(key))
    return _CorpusRecoveryRequest(
        config=retry_payload.config,
        paths=tuple(merged),
        inventory_count=retry_payload.inventory_count,
        # Merged concurrent paths have not failed an authoritative pass yet;
        # only the narrowed set keeps its two-consecutive-failures standing.
        retried=retry_payload.retried,
    )


def _refused_queue_outcome():
    """Drop deliberate lifecycle disables; defer temporary maintenance fences.

    Only a positively observed ``disabled`` sentinel discards the event: the
    operator turned the installation off, and dropped admission is the
    documented behavior. ``indeterminate`` (a transient sentinel read failure)
    and ``enabled`` (a maintenance fence refused admission) both DEFER — the
    work is rescheduled without consuming a bounded retry attempt, because a
    fence (a running ``daecore refresh`` can hold one for minutes) is not
    evidence of a fault and must never exhaust a scope into the terminal
    blocked state. Deferred backlog stays visible in the queue snapshot.
    """
    from daecore.server.change_queue import QueueOutcome

    try:
        from daecore.sentinel.lifecycle import sentinel_state

        state = sentinel_state(scope='user')
    except Exception:  # noqa: BLE001 - an unreadable kill switch reads as indeterminate
        state = 'indeterminate'
    return QueueOutcome.DROP if state == 'disabled' else QueueOutcome.DEFER


def _workspace_inventory_paths(config: Config) -> list[Path]:
    """Current and formerly-indexed source paths for one registered workspace."""
    from daecore.retrieval.build.source import source_path_to_abs
    from daecore.retrieval.freshness import current_source_file_map
    from daecore.storage.index import connections

    current = current_source_file_map(config)
    # The index read is authoritative for deletions: files that vanished from
    # disk are found only here. A read failure must therefore fail the whole
    # recovery pass (the queue converts the raise into a bounded RETRY) —
    # swallowing it would narrow the rescan to surviving files and publish a
    # false `watcher_recovered` receipt while deleted chunks keep serving.
    conn = connections.open_db_readonly(config.index_path, allow_wal=True)
    try:
        workspace_id = str(config.workspace_id or '')
        if workspace_id:
            rows = conn.execute(
                'SELECT DISTINCT source_path FROM chunks '
                'WHERE memory_id IS NULL AND workspace_id = ? '
                "AND source_path IS NOT NULL AND source_path <> ''",
                (workspace_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                'SELECT DISTINCT source_path FROM chunks '
                'WHERE memory_id IS NULL AND workspace_id IS NULL '
                "AND source_path IS NOT NULL AND source_path <> ''"
            ).fetchall()
        indexed = {str(row['source_path']) for row in rows}
    finally:
        conn.close()
    paths = dict(current)
    for source_path in indexed - set(current):
        paths[source_path] = source_path_to_abs(config, source_path)
    return [paths[key] for key in sorted(paths)]


def _is_corpus_event_candidate(path: Path) -> bool:
    """Cheap parser-surface filter before workspace, ignore, or index reads."""

    from daecore.document_formats import PARSER_DOCUMENT_SUFFIXES

    return path.suffix.lower() in PARSER_DOCUMENT_SUFFIXES


def _path_within_or_equal(path: str | Path, root: str | Path) -> bool:
    path_text = os.path.normcase(os.path.abspath(os.fspath(path)))
    root_text = os.path.normcase(os.path.abspath(os.fspath(root)))
    return path_text == root_text or path_text.startswith(root_text + os.sep)


@dataclass(frozen=True)
class _StartupSweep:
    """One boot's synthetic change sweep across every watched workspace.

    ``skipped`` counts workspaces whose index could not be read
    at all, so nothing replayed for them; ``degraded`` counts workspaces whose
    watermark or inventory could not be read, so only part of the sweep ran.
    """

    paths: tuple[Path, ...]
    workspace_count: int
    enumerated: int
    substages: dict[str, float]
    skipped: int = 0
    degraded: int = 0


class WatcherService:
    """Own event admission, both queues, observer workers, and shutdown."""

    def __init__(self, serving) -> None:
        self._serving = serving
        self._change_queues_lock: threading.Lock = threading.Lock()
        self._corpus_queue = None
        self._native_queue = None
        self._corpus_blocked_identities: dict = {}
        self._watcher_observer = None
        self._watcher_started: bool = False
        self._watcher_started_lock = threading.RLock()
        self._watcher_watch_count: int = 0
        self._watcher_requested_watch_count: int = 0
        self._watcher_handler = None
        self._watcher_watches: dict[str, object] = {}
        self._watcher_root_config = None
        self._startup_replay_pending: dict[str, str] = {}
        self._startup_replay_lock: threading.Lock = threading.Lock()
        self._native_watcher_observer = None
        self._native_watcher_handler = None
        self._native_watcher_watches: dict[str, object] | None = None
        self._native_watcher_root_config = None
        self._native_watcher_started: bool = False
        self._native_watcher_started_lock: threading.Lock = threading.Lock()
        self._native_watcher_watch_count: int = 0
        self._native_watcher_requested_watch_count: int = 0
        self._lifecycle_stopping: threading.Event = threading.Event()
        self._watcher_workspace_configs: dict[str, object] | None = None
        self._config_lock = threading.RLock()
        self._routing_memo_lock = threading.Lock()
        self._registry_memo = None
        self._native_routes_memo = None
        self._workspace_lifecycle = None


    def _workspace_config_map(self) -> dict[str, Config] | None:
        """Cached ``{workspace_id: Config}`` for the global watcher, or None.

        In global multi-workspace mode each registered workspace's indexing Config
        is resolved ONCE from its authority stanza and pinned to the
        SHARED global index path + tagged with its ``workspace_id`` — the same shape
        ``resolve_workspace_config`` produces for the global build core. A live file
        event maps to its workspace by containment and runs the per-chunk delta
        against that workspace's config so only the right workspace's rows move.

        Always returns a dict (empty when no workspaces are registered). Per-event
        resolution is deliberately avoided: it would re-run git/autodetect on every
        keystroke.
        """
        daemon_cfg = self._serving.config()
        with self._config_lock:
            cached = self._watcher_workspace_configs
            if cached is not None:
                return cached

        from dataclasses import replace as _replace

        from daecore.retrieval.workspace_resolution import resolve_workspace_config
        from daecore.workspace.registry import load_registry

        reg = load_registry()
        routing_cfg = daemon_cfg

        # At daemon boot the authority may be newer than the served generation.
        # Until the config observer's cached global rebuild publishes, routing a
        # file event through the live stanza would expose the new policy before
        # the generation flip. Keep corpus watching empty instead. The successful
        # reconcile clears this memo and starts the watcher against the published
        # revision; native-memory synchronization is a separate service.
        if getattr(daemon_cfg, 'is_global', False):
            from daecore.config import corpus_revision_is_applied
            from daecore.storage.index.generations import index_exists

            try:
                routing_cfg = _automatic_corpus_config(daemon_cfg, reg)
            except Exception:  # noqa: BLE001 - invalid live policy fails closed
                routing_cfg = None
            if routing_cfg is None:
                return {}
            served_exists = index_exists(Path(routing_cfg.index_path))
            if served_exists and not self._serving.index_build_in_progress():
                try:
                    revision_applied = corpus_revision_is_applied(routing_cfg)
                except Exception:  # noqa: BLE001 - unreadable serving state fails closed
                    revision_applied = False
                if not revision_applied:
                    return {}
        resolved: dict[str, Config] = {}
        if reg is not None:
            # A disabled workspace is excluded from the routing map, which excludes
            # it from watch-spec resolution AND per-event ownership in one place.
            for entry in reg.serving_workspaces():
                if (self._workspace_lifecycle is not None
                        and not self._workspace_lifecycle.verified_for_watching(entry)):
                    continue
                cfg = resolve_workspace_config(
                    entry, embedder_model=routing_cfg.embedder_model,
                    manifest_index_path=routing_cfg.index_path,
                )
                if cfg is None:
                    continue
                # Pin to the SHARED global index (the per-workspace resolve returns
                # the repo-local index_path); is_global stays True so the delta
                # reads config.workspace_id and the shared rows.
                resolved[entry.workspace_id] = _replace(
                    cfg, index_path=routing_cfg.index_path, is_global=True,
                )
        with self._config_lock:
            self._watcher_workspace_configs = resolved
        return resolved


    def _cached_registry(self):
        """Load the workspace registry through the stat-guarded routing memo."""

        from daecore.workspace.registry import load_registry, registry_path

        identity = _stat_identity(registry_path())
        if identity is not None:
            with self._routing_memo_lock:
                memo = self._registry_memo
                if memo is not None and memo[0] == identity:
                    return memo[1]
        registry = load_registry()
        if identity is not None:
            with self._routing_memo_lock:
                self._registry_memo = (identity, registry)
        return registry


    def _config_for_event_path(self, abs_path: Path) -> Config | None:
        """Resolve the indexing Config for a watched file event.

        Looks up the registered workspace CONTAINING the file (longest-root-wins)
        in the cached workspace-config map. Returns None when no registered workspace
        owns the path (an un-absorbed edit is not indexed) so the caller can skip
        rather than misattribute the edit to daecore's own corpus.
        """
        ws_map = self._workspace_config_map()
        reg = self._cached_registry()
        entry = reg.workspace_for_path(abs_path)
        if entry is None:
            return None
        return ws_map.get(entry.workspace_id)

    def _unverified_workspace(self, abs_path: Path):
        """Retain events while the first root probe is pending, without source I/O."""
        if self._workspace_lifecycle is None:
            return None
        entry = self._cached_registry().workspace_for_path(abs_path)
        if (entry is not None and not entry.disabled and entry.availability == 'available'
                and not self._workspace_lifecycle.verified_for_watching(entry)):
            return entry
        return None


    def reconcile_corpus(self, *, on_available=None) -> None:
        """Wake bounded availability checks without touching source roots on this tick."""
        if self._lifecycle_stopping.is_set():
            return
        if _automatic_sync_enabled():
            # A quiet workspace has no new event after a manual refresh. The
            # daemon's existing maintenance tick owns recovery; health only
            # reports the queue and never schedules index changes.
            with self._change_queues_lock:
                blocked_scopes = tuple(self._corpus_blocked_identities)
                corpus_queue = self._corpus_queue
            if corpus_queue is not None:
                for scope in blocked_scopes:
                    self._maybe_unblock_corpus_scope(corpus_queue, scope)
        if self._workspace_lifecycle is None:
            from daecore.server.workspace_lifecycle import WorkspaceLifecycle

            self._workspace_lifecycle = WorkspaceLifecycle(
                self._serving, on_change=self._invalidate_workspace_routing,
                on_watch=self._refresh_workspace_watches,
            )
        self._workspace_lifecycle.wake(on_available=on_available)

    def _invalidate_workspace_routing(self) -> None:
        with self._config_lock:
            self._watcher_workspace_configs = None

    def _refresh_workspace_watches(self) -> bool:
        if not _automatic_sync_enabled() or self._lifecycle_stopping.is_set():
            return True
        if self._serving.index_build_in_progress():
            return False
        if not self._watcher_started and not self._cached_registry().serving_workspaces():
            return True
        return self._ensure_corpus_watch_coverage()


    def _apply_delta_event(self, abs_path: Path, config: Config | None = None) -> bool | None:
        """Worker entry: normalize, delta, log, invalidate caches.

        Runs on the queue worker thread. Acquires ``_rebuild_lock`` so
        background-rebuild + swap cannot interleave with the per-file write.
        Queue callers pass the OWNING workspace's ``config`` they resolved at
        enqueue/recovery time; when omitted it is resolved here. ``False`` is a
        bounded RETRY signal to the queue (escalating to scope recovery after
        repeated failures), not a silent skip. ``None`` is ordinary backpressure
        and defers without spending that retry budget.
        """
        from daecore.retrieval.delta import (
            delta_update_discovered_file,
            delta_update_for_file,
            unchanged_source_projection,
        )
        from daecore.storage.index import errors
        # A path the startup sweep enqueued is a replay. The claim is consumed
        # here, on the first attempt that reaches the worker, so it can never
        # outlive the sweep and tag a later live edit of the same path as replay
        # work; the price is that a retried sweep path counts as live work on its
        # retry, which undercounts the cold-start rule rather than corrupting it.
        # A live edit coalesced onto the same key before that first attempt is
        # attributed to the replay, the conservative reading for the same rule.
        replay = self._consume_replay_claim(abs_path)

        # The config carries the right repo_root, sources, and workspace_id so
        # the delta is scoped to that workspace's rows in the shared index. None
        # means no registered workspace owns this path -> skip. Registry loading
        # fails LOUD on an unreadable/legacy registry; converting the raise into
        # a bounded retry keeps the queue worker alive while the receipt in the
        # event log names the cause.
        if config is None:
            try:
                if self._unverified_workspace(abs_path) is not None:
                    return None
                config = self._config_for_event_path(abs_path)
            except Exception as e:  # noqa: BLE001 — never crash the queue worker
                print(
                    f"daecore live-reindex: delta deferred for {abs_path} "
                    f"(workspace resolution failed: {e})",
                    file=sys.stderr,
                )
                return False
        if config is None:
            return True
        registry = self._cached_registry()
        from daecore.workspace.identity import root_key

        entry = registry.get(config.workspace_id) if registry is not None else None
        if (entry is None or entry.disabled or entry.availability != 'available'
                or root_key(entry.root_path) != root_key(config.repo_root)):
            return True  # A queued event cannot restore a removed or moved root.
        t0 = time.perf_counter()
        if envconf.get('DAECORE_LIVE_REINDEX_DEBUG'):
            print(f"  APPLY: {abs_path}", file=sys.stderr)

        try:
            rel_posix = logical_relative_path(abs_path, config.repo_root)
        except (OSError, ValueError):
            return True  # outside repo
        route = _corpus_event_route(config, abs_path)
        if route is None and _corpus_event_is_ignored(config, abs_path):
            return True
        if abs_path.is_file() and route is None:
            return True

        try:
            from daecore.storage.index.generations import GenerationLeaseHeldError, generation_lease

            with self._serving.index_updates(), generation_lease(config.index_path):
                current = self._cached_registry().get(entry.workspace_id)
                if (current is None or current.disabled or current.availability != 'available'
                        or root_key(current.root_path) != root_key(config.repo_root)):
                    return True
                # A file whose bytes the index already projected changes nothing:
                # a policy change rebuilds the whole workspace and never arrives
                # as a file event. Ending here keeps a read-triggered or touched
                # file from re-running admission, the classifier, and an index
                # transaction; the event still records the replay.
                result = unchanged_source_projection(config, abs_path)
                if result is None:
                    # One daemon-owned resident session embeds every incremental
                    # change. The handle is lazy: only a delta that actually
                    # inserts chunks resolves (and, cold, constructs) the
                    # session — a deletion stays model-free. A suspended
                    # corpus-embedding role raises at that first embed and the
                    # generic failure path defers this event for retry.
                    document_embedder = self._serving.delta_embedder
                    if route == "discovered":
                        result, config = delta_update_discovered_file(
                            config, abs_path, document_embedder=document_embedder,
                            resident_classifier=True,
                        )
                        workspace_id = str(config.workspace_id or "")
                        if workspace_id:
                            with self._config_lock:
                                if self._watcher_workspace_configs is not None:
                                    self._watcher_workspace_configs[workspace_id] = config
                    else:
                        result = delta_update_for_file(
                            config, abs_path, document_embedder=document_embedder,
                            resident_classifier=True,
                        )
        except GenerationLeaseHeldError:
            # Another process is publishing. The queue retries this event;
            # ordinary writer backpressure is not an indexing error.
            return None
        except (
            errors.PassageGeometryMismatchError,
            errors.EmbeddingCompatibilityMismatchError,
        ) as e:
            # Both are whole-index contract changes a per-file delta can never
            # repair: the stored passage layout or the stored vectors' embedding
            # compatibility no longer matches the active runtime. Pause once and
            # require the authoritative rebuild.
            drift_reason = (
                'embedding_compatibility_drift'
                if isinstance(e, errors.EmbeddingCompatibilityMismatchError)
                else 'passage_geometry_drift'
            )
            pause_scope = str(config.workspace_id or Path(config.repo_root).resolve())
            newly_latched = _latch_corpus_pause_guarded(
                scope=pause_scope,
                reason=drift_reason,
                detail=str(e),
                required_action='daecore refresh --all',
            )
            if newly_latched is None:
                return False
            if newly_latched:
                changed = (
                    'embedding compatibility changed'
                    if drift_reason == 'embedding_compatibility_drift'
                    else 'passage geometry changed'
                )
                print(
                    f'daecore live-reindex: {changed}; automatic '
                    'updates paused until `daecore refresh --all` completes',
                    file=sys.stderr,
                )
                _append_reindex_event({
                    'kind': 'watcher_paused',
                    'scope': pause_scope,
                    'reason': drift_reason,
                    'detail': str(e),
                    'required_action': 'daecore refresh --all',
                    'pid': os.getpid(),
                })
            return True
        except Exception as e:  # noqa: BLE001 — never crash the watcher
            print(
                f"daecore live-reindex: delta failed for {abs_path} ({e})",
                file=sys.stderr,
            )
            _append_reindex_event({
                'kind': 'error', 'source_path': rel_posix,
                'inserted': 0, 'deleted': 0, 'unchanged': 0, 'chunk_count': 0,
                'error': str(e),
            })
            return False
        if envconf.get('DAECORE_LIVE_REINDEX_DEBUG'):
            print(f"  RESULT: {result}", file=sys.stderr)

        duration_ms = int((time.perf_counter() - t0) * 1000)

        event = {
            'kind': result['action'],
            'source_path': result['source_path'],
            'inserted': result['inserted'],
            'deleted': result['deleted'],
            'unchanged': result['unchanged'],
            'chunk_count': result['chunk_count'],
            'inserted_ids': result.get('inserted_ids', []),
            'deleted_ids': result.get('deleted_ids', []),
            'duration_ms': duration_ms,
        }
        if replay:
            event['replay'] = True
        if result.get('content_unchanged') is not None:
            event['content_unchanged'] = bool(result['content_unchanged'])
        _append_reindex_event(event)
        return True


    def rebuild_workspace(self, scope: str) -> bool:
        """Re-resolve and atomically republish one workspace after a policy edit.

        A corpus-policy change (an authority-file save touching this workspace's
        stanza or the global ignore layer) can both add and remove files, so a
        per-path delta cannot be authoritative. Rebuild the complete workspace
        through the ordinary generation path, which may reuse valid cached work
        and never requests ``--cold``. The build core probes the root before
        resolving its current policy. True means this queue item is finished;
        obsolete scopes emit a skip receipt without publishing a generation.
        """
        from daecore.retrieval.build.vectors import BuildCancelled
        from daecore.retrieval.rebuild import rebuild_index
        try:
            registry = self._cached_registry()
            entry = registry.get(scope) if registry is not None else None
            if entry is None or entry.disabled or entry.availability not in {'available', 'catchup'}:
                reason = 'unregistered' if entry is None else 'disabled' if entry.disabled else entry.availability
                _append_reindex_event({'kind': 'watcher_rebuild_skipped', 'scope': scope, 'reason': reason})
                return True
            global_config = _automatic_corpus_config(self._serving.config(), registry)
            if global_config is None:
                return False
            with self._serving.index_updates():
                result = rebuild_index(
                    global_config,
                    registry,
                    workspace_id=scope,
                    # Automatic background work: steps aside for a live manual
                    # refresh (the BuildCancelled handler below) instead of
                    # holding the generation lease against it. Operator absorb
                    # calls the same function WITHOUT this flag on purpose.
                    yield_to_manual_priority=True,
                )
        except BuildCancelled as exc:
            # The build yielded to a manual refresh's priority fence at a durable
            # batch boundary. The queue retries it after the fence clears (new
            # admissions defer at the quiescence gate meanwhile).
            _append_reindex_event({
                'kind': 'watcher_rebuild_preempted',
                'scope': scope,
                'detail': str(exc),
                'pid': os.getpid(),
            })
            print(
                f'daecore live-reindex: workspace rebuild for {scope} yielded '
                'to a manual refresh; it retries after the manual run completes',
                file=sys.stderr,
            )
            return False
        except Exception as exc:  # noqa: BLE001 - classify below; queue stays alive
            print(
                f'daecore live-reindex: workspace policy rebuild failed for '
                f'{scope} ({type(exc).__name__}: {exc})',
                file=sys.stderr,
            )
            _append_reindex_event({
                'kind': 'watcher_policy_rebuild_failed',
                'scope': scope,
                'detail': f'{type(exc).__name__}: {exc}',
                'pid': os.getpid(),
            })
            return False

        withheld = result.get('publication_incomplete')
        if withheld:
            _append_reindex_event({
                'kind': 'watcher_rebuild_withheld',
                'scope': scope,
                'detail': str(withheld),
                'recovery': 'workspace-policy-rebuild',
            })
            return False

        with self._config_lock:
            # Rebuild the complete routing view from the published manifests. The
            # pre-publication sentinel may be `{}`, and filling only this scope
            # would strand every other workspace outside live routing.
            self._watcher_workspace_configs = None
        if scope in result.get('unavailable_workspaces', {}):
            _append_reindex_event({
                'kind': 'watcher_rebuild_skipped', 'scope': scope,
                'reason': 'workspace-unavailable-after-publication',
                'detail': result['unavailable_workspaces'][scope],
            })
            self._ensure_corpus_watch_coverage()
            return True
        recovery = (
            'workspace-policy-rebuild'
            if result.get('scoped') is True
            else 'global-policy-rebuild'
        )
        _append_reindex_event({
            'kind': 'watcher_recovered',
            'scope': scope,
            'recovery': recovery,
            'path_count': int(result.get('chunk_count', 0) or 0),
        })
        self._ensure_corpus_watch_coverage()
        return True


    def rebuild_all(self) -> bool:
        """One cache-aware full-generation build after a global policy change.

        A save touching the global ignore layer or several workspace stanzas
        obsoletes every workspace's corpus at once: one
        generation build with a single atomic pointer flip replaces N scoped
        rebuilds and keeps the published index a consistent revision. Serving
        continues on the prior generation throughout; the routing config map is
        dropped afterwards so live events re-resolve under the new policy.
        """
        from daecore.retrieval.build.vectors import BuildCancelled
        from daecore.retrieval.rebuild import rebuild_index
        from daecore.workspace.registry import load_registry

        try:
            registry = load_registry()
            config = _automatic_corpus_config(self._serving.config(), registry)
            if config is None:
                return False
            with self._serving.index_updates():
                result = rebuild_index(
                    config,
                    registry,
                    yield_to_manual_priority=True,
                )
        except BuildCancelled as exc:
            _append_reindex_event({
                'kind': 'watcher_rebuild_preempted',
                'scope': '*',
                'detail': str(exc),
                'pid': os.getpid(),
            })
            print(
                'daecore config-observer: global policy rebuild yielded to a '
                'manual refresh; it retries after the manual run completes',
                file=sys.stderr,
            )
            return False
        except Exception as exc:  # noqa: BLE001 - dispatch stays alive; receipt carries the cause
            print(
                'daecore config-observer: global policy rebuild failed '
                f'({type(exc).__name__}: {exc})',
                file=sys.stderr,
            )
            _append_reindex_event({
                'kind': 'watcher_policy_rebuild_failed',
                'scope': '*',
                'detail': f'{type(exc).__name__}: {exc}',
                'pid': os.getpid(),
            })
            return False

        withheld = result.get('publication_incomplete')
        if withheld:
            _append_reindex_event({
                'kind': 'watcher_rebuild_withheld',
                'scope': '*',
                'detail': str(withheld),
                'recovery': 'global-policy-rebuild',
            })
            return False

        with self._config_lock:
            self._watcher_workspace_configs = None
        _append_reindex_event({
            'kind': 'watcher_recovered',
            'scope': '*',
            'recovery': 'global-policy-rebuild',
            'path_count': int(result.get('chunk_count', 0) or 0),
        })
        self._ensure_corpus_watch_coverage()
        return True


    def _apply_native_memory_event(self, abs_path: Path, sources) -> bool:
        """Synchronize the consented native-memory source containing ``abs_path``."""
        config = self._serving.config()
        t0 = time.perf_counter()
        try:
            from datetime import UTC, datetime, timedelta
            from uuid import uuid4

            from daecore.memory.native_import import (
                NativeReconciliation,
                import_native_memory_sources,
            )
            source_group = tuple(sources)
            positive_paths = (
                (abs_path,)
                if source_group
                and all(source.readable for source in source_group)
                and not abs_path.exists()
                else ()
            )
            reconciliation = NativeReconciliation(
                epoch_id=f'native-watcher:{uuid4().hex}',
                observed_at=datetime.now(tz=UTC),
                minimum_epoch_separation=timedelta(
                    milliseconds=max(0, config.live_reindex.quiet_window_ms)
                ),
                positive_removed_paths=positive_paths,
            )
            report = import_native_memory_sources(
                config,
                list(source_group),
                store=self._serving.memory_store(),
                reconciliation=reconciliation,
                complete_source_set=False,
            )
        except Exception as e:  # noqa: BLE001 - watcher must never crash
            print(
                f"daecore native-memory-sync: failed for {abs_path} ({e})",
                file=sys.stderr,
            )
            _append_reindex_event({
                'kind': 'error',
                'source_path': str(abs_path),
                'inserted': 0,
                'deleted': 0,
                'unchanged': 0,
                'chunk_count': 0,
                'error': str(e),
            })
            return False

        duration_ms = int((time.perf_counter() - t0) * 1000)
        _append_reindex_event(_native_sync_event(report, str(abs_path), duration_ms))
        return not (report.errors or report.skipped_oversize or report.transient_unavailable_sources)


    def _corpus_index_identity(self):
        """Serving generation NUMBER, or None when unreadable.

        Deliberately not ``cache._read_index_identity``: that identity folds in
        the resolved database stat, which changes on every in-place delta write
        within one generation — so any live edit in a healthy workspace would
        read as "a new generation was published" and spuriously re-arm blocked
        scopes. Only a committed publish increments the pointer generation.
        """
        from daecore.storage.index.pointer import read_pointer

        try:
            pointer = read_pointer(self._serving.config().index_path)
        except Exception:  # noqa: BLE001 - identity is advisory unblock evidence
            return None
        return None if pointer is None else pointer.generation


    def _consume_replay_claim(self, abs_path: Path | str) -> bool:
        """Take the startup sweep's replay claim on ``abs_path``, if it holds one."""
        key = os.path.normcase(str(abs_path))
        with self._startup_replay_lock:
            return self._startup_replay_pending.pop(key, None) is not None


    def _release_replay_claims(self, scope: str) -> None:
        """Release every replay claim routed under ``scope``.

        A scope that collapsed its pending paths into one authoritative recovery
        pass, or that blocked, no longer delivers those paths to the worker one
        by one; whatever the recovery pass did not consume would otherwise tag a
        later live edit as replay work.
        """
        with self._startup_replay_lock:
            pending = self._startup_replay_pending
            for key in [key for key, held in pending.items() if held == scope]:
                pending.pop(key, None)


    def _corpus_queue_exhausted(self, scope: str, attempts: int, reason: str) -> None:
        # Record which generation the scope failed against. `daecore refresh`
        # publishes a new generation; a later event observing that flip re-arms
        # the scope (see _maybe_unblock_corpus_scope), which is what makes the
        # advertised remedy actually restore live updates without a restart.
        with self._change_queues_lock:
            self._corpus_blocked_identities[scope] = self._corpus_index_identity()
        self._release_replay_claims(scope)
        _queue_exhausted(
            scope,
            attempts,
            reason,
            required_action='daecore refresh',
        )


    def _maybe_unblock_corpus_scope(self, queue, scope: str) -> None:
        """Re-arm a blocked corpus scope once a newer index generation is served."""
        with self._change_queues_lock:
            if scope not in self._corpus_blocked_identities:
                return
        current = self._corpus_index_identity()
        if current is None:
            return
        with self._change_queues_lock:
            if scope not in self._corpus_blocked_identities:
                return
            recorded = self._corpus_blocked_identities[scope]
            if current == recorded:
                return
            if recorded is None:
                # The first readable generation establishes a baseline; only
                # a later publication proves that a refresh replaced it.
                self._corpus_blocked_identities[scope] = current
                return
            # A resumed worker can exhaust again immediately. Keep its new
            # failure record from being erased by this earlier unblock.
            unblocked = queue.unblock_scope(scope)
            self._corpus_blocked_identities.pop(scope, None)
        if unblocked:
            _append_reindex_event({
                'kind': 'watcher_unblocked',
                'scope': scope,
                'recovery': 'workspace-inventory-rescan',
            })


    def _corpus_change_queue(self, config: Config):
        from daecore.server.change_queue import CoalescingChangeQueue

        with self._change_queues_lock:
            queue = self._corpus_queue
            if queue is None and self._lifecycle_stopping.is_set():
                # An in-flight event racing shutdown must not lazily recreate a
                # queue (and its worker thread) that nothing will ever close.
                return None
            if queue is None:
                quiet = max(0.05, config.live_reindex.quiet_window_ms / 1000)
                queue = CoalescingChangeQueue(
                    name='corpus-change',
                    quiet_seconds=quiet,
                    max_wait_seconds=max(
                        quiet, config.live_reindex.max_wait_ms / 1000,
                    ),
                    limit=CORPUS_CHANGE_QUEUE_LIMIT,
                    apply=self._apply_corpus_queued_event,
                    recover=self._recover_corpus_scope,
                    on_overflow=_on_corpus_queue_overflow,
                    on_error=_queue_error,
                    on_exhausted=self._corpus_queue_exhausted,
                    merge_scope_retry=_merge_corpus_scope_retry,
                )
                self._corpus_queue = queue
            return queue


    def _native_change_queue(self, config: Config):
        from daecore.server.change_queue import CoalescingChangeQueue

        with self._change_queues_lock:
            queue = self._native_queue
            if queue is None and self._lifecycle_stopping.is_set():
                # Symmetric with the corpus queue: no lazy recreation mid-shutdown.
                return None
            if queue is None:
                quiet = max(0.05, config.live_reindex.quiet_window_ms / 1000)
                queue = CoalescingChangeQueue(
                    name='native-change',
                    quiet_seconds=quiet,
                    max_wait_seconds=max(
                        quiet, config.live_reindex.max_wait_ms / 1000,
                    ),
                    limit=NATIVE_CHANGE_QUEUE_LIMIT,
                    apply=self._apply_native_queued_event,
                    recover=self._recover_native_scope,
                    on_overflow=_on_native_queue_overflow,
                    on_error=_queue_error,
                    on_exhausted=_native_queue_exhausted,
                )
                self._native_queue = queue
            return queue


    def _scope_workspace_disabled(self, scope: str) -> bool:
        """True when ``scope`` names a registered workspace the operator disabled.

        Queue payloads carry the Config resolved at enqueue time, so a drain that
        runs after ``daecore disable <workspace>`` must re-check the registry:
        buffered work for a disabled workspace is dropped, per the availability
        contract — an event can otherwise sit deferred behind a maintenance fence
        for minutes and then index a workspace the operator turned off. A
        path-shaped scope (single-repo mode, no workspace id) never matches; a
        registry read failure fails open so a transient fault cannot drop live
        work for an enabled workspace.
        """
        try:
            reg = self._cached_registry()
            entry = reg.get(scope) if reg is not None else None
        except Exception:  # noqa: BLE001 - fail open on registry read faults
            return False
        return entry is not None and entry.disabled


    def _apply_corpus_queued_event(self, abs_path: str, scope: str, config: Config):
        """Apply one corpus path under the workspace config resolved at enqueue."""
        from daecore.server.change_queue import QueueOutcome
        from daecore.server.watcher_state import read_corpus_pause

        if self._scope_workspace_disabled(scope):
            self._consume_replay_claim(abs_path)
            return QueueOutcome.DROP
        # A pause is a temporary admission fence. Retain the event so a repaired
        # configuration applies every edit observed while convergence was paused.
        pause = read_corpus_pause(scope=scope)
        if pause is not None:
            if _pause_retains_corpus_work(pause):
                return QueueOutcome.DEFER
            self._consume_replay_claim(abs_path)
            return QueueOutcome.DROP
        from daecore.daemon.quiescence import background_mutation_unit

        with background_mutation_unit('live-reindex-watcher') as admitted:
            if not admitted:
                outcome = _refused_queue_outcome()
                if outcome is QueueOutcome.DROP:
                    self._consume_replay_claim(abs_path)
                return outcome
            applied = self._apply_delta_event(Path(abs_path), config)
            if applied is None:
                return QueueOutcome.DEFER
            return QueueOutcome.APPLIED if applied else QueueOutcome.RETRY


    def _apply_native_queued_event(self, abs_path: str, scope: str, source):
        """Apply one native path under canonical-store authority, never index authority."""
        del scope
        from daecore.daemon.quiescence import background_mutation_unit
        from daecore.server.change_queue import QueueOutcome

        with background_mutation_unit('native-memory-sync') as admitted:
            if not admitted:
                return _refused_queue_outcome()
            return (
                QueueOutcome.APPLIED
                if self._apply_native_memory_event(Path(abs_path), source)
                else QueueOutcome.RETRY
            )


    def _recover_corpus_scope(self, scope: str, payload: Config | _CorpusRecoveryRequest):
        from daecore.daemon.quiescence import background_mutation_unit
        from daecore.server.change_queue import QueueOutcome, QueueRetry
        from daecore.server.watcher_state import read_corpus_pause

        if self._scope_workspace_disabled(scope):
            self._release_replay_claims(scope)
            return QueueOutcome.DROP
        if payload is None:
            entry = self._cached_registry().get(scope)
            if entry is None or entry.disabled or entry.availability != 'available':
                return QueueOutcome.DROP
            if self._unverified_workspace(Path(entry.root_path)) is not None:
                return QueueOutcome.DEFER
            payload = self._workspace_config_map().get(scope)
            if payload is None:
                return QueueOutcome.DEFER
        pause = read_corpus_pause(scope=scope)
        if pause is not None:
            if not _pause_retains_corpus_work(pause):
                self._release_replay_claims(scope)
                return QueueOutcome.DROP
            return QueueOutcome.DEFER
        if isinstance(payload, _CorpusRecoveryRequest):
            config = payload.config
            paths = list(payload.paths)
            inventory_count = payload.inventory_count
            enumeration_ms = 0.0
        else:
            config = payload
            # A deferred scope keeps its inventory obligation. Check admission
            # before paying for another filesystem walk or opening the index,
            # and let foreground observation wait for this read to finish.
            with background_mutation_unit(
                'live-reindex-watcher', trace_routine_lifecycle=False,
            ) as admitted:
                if not admitted:
                    return _refused_queue_outcome()
                t_enumerate = time.perf_counter()
                paths = _workspace_inventory_paths(config)
                enumeration_ms = (time.perf_counter() - t_enumerate) * 1000.0
                inventory_count = len(paths)

        failed: list[Path] = []
        # Per-path stat, compare, and enqueue happen inside the delta apply; the
        # sweep records their aggregate beside the enumeration it paid for.
        t_apply = time.perf_counter()
        for path in paths:
            with background_mutation_unit(
                'live-reindex-watcher',
                trace_routine_lifecycle=False,
            ) as admitted:
                if not admitted:
                    return _refused_queue_outcome()
                applied = self._apply_delta_event(path, config)
                if applied is None:
                    return QueueOutcome.DEFER
                if not applied:
                    failed.append(path)
            pause = read_corpus_pause(scope=scope)
            if pause is not None:
                # A config pause that lands during the pass retains the whole
                # dirty scope. A hard-refresh pause consumes it because its
                # required authoritative inventory covers every path.
                if not _pause_retains_corpus_work(pause):
                    self._release_replay_claims(scope)
                    return QueueOutcome.DROP
                return QueueOutcome.DEFER
        apply_ms = (time.perf_counter() - t_apply) * 1000.0
        # The pass consumed the claims of every current path it applied; a claim
        # left for this scope belongs to a path the inventory no longer holds.
        self._release_replay_claims(scope)
        if failed:
            # Paths that failed in TWO consecutive authoritative passes are
            # persistently failing. Give up on exactly THOSE, loudly — one
            # unparseable or locked file must never stop live updates for every
            # other file in the workspace, and a concurrent event merged into
            # this pass (at most one failure) keeps its retry. The next edit to
            # a dropped path re-enters as a fresh bounded path event, so the
            # failure stays visible without re-arming an infinite loop. When the
            # previously-failed set was the WHOLE inventory the cause is
            # scope-level (index unreadable, embedder broken): keep retrying so
            # the queue escalates to the visible blocked state instead of
            # silently dropping the workspace's backlog.
            previously_failed = (
                set(payload.retried)
                if isinstance(payload, _CorpusRecoveryRequest)
                else set()
            )
            give_up = (
                [path for path in failed if path in previously_failed]
                if len(previously_failed) < inventory_count
                else []
            )
            if give_up:
                shown = ', '.join(str(path) for path in give_up[:5])
                if len(give_up) > 5:
                    shown += f', … {len(give_up) - 5} more'
                _append_reindex_event({
                    'kind': 'error',
                    'source_path': scope,
                    'inserted': 0,
                    'deleted': 0,
                    'unchanged': 0,
                    'chunk_count': 0,
                    'error': (
                        f'watcher gave up on {len(give_up)} persistently failing '
                        f'path(s) after two full recovery passes: {shown}; the '
                        f'rest of the workspace stays live'
                    ),
                })
            remaining = tuple(path for path in failed if path not in set(give_up))
            if not remaining:
                return QueueOutcome.DROP
            # The authoritative inventory already recovered every path that could
            # be applied. Preserve the queue's scope-level attempt counter while
            # narrowing later retries to only failures; re-enqueuing them as fresh
            # path events would reset attempts and recreate an infinite
            # path->scope->path loop around one permanently bad file.
            return QueueRetry(_CorpusRecoveryRequest(
                config=config,
                paths=remaining,
                inventory_count=inventory_count,
                retried=remaining,
            ))
        _append_reindex_event({
            'kind': 'watcher_recovered',
            'scope': scope,
            'recovery': 'workspace-inventory-rescan',
            'path_count': inventory_count,
            'substages': {
                'enumeration_ms': round(enumeration_ms, 3),
                'apply_ms': round(apply_ms, 3),
            },
        })
        return QueueOutcome.APPLIED


    def _recover_native_scope(self, scope: str, sources):
        from daecore.daemon.quiescence import background_mutation_unit
        from daecore.server.change_queue import QueueOutcome

        with background_mutation_unit('native-memory-sync') as admitted:
            if not admitted:
                return _refused_queue_outcome()
            # ``scope`` is one consented physical root, not a changed file:
            # overflow collapsed the per-file observations, so no positive-removal
            # evidence exists to pass. The route scan is authoritative only for
            # that root; sibling roots in the same consent unit remain untouched.
            # Missing records withdraw through multi-epoch absence confirmation —
            # one recovery pass must not fabricate deletion evidence it never saw.
            if not self._apply_native_memory_event(Path(scope), sources):
                return QueueOutcome.RETRY
        _append_reindex_event({
            'kind': 'native_watcher_recovered',
            'scope': scope,
            'recovery': 'native-source-reconciliation',
        })
        return QueueOutcome.APPLIED


    def _enqueue_event(self, abs_path: str, *, replay: bool = False) -> None:
        """Route one filesystem event into a bounded domain-specific queue.

        A path the startup sweep claimed as replay work reaches the delta worker
        only through the corpus queue. Every other outcome here is terminal for
        that claim, so it is released at once rather than left to tag a later
        live edit of the same path.
        """
        if not self._route_event(abs_path, replay=replay):
            self._consume_replay_claim(abs_path)


    def _route_event(self, abs_path: str, *, replay: bool = False) -> bool:
        """Enqueue one event; ``True`` only when the corpus queue accepted it."""
        config = self._serving.config()
        automatic, policy_error = _automatic_sync_state()
        if policy_error is not None:
            newly_latched = _latch_corpus_pause_guarded(
                scope='*',
                reason='sync_policy_unreadable',
                detail=policy_error,
                required_action=(
                    'repair the policy with `daecore sync --auto` or '
                    '`daecore sync --off`'
                ),
            )
            if newly_latched:
                _append_reindex_event({
                    'kind': 'watcher_paused',
                    'scope': '*',
                    'reason': 'sync_policy_unreadable',
                    'detail': policy_error,
                    'required_action': (
                        'repair with `daecore sync --auto` or `daecore sync --off`'
                    ),
                    'pid': os.getpid(),
                })
            return False
        if automatic is not True:
            return False
        path = Path(abs_path)
        route = self._matching_native_memory_source(config, path)
        if route is not None:
            try:
                from daecore.memory.native_import import (
                    is_importable_native_memory_file,
                    refresh_native_memory_source,
                )
                if is_importable_native_memory_file(route.kind, path):
                    source_group = (refresh_native_memory_source(route),)
                    native_queue = self._native_change_queue(config)
                    if native_queue is not None:
                        native_queue.enqueue(
                            str(path), scope=str(route.path), payload=source_group,
                        )
                    return False
            except Exception:  # noqa: BLE001 - native routing is best-effort
                return False
        try:
            unverified = self._unverified_workspace(path)
            if unverified is not None:
                queue = self._corpus_change_queue(config)
                return bool(queue and queue.enqueue(str(path), scope=unverified.workspace_id, payload=None))
            corpus_config = self._config_for_event_path(path)
        except Exception:  # noqa: BLE001 untriaged
            return False
        if corpus_config is None:
            return False
        scope = str(corpus_config.workspace_id or Path(corpus_config.repo_root).resolve())
        queue = self._corpus_change_queue(config)
        if queue is None:
            return False
        self._maybe_unblock_corpus_scope(queue, scope)
        with self._change_queues_lock:
            blocked = scope in self._corpus_blocked_identities
        if blocked:
            # The queue absorbs the event into the blocked scope's recovery
            # payload; the path itself never reaches the worker.
            queue.enqueue(str(path), scope=scope, payload=corpus_config)
            return False
        if replay:
            # Overlapping roots can discover the same path. Stamp the actual
            # routing owner, so its pause, overflow, or shutdown can release it.
            with self._startup_replay_lock:
                self._startup_replay_pending[os.path.normcase(str(path))] = scope
        return bool(queue.enqueue(
            str(path), scope=scope, payload=corpus_config,
        ))


    def _change_queue_snapshot(self) -> dict[str, object]:
        with self._change_queues_lock:
            corpus = self._corpus_queue
            native = self._native_queue
        return {
            'corpus': corpus.snapshot() if corpus is not None else None,
            'native': native.snapshot() if native is not None else None,
        }


    def snapshot(self) -> dict[str, object]:
        """Cheap JSON-ready watcher coverage, backlog, and durable pause state."""
        from dataclasses import asdict

        from daecore.server.watcher_state import read_corpus_pauses

        enabled, policy_error = _automatic_sync_state()
        pauses = read_corpus_pauses()
        # Only a wildcard pause is an installation-wide fact. Scoped pauses stop
        # one workspace's updates while every other workspace stays live, so they
        # must not flip the daemon-level state (nor mask a genuinely disabled or
        # never-started watcher); they surface through `pauses`/`paused_scopes`.
        wildcard_pause = next((item for item in pauses if item.scope == '*'), None)
        queues = self._change_queue_snapshot()
        try:
            from daecore.config import inspect_config_application

            configuration = inspect_config_application(
                daemon_running=True,
            ).as_dict()
        except Exception as exc:  # noqa: BLE001 - health must stay serializable
            configuration = {
                'valid': False,
                'error': f'{type(exc).__name__}: {exc}',
            }

        def _queue_fields(snapshot) -> dict[str, object]:
            if snapshot is None:
                return {
                    'queue_depth': 0,
                    'inflight': 0,
                    'dirty_scopes': 0,
                    'blocked_scopes': 0,
                    'worker_running': False,
                    'oldest_deferred_age_seconds': None,
                }
            return {
                'queue_depth': snapshot.pending_paths,
                'inflight': snapshot.inflight,
                'dirty_scopes': len(snapshot.dirty_scopes),
                'blocked_scopes': len(snapshot.blocked_scopes),
                'worker_running': snapshot.worker_running,
                'oldest_deferred_age_seconds': snapshot.oldest_deferred_age_seconds,
            }

        if policy_error is not None:
            corpus_state = 'policy_error'
        elif enabled is False:
            corpus_state = 'disabled'
        elif wildcard_pause is not None:
            corpus_state = 'paused'
        elif self._lifecycle_stopping.is_set():
            corpus_state = 'stopping'
        elif self._watcher_started:
            corpus_state = 'active'
        else:
            corpus_state = 'not_running'
        # Corpus and native-memory automation share the installation policy;
        # reporting 'not_running' for a deliberate disable would read as a fault.
        if policy_error is not None:
            native_state = 'policy_error'
        elif enabled is False:
            native_state = 'disabled'
        elif self._lifecycle_stopping.is_set():
            native_state = 'stopping'
        elif (
            self._native_watcher_started
            and self._native_watcher_watch_count
            < self._native_watcher_requested_watch_count
        ):
            native_state = 'partial'
        elif self._native_watcher_started:
            native_state = 'active'
        else:
            native_state = 'not_running'
        return {
            'corpus': {
                'enabled': enabled,
                'state': corpus_state,
                'policy_error': policy_error,
                'watch_count': self._watcher_watch_count,
                'requested_watch_count': self._watcher_requested_watch_count,
                'pause': asdict(wildcard_pause) if wildcard_pause is not None else None,
                'pauses': [asdict(item) for item in pauses],
                'paused_scopes': len(pauses),
                **_queue_fields(queues['corpus']),
            },
            'native_memory': {
                'state': native_state,
                'watch_count': self._native_watcher_watch_count,
                'requested_watch_count': self._native_watcher_requested_watch_count,
                **_queue_fields(queues['native']),
            },
            'configuration': configuration,
            'workspace_lifecycle': (
                self._workspace_lifecycle.snapshot() if self._workspace_lifecycle is not None
                else {'errors': {}, 'pending': []}
            ),
        }


    def _close_change_queues(self, *, drain: bool = False, timeout: float = 2.0) -> None:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._change_queues_lock:
            corpus = self._corpus_queue
            native = self._native_queue
        failures = []
        for lane, queue in (('corpus', corpus), ('native', native)):
            if queue is None:
                continue
            try:
                queue.close(drain=drain, timeout=max(0.0, deadline - time.monotonic()))
                state = queue.snapshot()
                if state.worker_running or state.inflight:
                    raise TimeoutError(f'{lane} change queue is still running')
            except Exception as exc:  # noqa: BLE001 untriaged
                failures.append(exc)
            else:
                with self._change_queues_lock:
                    if lane == 'corpus':
                        self._corpus_queue = None
                    else:
                        self._native_queue = None
        if failures:
            raise ExceptionGroup('change queues have not finished draining', failures)


    def _consented_native_memory_routes(self, config: Config) -> list:
        """Read cheap event-routing descriptors from consent, without tree scans.

        Route descriptors are memoized behind the consent file's stat identity —
        they are consulted for every filesystem notification, while consent
        changes only on explicit grants. Only the descriptors are cached; the
        import path still refreshes the source immediately before use.
        """

        try:
            from daecore.memory.consent import consent_path
            from daecore.memory.native_import import consented_native_memory_routes

            del config
            identity = _stat_identity(consent_path())
            if identity is not None:
                with self._routing_memo_lock:
                    memo = self._native_routes_memo
                    if memo is not None and memo[0] == identity:
                        return list(memo[1])
            routes = consented_native_memory_routes()
            if identity is not None:
                with self._routing_memo_lock:
                    self._native_routes_memo = (identity, list(routes))
            return routes
        except Exception:  # noqa: BLE001 - native event routing is best-effort
            return []


    def _matching_native_memory_source(self, config: Config, path: Path):
        for source in self._consented_native_memory_routes(config):
            if _path_within_or_equal(path, source.path):
                return source
        return None


    def _is_native_memory_event_path(self, config: Config, path: Path) -> bool:
        source = self._matching_native_memory_source(config, path)
        if source is None:
            return False
        try:
            from daecore.memory.native_import import is_importable_native_memory_file
            return is_importable_native_memory_file(source.kind, path)
        except Exception:  # noqa: BLE001 untriaged
            return False


    def _make_watcher_handler(self):
        """Build a watchdog handler that filters and enqueues watched events.

        Declared source files and discovery-eligible document formats are matched
        against the owning workspace policy. Native-memory files are deliberately
        rejected here because their own observer has a different mutation owner.
        """
        service = self
        from watchdog.events import FileSystemEventHandler

        class _Handler(FileSystemEventHandler):
            def _accept(self, path: str) -> bool:
                config = service._serving.config()
                candidate = Path(path)
                if service._is_native_memory_event_path(config, candidate):
                    return False
                if not _is_corpus_event_candidate(candidate):
                    return False
                try:
                    if service._unverified_workspace(candidate) is not None:
                        return True
                    match_cfg = service._config_for_event_path(candidate)
                    if match_cfg is None:
                        return False
                    return _corpus_event_route(match_cfg, candidate) is not None
                except Exception:  # noqa: BLE001 untriaged
                    return False

            def _accept_deleted(self, path: str) -> bool:
                config = service._serving.config()
                candidate = Path(path)
                if service._is_native_memory_event_path(config, candidate):
                    return False
                if not _is_corpus_event_candidate(candidate):
                    return False
                try:
                    match_cfg = service._config_for_event_path(candidate)
                    if match_cfg is not None:
                        route = _corpus_event_route(match_cfg, candidate)
                        if route is not None:
                            return True
                        if _corpus_event_is_ignored(match_cfg, candidate):
                            return False
                except Exception:  # noqa: BLE001 untriaged
                    pass
                return candidate.suffix.lower() in ADMISSION_ELIGIBLE_SUFFIXES

            def __init__(self) -> None:
                super().__init__()
                self._gate = _ModificationGate()

            def on_created(self, event):
                if event.is_directory or not self._accept(event.src_path):
                    return
                self._gate.observable(Path(event.src_path))
                service._enqueue_event(event.src_path)

            def on_modified(self, event):
                if event.is_directory or not self._accept(event.src_path):
                    return
                if self._gate.observable(Path(event.src_path)):
                    service._enqueue_event(event.src_path)

            def on_deleted(self, event):
                if event.is_directory:
                    self._gate.forget_tree(Path(event.src_path))
                    return
                self._gate.forget(Path(event.src_path))
                if self._accept_deleted(event.src_path):
                    service._enqueue_event(event.src_path)

            def on_moved(self, event):
                if event.is_directory:
                    self._gate.forget_tree(Path(event.src_path))
                    return
                # Treat as DELETE(old) + CREATE(new). Net result: chunks for old
                # path go away; new path gets indexed if it matches.
                self._gate.forget(Path(event.src_path))
                if self._accept_deleted(event.src_path):
                    service._enqueue_event(event.src_path)
                if self._accept(event.dest_path):
                    self._gate.observable(Path(event.dest_path))
                    service._enqueue_event(event.dest_path)

        return _Handler()


    def _make_native_watcher_handler(self):
        """Build the native-memory-only filesystem event handler."""
        service = self
        from watchdog.events import FileSystemEventHandler

        class _Handler(FileSystemEventHandler):
            def __init__(self) -> None:
                super().__init__()
                self._gate = _ModificationGate()

            def _accept(self, path: str) -> bool:
                return service._is_native_memory_event_path(service._serving.config(), Path(path))

            def on_created(self, event):
                if event.is_directory or not self._accept(event.src_path):
                    return
                self._gate.observable(Path(event.src_path))
                service._enqueue_event(event.src_path)

            def on_modified(self, event):
                if event.is_directory or not self._accept(event.src_path):
                    return
                if self._gate.observable(Path(event.src_path)):
                    service._enqueue_event(event.src_path)

            def on_deleted(self, event):
                if event.is_directory:
                    self._gate.forget_tree(Path(event.src_path))
                    return
                self._gate.forget(Path(event.src_path))
                if self._accept(event.src_path):
                    service._enqueue_event(event.src_path)

            def on_moved(self, event):
                if event.is_directory:
                    self._gate.forget_tree(Path(event.src_path))
                    return
                self._gate.forget(Path(event.src_path))
                if self._accept(event.src_path):
                    service._enqueue_event(event.src_path)
                if self._accept(event.dest_path):
                    self._gate.observable(Path(event.dest_path))
                    service._enqueue_event(event.dest_path)

        return _Handler()


    def _resolve_watch_specs(self, config: Config) -> list[tuple[Path, bool]]:
        """Resolve one recursive corpus watch root per registered workspace.

        Watching every declared or discovered source creates hundreds of watchdog
        emitter threads and thousands of Windows handles in larger installations.
        The event handler already applies the workspace's parser, source, and ignore
        policy, so one recursive workspace-root observer has the same admission
        boundary with bounded operating-system resources.
        """
        ws_map = self._workspace_config_map()
        configs = (
            list(ws_map.values())
            if ws_map
            else []
            if getattr(config, 'is_global', False)
            else [config]
        )
        roots: dict[str, Path] = {}
        for workspace_config in configs:
            try:
                root = Path(workspace_config.repo_root).resolve()
            except OSError:
                continue
            if root.exists() and root.is_dir():
                roots.setdefault(os.path.normcase(str(root)), root)
        return [(root, True) for root in roots.values()]


    def _resolve_native_watch_specs(self, config: Config) -> list[tuple[Path, bool]]:
        """Resolve consented native-memory roots for their separate observer."""
        from daecore.workspace.identity import root_key

        roots: dict[str, Path] = {}
        for source in self._consented_native_memory_routes(config):
            try:
                root = Path(source.path).resolve()
            except OSError:
                continue
            if root.exists() and root.is_dir():
                roots.setdefault(root_key(root), root)
        return [(root, True) for root in roots.values()]


    def _ensure_corpus_watch_coverage(self) -> bool:
        """Reconcile corpus watches with the fully published routing view.

        Config reconciliation may finish before the file watcher starts, or may
        make a previously unavailable workspace routable while an observer is
        already running. In the first case the ordinary start path owns setup; in
        the second, retire obsolete watches and add uncovered roots. Calling this before
        publication would race live policy against the served generation, so the
        rebuild callbacks above are its only callers.
        """
        with self._watcher_started_lock:
            if self._lifecycle_stopping.is_set():
                return False
            if not self._watcher_started:
                self.start_corpus()
                return self._watcher_started
            observer = self._watcher_observer
            handler = self._watcher_handler
            config = self._watcher_root_config
            if observer is None or handler is None or config is None:
                return False
            try:
                specs = self._resolve_watch_specs(config)
            except Exception as exc:  # noqa: BLE001 - keep existing coverage alive
                print(
                    'daecore live-reindex: refreshed watch coverage could not be '
                    f'resolved ({exc})',
                    file=sys.stderr,
                )
                return False
            scheduled = self._watcher_watches
            self._watcher_requested_watch_count = len(specs)
            from daecore.workspace.identity import root_key

            desired = {root_key(path) for path, _ in specs}
            retained = set()
            if getattr(config, 'is_global', False):
                # A pending/unreadable routing revision is not evidence that
                # existing healthy roots disappeared. Keep their OS watches
                # and retry coverage; delta routing still gates publication.
                retained = {root_key(entry.root_path)
                            for entry in self._cached_registry().serving_workspaces()}
            for key in set(scheduled) - desired:
                if key in retained:
                    continue
                try:
                    observer.unschedule(scheduled[key])
                except Exception as exc:  # noqa: BLE001 untriaged - retain ownership so the next pass can retry
                    print(f'daecore live-reindex: cannot retire watch {key} ({exc})', file=sys.stderr)
                else:
                    scheduled.pop(key)
            for path, recursive in specs:
                key = root_key(path)
                if key in scheduled:
                    continue
                try:
                    watch = observer.schedule(handler, str(path), recursive=recursive)
                except Exception as exc:  # noqa: BLE001 - one root cannot stop others
                    print(
                        f'daecore live-reindex: cannot watch {path} ({exc}); skipping',
                        file=sys.stderr,
                    )
                else:
                    scheduled[key] = watch
            self._watcher_watch_count = len(scheduled)
            return set(scheduled) == desired


    def reconcile_native_coverage(self) -> None:
        """Reconcile native watches after consent changes without a restart."""
        if self._lifecycle_stopping.is_set() or not _automatic_sync_enabled():
            return
        if not self._native_watcher_started:
            try:
                config = self._serving.config()
            except Exception:  # noqa: BLE001 - the next lifecycle tick retries
                return
            self._start_native_memory_watcher(config)
            return
        observer = self._native_watcher_observer
        handler = self._native_watcher_handler
        config = self._native_watcher_root_config
        if observer is None or handler is None or config is None:
            return
        try:
            specs = self._resolve_native_watch_specs(config)
        except Exception as exc:  # noqa: BLE001 - keep existing coverage alive
            _append_native_watcher_failed(str(exc))
            return
        from daecore.workspace.identity import root_key

        watches = self._native_watcher_watches
        if watches is None:
            watches = {}
            self._native_watcher_watches = watches
        self._native_watcher_requested_watch_count = len(specs)
        desired = {root_key(path) for path, _recursive in specs}
        for key in tuple(watches):
            if key in desired:
                continue
            try:
                observer.unschedule(watches[key])
            except Exception as exc:  # noqa: BLE001 - keep the still-live watch visible
                _append_native_watcher_failed(
                    f'cannot stop obsolete native-memory watch {key}: {exc}'
                )
            else:
                del watches[key]
        for path, recursive in specs:
            key = root_key(path)
            if key in watches:
                continue
            try:
                watch = observer.schedule(handler, str(path), recursive=recursive)
            except Exception as exc:  # noqa: BLE001 - one source cannot stop others
                _append_native_watcher_failed(f'cannot watch {path}: {exc}')
            else:
                watches[key] = watch
        self._native_watcher_watch_count = len(desired & set(watches))


    def _startup_changed_paths(self, config: Config) -> _StartupSweep:
        """Paths changed while offline across every watched corpus config.

        Global mode watches registered workspaces, not the daemon's inert global
        source list. The synthetic race-window sweep must use the same configs or
        it reports success while replaying none of those workspaces. One broken
        workspace stays local to that workspace; it must not suppress replay for
        the others, and it is counted rather than folded into a healthy-looking
        total. Substage costs sum across workspaces.
        """
        from daecore.retrieval.freshness import files_changed_since_indexed

        ws_map = self._workspace_config_map()
        configs = list(ws_map.values()) if ws_map else [config]
        modified: dict[str, Path] = {}
        enumerated = skipped = degraded = 0
        substages: dict[str, float] = {
            'enumeration_ms': 0.0, 'stat_ms': 0.0, 'compare_ms': 0.0,
        }
        for workspace_config in configs:
            try:
                report = files_changed_since_indexed(workspace_config)
            except Exception as exc:  # noqa: BLE001 — boot replay is best-effort per workspace
                skipped += 1
                print(
                    'daecore: synthetic mtime sweep skipped one workspace '
                    f'({exc})',
                    file=sys.stderr,
                )
                continue
            if report.degraded:
                degraded += 1
                print(
                    'daecore: synthetic mtime sweep degraded for one workspace '
                    f'(unreadable: {", ".join(report.degraded)})',
                    file=sys.stderr,
                )
            enumerated += report.enumerated
            for stage, elapsed in report.substages.items():
                substages[stage] = substages.get(stage, 0.0) + elapsed
            for path in report.paths:
                resolved = Path(path).resolve()
                key = os.path.normcase(str(resolved))
                modified[key] = resolved
        return _StartupSweep(
            paths=tuple(sorted(
                modified.values(), key=lambda path: os.path.normcase(str(path)),
            )),
            workspace_count=len(configs),
            enumerated=enumerated,
            substages={stage: round(elapsed, 3) for stage, elapsed in substages.items()},
            skipped=skipped,
            degraded=degraded,
        )


    @contextmanager
    def _native_import_mutation_scope(self, _source, _item):
        """Wait cooperatively for one file-sized native import mutation unit."""
        from daecore.daemon.quiescence import background_mutation_unit
        from daecore.sentinel.lifecycle import sentinel_state

        while not self._lifecycle_stopping.is_set():
            with background_mutation_unit(
                "native-memory-sync",
                trace_routine_lifecycle=False,
            ) as admitted:
                if admitted:
                    yield
                    return
            if sentinel_state(scope='user') != 'enabled':
                raise RuntimeError('native memory synchronization stopped by lifecycle state')
            self._lifecycle_stopping.wait(0.5)
        raise RuntimeError('native memory synchronization stopped with the daemon')


    def _sync_native_memory_owned(self, config: Config, sources, *, startup: bool = True) -> bool:
        if not sources:
            return True
        t0 = time.perf_counter()
        try:
            from daecore.memory.native_import import import_native_memory_sources
            report = import_native_memory_sources(
                config,
                sources,
                store=self._serving.memory_store(),
                mutation_scope=self._native_import_mutation_scope,
            )
        except Exception as e:  # noqa: BLE001 untriaged
            print(f"daecore: native memory startup sync skipped ({e})", file=sys.stderr)
            _append_reindex_event({
                'kind': 'error',
                'source_path': 'native-memory',
                'inserted': 0,
                'deleted': 0,
                'unchanged': 0,
                'chunk_count': 0,
                'error': str(e),
            })
            return False
        duration_ms = int((time.perf_counter() - t0) * 1000)
        event = _native_sync_event(report, 'native-memory', duration_ms)
        if startup:
            event['startup'] = True
        _append_reindex_event(event)
        if report.changed_records:
            print(
                "daecore: native memory synchronized "
                f"({report.records_imported} new, {report.records_updated} updated, "
                f"{report.records_withdrawn} withdrawn)",
                file=sys.stderr,
            )
        return not (
            report.errors
            or report.skipped_oversize
            or report.transient_unavailable_sources
        )


    def _sync_native_memory_on_startup(self, config: Config, *, startup: bool = True) -> bool:
        """Synchronize native memory through file-sized admission checkpoints."""
        if not _automatic_sync_enabled():
            return False
        full_discovery_completed = False
        try:
            from daecore.memory.consent import consent_state
            from daecore.memory.native_import import (
                discover_native_memory_sources,
                refresh_consented_native_memory_sources,
                select_consented_native_memory_sources,
            )
            from daecore.sync.discovery import persist_native_discovery
            from daecore.workspace.registry import load_registry

            if startup:
                sources = refresh_consented_native_memory_sources()
            else:
                from daecore.daemon.quiescence import (
                    background_mutation_unit,
                )

                discovered = discover_native_memory_sources(include_empty=True)
                registry = load_registry()
                consent = consent_state()
                with background_mutation_unit('native-memory-sync') as admitted:
                    if not admitted:
                        return False
                    persist_native_discovery(
                        discovered,
                        complete_scan=True,
                        workspace_display={
                            entry.workspace_id: entry.display_name
                            for entry in (
                                registry.workspaces if registry is not None else ()
                            )
                        },
                    )
                full_discovery_completed = True
                sources = select_consented_native_memory_sources(
                    discovered,
                    state=consent,
                    include_all_consent=True,
                )
        except Exception as exc:  # noqa: BLE001 - catch-up still runs from persisted consent
            print(f'daecore: native memory discovery skipped ({exc})', file=sys.stderr)
            try:
                from daecore.memory.native_import import refresh_consented_native_memory_sources

                sources = refresh_consented_native_memory_sources()
            except Exception as fallback_exc:  # noqa: BLE001 - watcher remains best-effort
                print(
                    f'daecore: consented native memory scan skipped ({fallback_exc})',
                    file=sys.stderr,
                )
                sources = []
        synchronized = self._sync_native_memory_owned(config, sources, startup=startup)
        return synchronized and (startup or full_discovery_completed)


    def _start_periodic_native_memory_sync(self, config: Config) -> None:
        self._serving.run_background(
            'daecore-native-memory-sync', lambda: self._run_periodic_native_memory_sync(config),
        )

    def _run_periodic_native_memory_sync(self, config: Config) -> None:
        """Run daily discovery, retrying a failed pass before reading its watermark."""
        while True:
            if not _automatic_sync_enabled():
                return
            try:
                from daecore.sync.discovery import seconds_until_native_discovery

                delay = seconds_until_native_discovery()
            except Exception as e:  # noqa: BLE001 - background loop is best-effort
                print(
                    f"daecore: native discovery schedule unreadable ({e})",
                    file=sys.stderr,
                )
                delay = 0.0
            if self._lifecycle_stopping.wait(max(0.0, delay)):
                return
            if not _automatic_sync_enabled():
                return
            while True:
                try:
                    completed = self._sync_native_memory_on_startup(
                        config, startup=False,
                    )
                except Exception as e:  # noqa: BLE001 - background loop is best-effort
                    print(
                        f"daecore: periodic native memory sync skipped ({e})",
                        file=sys.stderr,
                    )
                    completed = False
                if not _automatic_sync_enabled():
                    return
                if completed:
                    break
                if self._lifecycle_stopping.wait(NATIVE_DISCOVERY_RETRY_SECONDS):
                    return


    def start_native(self) -> None:
        """Boot native-memory reconciliation: one startup pass, then a daily loop.

        Deliberately independent of the corpus file watcher. This previously ran at
        the tail of ``_start_file_watcher``, which put it behind that function's
        early returns — no ``watchdog`` package, no resolved corpus watch specs,
        automatic sync being off, or a failed ``Observer.start()`` each silently
        took native memory down with it. Mirrored native sources have nothing to do
        with corpus watching, so a corpus-side problem must not strand them.

        Idempotent and best-effort: never raises into boot.
        """
        if self._lifecycle_stopping.is_set():
            return
        try:
            config = self._serving.config()
        except Exception as exc:  # noqa: BLE001 — native sync must not fail boot
            print(
                f"daecore: native memory sync boot skipped ({exc})",
                file=sys.stderr,
            )
            return
        if not _automatic_sync_enabled():
            return
        # The startup pass is one reconciliation; LIVE coverage (the observer and
        # the periodic loop) must survive its failure — an unreadable memory file
        # at boot would otherwise leave native sync dead for the daemon lifetime.
        try:
            self._sync_native_memory_on_startup(config)
        except Exception as exc:  # noqa: BLE001 untriaged
            print(
                f"daecore: native memory startup sync skipped ({exc})",
                file=sys.stderr,
            )
        for start in (self._start_periodic_native_memory_sync, self._start_native_memory_watcher):
            try:
                start(config)
            except Exception as exc:  # noqa: BLE001 untriaged
                print(f"daecore: native memory service start failed ({exc})", file=sys.stderr)


    def _start_native_memory_watcher(self, config: Config) -> None:
        """Start the consented native-memory observer independently of corpus watch."""
        if self._lifecycle_stopping.is_set():
            return
        if not _automatic_sync_enabled():
            return
        with self._native_watcher_started_lock:
            if self._lifecycle_stopping.is_set() or self._native_watcher_observer is not None:
                return
            specs = self._resolve_native_watch_specs(config)
            self._native_watcher_requested_watch_count = len(specs)
            if not specs:
                return
            try:
                from watchdog.observers import Observer
                _narrow_windows_notify_flags()
                observer = Observer()
                handler = self._make_native_watcher_handler()
            except Exception as exc:  # noqa: BLE001 - periodic reconciliation remains alive
                _append_native_watcher_failed(
                    f'native watcher could not be constructed: {exc}'
                )
                return
            from daecore.workspace.identity import root_key

            scheduled: dict[str, object] = {}
            for path, recursive in specs:
                try:
                    watch = observer.schedule(handler, str(path), recursive=recursive)
                except Exception:  # noqa: BLE001 - partial native coverage is observable
                    continue
                scheduled[root_key(path)] = watch
            if not scheduled:
                _append_native_watcher_failed('every native-memory watch failed to schedule')
                return
            self._native_watcher_observer = observer
            try:
                observer.start()
            except Exception as exc:  # noqa: BLE001 untriaged
                _append_native_watcher_failed(str(exc))
                self._cleanup_failed_start('native', observer)
                return
            if self._lifecycle_stopping.is_set():
                self._cleanup_failed_start('native', observer)
                return
            self._native_watcher_observer = observer
            self._native_watcher_handler = handler
            self._native_watcher_watches = scheduled
            self._native_watcher_root_config = config
            self._native_watcher_started = True
            self._native_watcher_watch_count = len(scheduled)
            _append_reindex_event({
                'kind': 'native_watcher_started',
                'pid': os.getpid(),
                'watch_count': len(scheduled),
                'requested_watch_count': len(specs),
            })
            self._serving.run_background(
                'daecore-native-watcher-supervisor',
                lambda: self._native_watcher_supervisor(observer),
            )


    def start_corpus(self) -> None:
        """Boot the watchdog Observer. Idempotent.

        Enabled attempts record a start, failure, or deferral while the daemon's
        first workspace-root checks are pending. Their owner retries coverage
        when a verified root becomes available.
        """
        if self._lifecycle_stopping.is_set():
            return
        with self._watcher_started_lock:
            if self._lifecycle_stopping.is_set() or self._watcher_observer is not None:
                return
            config = self._serving.config()
            if not _automatic_sync_enabled():
                return
            # Every enabled boot attempt records an outcome. These paths used to
            # return silently, so a PREVIOUS boot's `watcher_started` stayed the
            # last lifecycle event and answered for a watcher that no longer
            # exists — the check reported healthy while nothing was watching.
            try:
                from watchdog.observers import Observer
            except Exception as exc:  # noqa: BLE001 — a broken import is a boot outcome
                print(
                    "daecore: automatic source sync requested but the active runtime is "
                    "unable to load its `watchdog` dependency. Repair it with "
                    "`daecore update`. "
                    "Use `daecore sync` for a one-time catch-up until then.",
                    file=sys.stderr,
                )
                _append_watcher_failed(
                    f'watchdog dependency could not be loaded: {exc}'
                )
                return

            try:
                # Decide before resolving/caching the routing view. A root can
                # finish verification during this check; its owner will retry
                # coverage after this startup lock is released.
                lifecycle = self._workspace_lifecycle
                entries = self._cached_registry().serving_workspaces()
                if (lifecycle is not None and entries
                        and not any(lifecycle.verified_for_watching(entry) for entry in entries)):
                    _append_reindex_event({
                        'kind': 'watcher_deferred', 'reason': 'workspace_verification',
                        'workspace_count': len(entries), 'pid': os.getpid(),
                    })
                    return
                specs = self._resolve_watch_specs(config)
            except Exception as exc:  # noqa: BLE001 — record the enabled boot failure
                _append_watcher_failed(
                    f'watch directories could not be resolved: {exc}'
                )
                return
            self._watcher_requested_watch_count = len(specs)
            if not specs:
                print(
                    "daecore: automatic sync is on but no source dirs resolved; "
                    "skipping watcher.",
                    file=sys.stderr,
                )
                _append_watcher_failed('no source directories resolved to watch')
                return

            try:
                _narrow_windows_notify_flags()
                observer = Observer()
                handler = self._make_watcher_handler()
            except Exception as exc:  # noqa: BLE001 — record the enabled boot failure
                _append_watcher_failed(
                    f'watcher could not be constructed: {exc}'
                )
                return
            scheduled_specs: list[tuple[Path, bool]] = []
            scheduled_watches = {}
            from daecore.workspace.identity import root_key

            for path, recursive in specs:
                try:
                    watch = observer.schedule(handler, str(path), recursive=recursive)
                except Exception as e:  # noqa: BLE001 — one bad watch must not abort others
                    print(
                        f"daecore live-reindex: cannot watch {path} ({e}); skipping",
                        file=sys.stderr,
                    )
                else:
                    scheduled_specs.append((path, recursive))
                    scheduled_watches[root_key(path)] = watch
            if not scheduled_specs:
                # An observer with no scheduled watches starts cleanly and observes
                # nothing — indistinguishable from a healthy watcher unless the
                # count is recorded.
                print(
                    "daecore live-reindex: no watch could be scheduled; "
                    "live updates disabled this session",
                    file=sys.stderr,
                )
                _append_watcher_failed('every watch failed to schedule')
                return
            self._watcher_observer = observer
            try:
                observer.start()
            except Exception as e:  # noqa: BLE001 — every failed start is observable
                print(
                    f"daecore live-reindex: Observer.start failed ({e}); "
                    "live updates disabled this session",
                    file=sys.stderr,
                )
                _append_watcher_failed(str(e))
                self._cleanup_failed_start('corpus', observer)
                return

            if self._lifecycle_stopping.is_set():
                self._cleanup_failed_start('corpus', observer)
                return

            self._watcher_observer = observer
            self._watcher_handler = handler
            self._watcher_watches = scheduled_watches
            self._watcher_root_config = config
            self._watcher_started = True
            self._watcher_watch_count = len(scheduled_specs)
            # The lifecycle availability monitor owns the boot-time baseline.
            # Do not reseed it here: this watcher may start after a config rebuild
            # discovered a returned root, and folding that transition into a new
            # baseline would lose the pending workspace catch-up.
            # Recovery marker for doctor's event-log view: a successful start clears
            # any prior watcher_failed. The watcher does not self-restart after the
            # observer thread dies, so a failure latches until the daemon restarts
            # and re-enters this path.
            _append_reindex_event({
                'kind': 'watcher_started',
                'pid': os.getpid(),
                'watch_count': len(scheduled_specs),
                'requested_watch_count': len(specs),
            })
            watch_summary = ', '.join(
                f"{p.name}{' (recursive)' if r else ''}"
                for p, r in scheduled_specs
            )
            print(
                f"daecore: automatic source sync active (quiet={config.live_reindex.quiet_window_ms}ms "
                f"max-wait={config.live_reindex.max_wait_ms}ms, "
                f"watching: {watch_summary})",
                file=sys.stderr,
            )

        # The observer is published. Its shutdown lock must not cover the disk
        # sweep; serving ownership keeps resources alive even for direct callers.
        from daecore.server.lifecycle import ServingClosed

        try:
            with self._serving.request():
                self._serving.run_background(
                    'daecore-watcher-supervisor',
                    lambda: self._watcher_supervisor(observer),
                )
                # Replay edits/deletions made while no observer was registered,
                # through the same queue as live events and with replay telemetry.
                sweep = self._startup_changed_paths(config)
                if self._lifecycle_stopping.is_set():
                    return
                if sweep.paths:
                    print(
                        f"daecore: replaying {len(sweep.paths)} edit(s) made between "
                        "warmup and watcher start",
                        file=sys.stderr,
                    )
                t_enqueue = time.perf_counter()
                for path in sweep.paths:
                    self._enqueue_event(str(path), replay=True)
                _append_reindex_event({
                    'kind': 'watcher_sweep',
                    'pid': os.getpid(),
                    'workspace_count': sweep.workspace_count,
                    'skipped': sweep.skipped,
                    'degraded': sweep.degraded,
                    'enumerated': sweep.enumerated,
                    'replay_count': len(sweep.paths),
                    'substages': {
                        **sweep.substages,
                        'enqueue_ms': round(
                            (time.perf_counter() - t_enqueue) * 1000.0, 3,
                        ),
                    },
                })
        except ServingClosed:
            return  # Shutdown owns the already-published observer.
        except Exception as e:  # noqa: BLE001 untriaged
            print(f"daecore: synthetic mtime sweep skipped ({e})", file=sys.stderr)


    def _watcher_supervisor(self, observer) -> None:
        """Detect watchdog Observer death and surface via SSE-bound event log."""
        while True:
            try:
                if not observer.is_alive():
                    break
            except Exception:  # noqa: BLE001 untriaged
                break
            if self._lifecycle_stopping.wait(5.0):
                return
        if self._lifecycle_stopping.is_set():
            return
        print(
            "daecore: live reindex watcher died; live updates paused. "
            "Restart daecore-mcp to resume.",
            file=sys.stderr,
        )
        _append_watcher_failed('observer thread terminated')
        with self._watcher_started_lock:
            self._watcher_started = False
            self._cleanup_failed_start('corpus', observer)
            self._watcher_watch_count = 0


    def _native_watcher_supervisor(self, observer) -> None:
        """Surface unexpected termination of the native-memory observer."""
        while True:
            try:
                if not observer.is_alive():
                    break
            except Exception:  # noqa: BLE001 untriaged
                break
            if self._lifecycle_stopping.wait(5.0):
                return
        if self._lifecycle_stopping.is_set():
            return
        _append_native_watcher_failed('observer thread terminated')
        with self._native_watcher_started_lock:
            self._native_watcher_started = False
            self._cleanup_failed_start('native', observer)
            self._native_watcher_handler = None
            self._native_watcher_watches = None
            self._native_watcher_root_config = None
            self._native_watcher_watch_count = 0


    def _retire_observer(self, lane: str, observer, *, timeout: float) -> None:
        from queue import Full

        deadline = time.monotonic() + max(0.0, timeout)
        # watchdog.stop() holds its dispatch lock and joins emitters without a
        # deadline. Signal its public stop event first, then join its threads
        # within our budget before asking it to clear watches and handlers.
        observer.stopped_event.set()
        try:
            observer.event_queue.put_nowait(observer.stop_event)
        except Full:
            pass  # A queued event already wakes the dispatcher to see stop.
        emitters = tuple(observer.emitters)
        for emitter in emitters:
            emitter.stop()
        for emitter in emitters:
            if emitter.ident is not None:
                emitter.join(timeout=max(0.0, deadline - time.monotonic()))
        if observer.is_alive():
            observer.join(timeout=max(0.0, deadline - time.monotonic()))
        if observer.is_alive() or any(emitter.is_alive() for emitter in emitters):
            raise TimeoutError(f'{lane} file observer is still running')
        # If final cleanup raises, keep ownership for the next close attempt,
        # including an observer whose dispatcher never successfully started.
        observer.stop()
        if lane == 'corpus' and self._watcher_observer is observer:
            self._watcher_observer = None
        elif lane == 'native' and self._native_watcher_observer is observer:
            self._native_watcher_observer = None

    def _cleanup_failed_start(self, lane: str, observer) -> None:
        try:
            self._retire_observer(lane, observer, timeout=2.0)
        except Exception as exc:  # noqa: BLE001 untriaged
            report = _append_watcher_failed if lane == 'corpus' else _append_native_watcher_failed
            report(f'observer cleanup incomplete: {type(exc).__name__}: {exc}')

    def close(self, *, timeout: float = 10.0) -> None:
        """Fence startup, stop both observers, and close bounded queues."""
        deadline = time.monotonic() + max(0.0, timeout)
        self._lifecycle_stopping.set()
        failures = []
        if self._workspace_lifecycle is not None:
            try:
                self._workspace_lifecycle.close(timeout=max(0.0, deadline - time.monotonic()))
            except Exception as exc:  # noqa: BLE001 untriaged
                failures.append(exc)
        for lane, lock in (('corpus', self._watcher_started_lock), ('native', self._native_watcher_started_lock)):
            if not lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
                failures.append(TimeoutError(f'{lane} observer startup is still running'))
                continue
            try:
                if lane == 'corpus':
                    observer = self._watcher_observer
                    self._watcher_started = False
                    self._watcher_watch_count = 0
                else:
                    observer = self._native_watcher_observer
                    self._native_watcher_handler = None
                    self._native_watcher_watches = None
                    self._native_watcher_root_config = None
                    self._native_watcher_started = False
                    self._native_watcher_watch_count = 0
            finally:
                lock.release()
            if observer is None:
                continue
            try:
                self._retire_observer(lane, observer, timeout=max(0.0, deadline - time.monotonic()))
            except Exception as exc:  # noqa: BLE001 untriaged
                failures.append(exc)
        try:
            self._close_change_queues(drain=True, timeout=max(0.0, deadline - time.monotonic()))
        except Exception as exc:  # noqa: BLE001 untriaged
            failures.append(exc)
        if failures:
            for exc in failures:
                _append_watcher_failed(f'shutdown incomplete: {type(exc).__name__}: {exc}')
            raise ExceptionGroup('file watcher shutdown is incomplete', failures)
