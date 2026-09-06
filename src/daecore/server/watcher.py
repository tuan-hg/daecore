"""File-system event pipeline for live index updates.

Watchdog monitors source directories resolved from the configuration authority. Each
file-system event routes into a bounded coalescing change queue
(``server.change_queue``) that collapses repeat edits behind a quiet window,
retries transient failures with bounded attempts, escalates overload to an
authoritative workspace rescan, and defers fenced work without consuming its
retry budget. Applied events reach the SQLite index via
``delta_update_for_file`` and are emitted to a JSONL log for downstream
consumers.

Lifecycle: started after optional warmup by ``_start_file_watcher``. Daemon
threads die with the process. ``_watcher_supervisor`` detects Observer death
and emits ``watcher_failed``; the watcher does not self-restart.

State lives in ``daecore.server._state`` so this module and ``server/__init__.py``
can both read and write it without a circular import.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from daecore import envconf
from daecore.config import Config
from daecore.document_formats import ADMISSION_ELIGIBLE_SUFFIXES
from daecore.filesystem_walk import logical_relative_path
from daecore.observability import query_log
from daecore.observability.semconv import validate_event_record
from daecore.server import _state
from daecore.server.lifecycle import _get_config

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


def _is_excluded_by_globs(rel_posix_path: str, exclude_globs: tuple[str, ...]) -> bool:
    """Match ``rel_posix_path`` against POSIX-style globs (per source.exclude_globs)."""
    from daecore.parsers import matches_exclude_glob

    return any(
        matches_exclude_glob(rel_posix_path, pattern)
        for pattern in exclude_globs
    )


def _workspace_config_map() -> dict[str, Config] | None:
    """Cached ``{workspace_id: Config}`` for the global watcher, or None.

    In global multi-workspace mode each registered workspace's indexing Config
    is resolved ONCE from its authority stanza and pinned to the
    SHARED global index path + tagged with its ``workspace_id`` — the same shape
    ``_resolve_workspace_config`` produces for the global build core. A live file
    event maps to its workspace by containment and runs the per-chunk delta
    against that workspace's config so only the right workspace's rows move.

    Always returns a dict (empty when no workspaces are registered). Per-event
    resolution is deliberately avoided: it would re-run git/autodetect on every
    keystroke.
    """
    daemon_cfg = _get_config()
    with _state._singleton_lock:
        cached = _state._watcher_workspace_configs
        if cached is not None:
            return cached

    from dataclasses import replace as _replace

    from daecore.retrieval.indexer import _resolve_workspace_config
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
        from daecore.config.application import corpus_revision_is_applied
        from daecore.storage.index_generations import index_exists

        try:
            routing_cfg = _automatic_corpus_config(daemon_cfg, reg)
        except Exception:  # noqa: BLE001 - invalid live policy fails closed
            routing_cfg = None
        if routing_cfg is None:
            return {}
        served_exists = index_exists(Path(routing_cfg.index_path))
        if served_exists and not _state._first_build_in_progress:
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
        for entry in reg.enabled_workspaces():
            cfg = _resolve_workspace_config(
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
    with _state._singleton_lock:
        _state._watcher_workspace_configs = resolved
    return resolved


# Stat-guarded routing memos. Every filesystem notification resolves the
# workspace registry and native-memory consent two or three times (accept,
# enqueue, apply), and both files change only on explicit operator actions
# (absorb/relocate, consent grants). The (mtime_ns, size) identity keeps each
# memo honest across processes; an ABSENT file is never cached — the loaders'
# absent path is already parse-free, and caching it would pin one test's or
# process's empty view across a later creation racing the stat.
_routing_memo_lock = threading.Lock()
_registry_memo: tuple[tuple[int, int], object] | None = None
_native_routes_memo: tuple[tuple[int, int], list] | None = None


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


def _cached_registry():
    """Load the workspace registry through the stat-guarded routing memo."""
    global _registry_memo
    from daecore.workspace.registry import load_registry, registry_path

    identity = _stat_identity(registry_path())
    if identity is not None:
        with _routing_memo_lock:
            memo = _registry_memo
            if memo is not None and memo[0] == identity:
                return memo[1]
    registry = load_registry()
    if identity is not None:
        with _routing_memo_lock:
            _registry_memo = (identity, registry)
    return registry


def _config_for_event_path(abs_path: Path) -> Config | None:
    """Resolve the indexing Config for a watched file event.

    Looks up the registered workspace CONTAINING the file (longest-root-wins)
    in the cached workspace-config map. Returns None when no registered workspace
    owns the path (an un-absorbed edit is not indexed) so the caller can skip
    rather than misattribute the edit to daecore's own corpus.
    """
    ws_map = _workspace_config_map()
    reg = _cached_registry()
    entry = reg.workspace_for_path(abs_path)
    if entry is None:
        return None
    return ws_map.get(entry.workspace_id)


# Workspace-availability reconciliation memo: registry identity plus one
# root-present bit per enabled workspace. The daemon lifecycle poller is its
# sole writer; this deliberately costs one cheap directory stat per enabled
# workspace each second so a removable/offline root returning cannot remain
# invisible until an unrelated registry edit.
_availability_memo: dict = {"identity": None, "available": None}


def _retry_corpus_watcher_start() -> None:
    """Start corpus watching once a previously pending routing view publishes."""
    if (
        _state._watcher_started
        or _state._first_build_in_progress
        or _state._lifecycle_stopping.is_set()
    ):
        return
    # A transient pending routing view returns an empty map without memoizing
    # it. Once publication catches up, resolution fills the memo and watching
    # can start on this otherwise unchanged lifecycle tick.
    if _workspace_config_map():
        _ensure_corpus_watch_coverage()


def reconcile_workspace_availability(*, on_available=None) -> tuple[str, ...]:
    """React to workspace enable/disable and root return while the daemon runs.

    On a change the routing map is invalidated and ``on_available`` requests
    the canonical cache-aware workspace rebuild. Watch coverage extends only
    after publication makes that workspace routable. A disabled or missing
    root's old OS watch is left scheduled; events route to no config and drop,
    avoiding a dependency on watchdog unschedule support.
    """
    if _state._lifecycle_stopping.is_set():
        return ()
    from daecore.workspace.registry import registry_path

    try:
        reg = _cached_registry()
        if reg is None:
            return ()
        enabled_entries = tuple(reg.enabled_workspaces())
        root_states: tuple[tuple[str, bool], ...] = tuple(
            (
                entry.workspace_id,
                Path(entry.root_path).is_dir(),
            )
            for entry in sorted(enabled_entries, key=lambda item: item.workspace_id)
        )
        identity = (_stat_identity(registry_path()), root_states)
        if identity == _availability_memo.get('identity'):
            _retry_corpus_watcher_start()
            return ()
        available_now = {
            workspace_id for workspace_id, present in root_states if present
        }
        previous = _availability_memo.get("available")
        with _state._singleton_lock:
            _state._watcher_workspace_configs = None
        if previous is None:
            _availability_memo['identity'] = identity
            _availability_memo['available'] = available_now
            return ()
        newly_available = tuple(sorted(available_now - previous))
        if not newly_available:
            _availability_memo['identity'] = identity
            _availability_memo['available'] = available_now
            return ()
        if on_available is None:
            # Serve can tick before the config observer is constructed. Do
            # not consume the one transition that owns the rebuild request.
            return ()
        for workspace_id in newly_available:
            on_available(workspace_id)
        _availability_memo['identity'] = identity
        _availability_memo['available'] = available_now
        return newly_available
    except Exception as exc:  # noqa: BLE001 - the poller swallows; surface + retry
        # Do not consume the transition: retry scheduling/rebuild dispatch on
        # the next lifecycle tick instead of waiting for another external edit.
        _availability_memo["identity"] = None
        print(
            "daecore live-reindex: workspace availability reconcile failed "
            f"({exc}); retrying on the next tick",
            file=sys.stderr,
        )
        return ()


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
    from daecore import storage
    from daecore.storage.index_generations import index_exists

    if not index_exists(Path(config.index_path)):
        return None

    conn = None
    try:
        conn = storage.open_db(str(config.index_path))
        entries = storage.read_ingestion_report_entries(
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

    from daecore.retrieval.indexer import _matching_source, normalize_source_path

    try:
        rel_path = normalize_source_path(abs_path, Path(config.repo_root))
    except (OSError, ValueError):
        return None

    if abs_path.is_file():
        match = _matching_source(config, abs_path)
        if match is not None:
            source, _source_path = match
            return "discovered" if source.origin == "discovered" else "declared"

    import daecore.admission.ignore_policy as admission

    ignore_rules = _config_ignore_rules(config)
    if ignore_rules and admission._is_ignored(rel_path, list(ignore_rules)):
        return None
    if _report_discovery_owns_path(config, rel_path):
        return "discovered"
    stored_route = _stored_corpus_route(config, rel_path)
    if stored_route is not None:
        return stored_route
    if getattr(config, "admission_report", None) is None or not abs_path.is_file():
        return None

    from daecore.auto_init.walker import consider_discovery_file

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
    return bool(ignore_rules and admission._is_ignored(rel_path, list(ignore_rules)))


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


def _apply_delta_event(abs_path: Path, config: Config | None = None) -> bool:
    """Worker entry: normalize, delta, log, invalidate caches.

    Runs on the queue worker thread. Acquires ``_rebuild_lock`` so
    background-rebuild + swap cannot interleave with the per-file write.
    Queue callers pass the OWNING workspace's ``config`` they resolved at
    enqueue/recovery time; when omitted it is resolved here. ``False`` is a
    bounded RETRY signal to the queue (escalating to scope recovery after
    repeated failures), not a silent skip.
    """
    from daecore import storage
    from daecore.retrieval.indexer import (
        delta_update_discovered_file,
        delta_update_for_file,
        unchanged_source_projection,
    )
    # A path the startup sweep enqueued is a replay. The claim is consumed
    # here, on the first attempt that reaches the worker, so it can never
    # outlive the sweep and tag a later live edit of the same path as replay
    # work; the price is that a retried sweep path counts as live work on its
    # retry, which undercounts the cold-start rule rather than corrupting it.
    # A live edit coalesced onto the same key before that first attempt is
    # attributed to the replay, the conservative reading for the same rule.
    replay = _consume_replay_claim(abs_path)

    # The config carries the right repo_root, sources, and workspace_id so
    # the delta is scoped to that workspace's rows in the shared index. None
    # means no registered workspace owns this path -> skip. Registry loading
    # fails LOUD on an unreadable/legacy registry; converting the raise into
    # a bounded retry keeps the queue worker alive while the receipt in the
    # event log names the cause.
    if config is None:
        try:
            config = _config_for_event_path(abs_path)
        except Exception as e:  # noqa: BLE001 — never crash the queue worker
            print(
                f"daecore live-reindex: delta deferred for {abs_path} "
                f"(workspace resolution failed: {e})",
                file=sys.stderr,
            )
            return False
    if config is None:
        return True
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
        with _state._rebuild_lock:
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
                from daecore.server.lifecycle import ResidentDeltaEmbedderHandle

                document_embedder = ResidentDeltaEmbedderHandle()
                if route == "discovered":
                    result, config = delta_update_discovered_file(
                        config, abs_path, document_embedder=document_embedder,
                    )
                    workspace_id = str(config.workspace_id or "")
                    if workspace_id:
                        with _state._singleton_lock:
                            if _state._watcher_workspace_configs is not None:
                                _state._watcher_workspace_configs[workspace_id] = config
                else:
                    result = delta_update_for_file(
                        config, abs_path, document_embedder=document_embedder,
                    )
    except (
        storage.PassageGeometryMismatchError,
        storage.EmbeddingCompatibilityMismatchError,
    ) as e:
        # Both are whole-index contract changes a per-file delta can never
        # repair: the stored passage layout or the stored vectors' embedding
        # compatibility no longer matches the active runtime. Pause once and
        # require the authoritative rebuild.
        drift_reason = (
            'embedding_compatibility_drift'
            if isinstance(e, storage.EmbeddingCompatibilityMismatchError)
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

    # Cache invalidation on any insert or delete.
    #
    # The MCP result cache entries point at chunks that may have been replaced
    # or removed — clear and rebind it to the updated generation/database
    # identity.
    #
    # The live SemanticSearcher._vocab_cache was materialised against the old
    # chunk set. After an insert with new terms, _query_definitely_misses
    # would report stale vocabulary. invalidate_caches() drops the per-instance
    # vocab without touching the SQLite handle.
    # `facets_restamped` covers a zero-insert/zero-delete edit (a frontmatter
    # authority/type/status flip) that still moved an unchanged chunk's
    # facet-filter columns — the live searcher's facet-rowid cache would
    # otherwise serve a stale rowid set until the next insert/delete.
    if result['inserted'] or result['deleted'] or result.get('facets_restamped'):
        with _state._singleton_lock:
            if _state._searcher is not None:
                _state._searcher.invalidate_caches()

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


def _automatic_corpus_config(config: Config, registry) -> Config | None:
    """Resolve the latest corpus plane while preserving staged runtime planes.

    The daemon singleton is intentionally process-stable.  Automatic policy
    builds still need the newest corpus-policy signature, but must never
    adopt a hard geometry edit or unrelated process settings.  Synthetic test
    configs carry no authority identity and retain their supplied behavior.
    """
    if getattr(config, 'authority_geometry_hash', None) is None:
        return config

    from daecore.config.application import hard_refresh_required
    from daecore.config.authority import (
        load_authority_document,
        validate_authority_document,
    )
    from daecore.config.loader import _config_from_authority

    doc = load_authority_document()
    validate_authority_document(doc, registry)
    requested = _config_from_authority(doc, registry=registry)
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

    from daecore.config.application import project_corpus_plane

    return project_corpus_plane(config, requested)


def _rebuild_workspace_for_policy_change(scope: str) -> bool:
    """Re-resolve and atomically republish one workspace after a policy edit.

    A corpus-policy change (an authority-file save touching this workspace's
    stanza or the global ignore layer) can both add and remove files, so a
    per-path delta cannot be authoritative. Rebuild the complete workspace
    through the ordinary generation path, which may reuse valid cached work
    and never requests ``--cold``. ``prior_config`` is the enqueue-time
    resolution always re-reads the current authority policy.
    """
    import dataclasses

    from daecore.retrieval.build.vectors import BuildCancelled
    from daecore.retrieval.indexer import (
        _resolve_workspace_config,
        build_workspace_index,
    )
    try:
        registry = _cached_registry()
        entry = registry.get(scope) if registry is not None else None
        if entry is None:
            raise ValueError(f'workspace {scope!r} is no longer registered')
        global_config = _automatic_corpus_config(_get_config(), registry)
        if global_config is None:
            return False
        fresh = _resolve_workspace_config(
            entry,
            embedder_model=global_config.embedder_model,
            embed_for_admission=True,
        )
        if fresh is None:
            raise ValueError(f'workspace {scope!r} could not be resolved')
        fresh = dataclasses.replace(
            fresh,
            index_path=global_config.index_path,
            is_global=True,
        )
        with _state._rebuild_lock:
            result = build_workspace_index(
                global_config,
                registry,
                scope,
                workspace_config_override=fresh,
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

    with _state._singleton_lock:
        # Rebuild the complete routing view from the published manifests. The
        # pre-publication sentinel may be `{}`, and filling only this scope
        # would strand every other workspace outside live routing.
        _state._watcher_workspace_configs = None
        if _state._searcher is not None:
            _state._searcher.invalidate_caches()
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
    _ensure_corpus_watch_coverage()
    return True


def _rebuild_all_for_config_change() -> bool:
    """One cache-aware full-generation build after a global policy change.

    A save touching the global ignore layer or several workspace stanzas
    obsoletes every workspace's corpus at once: one
    generation build with a single atomic pointer flip replaces N scoped
    rebuilds and keeps the published index a consistent revision. Serving
    continues on the prior generation throughout; the routing config map is
    dropped afterwards so live events re-resolve under the new policy.
    """
    from daecore.retrieval.build.vectors import BuildCancelled
    from daecore.retrieval.indexer import build_global_index
    from daecore.workspace.registry import load_registry

    try:
        registry = load_registry()
        config = _automatic_corpus_config(_get_config(), registry)
        if config is None:
            return False
        with _state._rebuild_lock:
            result = build_global_index(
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

    with _state._singleton_lock:
        _state._watcher_workspace_configs = None
        if _state._searcher is not None:
            _state._searcher.invalidate_caches()
    _append_reindex_event({
        'kind': 'watcher_recovered',
        'scope': '*',
        'recovery': 'global-policy-rebuild',
        'path_count': int(result.get('chunk_count', 0) or 0),
    })
    _ensure_corpus_watch_coverage()
    return True


def _apply_native_memory_event(abs_path: Path, sources) -> bool:
    """Synchronize the consented native-memory source containing ``abs_path``."""
    config = _get_config()
    t0 = time.perf_counter()
    try:
        from datetime import UTC, datetime, timedelta
        from uuid import uuid4

        from daecore.memory.native_import import (
            NativeReconciliation,
            import_native_memory_sources,
        )
        from daecore.server import _get_memory_store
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
        with _state._rebuild_lock:
            report = import_native_memory_sources(
                config,
                list(source_group),
                store=_get_memory_store(),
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
    return not report.errors and not report.transient_unavailable_sources


def _native_sync_event(report, source_path: str, duration_ms: int) -> dict:
    """One native_memory_sync event, shaped to the reindex_events schema."""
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
        'errors': list(report.errors),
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


def _corpus_index_identity():
    """Serving generation NUMBER, or None when unreadable.

    Deliberately not ``cache._read_index_identity``: that identity folds in
    the resolved database stat, which changes on every in-place delta write
    within one generation — so any live edit in a healthy workspace would
    read as "a new generation was published" and spuriously re-arm blocked
    scopes. Only a committed publish increments the pointer generation.
    """
    from daecore.storage.index_generations import read_pointer

    try:
        pointer = read_pointer(_get_config().index_path)
    except Exception:  # noqa: BLE001 - identity is advisory unblock evidence
        return None
    return None if pointer is None else pointer.generation


def _consume_replay_claim(abs_path: Path | str) -> bool:
    """Take the startup sweep's replay claim on ``abs_path``, if it holds one."""
    key = os.path.normcase(str(abs_path))
    with _state._startup_replay_lock:
        return _state._startup_replay_pending.pop(key, None) is not None


def _release_replay_claims(scope: str) -> None:
    """Release every replay claim routed under ``scope``.

    A scope that collapsed its pending paths into one authoritative recovery
    pass, or that blocked, no longer delivers those paths to the worker one
    by one; whatever the recovery pass did not consume would otherwise tag a
    later live edit as replay work.
    """
    with _state._startup_replay_lock:
        pending = _state._startup_replay_pending
        for key in [key for key, held in pending.items() if held == scope]:
            pending.pop(key, None)


def _corpus_queue_exhausted(scope: str, attempts: int, reason: str) -> None:
    # Record which generation the scope failed against. `daecore refresh`
    # publishes a new generation; a later event observing that flip re-arms
    # the scope (see _maybe_unblock_corpus_scope), which is what makes the
    # advertised remedy actually restore live updates without a restart.
    with _state._change_queues_lock:
        _state._corpus_blocked_identities[scope] = _corpus_index_identity()
    _release_replay_claims(scope)
    _queue_exhausted(
        scope,
        attempts,
        reason,
        required_action='daecore refresh',
    )


def _maybe_unblock_corpus_scope(queue, scope: str) -> None:
    """Re-arm a blocked corpus scope once a newer index generation is served."""
    with _state._change_queues_lock:
        tracked = scope in _state._corpus_blocked_identities
        recorded = _state._corpus_blocked_identities.get(scope)
    if not tracked:
        return
    current = _corpus_index_identity()
    if current is None or current == recorded:
        return
    if recorded is None:
        # The generation was unreadable when the scope blocked, so a readable
        # one now is not yet evidence that `daecore refresh` ran. Arm the
        # baseline and unblock only when a LATER generation supersedes it.
        with _state._change_queues_lock:
            if scope in _state._corpus_blocked_identities:
                _state._corpus_blocked_identities[scope] = current
        return
    unblocked = queue.unblock_scope(scope)
    with _state._change_queues_lock:
        _state._corpus_blocked_identities.pop(scope, None)
    if unblocked:
        _append_reindex_event({
            'kind': 'watcher_unblocked',
            'scope': scope,
            'recovery': 'workspace-inventory-rescan',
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


def _corpus_change_queue(config: Config):
    from daecore.server.change_queue import CoalescingChangeQueue

    with _state._change_queues_lock:
        queue = _state._corpus_change_queue
        if queue is None and _state._lifecycle_stopping.is_set():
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
                apply=_apply_corpus_queued_event,
                recover=_recover_corpus_scope,
                on_overflow=_on_corpus_queue_overflow,
                on_error=_queue_error,
                on_exhausted=_corpus_queue_exhausted,
                merge_scope_retry=_merge_corpus_scope_retry,
            )
            _state._corpus_change_queue = queue
        return queue


def _native_change_queue(config: Config):
    from daecore.server.change_queue import CoalescingChangeQueue

    with _state._change_queues_lock:
        queue = _state._native_change_queue
        if queue is None and _state._lifecycle_stopping.is_set():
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
                apply=_apply_native_queued_event,
                recover=_recover_native_scope,
                on_overflow=_on_native_queue_overflow,
                on_error=_queue_error,
                on_exhausted=_native_queue_exhausted,
            )
            _state._native_change_queue = queue
        return queue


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


def _scope_workspace_disabled(scope: str) -> bool:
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
        reg = _cached_registry()
        entry = reg.get(scope) if reg is not None else None
    except Exception:  # noqa: BLE001 - fail open on registry read faults
        return False
    return entry is not None and entry.disabled


def _apply_corpus_queued_event(abs_path: str, scope: str, config: Config):
    """Apply one corpus path under the workspace config resolved at enqueue."""
    from daecore.server.change_queue import QueueOutcome
    from daecore.server.watcher_state import read_corpus_pause

    if _scope_workspace_disabled(scope):
        return QueueOutcome.DROP
    # A pause is a temporary admission fence. Retain the event so a repaired
    # configuration applies every edit observed while convergence was paused.
    pause = read_corpus_pause(scope=scope)
    if pause is not None:
        return (
            QueueOutcome.DEFER
            if _pause_retains_corpus_work(pause)
            else QueueOutcome.DROP
        )
    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    with background_mutation_unit('live-reindex-watcher') as admitted:
        if not admitted:
            return _refused_queue_outcome()
        return (
            QueueOutcome.APPLIED
            if _apply_delta_event(Path(abs_path), config)
            else QueueOutcome.RETRY
        )


def _apply_native_queued_event(abs_path: str, scope: str, source):
    """Apply one native path under canonical-store authority, never index authority."""
    del scope
    from daecore.daemon.maintenance.quiescence import background_mutation_unit
    from daecore.server.change_queue import QueueOutcome

    with background_mutation_unit('native-memory-sync') as admitted:
        if not admitted:
            return _refused_queue_outcome()
        return (
            QueueOutcome.APPLIED
            if _apply_native_memory_event(Path(abs_path), source)
            else QueueOutcome.RETRY
        )


def _workspace_inventory_paths(config: Config) -> list[Path]:
    """Current and formerly-indexed source paths for one registered workspace."""
    from daecore import storage
    from daecore.retrieval.indexer import (
        _current_source_file_map,
        _source_path_to_abs,
    )

    current = _current_source_file_map(config)
    # The index read is authoritative for deletions: files that vanished from
    # disk are found only here. A read failure must therefore fail the whole
    # recovery pass (the queue converts the raise into a bounded RETRY) —
    # swallowing it would narrow the rescan to surviving files and publish a
    # false `watcher_recovered` receipt while deleted chunks keep serving.
    conn = storage.open_db(str(config.index_path))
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
        paths[source_path] = _source_path_to_abs(config, source_path)
    return [paths[key] for key in sorted(paths)]


def _recover_corpus_scope(scope: str, payload: Config | _CorpusRecoveryRequest):
    from daecore.daemon.maintenance.quiescence import background_mutation_unit
    from daecore.server.change_queue import QueueOutcome, QueueRetry
    from daecore.server.watcher_state import read_corpus_pause

    if _scope_workspace_disabled(scope):
        _release_replay_claims(scope)
        return QueueOutcome.DROP
    pause = read_corpus_pause(scope=scope)
    if pause is not None:
        if not _pause_retains_corpus_work(pause):
            _release_replay_claims(scope)
            return QueueOutcome.DROP
        return QueueOutcome.DEFER
    if isinstance(payload, _CorpusRecoveryRequest):
        config = payload.config
        paths = list(payload.paths)
        inventory_count = payload.inventory_count
        enumeration_ms = 0.0
    else:
        config = payload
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
            if not _apply_delta_event(path, config):
                failed.append(path)
        pause = read_corpus_pause(scope=scope)
        if pause is not None:
            # A config pause that lands during the pass retains the whole
            # dirty scope. A hard-refresh pause consumes it because its
            # required authoritative inventory covers every path.
            if not _pause_retains_corpus_work(pause):
                _release_replay_claims(scope)
                return QueueOutcome.DROP
            return QueueOutcome.DEFER
    apply_ms = (time.perf_counter() - t_apply) * 1000.0
    # The pass consumed the claims of every current path it applied; a claim
    # left for this scope belongs to a path the inventory no longer holds.
    _release_replay_claims(scope)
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


def _recover_native_scope(scope: str, sources):
    from daecore.daemon.maintenance.quiescence import background_mutation_unit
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
        if not _apply_native_memory_event(Path(scope), sources):
            return QueueOutcome.RETRY
    _append_reindex_event({
        'kind': 'native_watcher_recovered',
        'scope': scope,
        'recovery': 'native-source-reconciliation',
    })
    return QueueOutcome.APPLIED


def _drain_pending_events() -> None:
    """Force-flush both bounded domain queues.

    Test-only seam (re-exported via ``daecore.server``): production drains
    happen through the queue workers and ``_close_change_queues``.
    """
    with _state._change_queues_lock:
        queues = (
            _state._corpus_change_queue,
            _state._native_change_queue,
        )
    for queue in queues:
        if queue is not None:
            queue.drain_now()


def _enqueue_event(abs_path: str) -> None:
    """Route one filesystem event into a bounded domain-specific queue.

    A path the startup sweep claimed as replay work reaches the delta worker
    only through the corpus queue. Every other outcome here is terminal for
    that claim, so it is released at once rather than left to tag a later
    live edit of the same path.
    """
    if not _route_event(abs_path):
        _consume_replay_claim(abs_path)


def _route_event(abs_path: str) -> bool:
    """Enqueue one event; ``True`` only when the corpus queue accepted it."""
    config = _get_config()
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
    route = _matching_native_memory_source(config, path)
    if route is not None:
        try:
            from daecore.memory.native_import import (
                is_importable_native_memory_file,
                refresh_native_memory_source,
            )
            if is_importable_native_memory_file(route.kind, path):
                source_group = (refresh_native_memory_source(route),)
                native_queue = _native_change_queue(config)
                if native_queue is not None:
                    native_queue.enqueue(
                        str(path), scope=str(route.path), payload=source_group,
                    )
                return False
        except Exception:  # noqa: BLE001 - native routing is best-effort
            return False
    try:
        corpus_config = _config_for_event_path(path)
    except Exception:
        return False
    if corpus_config is None:
        return False
    scope = str(corpus_config.workspace_id or Path(corpus_config.repo_root).resolve())
    queue = _corpus_change_queue(config)
    if queue is None:
        return False
    _maybe_unblock_corpus_scope(queue, scope)
    with _state._change_queues_lock:
        blocked = scope in _state._corpus_blocked_identities
    if blocked:
        # The queue absorbs the event into the blocked scope's recovery
        # payload; the path itself never reaches the worker.
        queue.enqueue(str(path), scope=scope, payload=corpus_config)
        return False
    return bool(queue.enqueue(
        str(path), scope=scope, payload=corpus_config,
    ))


def _change_queue_snapshot() -> dict[str, object]:
    with _state._change_queues_lock:
        corpus = _state._corpus_change_queue
        native = _state._native_change_queue
    return {
        'corpus': corpus.snapshot() if corpus is not None else None,
        'native': native.snapshot() if native is not None else None,
    }


def watcher_health_snapshot() -> dict[str, object]:
    """Cheap JSON-ready watcher coverage, backlog, and durable pause state."""
    from dataclasses import asdict

    from daecore.server.watcher_state import read_corpus_pauses

    enabled, policy_error = _automatic_sync_state()
    # A quiet workspace has no next event to trigger the unblock probe, so a
    # blocked scope would outlive the very `daecore refresh` doctor tells the
    # operator to run. Health reads are the other regular pulse — probing
    # here makes the WARN -> refresh -> doctor flow self-healing.
    with _state._change_queues_lock:
        blocked_scopes = list(_state._corpus_blocked_identities)
        corpus_queue = _state._corpus_change_queue
    if corpus_queue is not None:
        for scope in blocked_scopes:
            _maybe_unblock_corpus_scope(corpus_queue, scope)
    pauses = read_corpus_pauses()
    # Only a wildcard pause is an installation-wide fact. Scoped pauses stop
    # one workspace's updates while every other workspace stays live, so they
    # must not flip the daemon-level state (nor mask a genuinely disabled or
    # never-started watcher); they surface through `pauses`/`paused_scopes`.
    wildcard_pause = next((item for item in pauses if item.scope == '*'), None)
    queues = _change_queue_snapshot()
    try:
        from daecore.config.application import inspect_config_application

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
    elif _state._watcher_started:
        corpus_state = 'active'
    elif _state._lifecycle_stopping.is_set():
        corpus_state = 'stopping'
    else:
        corpus_state = 'not_running'
    # Corpus and native-memory automation share the installation policy;
    # reporting 'not_running' for a deliberate disable would read as a fault.
    if policy_error is not None:
        native_state = 'policy_error'
    elif enabled is False:
        native_state = 'disabled'
    elif (
        _state._native_watcher_started
        and _state._native_watcher_watch_count
        < _state._native_watcher_requested_watch_count
    ):
        native_state = 'partial'
    elif _state._native_watcher_started:
        native_state = 'active'
    elif _state._lifecycle_stopping.is_set():
        native_state = 'stopping'
    else:
        native_state = 'not_running'
    return {
        'corpus': {
            'enabled': enabled,
            'state': corpus_state,
            'policy_error': policy_error,
            'watch_count': _state._watcher_watch_count,
            'requested_watch_count': _state._watcher_requested_watch_count,
            'pause': asdict(wildcard_pause) if wildcard_pause is not None else None,
            'pauses': [asdict(item) for item in pauses],
            'paused_scopes': len(pauses),
            **_queue_fields(queues['corpus']),
        },
        'native_memory': {
            'state': native_state,
            'watch_count': _state._native_watcher_watch_count,
            'requested_watch_count': _state._native_watcher_requested_watch_count,
            **_queue_fields(queues['native']),
        },
        'configuration': configuration,
    }


def _close_change_queues(*, drain: bool = False) -> None:
    with _state._change_queues_lock:
        corpus = _state._corpus_change_queue
        native = _state._native_change_queue
        _state._corpus_change_queue = None
        _state._native_change_queue = None
    for queue in (corpus, native):
        if queue is not None:
            queue.close(drain=drain)


def _consented_native_memory_routes(config: Config) -> list:
    """Read cheap event-routing descriptors from consent, without tree scans.

    Route descriptors are memoized behind the consent file's stat identity —
    they are consulted for every filesystem notification, while consent
    changes only on explicit grants. Only the descriptors are cached; the
    import path still refreshes the source immediately before use.
    """
    global _native_routes_memo
    try:
        from daecore.memory.native_import import consented_native_memory_routes
        from daecore.memory.native_import.consent import _consent_path

        del config
        identity = _stat_identity(_consent_path())
        if identity is not None:
            with _routing_memo_lock:
                memo = _native_routes_memo
                if memo is not None and memo[0] == identity:
                    return list(memo[1])
        routes = consented_native_memory_routes()
        if identity is not None:
            with _routing_memo_lock:
                _native_routes_memo = (identity, list(routes))
        return routes
    except Exception:  # noqa: BLE001 - native event routing is best-effort
        return []


def _matching_native_memory_source(config: Config, path: Path):
    for source in _consented_native_memory_routes(config):
        if _path_within_or_equal(path, source.path):
            return source
    return None


def _is_native_memory_event_path(config: Config, path: Path) -> bool:
    source = _matching_native_memory_source(config, path)
    if source is None:
        return False
    try:
        from daecore.memory.native_import import is_importable_native_memory_file
        return is_importable_native_memory_file(source.kind, path)
    except Exception:  # noqa: BLE001
        return False


def _is_corpus_event_candidate(path: Path) -> bool:
    """Cheap parser-surface filter before workspace, ignore, or index reads."""

    from daecore.parsers.auto import AUTO_PARSER_SUFFIXES

    return path.suffix.lower() in AUTO_PARSER_SUFFIXES


def _path_within_or_equal(path: str | Path, root: str | Path) -> bool:
    path_text = os.path.normcase(os.path.abspath(os.fspath(path)))
    root_text = os.path.normcase(os.path.abspath(os.fspath(root)))
    return path_text == root_text or path_text.startswith(root_text + os.sep)


def _make_watcher_handler():
    """Build a watchdog handler that filters and enqueues watched events.

    Declared source files and discovery-eligible document formats are matched
    against the owning workspace policy. Native-memory files are deliberately
    rejected here because their own observer has a different mutation owner.
    """
    from watchdog.events import FileSystemEventHandler

    class _Handler(FileSystemEventHandler):
        def _accept(self, path: str) -> bool:
            config = _get_config()
            candidate = Path(path)
            if _is_native_memory_event_path(config, candidate):
                return False
            if not _is_corpus_event_candidate(candidate):
                return False
            try:
                match_cfg = _config_for_event_path(candidate)
                if match_cfg is None:
                    return False
                return _corpus_event_route(match_cfg, candidate) is not None
            except Exception:  # noqa: BLE001
                return False

        def _accept_deleted(self, path: str) -> bool:
            config = _get_config()
            candidate = Path(path)
            if _is_native_memory_event_path(config, candidate):
                return False
            if not _is_corpus_event_candidate(candidate):
                return False
            try:
                match_cfg = _config_for_event_path(candidate)
                if match_cfg is not None:
                    route = _corpus_event_route(match_cfg, candidate)
                    if route is not None:
                        return True
                    if _corpus_event_is_ignored(match_cfg, candidate):
                        return False
            except Exception:  # noqa: BLE001
                pass
            return candidate.suffix.lower() in ADMISSION_ELIGIBLE_SUFFIXES

        def __init__(self) -> None:
            super().__init__()
            self._gate = _ModificationGate()

        def on_created(self, event):
            if event.is_directory or not self._accept(event.src_path):
                return
            self._gate.observable(Path(event.src_path))
            _enqueue_event(event.src_path)

        def on_modified(self, event):
            if event.is_directory or not self._accept(event.src_path):
                return
            if self._gate.observable(Path(event.src_path)):
                _enqueue_event(event.src_path)

        def on_deleted(self, event):
            if event.is_directory:
                self._gate.forget_tree(Path(event.src_path))
                return
            self._gate.forget(Path(event.src_path))
            if self._accept_deleted(event.src_path):
                _enqueue_event(event.src_path)

        def on_moved(self, event):
            if event.is_directory:
                self._gate.forget_tree(Path(event.src_path))
                return
            # Treat as DELETE(old) + CREATE(new). Net result: chunks for old
            # path go away; new path gets indexed if it matches.
            self._gate.forget(Path(event.src_path))
            if self._accept_deleted(event.src_path):
                _enqueue_event(event.src_path)
            if self._accept(event.dest_path):
                self._gate.observable(Path(event.dest_path))
                _enqueue_event(event.dest_path)

    return _Handler()


def _make_native_watcher_handler():
    """Build the native-memory-only filesystem event handler."""
    from watchdog.events import FileSystemEventHandler

    class _Handler(FileSystemEventHandler):
        def __init__(self) -> None:
            super().__init__()
            self._gate = _ModificationGate()

        def _accept(self, path: str) -> bool:
            return _is_native_memory_event_path(_get_config(), Path(path))

        def on_created(self, event):
            if event.is_directory or not self._accept(event.src_path):
                return
            self._gate.observable(Path(event.src_path))
            _enqueue_event(event.src_path)

        def on_modified(self, event):
            if event.is_directory or not self._accept(event.src_path):
                return
            if self._gate.observable(Path(event.src_path)):
                _enqueue_event(event.src_path)

        def on_deleted(self, event):
            if event.is_directory:
                self._gate.forget_tree(Path(event.src_path))
                return
            self._gate.forget(Path(event.src_path))
            if self._accept(event.src_path):
                _enqueue_event(event.src_path)

        def on_moved(self, event):
            if event.is_directory:
                self._gate.forget_tree(Path(event.src_path))
                return
            self._gate.forget(Path(event.src_path))
            if self._accept(event.src_path):
                _enqueue_event(event.src_path)
            if self._accept(event.dest_path):
                self._gate.observable(Path(event.dest_path))
                _enqueue_event(event.dest_path)

    return _Handler()


def _resolve_watch_specs(config: Config) -> list[tuple[Path, bool]]:
    """Resolve one recursive corpus watch root per registered workspace.

    Watching every declared or discovered source creates hundreds of watchdog
    emitter threads and thousands of Windows handles in larger installations.
    The event handler already applies the workspace's parser, source, and ignore
    policy, so one recursive workspace-root observer has the same admission
    boundary with bounded operating-system resources.
    """
    ws_map = _workspace_config_map()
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


def _resolve_native_watch_specs(config: Config) -> list[tuple[Path, bool]]:
    """Resolve consented native-memory roots for their separate observer."""
    from daecore.workspace.identity import root_key

    roots: dict[str, Path] = {}
    for source in _consented_native_memory_routes(config):
        try:
            root = Path(source.path).resolve()
        except OSError:
            continue
        if root.exists() and root.is_dir():
            roots.setdefault(root_key(root), root)
    return [(root, True) for root in roots.values()]


def _ensure_corpus_watch_coverage() -> None:
    """Extend corpus watching from the fully published routing view.

    Config reconciliation may finish before the file watcher starts, or may
    make a previously unavailable workspace routable while an observer is
    already running. In the first case the ordinary start path owns setup; in
    the second, schedule only roots not already covered. Calling this before
    publication would race live policy against the served generation, so the
    rebuild callbacks above are its only callers.
    """
    if _state._lifecycle_stopping.is_set():
        return
    if not _state._watcher_started:
        _start_file_watcher()
        return
    observer = _state._watcher_observer
    handler = _state._watcher_handler
    config = _state._watcher_root_config
    if observer is None or handler is None or config is None:
        return
    try:
        specs = _resolve_watch_specs(config)
    except Exception as exc:  # noqa: BLE001 - keep existing coverage alive
        print(
            'daecore live-reindex: refreshed watch coverage could not be '
            f'resolved ({exc})',
            file=sys.stderr,
        )
        return
    scheduled = _state._watcher_scheduled_paths
    if scheduled is None:
        scheduled = set()
        _state._watcher_scheduled_paths = scheduled
    for path, recursive in specs:
        key = str(path).replace('\\', '/').lower()
        if key in scheduled:
            continue
        try:
            observer.schedule(handler, str(path), recursive=recursive)
        except Exception as exc:  # noqa: BLE001 - one root cannot stop others
            print(
                f'daecore live-reindex: cannot watch {path} ({exc}); skipping',
                file=sys.stderr,
            )
        else:
            scheduled.add(key)
            _state._watcher_watch_count += 1


def _ensure_native_watch_coverage() -> None:
    """Reconcile native watches after consent changes without a restart."""
    if _state._lifecycle_stopping.is_set() or not _automatic_sync_enabled():
        return
    if not _state._native_watcher_started:
        try:
            config = _get_config()
        except Exception:  # noqa: BLE001 - the next lifecycle tick retries
            return
        _start_native_memory_watcher(config)
        return
    observer = _state._native_watcher_observer
    handler = _state._native_watcher_handler
    config = _state._native_watcher_root_config
    if observer is None or handler is None or config is None:
        return
    try:
        specs = _resolve_native_watch_specs(config)
    except Exception as exc:  # noqa: BLE001 - keep existing coverage alive
        _append_native_watcher_failed(str(exc))
        return
    from daecore.workspace.identity import root_key

    watches = _state._native_watcher_watches
    if watches is None:
        watches = {}
        _state._native_watcher_watches = watches
    _state._native_watcher_requested_watch_count = len(specs)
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
    _state._native_watcher_watch_count = len(desired & set(watches))


@dataclass(frozen=True)
class _StartupSweep:
    """One boot's synthetic change sweep across every watched workspace.

    ``claims`` maps each replayed path (normcase) to the corpus scope it is
    routed under. ``skipped`` counts workspaces whose index could not be read
    at all, so nothing replayed for them; ``degraded`` counts workspaces whose
    watermark or inventory could not be read, so only part of the sweep ran.
    """

    paths: tuple[Path, ...]
    workspace_count: int
    enumerated: int
    substages: dict[str, float]
    claims: dict[str, str] = field(default_factory=dict)
    skipped: int = 0
    degraded: int = 0


def _startup_changed_paths(config: Config) -> _StartupSweep:
    """Paths changed while offline across every watched corpus config.

    Global mode watches registered workspaces, not the daemon's inert global
    source list. The synthetic race-window sweep must use the same configs or
    it reports success while replaying none of those workspaces. One broken
    workspace stays local to that workspace; it must not suppress replay for
    the others, and it is counted rather than folded into a healthy-looking
    total. Substage costs sum across workspaces.
    """
    from daecore.retrieval.indexer import files_changed_since_indexed

    ws_map = _workspace_config_map()
    configs = list(ws_map.values()) if ws_map else [config]
    modified: dict[str, Path] = {}
    claims: dict[str, str] = {}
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
        scope = str(
            workspace_config.workspace_id or Path(workspace_config.repo_root).resolve(),
        )
        for path in report.paths:
            resolved = Path(path).resolve()
            key = os.path.normcase(str(resolved))
            modified[key] = resolved
            claims.setdefault(key, scope)
    return _StartupSweep(
        paths=tuple(sorted(
            modified.values(), key=lambda path: os.path.normcase(str(path)),
        )),
        workspace_count=len(configs),
        enumerated=enumerated,
        substages={stage: round(elapsed, 3) for stage, elapsed in substages.items()},
        claims=claims,
        skipped=skipped,
        degraded=degraded,
    )


@contextmanager
def _native_import_mutation_scope(_source, _item):
    """Wait cooperatively for one file-sized native import mutation unit."""
    from daecore.daemon.maintenance.quiescence import background_mutation_unit
    from daecore.sentinel.lifecycle import sentinel_state

    while not _state._lifecycle_stopping.is_set():
        with background_mutation_unit(
            "native-memory-sync",
            trace_routine_lifecycle=False,
        ) as admitted:
            if admitted:
                yield
                return
        if sentinel_state(scope='user') != 'enabled':
            raise RuntimeError('native memory synchronization stopped by lifecycle state')
        _state._lifecycle_stopping.wait(0.5)
    raise RuntimeError('native memory synchronization stopped with the daemon')


def _sync_native_memory_owned(config: Config, sources, *, startup: bool = True) -> bool:
    if not sources:
        return True
    t0 = time.perf_counter()
    try:
        from daecore.memory.native_import import import_native_memory_sources
        from daecore.server import _get_memory_store
        with _state._rebuild_lock:
            report = import_native_memory_sources(
                config,
                sources,
                store=_get_memory_store(),
                mutation_scope=_native_import_mutation_scope,
            )
    except Exception as e:  # noqa: BLE001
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


def _sync_native_memory_on_startup(config: Config, *, startup: bool = True) -> bool:
    """Synchronize native memory through file-sized admission checkpoints."""
    if not _automatic_sync_enabled():
        return False
    full_discovery_completed = False
    try:
        from daecore.memory.native_import import (
            consent_state,
            discover_native_memory_sources,
            refresh_consented_native_memory_sources,
            select_consented_native_memory_sources,
        )
        from daecore.sync.discovery import persist_native_discovery
        from daecore.workspace.registry import load_registry

        if startup:
            sources = refresh_consented_native_memory_sources()
        else:
            from daecore.daemon.maintenance.quiescence import (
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
                    existing_consent=consent,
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
    synchronized = _sync_native_memory_owned(config, sources, startup=startup)
    return synchronized and (startup or full_discovery_completed)


def _start_periodic_native_memory_sync(config: Config) -> None:
    """Start restart-stable daily full discovery in a background thread."""
    with _state._native_memory_sync_thread_started_lock:
        if _state._native_memory_sync_thread_started:
            return
        _state._native_memory_sync_thread_started = True

    threading.Thread(
        target=_run_periodic_native_memory_sync,
        args=(config,),
        name='daecore-native-memory-sync',
        daemon=True,
    ).start()


def _run_periodic_native_memory_sync(config: Config) -> None:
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
        if delay > 0:
            time.sleep(delay)
        if not _automatic_sync_enabled():
            return
        while True:
            try:
                completed = _sync_native_memory_on_startup(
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
            time.sleep(NATIVE_DISCOVERY_RETRY_SECONDS)


def _start_native_memory_sync() -> None:
    """Boot native-memory reconciliation: one startup pass, then a daily loop.

    Deliberately independent of the corpus file watcher. This previously ran at
    the tail of ``_start_file_watcher``, which put it behind that function's
    early returns — no ``watchdog`` package, no resolved corpus watch specs,
    automatic sync being off, or a failed ``Observer.start()`` each silently
    took native memory down with it. Mirrored native sources have nothing to do
    with corpus watching, so a corpus-side problem must not strand them.

    Idempotent and best-effort: never raises into boot.
    """
    if _state._lifecycle_stopping.is_set():
        return
    try:
        config = _get_config()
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
        _sync_native_memory_on_startup(config)
    except Exception as exc:  # noqa: BLE001
        print(
            f"daecore: native memory startup sync skipped ({exc})",
            file=sys.stderr,
        )
    try:
        _start_periodic_native_memory_sync(config)
        _start_native_memory_watcher(config)
    except Exception as exc:  # noqa: BLE001
        print(
            f"daecore: native memory sync boot skipped ({exc})",
            file=sys.stderr,
        )


def _start_native_memory_watcher(config: Config) -> None:
    """Start the consented native-memory observer independently of corpus watch."""
    if _state._lifecycle_stopping.is_set():
        return
    if not _automatic_sync_enabled():
        return
    with _state._native_watcher_started_lock:
        if _state._native_watcher_started:
            return
        specs = _resolve_native_watch_specs(config)
        _state._native_watcher_requested_watch_count = len(specs)
        if not specs:
            return
        try:
            from watchdog.observers import Observer
            _narrow_windows_notify_flags()
            observer = Observer()
            handler = _make_native_watcher_handler()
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
        try:
            observer.start()
        except Exception as exc:  # noqa: BLE001
            _append_native_watcher_failed(str(exc))
            return
        if _state._lifecycle_stopping.is_set():
            observer.stop()
            observer.join(timeout=2.0)
            return
        _state._native_watcher_observer = observer
        _state._native_watcher_handler = handler
        _state._native_watcher_watches = scheduled
        _state._native_watcher_root_config = config
        _state._native_watcher_started = True
        _state._native_watcher_watch_count = len(scheduled)
        _append_reindex_event({
            'kind': 'native_watcher_started',
            'pid': os.getpid(),
            'watch_count': len(scheduled),
            'requested_watch_count': len(specs),
        })
        threading.Thread(
            target=_native_watcher_supervisor,
            args=(observer,),
            name='daecore-native-watcher-supervisor',
            daemon=True,
        ).start()


def _start_file_watcher() -> None:
    """Boot the watchdog Observer. Idempotent.

    Returns quietly only when automatic synchronization is off. Every enabled
    attempt records either ``watcher_started`` or ``watcher_failed``.
    """
    if _state._lifecycle_stopping.is_set():
        return
    with _state._watcher_started_lock:
        if _state._watcher_started:
            return
        config = _get_config()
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
            specs = _resolve_watch_specs(config)
        except Exception as exc:  # noqa: BLE001 — record the enabled boot failure
            _append_watcher_failed(
                f'watch directories could not be resolved: {exc}'
            )
            return
        _state._watcher_requested_watch_count = len(specs)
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
            handler = _make_watcher_handler()
        except Exception as exc:  # noqa: BLE001 — record the enabled boot failure
            _append_watcher_failed(
                f'watcher could not be constructed: {exc}'
            )
            return
        scheduled_specs: list[tuple[Path, bool]] = []
        for path, recursive in specs:
            try:
                observer.schedule(handler, str(path), recursive=recursive)
            except Exception as e:  # noqa: BLE001 — one bad watch must not abort others
                print(
                    f"daecore live-reindex: cannot watch {path} ({e}); skipping",
                    file=sys.stderr,
                )
            else:
                scheduled_specs.append((path, recursive))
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
        try:
            observer.start()
        except Exception as e:  # noqa: BLE001 — every failed start is observable
            print(
                f"daecore live-reindex: Observer.start failed ({e}); "
                "live updates disabled this session",
                file=sys.stderr,
            )
            _append_watcher_failed(str(e))
            return

        if _state._lifecycle_stopping.is_set():
            observer.stop()
            observer.join(timeout=2.0)
            return

        _state._watcher_observer = observer
        _state._watcher_handler = handler
        _state._watcher_scheduled_paths = {
            str(path).replace("\\", "/").lower() for path, _r in scheduled_specs
        }
        _state._watcher_root_config = config
        _state._watcher_started = True
        _state._watcher_watch_count = len(scheduled_specs)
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

        # Synthetic change sweep: replay edits and deletions made while no
        # observer was registered, including the bounded daemon replacement
        # during `daecore update`. Enqueue -> debounce -> delta apply, exactly
        # like a live event; no manual refresh is needed for ordinary changes.
        # The sweep event records what each substage cost and how many paths
        # it replayed; every replayed delta is tagged so cold-start telemetry
        # can tell sweep work from live edits.
        try:
            sweep = _startup_changed_paths(config)
            # Published in one attribute assignment; the worker reads the
            # attribute afresh on every event, so it never sees a half-built
            # claim set.
            _state._startup_replay_pending = dict(sweep.claims)
            if sweep.paths:
                print(
                    f"daecore: replaying {len(sweep.paths)} edit(s) made between "
                    "warmup and watcher start",
                    file=sys.stderr,
                )
            t_enqueue = time.perf_counter()
            for path in sweep.paths:
                _enqueue_event(str(path))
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
        except Exception as e:  # noqa: BLE001
            print(f"daecore: synthetic mtime sweep skipped ({e})", file=sys.stderr)

        # Supervisor: detect Observer thread death and surface it. Daemon
        # thread polls is_alive() at a low cadence; on death, emits a
        # ``watcher_failed`` event (Console shows "live updates paused")
        # and clears state so a reload could restart the watcher.
        threading.Thread(
            target=_watcher_supervisor,
            args=(observer,),
            name='daecore-watcher-supervisor',
            daemon=True,
        ).start()


def _watcher_supervisor(observer) -> None:
    """Detect watchdog Observer death and surface via SSE-bound event log."""
    while True:
        try:
            if not observer.is_alive():
                break
        except Exception:  # noqa: BLE001
            break
        time.sleep(5.0)
    if _state._lifecycle_stopping.is_set():
        return
    print(
        "daecore: live reindex watcher died; live updates paused. "
        "Restart daecore-mcp to resume.",
        file=sys.stderr,
    )
    _append_watcher_failed('observer thread terminated')
    with _state._watcher_started_lock:
        _state._watcher_started = False
        _state._watcher_observer = None
        _state._watcher_watch_count = 0


def _native_watcher_supervisor(observer) -> None:
    """Surface unexpected termination of the native-memory observer."""
    while True:
        try:
            if not observer.is_alive():
                break
        except Exception:  # noqa: BLE001
            break
        time.sleep(5.0)
    if _state._lifecycle_stopping.is_set():
        return
    _append_native_watcher_failed('observer thread terminated')
    with _state._native_watcher_started_lock:
        _state._native_watcher_started = False
        _state._native_watcher_observer = None
        _state._native_watcher_handler = None
        _state._native_watcher_watches = None
        _state._native_watcher_root_config = None
        _state._native_watcher_watch_count = 0


def _stop_file_watchers() -> None:
    """Fence startup, stop both observers, and close bounded queues."""
    _state._lifecycle_stopping.set()
    with _state._watcher_started_lock:
        corpus = _state._watcher_observer
        _state._watcher_observer = None
        _state._watcher_started = False
        _state._watcher_watch_count = 0
    with _state._native_watcher_started_lock:
        native = _state._native_watcher_observer
        _state._native_watcher_observer = None
        _state._native_watcher_handler = None
        _state._native_watcher_watches = None
        _state._native_watcher_root_config = None
        _state._native_watcher_started = False
        _state._native_watcher_watch_count = 0
    for observer in (corpus, native):
        if observer is None:
            continue
        try:
            observer.stop()
        except Exception:  # noqa: BLE001 - shutdown continues for other services
            pass
        try:
            observer.join(timeout=2.0)
        except Exception:  # noqa: BLE001 - process shutdown remains best-effort
            pass
    _close_change_queues(drain=True)
