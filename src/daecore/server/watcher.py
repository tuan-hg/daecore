"""File-system event pipeline for live index updates.

Watchdog monitors the source directories defined in daecore.toml. Each
file-system event is normalised, debounced, and applied to the SQLite index
via ``delta_update_for_file``. Events are emitted to a JSONL log for downstream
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
from pathlib import Path

from daecore import envconf
from daecore.config import Config
from daecore.document_formats import ADMISSION_ELIGIBLE_SUFFIXES
from daecore.filesystem_walk import logical_relative_path
from daecore.observability import query_log
from daecore.observability.semconv import validate_event_record
from daecore.retrieval.watch_specs import derive_watch_specs
from daecore.server import _state
from daecore.server import cache as server_cache
from daecore.server.lifecycle import _get_config

NATIVE_MEMORY_PERIODIC_SYNC_INTERVAL_SECONDS = 24 * 60 * 60


def _append_watcher_failed(error: str) -> None:
    """Record that this process's watcher boot did not produce a live watcher."""
    _append_reindex_event({
        'kind': 'watcher_failed',
        'inserted': 0, 'deleted': 0, 'unchanged': 0, 'chunk_count': 0,
        'error': error,
        'pid': os.getpid(),
    })


def _append_reindex_event(event: dict) -> None:
    """Append one event line to reindex_events.jsonl. Best-effort.

    Schema (v1):
        {
          "ts": "<ISO8601 UTC>",
          "kind": "created" | "modified" | "deleted" | "no_match"
                | "no_chunks" | "native_memory_sync" | "watcher_failed" | "error",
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
    import fnmatch as _fnmatch
    return any(_fnmatch.fnmatchcase(rel_posix_path, g) for g in exclude_globs)


def _workspace_config_map() -> dict[str, Config] | None:
    """Cached ``{workspace_id: Config}`` for the global watcher, or None.

    In global multi-workspace mode each registered workspace's indexing Config
    is resolved ONCE (repo ``daecore.toml`` or autodetect) and pinned to the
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
    resolved: dict[str, Config] = {}
    if reg is not None:
        for entry in reg.workspaces:
            cfg = _resolve_workspace_config(
                entry, embedder_model=daemon_cfg.embedder_model,
                manifest_index_path=daemon_cfg.index_path,
            )
            if cfg is None:
                continue
            # Pin to the SHARED global index (the per-workspace resolve returns
            # the repo-local index_path); is_global stays True so the delta
            # reads config.workspace_id and the shared rows.
            resolved[entry.workspace_id] = _replace(
                cfg, index_path=daemon_cfg.index_path, is_global=True,
            )
    with _state._singleton_lock:
        _state._watcher_workspace_configs = resolved
    return resolved


def _config_for_event_path(abs_path: Path) -> Config | None:
    """Resolve the indexing Config for a watched file event.

    Looks up the registered workspace CONTAINING the file (longest-root-wins)
    in the cached workspace-config map. Returns None when no registered workspace
    owns the path (an un-absorbed edit is not indexed) so the caller can skip
    rather than misattribute the edit to daecore's own corpus.
    """
    ws_map = _workspace_config_map()
    from daecore.workspace.registry import load_registry
    reg = load_registry()
    entry = reg.workspace_for_path(abs_path)
    if entry is None:
        return None
    return ws_map.get(entry.workspace_id)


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


def _corpus_event_route(config: Config, abs_path: Path) -> str | None:
    """Choose declared or discovery ownership for one filesystem event."""

    from daecore.retrieval.indexer import _matching_source, normalize_source_path

    try:
        rel_path = normalize_source_path(abs_path, Path(config.repo_root))
    except (OSError, ValueError):
        return None
    if rel_path == ".daecoreignore":
        return "refresh-required"

    from daecore import admission

    try:
        ignore_rules = admission.load_ignore_rules(Path(config.repo_root))
    except (admission.InvalidIgnoreFileError, admission.UnreadableIgnoreFileError):
        return "refresh-required"
    if ignore_rules and admission._is_ignored(rel_path, ignore_rules):
        return None

    if abs_path.is_file():
        match = _matching_source(config, abs_path)
        if match is not None:
            source, _source_path = match
            return "discovered" if source.origin == "discovered" else "declared"
    if _report_discovery_owns_path(config, rel_path):
        return "discovered"
    stored_route = _stored_corpus_route(config, rel_path)
    if stored_route is not None:
        return stored_route
    if getattr(config, "admission_report", None) is None or not abs_path.is_file():
        return None

    from daecore.auto_init.walker import consider_discovery_file

    candidate, _exclusion = consider_discovery_file(
        Path(config.repo_root), abs_path
    )
    return "discovered" if candidate is not None else None


def _corpus_event_is_ignored(config: Config, abs_path: Path) -> bool:
    """Distinguish an ignored deleted path from the legacy delete fallback."""

    from daecore import admission

    try:
        rel_path = logical_relative_path(abs_path, config.repo_root)
        ignore_rules = admission.load_ignore_rules(Path(config.repo_root))
    except (
        OSError,
        ValueError,
        admission.InvalidIgnoreFileError,
        admission.UnreadableIgnoreFileError,
    ):
        return False
    return bool(ignore_rules and admission._is_ignored(rel_path, ignore_rules))


def _apply_delta_event(abs_path: Path) -> None:
    """Worker entry: normalize, delta, log, invalidate caches.

    Runs on the debounce-drain thread. Acquires ``_rebuild_lock`` so
    background-rebuild + swap cannot interleave with the per-file write.
    """
    from daecore.retrieval.indexer import (
        delta_update_discovered_file,
        delta_update_for_file,
    )
    # Resolve the OWNING workspace's config — carries the right repo_root,
    # sources, and workspace_id so the delta is scoped to that workspace's rows
    # in the shared index. None means no registered workspace owns this path -> skip.
    # Guarded symmetrically with `_Handler._accept`: load_registry() fails LOUD on
    # an unreadable/legacy registry, and this runs on the unsupervised drain
    # thread AFTER the pending buffer is cleared -- an uncaught raise would kill
    # the drain thread and silently drop the debounced edits. Skip the event.
    try:
        config = _config_for_event_path(abs_path)
    except Exception as e:  # noqa: BLE001 — never crash the watcher drain thread
        print(
            f"daecore live-reindex: skipped {abs_path} "
            f"(workspace resolution failed: {e})",
            file=sys.stderr,
        )
        return
    if config is None:
        return
    t0 = time.perf_counter()
    if envconf.get('DAECORE_LIVE_REINDEX_DEBUG'):
        print(f"  APPLY: {abs_path}", file=sys.stderr)

    try:
        rel_posix = logical_relative_path(abs_path, config.repo_root)
    except (OSError, ValueError):
        return  # outside repo
    route = _corpus_event_route(config, abs_path)
    if route is None and _corpus_event_is_ignored(config, abs_path):
        return
    if abs_path.is_file() and route is None:
        return
    if route == "refresh-required":
        message = (
            "workspace ignore policy changed or could not be read; "
            "run `daecore refresh` to reconcile the complete workspace"
        )
        print(f"daecore live-reindex: {message}", file=sys.stderr)
        _append_reindex_event({
            'kind': 'error', 'source_path': rel_posix,
            'inserted': 0, 'deleted': 0, 'unchanged': 0, 'chunk_count': 0,
            'error': message,
        })
        return

    try:
        with _state._rebuild_lock:
            if route == "discovered":
                result, config = delta_update_discovered_file(config, abs_path)
                workspace_id = str(config.workspace_id or "")
                if workspace_id:
                    with _state._singleton_lock:
                        if _state._watcher_workspace_configs is not None:
                            _state._watcher_workspace_configs[workspace_id] = config
            else:
                result = delta_update_for_file(config, abs_path)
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
        return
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
        # Lazy import to avoid circular dependency and to preserve monkeypatch
        # interception: callers patch _cache_clear on server.__init__, which
        # delegates here. Importing at call-time means the patch is visible.
        from daecore.server import _cache_clear  # noqa: PLC0415
        with _state._singleton_lock:
            _cache_clear()
            server_cache.mark_index_refreshed(config.index_path)
            if _state._searcher is not None:
                _state._searcher.invalidate_caches()

    _append_reindex_event({
        'kind': result['action'],
        'source_path': result['source_path'],
        'inserted': result['inserted'],
        'deleted': result['deleted'],
        'unchanged': result['unchanged'],
        'chunk_count': result['chunk_count'],
        'inserted_ids': result.get('inserted_ids', []),
        'deleted_ids': result.get('deleted_ids', []),
        'duration_ms': duration_ms,
    })


def _apply_native_memory_event(abs_path: Path, source) -> None:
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
        positive_paths = (
            (abs_path,)
            if source.readable and not abs_path.exists()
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
                [source],
                store=_get_memory_store(),
                reconciliation=reconciliation,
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
        return

    if report.changed_records:
        from daecore.server import _cache_clear  # noqa: PLC0415
        with _state._singleton_lock:
            _cache_clear()

    duration_ms = int((time.perf_counter() - t0) * 1000)
    _append_reindex_event(_native_sync_event(report, str(abs_path), duration_ms))


def _native_sync_event(report, source_path: str, duration_ms: int) -> dict:
    """One native_memory_sync event, shaped to the reindex_events schema.

    The import report counts flagged/unavailable records (ints); the event
    schema declares those fields BOOL. Passing the counts through made the
    validator drop EVERY native sync event silently — the whole stream, since
    even 0 is not a bool. The signal the event carries is "did this sync admit
    flagged/unscanned records"; the counts live on the records themselves and
    surface through doctor.
    """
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
        'scanner_flagged': bool(report.scanner_flagged),
        'scanner_unavailable': bool(report.scanner_unavailable),
        'errors': list(report.errors),
    }


def _apply_watched_event(abs_path: Path) -> None:
    """Dispatch one debounced file event to corpus reindex or native sync."""
    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    with background_mutation_unit("live-reindex-watcher") as admitted:
        if not admitted:
            return
        config = _get_config()
        route = _matching_native_memory_source(config, abs_path)
        if route is not None:
            try:
                from daecore.memory.native_import import (
                    is_importable_native_memory_file,
                    refresh_native_memory_source,
                )
            except Exception:  # noqa: BLE001 - native routing is best-effort
                return
            if is_importable_native_memory_file(route.kind, abs_path):
                # Refresh only the matched consent unit after debounce. The
                # hot event filter remains ledger-only, while creates and
                # deletions still import an up-to-date file population.
                source = refresh_native_memory_source(route)
                _apply_native_memory_event(abs_path, source)
                return
        _apply_delta_event(abs_path)


def _drain_pending_events() -> None:
    """Drain ALL pending paths now, applying each. Shutdown + test helper.

    Unlike the per-path quiet-window timers, this forces an immediate flush of
    everything outstanding (e.g. at watcher shutdown). Snapshot the pending
    paths under the lock, cancel and clear every live per-path timer, then
    apply each path OUTSIDE the lock (``_apply_watched_event`` does I/O and
    acquires ``_rebuild_lock``).
    """
    with _state._pending_events_lock:
        snapshot = list(_state._pending_events)
        for timer in _state._pending_timers.values():
            timer.cancel()
        _state._pending_timers.clear()
        _state._pending_events.clear()
    for abs_path_str in snapshot:
        _apply_watched_event(Path(abs_path_str))


def _drain_one_path(abs_path: str) -> None:
    """Apply the single ``abs_path`` whose quiet-window timer just fired.

    Pop the path from BOTH pending dicts under the lock, then apply it OUTSIDE
    the lock (``_apply_watched_event`` does I/O + acquires ``_rebuild_lock``).
    """
    with _state._pending_events_lock:
        _state._pending_events.pop(abs_path, None)
        _state._pending_timers.pop(abs_path, None)
    _apply_watched_event(Path(abs_path))


def _enqueue_event(abs_path: str) -> None:
    """Per-file trailing debounce; (re)schedule ``abs_path``'s quiet-window timer.

    The file re-indexes ``quiet_window`` after its LAST edit (so a doc under
    active editing gets a settle period), but no later than ``max_wait`` after
    its FIRST pending edit (the continuous-edit cap bounds staleness). Each
    path owns its own timer, so a file being hammered with edits never starves
    indexing of quiet files — only its own timer keeps sliding.
    """
    cfg = _get_config()
    quiet_s = max(0.05, cfg.live_reindex.quiet_window_ms / 1000)
    max_wait_s = max(quiet_s, cfg.live_reindex.max_wait_ms / 1000)
    now = time.monotonic()
    with _state._pending_events_lock:
        first_seen = _state._pending_events.setdefault(abs_path, now)
        existing = _state._pending_timers.get(abs_path)
        if existing is not None:
            existing.cancel()
            _state._pending_timers.pop(abs_path, None)
        # Quiet window slides on each edit; max-wait clamps the deadline so a
        # continuously-touched file still drains once first_seen + max_wait
        # passes (delay floors at 0 when the cap is already exceeded).
        deadline = min(now + quiet_s, first_seen + max_wait_s)
        delay = max(0.0, deadline - now)
        timer = threading.Timer(delay, _drain_one_path, args=(abs_path,))
        timer.daemon = True
        _state._pending_timers[abs_path] = timer
        timer.start()


def _consented_native_memory_sources(config: Config) -> list:
    try:
        from daecore.memory.native_import import (
            consented_native_memory_sources,
        )
        # Installation-global: the daemon reconciles every consented native
        # source, not just those under the repo it was started from.
        del config
        return consented_native_memory_sources()
    except Exception:  # noqa: BLE001 - native sync is best-effort
        return []


def _consented_native_memory_routes(config: Config) -> list:
    """Read cheap event-routing descriptors from consent, without tree scans."""
    try:
        from daecore.memory.native_import import consented_native_memory_routes

        del config
        return consented_native_memory_routes()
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

    if path.name == ".daecoreignore":
        return True
    from daecore.parsers.auto import AUTO_PARSER_SUFFIXES

    return path.suffix.lower() in AUTO_PARSER_SUFFIXES


def _path_within_or_equal(path: str | Path, root: str | Path) -> bool:
    path_text = os.path.normcase(os.path.abspath(os.fspath(path)))
    root_text = os.path.normcase(os.path.abspath(os.fspath(root)))
    return path_text == root_text or path_text.startswith(root_text + os.sep)


def _make_watcher_handler():
    """Build a watchdog handler that filters and enqueues watched events.

    Declared source files and discovery-eligible document formats are matched
    against the owning workspace policy.
    Consented native Claude/Codex memory files are matched by source directory
    plus known native filename.
    """
    from watchdog.events import FileSystemEventHandler

    class _Handler(FileSystemEventHandler):
        def _accept(self, path: str) -> bool:
            config = _get_config()
            candidate = Path(path)
            if _is_native_memory_event_path(config, candidate):
                return True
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
                return True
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

        def _handle(self, src_path: str) -> None:
            if not self._accept(src_path):
                return
            _enqueue_event(src_path)

        def on_created(self, event):
            if not event.is_directory:
                self._handle(event.src_path)

        def on_modified(self, event):
            if not event.is_directory:
                self._handle(event.src_path)

        def on_deleted(self, event):
            if event.is_directory:
                return
            if self._accept_deleted(event.src_path):
                _enqueue_event(event.src_path)

        def on_moved(self, event):
            if event.is_directory:
                return
            # Treat as DELETE(old) + CREATE(new). Net result: chunks for old
            # path go away; new path gets indexed if it matches.
            if self._accept_deleted(event.src_path):
                _enqueue_event(event.src_path)
            self._handle(event.dest_path)

    return _Handler()


def _resolve_watch_specs(config: Config) -> list[tuple[Path, bool]]:
    """Resolve the concrete (abs_dir, recursive) watch targets for this daemon.

    Impure shell around the shared, pure ``derive_watch_specs``:
      1. Collect the configs to derive from. In global multi-workspace mode the
         daemon config is daecore's OWN config (repo_root=~/.daecore), so
         iterating only its sources would watch nothing in the absorbed
         workspaces. Expand to EVERY registered workspace's config (each with its
         own repo_root). With ZERO absorbed workspaces ws_map is empty -> fall
         back to the daemon config's own (inert global default) sources.
      2. Derive source-backed targets via the SHARED derivation, so the watcher
         and the build can never disagree about which dirs back a source.
      3. Append consented native-memory source roots (watcher-only concern).
      4. Fold duplicates (recursive wins) and drop targets absent on disk.
    """
    ws_map = _workspace_config_map()
    configs = list(ws_map.values()) if ws_map else [config]
    specs: list[tuple[Path, bool]] = list(derive_watch_specs(configs))
    if config.live_reindex.enabled:
        for source in _consented_native_memory_routes(config):
            try:
                specs.append((Path(source.path).resolve(), True))
            except OSError:
                continue
    by_dir: dict[Path, bool] = {}
    for d, r in specs:
        by_dir[d] = by_dir.get(d, False) or r
    return [(d, r) for d, r in by_dir.items() if d.exists()]


def _startup_modified_files(config: Config) -> list[Path]:
    """Files changed during boot across every corpus config being watched.

    Global mode watches registered workspaces, not the daemon's inert global
    source list. The synthetic race-window sweep must use the same configs or
    it reports success while replaying none of those workspaces. One broken
    workspace stays local to that workspace; it must not suppress replay for
    the others.
    """
    from daecore.retrieval.indexer import files_modified_since_indexed

    ws_map = _workspace_config_map()
    configs = list(ws_map.values()) if ws_map else [config]
    modified: dict[str, Path] = {}
    for workspace_config in configs:
        try:
            paths = files_modified_since_indexed(workspace_config)
        except Exception as exc:  # noqa: BLE001 — boot replay is best-effort per workspace
            print(
                'daecore: synthetic mtime sweep skipped one workspace '
                f'({exc})',
                file=sys.stderr,
            )
            continue
        for path in paths:
            resolved = Path(path).resolve()
            modified[os.path.normcase(str(resolved))] = resolved
    return sorted(modified.values(), key=lambda path: os.path.normcase(str(path)))


def _sync_native_memory_owned(config: Config, *, startup: bool = True) -> None:
    sources = _consented_native_memory_sources(config)
    if not sources:
        return
    t0 = time.perf_counter()
    try:
        from daecore.memory.native_import import import_native_memory_sources
        from daecore.server import _get_memory_store
        with _state._rebuild_lock:
            report = import_native_memory_sources(
                config, sources, store=_get_memory_store(),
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
        return
    if report.changed_records:
        from daecore.server import _cache_clear  # noqa: PLC0415
        with _state._singleton_lock:
            _cache_clear()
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


def _sync_native_memory_on_startup(config: Config, *, startup: bool = True) -> None:
    """Synchronize native memory as one maintenance-visible mutation unit."""
    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    with background_mutation_unit("native-memory-sync") as admitted:
        if not admitted:
            return
        _sync_native_memory_owned(config, startup=startup)


def _start_periodic_native_memory_sync(config: Config) -> None:
    """Start the daily native-memory reconciliation loop."""
    with _state._native_memory_sync_thread_started_lock:
        if _state._native_memory_sync_thread_started:
            return
        _state._native_memory_sync_thread_started = True

    def _loop() -> None:
        while True:
            time.sleep(NATIVE_MEMORY_PERIODIC_SYNC_INTERVAL_SECONDS)
            try:
                _sync_native_memory_on_startup(config, startup=False)
            except Exception as e:  # noqa: BLE001 - background loop is best-effort
                print(
                    f"daecore: periodic native memory sync skipped ({e})",
                    file=sys.stderr,
                )

    threading.Thread(
        target=_loop,
        name='daecore-native-memory-sync',
        daemon=True,
    ).start()


def _start_native_memory_sync() -> None:
    """Boot native-memory reconciliation: one startup pass, then a daily loop.

    Deliberately independent of the corpus file watcher. This previously ran at
    the tail of ``_start_file_watcher``, which put it behind that function's
    early returns — no ``watchdog`` package, no resolved corpus watch specs, a
    disabled ``[live_reindex]``, or a failed ``Observer.start()`` each silently
    took native memory down with it. Mirrored native sources have nothing to do
    with corpus watching, so a corpus-side problem must not strand them.

    Idempotent and best-effort: never raises into boot.
    """
    try:
        config = _get_config()
        _sync_native_memory_on_startup(config)
        _start_periodic_native_memory_sync(config)
    except Exception as exc:  # noqa: BLE001 — native sync must not fail boot
        print(
            f"daecore: native memory sync boot skipped ({exc})",
            file=sys.stderr,
        )


def _start_file_watcher() -> None:
    """Boot the watchdog Observer. Idempotent.

    Returns quietly only when ``[live_reindex].enabled = false``. Every enabled
    attempt records either ``watcher_started`` or ``watcher_failed``.
    """
    with _state._watcher_started_lock:
        if _state._watcher_started:
            return
        config = _get_config()
        if not config.live_reindex.enabled:
            return
        # Every enabled boot attempt records an outcome. These paths used to
        # return silently, so a PREVIOUS boot's `watcher_started` stayed the
        # last lifecycle event and answered for a watcher that no longer
        # exists — the check reported healthy while nothing was watching.
        try:
            from watchdog.observers import Observer
        except Exception as exc:  # noqa: BLE001 — a broken import is a boot outcome
            print(
                "daecore: live reindex requested but the active runtime is "
                "unable to load its `watchdog` dependency. Repair it with "
                "`daecore update --full`. "
                "Falling back to manual `refresh_archive` until then.",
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
        if not specs:
            print(
                "daecore: live reindex enabled but no source dirs resolved; "
                "skipping watcher.",
                file=sys.stderr,
            )
            _append_watcher_failed('no source directories resolved to watch')
            return

        try:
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

        _state._watcher_observer = observer
        _state._watcher_started = True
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
            f"daecore: live reindex active (quiet={config.live_reindex.quiet_window_ms}ms "
            f"max-wait={config.live_reindex.max_wait_ms}ms, "
            f"watching: {watch_summary})",
            file=sys.stderr,
        )

        # Synthetic mtime sweep: replay any source-file edits made between
        # warmup completion and Observer.start() as if watchdog had reported
        # them. Without this, an edit landing in that ~ms window is silently
        # lost (the file system event fired before the handler was registered).
        # Enqueue -> debounce -> delta apply, exactly like a live event.
        try:
            stale_files = _startup_modified_files(config)
            if stale_files:
                print(
                    f"daecore: replaying {len(stale_files)} edit(s) made between "
                    "warmup and watcher start",
                    file=sys.stderr,
                )
                for p in stale_files:
                    _enqueue_event(str(p))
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
    print(
        "daecore: live reindex watcher died; live updates paused. "
        "Restart daecore-mcp to resume.",
        file=sys.stderr,
    )
    _append_watcher_failed('observer thread terminated')
    with _state._watcher_started_lock:
        _state._watcher_started = False
        _state._watcher_observer = None
