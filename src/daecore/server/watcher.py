"""File-system event pipeline for live index updates.

Watchdog monitors the source directories defined in daecore.toml. Each
file-system event is normalised, debounced, and applied to the SQLite index
via ``delta_update_for_file``. Events are emitted to a JSONL log for downstream
consumers.

Lifecycle: started after warmup by ``_start_file_watcher``. Daemon threads;
die with the process. Auto-restart on crash is handled by ``_watcher_supervisor``,
which polls the Observer's liveness and emits ``watcher_failed`` if it dies.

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
from daecore.observability import query_log
from daecore.observability.semconv import validate_event_record
from daecore.server import _state
from daecore.server import cache as server_cache
from daecore.server.lifecycle import _get_config

NATIVE_MEMORY_PERIODIC_SYNC_INTERVAL_SECONDS = 24 * 60 * 60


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


def _apply_delta_event(abs_path: Path) -> None:
    """Worker entry: normalize, delta, log, invalidate caches.

    Runs on the debounce-drain thread. Acquires ``_rebuild_lock`` so
    background-rebuild + swap cannot interleave with the per-file write.
    """
    from daecore.retrieval.indexer import delta_update_for_file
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

    # Pre-filter: source path must not be in any matching source's
    # ``exclude_globs``. Watchdog can fire events for paths that normalise
    # into a source dir but are explicitly excluded (drafts/, build artifacts).
    try:
        rel_posix = str(Path(abs_path).resolve().relative_to(config.repo_root.resolve()).as_posix())
    except ValueError:
        return  # outside repo
    for source in config.sources:
        if _is_excluded_by_globs(rel_posix, source.exclude_globs):
            return

    try:
        with _state._rebuild_lock:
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
    # or removed — clear it. Bump the server_cache mtime watermark so the
    # next mtime probe doesn't immediately re-clear what was just stored.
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
        from daecore.storage.index_generations import resolve_index_path  # noqa: PLC0415
        with _state._singleton_lock:
            _cache_clear()
            try:
                # Resolve the pointer: a raw getmtime on the retired bare
                # index.db raises, and the except below then poisons the cache
                # watermark to +inf — permanently disabling mtime-based
                # staleness invalidation for the rest of the daemon's life.
                server_cache.set_index_mtime(
                    os.path.getmtime(str(resolve_index_path(config.index_path)))
                )
            except OSError:
                server_cache.set_index_mtime(float('inf'))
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
        from daecore.memory.native_import import import_native_memory_sources
        from daecore.server import _get_memory_store
        with _state._rebuild_lock:
            report = import_native_memory_sources(
                config, [source], store=_get_memory_store(),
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
    _append_reindex_event({
        'kind': 'native_memory_sync',
        'source_path': str(abs_path),
        'inserted': report.records_imported,
        'updated': report.records_updated,
        'deleted': report.records_archived + report.records_pruned,
        'archived': report.records_archived,
        'pruned': report.records_pruned,
        'unchanged': report.skipped_unchanged,
        'chunk_count': report.records_imported + report.records_updated,
        'duration_ms': duration_ms,
        'scanner_flagged': report.scanner_flagged,
        'scanner_unavailable': report.scanner_unavailable,
        'errors': list(report.errors),
    })


def _apply_watched_event(abs_path: Path) -> None:
    """Dispatch one debounced file event to corpus reindex or native sync."""
    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    with background_mutation_unit("live-reindex-watcher") as admitted:
        if not admitted:
            return
        config = _get_config()
        source = _matching_native_memory_source(config, abs_path)
        if source is not None and _is_native_memory_event_path(config, abs_path):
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
            consent_state,
            discover_native_memory_sources,
            has_consent,
        )
        state = consent_state()
        return [
            source for source in discover_native_memory_sources(
                project_root=config.repo_root,
                include_empty=True,
            )
            if has_consent(source, state)
        ]
    except Exception:  # noqa: BLE001 - native sync is best-effort
        return []


def _matching_native_memory_source(config: Config, path: Path):
    for source in _consented_native_memory_sources(config):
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


def _path_within_or_equal(path: str | Path, root: str | Path) -> bool:
    path_text = os.path.normcase(os.path.abspath(os.fspath(path)))
    root_text = os.path.normcase(os.path.abspath(os.fspath(root)))
    return path_text == root_text or path_text.startswith(root_text + os.sep)


def _make_watcher_handler():
    """Build a watchdog handler that filters and enqueues watched events.

    Corpus source files are markdown-only and matched against ``[[sources]]``.
    Consented native Claude/Codex memory files are matched by source directory
    plus known native filename.
    """
    from watchdog.events import FileSystemEventHandler

    class _Handler(FileSystemEventHandler):
        def _accept(self, path: str) -> bool:
            config = _get_config()
            if _is_native_memory_event_path(config, Path(path)):
                return True
            if not path.lower().endswith('.md'):
                return False
            # Match check: only enqueue if a [[sources]] block covers the file.
            # Cheap (O(sources)); avoids burning the worker thread on noise. The
            # owning workspace's config (resolved by containment) supplies the
            # right sources + repo_root. A path no registered workspace owns
            # resolves to None -> skip.
            try:
                from daecore.retrieval.indexer import _matching_source
                match_cfg = _config_for_event_path(Path(path))
                if match_cfg is None:
                    return False
                return _matching_source(match_cfg, Path(path)) is not None
            except Exception:  # noqa: BLE001
                return False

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
            # File-deletion accepts native paths and markdown paths even when
            # the deleted file can no longer be matched by the indexer.
            config = _get_config()
            if (
                _is_native_memory_event_path(config, Path(event.src_path))
                or event.src_path.lower().endswith('.md')
            ):
                _enqueue_event(event.src_path)

        def on_moved(self, event):
            if event.is_directory:
                return
            # Treat as DELETE(old) + CREATE(new). Net result: chunks for old
            # path go away; new path gets indexed if it matches.
            config = _get_config()
            if (
                _is_native_memory_event_path(config, Path(event.src_path))
                or event.src_path.lower().endswith('.md')
            ):
                _enqueue_event(event.src_path)
            if event.dest_path.lower().endswith('.md'):
                self._handle(event.dest_path)

    return _Handler()


def _resolve_watch_specs(config: Config) -> list[tuple[Path, bool]]:
    """Map [[sources]] config into (abs_dir, recursive) watch targets.

    Heuristic:
      - ``path`` pointing at a file: watch its parent, non-recursive.
      - ``path`` pointing at a dir: watch it with the source's ``recursive``.
      - ``path_glob``: take the literal prefix before the first wildcard
        char as the watch base; recursive if the glob contains ``**``.

    Duplicates are folded; recursive wins over non-recursive for the
    same directory.
    """
    specs: list[tuple[Path, bool]] = []
    # In global multi-workspace mode the daemon config is daecore's OWN config
    # (repo_root=~/.daecore), so iterating only its sources would watch nothing
    # in the absorbed workspaces. Expand to EVERY registered workspace's sources
    # (each resolved against its own repo_root) so a live edit anywhere reaches
    # the delta path. With ZERO absorbed workspaces ws_map is empty -> fall back
    # to the daemon config's own (inert global default) sources; harmless and
    # keeps the spec-derivation logic unit-testable.
    ws_map = _workspace_config_map()
    configs = list(ws_map.values()) if ws_map else [config]
    for cfg in configs:
        for source in cfg.sources:
            if source.path:
                p = (cfg.repo_root / source.path).resolve()
                if p.is_file():
                    specs.append((p.parent, False))
                elif p.is_dir():
                    specs.append((p, bool(source.recursive)))
            if source.path_glob:
                wild = next(
                    (i for i, ch in enumerate(source.path_glob) if ch in '*?['),
                    len(source.path_glob),
                )
                prefix = source.path_glob[:wild].rstrip('/')
                base = (
                    (cfg.repo_root / prefix).resolve()
                    if prefix else cfg.repo_root.resolve()
                )
                recursive = '**' in source.path_glob or bool(source.recursive)
                specs.append((base, recursive))
    if config.live_reindex.enabled:
        for source in _consented_native_memory_sources(config):
            try:
                specs.append((Path(source.path).resolve(), True))
            except OSError:
                continue
    by_dir: dict[Path, bool] = {}
    for d, r in specs:
        by_dir[d] = by_dir.get(d, False) or r
    return [(d, r) for d, r in by_dir.items() if d.exists()]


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
    event = {
        'kind': 'native_memory_sync',
        'source_path': 'native-memory',
        'inserted': report.records_imported,
        'updated': report.records_updated,
        'deleted': report.records_archived + report.records_pruned,
        'archived': report.records_archived,
        'pruned': report.records_pruned,
        'unchanged': report.skipped_unchanged,
        'chunk_count': report.records_imported + report.records_updated,
        'duration_ms': duration_ms,
        'scanner_flagged': report.scanner_flagged,
        'scanner_unavailable': report.scanner_unavailable,
        'errors': list(report.errors),
    }
    if startup:
        event['startup'] = True
    _append_reindex_event(event)
    if report.changed_records:
        print(
            "daecore: native memory synchronized "
            f"({report.records_imported} new, {report.records_updated} updated, "
            f"{report.records_archived} archived, {report.records_pruned} pruned)",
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
    """Start a daily native-memory sync loop for retention pruning."""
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


def _start_file_watcher() -> None:
    """Boot the watchdog Observer. Idempotent.

    Skips silently if ``[live_reindex].enabled = false``, if ``watchdog``
    isn't installed, or if no source dirs exist on disk yet.
    """
    with _state._watcher_started_lock:
        if _state._watcher_started:
            return
        config = _get_config()
        if not config.live_reindex.enabled:
            return
        try:
            from watchdog.observers import Observer
        except ImportError:
            print(
                "daecore: live reindex requested but the active runtime is "
                "missing its `watchdog` dependency. Repair it with "
                "`daecore update --full`. "
                "Falling back to manual `refresh_archive` until then.",
                file=sys.stderr,
            )
            return

        specs = _resolve_watch_specs(config)
        if not specs:
            print(
                "daecore: live reindex enabled but no source dirs resolved; "
                "skipping watcher.",
                file=sys.stderr,
            )
            return

        observer = Observer()
        handler = _make_watcher_handler()
        for path, recursive in specs:
            try:
                observer.schedule(handler, str(path), recursive=recursive)
            except OSError as e:
                print(
                    f"daecore live-reindex: cannot watch {path} ({e}); skipping",
                    file=sys.stderr,
                )
        try:
            observer.start()
        except RuntimeError as e:
            print(
                f"daecore live-reindex: Observer.start failed ({e}); "
                "live updates disabled this session",
                file=sys.stderr,
            )
            _append_reindex_event({
                'kind': 'watcher_failed',
                'inserted': 0, 'deleted': 0, 'unchanged': 0, 'chunk_count': 0,
                'error': str(e),
            })
            return

        _state._watcher_observer = observer
        _state._watcher_started = True
        # Recovery marker for doctor's event-log view: a successful start clears
        # any prior watcher_failed. The watcher does not self-restart after the
        # observer thread dies, so a failure latches until the daemon restarts
        # and re-enters this path.
        _append_reindex_event({'kind': 'watcher_started'})
        watch_summary = ', '.join(
            f"{p.name}{' (recursive)' if r else ''}" for p, r in specs
        )
        print(
            f"daecore: live reindex active (quiet={config.live_reindex.quiet_window_ms}ms "
            f"max-wait={config.live_reindex.max_wait_ms}ms, "
            f"watching: {watch_summary})",
            file=sys.stderr,
        )

        _sync_native_memory_on_startup(config)
        _start_periodic_native_memory_sync(config)

        # Synthetic mtime sweep: replay any source-file edits made between
        # warmup completion and Observer.start() as if watchdog had reported
        # them. Without this, an edit landing in that ~ms window is silently
        # lost (the file system event fired before the handler was registered).
        # Enqueue -> debounce -> delta apply, exactly like a live event.
        try:
            from daecore.retrieval.indexer import files_modified_since_indexed
            stale_files = files_modified_since_indexed(config)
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
    _append_reindex_event({
        'kind': 'watcher_failed',
        'inserted': 0, 'deleted': 0, 'unchanged': 0, 'chunk_count': 0,
        'error': 'observer thread terminated',
    })
    with _state._watcher_started_lock:
        _state._watcher_started = False
        _state._watcher_observer = None
