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
from pathlib import Path

from daecore.config import Config
from daecore.document_formats import ADMISSION_ELIGIBLE_SUFFIXES
from daecore.relay_support.diagnostics import stderr_note
from daecore.server import watch_events, watch_routing
from daecore.server.corpus_mutation import CorpusMutation
from daecore.server.native_sync import NativeSync
from daecore.server.watch_queues import WatchQueues

# Native-memory size refusals the health snapshot names; the rest are counted.
_SKIPPED_SHOWN = 20
# Seconds between retries of a stopped native observer's failed cleanup.
_NATIVE_RETIRE_RETRY_SECONDS = 30.0


class WatcherService:
    """Own event admission, both queues, observer workers, and shutdown."""

    def __init__(self, serving) -> None:
        self._serving = serving
        self._watcher_observer = None
        self._watcher_started: bool = False
        self._watcher_started_lock = threading.RLock()
        self._watcher_watch_count: int = 0
        self._watcher_requested_watch_count: int = 0
        self._watcher_handler = None
        self._watcher_watches: dict[str, object] = {}
        self._watcher_root_config = None
        self._native_watcher_observer = None
        self._native_watcher_handler = None
        self._native_watcher_watches: dict[str, object] | None = None
        self._native_watcher_root_config = None
        self._native_watcher_started: bool = False
        self._native_watcher_started_lock: threading.Lock = threading.Lock()
        self._native_watcher_watch_count: int = 0
        self._native_watcher_requested_watch_count: int = 0
        # When a stopped native observer whose cleanup failed may be retired again.
        self._native_retire_after = 0.0
        self._lifecycle_stopping: threading.Event = threading.Event()
        # A full native-memory sync covers every scope a failure blocked.
        self._native_sync = NativeSync(
            serving, self._lifecycle_stopping,
            on_reconciled=lambda: self._watch_queues.unblock_native_scopes(),
        )
        self._corpus_mutation = CorpusMutation(self, serving)
        self._watch_queues = WatchQueues(
            self, serving, stopping=self._lifecycle_stopping,
            native_sync=self._native_sync, mutation=self._corpus_mutation,
        )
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
                routing_cfg = watch_routing.automatic_corpus_config(daemon_cfg, reg)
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

        identity = watch_events._stat_identity(registry_path())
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
        if watch_routing._automatic_sync_enabled():
            # A quiet workspace has no new event after a manual refresh. The
            # daemon's existing maintenance tick owns recovery; health only
            # reports the queue and never schedules index changes.
            self._watch_queues.unblock_recovered_scopes()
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
        if not watch_routing._automatic_sync_enabled() or self._lifecycle_stopping.is_set():
            return True
        if self._serving.index_build_in_progress():
            return False
        if not self._watcher_started and not self._cached_registry().serving_workspaces():
            return True
        return self._ensure_corpus_watch_coverage()


    def rebuild_workspace(self, scope: str) -> bool:
        """Republish one workspace after a policy edit; True when the queue item is finished."""
        return self._corpus_mutation.rebuild_workspace(scope)

    def rebuild_all(self) -> bool:
        """Republish every workspace in one generation after a global policy change."""
        return self._corpus_mutation.rebuild_all()

    def _remember_workspace_config(self, workspace_id: str, config: Config) -> None:
        """Route later events for a discovered workspace through its resolved config."""
        with self._config_lock:
            if self._watcher_workspace_configs is not None:
                self._watcher_workspace_configs[workspace_id] = config


    def _enqueue_event(self, abs_path: str, *, replay: bool = False) -> None:
        """Route one filesystem event into a bounded domain-specific queue.

        A path the startup sweep claimed as replay work reaches the delta worker
        only through the corpus queue. Every other outcome here is terminal for
        that claim, so it is released at once rather than left to tag a later
        live edit of the same path.
        """
        if not self._route_event(abs_path, replay=replay):
            self._watch_queues.consume_replay_claim(abs_path)


    def _route_event(self, abs_path: str, *, replay: bool = False) -> bool:
        """Enqueue one event; ``True`` only when the corpus queue accepted it."""
        config = self._serving.config()
        automatic, policy_error = watch_routing._automatic_sync_state()
        if policy_error is not None:
            newly_latched = watch_routing._latch_corpus_pause_guarded(
                scope='*',
                reason='sync_policy_unreadable',
                detail=policy_error,
                required_action=(
                    'repair the policy with `daecore sync --auto` or '
                    '`daecore sync --off`'
                ),
            )
            if newly_latched:
                watch_events.append_reindex_event({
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
                from daecore.memory.native_import import is_importable_native_memory_file

                if is_importable_native_memory_file(route.kind, path):
                    # The route's files are read again before every attempt.
                    native_queue = self._watch_queues.native_queue(config)
                    if native_queue is not None:
                        native_queue.enqueue(
                            str(path), scope=str(route.path), payload=(route,),
                        )
                    return False
            except Exception:  # noqa: BLE001 - native routing is best-effort
                return False
        try:
            unverified = self._unverified_workspace(path)
            if unverified is not None:
                queue = self._watch_queues.corpus_queue(config)
                return bool(queue and queue.enqueue(str(path), scope=unverified.workspace_id, payload=None))
            corpus_config = self._config_for_event_path(path)
        except Exception:  # noqa: BLE001 - a dropped event is recovered by the next sweep
            return False
        if corpus_config is None:
            return False
        scope = str(corpus_config.workspace_id or Path(corpus_config.repo_root).resolve())
        queue = self._watch_queues.corpus_queue(config)
        if queue is None:
            return False
        self._watch_queues.maybe_unblock_corpus_scope(queue, scope)
        blocked = self._watch_queues.corpus_scope_blocked(scope)
        if blocked:
            # The queue absorbs the event into the blocked scope's recovery
            # payload; the path itself never reaches the worker.
            queue.enqueue(str(path), scope=scope, payload=corpus_config)
            return False
        if replay:
            # Overlapping roots can discover the same path. Stamp the actual
            # routing owner, so its pause, overflow, or shutdown can release it.
            self._watch_queues.claim_replay(path, scope)
        return bool(queue.enqueue(
            str(path), scope=scope, payload=corpus_config,
        ))


    def snapshot(self) -> dict[str, object]:
        """Cheap JSON-ready watcher coverage, backlog, and durable pause state."""
        from dataclasses import asdict

        from daecore.corpus_pause import read_corpus_pauses

        enabled, policy_error = watch_routing._automatic_sync_state()
        pauses = read_corpus_pauses()
        # Only a wildcard pause is an installation-wide fact. Scoped pauses stop
        # one workspace's updates while every other workspace stays live, so they
        # must not flip the daemon-level state (nor mask a genuinely disabled or
        # never-started watcher); they surface through `pauses`/`paused_scopes`.
        wildcard_pause = next((item for item in pauses if item.scope == '*'), None)
        queues = self._watch_queues.snapshot()
        skipped = self._native_sync.skipped_items()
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
                # Items too large to mirror: a warning, never a fault or retry.
                # Local probes read the health document whole, within 64 KiB.
                'skipped': skipped[:_SKIPPED_SHOWN],
                'skipped_count': len(skipped),
            },
            'configuration': configuration,
            'workspace_lifecycle': (
                self._workspace_lifecycle.snapshot() if self._workspace_lifecycle is not None
                else {'errors': {}, 'pending': []}
            ),
        }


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
            identity = watch_events._stat_identity(consent_path())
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
            if watch_routing._lexically_within_or_equal(path, source.path):
                return source
        return None


    def _is_native_memory_event_path(self, config: Config, path: Path) -> bool:
        source = self._matching_native_memory_source(config, path)
        if source is None:
            return False
        try:
            from daecore.memory.native_import import is_importable_native_memory_file
            return is_importable_native_memory_file(source.kind, path)
        except Exception:  # noqa: BLE001 - an unclassifiable path is left to corpus routing
            return False


    def _accept_corpus_event(self, path: str) -> bool:
        config = self._serving.config()
        candidate = Path(path)
        if self._is_native_memory_event_path(config, candidate):
            return False
        if not watch_routing.is_corpus_event_candidate(candidate):
            return False
        try:
            if self._unverified_workspace(candidate) is not None:
                return True
            match_cfg = self._config_for_event_path(candidate)
            if match_cfg is None:
                return False
            return watch_routing.corpus_event_route(match_cfg, candidate) is not None
        except Exception:  # noqa: BLE001 - a dropped event is recovered by the next sweep
            return False


    def _accept_corpus_deletion(self, path: str) -> bool:
        config = self._serving.config()
        candidate = Path(path)
        if self._is_native_memory_event_path(config, candidate):
            return False
        if not watch_routing.is_corpus_event_candidate(candidate):
            return False
        try:
            match_cfg = self._config_for_event_path(candidate)
            if match_cfg is not None:
                route = watch_routing.corpus_event_route(match_cfg, candidate)
                if route is not None:
                    return True
                if watch_routing._corpus_event_is_ignored(match_cfg, candidate):
                    return False
        except Exception:  # noqa: BLE001 - an unroutable deletion falls back to the suffix rule
            pass
        return candidate.suffix.lower() in ADMISSION_ELIGIBLE_SUFFIXES


    def _make_watcher_handler(self):
        return watch_events.make_handler(
            accept=self._accept_corpus_event, accept_deleted=self._accept_corpus_deletion,
            enqueue=self._enqueue_event,
        )


    def _make_native_watcher_handler(self):
        return watch_events.make_handler(
            accept=lambda path: self._is_native_memory_event_path(self._serving.config(), Path(path)),
            enqueue=self._enqueue_event,
        )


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
                stopped = self._watcher_observer
                if stopped is not None:
                    # A stopped observer whose cleanup failed refuses every
                    # start; retire it first, or retry with the next pass.
                    self._cleanup_failed_start('corpus', stopped)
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
                except Exception as exc:  # noqa: BLE001 - ownership is retained so the next pass can retry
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
        if self._lifecycle_stopping.is_set() or not watch_routing._automatic_sync_enabled():
            return
        if not self._native_watcher_started:
            try:
                config = self._serving.config()
            except Exception:  # noqa: BLE001 - the next lifecycle tick retries
                return
            if self._retire_stopped_native_observer():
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
            watch_events._append_native_watcher_failed(str(exc))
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
                watch_events._append_native_watcher_failed(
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
                watch_events._append_native_watcher_failed(f'cannot watch {path}: {exc}')
            else:
                watches[key] = watch
        self._native_watcher_watch_count = len(desired & set(watches))


    def _retire_stopped_native_observer(self) -> bool:
        """Whether no stopped native observer is left to refuse a start.

        One whose cleanup failed is retired again, at most every 30 s: this runs
        on the daemon's one-second tick, and a cleanup can wait 2 s.
        """
        with self._native_watcher_started_lock:
            stopped = self._native_watcher_observer
            if stopped is None or self._native_watcher_started:
                return stopped is None
            now = time.monotonic()
            if now < self._native_retire_after:
                return False
            self._native_retire_after = now + _NATIVE_RETIRE_RETRY_SECONDS
            self._cleanup_failed_start('native', stopped)
            return self._native_watcher_observer is None


    def _startup_changed_paths(self, config: Config) -> watch_routing._StartupSweep:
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
        return watch_routing._StartupSweep(
            paths=tuple(sorted(
                modified.values(), key=lambda path: os.path.normcase(str(path)),
            )),
            workspace_count=len(configs),
            enumerated=enumerated,
            substages={stage: round(elapsed, 3) for stage, elapsed in substages.items()},
            skipped=skipped,
            degraded=degraded,
        )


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
        if not watch_routing._automatic_sync_enabled():
            return
        # The startup pass is one reconciliation; LIVE coverage (the observer and
        # the periodic loop) must survive its failure — an unreadable memory file
        # at boot would otherwise leave native sync dead for the daemon lifetime.
        try:
            self._native_sync.synchronize(config)
        except Exception as exc:  # noqa: BLE001 - live coverage must survive a failed startup pass
            print(
                f"daecore: native memory startup sync skipped ({exc})",
                file=sys.stderr,
            )
        for start in (self._native_sync.start, self._start_native_memory_watcher):
            try:
                start(config)
            except Exception as exc:  # noqa: BLE001 - one native service failing must not stop the other
                print(f"daecore: native memory service start failed ({exc})", file=sys.stderr)


    def _start_native_memory_watcher(self, config: Config) -> None:
        """Start the consented native-memory observer independently of corpus watch."""
        if self._lifecycle_stopping.is_set():
            return
        if not watch_routing._automatic_sync_enabled():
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
                watch_events.narrow_windows_notify_flags()
                observer = Observer()
                handler = self._make_native_watcher_handler()
            except Exception as exc:  # noqa: BLE001 - periodic reconciliation remains alive
                watch_events._append_native_watcher_failed(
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
                watch_events._append_native_watcher_failed('every native-memory watch failed to schedule')
                return
            self._native_watcher_observer = observer
            try:
                observer.start()
            except Exception as exc:  # noqa: BLE001 - a failed start is reported and cleaned up
                watch_events._append_native_watcher_failed(str(exc))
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
            watch_events.append_reindex_event({
                'kind': 'native_watcher_started',
                'pid': os.getpid(),
                'watch_count': len(scheduled),
                'requested_watch_count': len(specs),
            })
            # Each observer has its own supervisor: a stopped one's may still be
            # returning when its replacement starts.
            self._serving.run_background(
                f'daecore-native-watcher-supervisor-{id(observer)}',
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
            if not watch_routing._automatic_sync_enabled():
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
                watch_events._append_watcher_failed(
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
                    watch_events.append_reindex_event({
                        'kind': 'watcher_deferred', 'reason': 'workspace_verification',
                        'workspace_count': len(entries), 'pid': os.getpid(),
                    })
                    return
                specs = self._resolve_watch_specs(config)
            except Exception as exc:  # noqa: BLE001 — record the enabled boot failure
                watch_events._append_watcher_failed(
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
                watch_events._append_watcher_failed('no source directories resolved to watch')
                return

            try:
                watch_events.narrow_windows_notify_flags()
                observer = Observer()
                handler = self._make_watcher_handler()
            except Exception as exc:  # noqa: BLE001 — record the enabled boot failure
                watch_events._append_watcher_failed(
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
                stderr_note(
                    "daecore live-reindex: no watch could be scheduled; "
                    "it is tried again automatically"
                )
                watch_events._append_watcher_failed('every watch failed to schedule')
                return
            self._watcher_observer = observer
            try:
                observer.start()
            except Exception as e:  # noqa: BLE001 — every failed start is observable
                stderr_note(
                    f"daecore live-reindex: Observer.start failed ({e}); "
                    "it is tried again automatically"
                )
                watch_events._append_watcher_failed(str(e))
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
            # any prior watcher_failed. After a failed start or the observer
            # thread's death, workspace coverage re-enters this path every 5 s
            # until a start succeeds.
            watch_events.append_reindex_event({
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
        from daecore.server.work import ServingClosed

        try:
            with self._serving.request():
                # Each observer has its own supervisor: a stopped one's may
                # still be returning when its replacement starts.
                self._serving.run_background(
                    f'daecore-watcher-supervisor-{id(observer)}',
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
                watch_events.append_reindex_event({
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
        except Exception as e:  # noqa: BLE001 - the next sweep retries
            print(f"daecore: synthetic mtime sweep skipped ({e})", file=sys.stderr)


    def _watcher_supervisor(self, observer) -> None:
        """Detect watchdog Observer death and surface via SSE-bound event log."""
        while observer.is_alive():
            if self._lifecycle_stopping.wait(5.0):
                return
        if self._lifecycle_stopping.is_set():
            return
        stderr_note("daecore: live reindex watcher stopped; it starts again automatically")
        watch_events._append_watcher_failed('observer thread terminated')
        with self._watcher_started_lock:
            self._watcher_started = False
            self._cleanup_failed_start('corpus', observer)
            self._watcher_watch_count = 0
        # Workspace coverage starts it again, retrying until it runs. Before
        # the first maintenance tick there is no lifecycle yet; its first pass
        # reconciles coverage anyway.
        lifecycle = self._workspace_lifecycle
        if lifecycle is not None:
            lifecycle.queue_coverage()


    def _native_watcher_supervisor(self, observer) -> None:
        """Surface unexpected termination of the native-memory observer."""
        while observer.is_alive():
            if self._lifecycle_stopping.wait(5.0):
                return
        if self._lifecycle_stopping.is_set():
            return
        watch_events._append_native_watcher_failed('observer thread terminated')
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
        except Exception as exc:  # noqa: BLE001 - reported; ownership stays for the next close
            report = watch_events._append_watcher_failed if lane == 'corpus' else watch_events._append_native_watcher_failed
            report(f'observer cleanup incomplete: {type(exc).__name__}: {exc}')

    def close(self, *, timeout: float = 10.0) -> None:
        """Fence startup, stop both observers, and close bounded queues."""
        deadline = time.monotonic() + max(0.0, timeout)
        self._lifecycle_stopping.set()
        failures = []
        if self._workspace_lifecycle is not None:
            try:
                self._workspace_lifecycle.close(timeout=max(0.0, deadline - time.monotonic()))
            except Exception as exc:  # noqa: BLE001 - collected and raised with the other shutdown failures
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
            except Exception as exc:  # noqa: BLE001 - collected and raised with the other shutdown failures
                failures.append(exc)
        try:
            self._watch_queues.close(drain=True, timeout=max(0.0, deadline - time.monotonic()))
        except Exception as exc:  # noqa: BLE001 - collected and raised with the other shutdown failures
            failures.append(exc)
        if failures:
            for exc in failures:
                watch_events._append_watcher_failed(f'shutdown incomplete: {type(exc).__name__}: {exc}')
            raise ExceptionGroup('file watcher shutdown is incomplete', failures)
