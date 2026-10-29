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
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from daecore import exception_text, file_watch
from daecore.config import Config
from daecore.document_formats import CONVENTION_DOCUMENT_SUFFIXES
from daecore.relay_support.diagnostics import stderr_note
from daecore.server import watch_events, watch_routing
from daecore.server.corpus_mutation import CorpusMutation
from daecore.server.native_sync import NativeSync
from daecore.server.watch_queues import WatchQueues

# Native-memory size refusals, given-up corpus paths and workspaces awaiting
# admission that the health snapshot names; the rest are counted.
_SKIPPED_SHOWN = 20
# Seconds between retries of a stopped native observer's failed cleanup.
_NATIVE_RETIRE_RETRY_SECONDS = 30.0
# Retries of a newly watched root's failed catch-up sweep before the next start.
_NEW_ROOT_SWEEP_RETRIES = 3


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
        # Newly watched roots whose catch-up sweep failed, by failures so far.
        self._watcher_unswept: dict[str, int] = {}
        self._watcher_root_config = None
        # Why corpus routing is empty on purpose: 'index_rebuild' while the
        # served index lags the current policy, 'configuration' while a refresh
        # or restart must apply it first. Each wait is recorded once.
        self._corpus_wait: str | None = None
        self._corpus_wait_recorded: str | None = None
        # The installation-wide rebuild in progress, for health.
        self._index_rebuild: dict[str, object] | None = None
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
        # Native failures recorded since coverage was last whole. The one-second
        # tick retries a failing start or watch, and each records once.
        self._native_failures: set[str] = set()
        self._native_failures_lock = threading.Lock()
        self._lifecycle_stopping: threading.Event = threading.Event()
        # A full native-memory sync covers every scope a failure blocked.
        self._native_sync = NativeSync(
            serving, self._lifecycle_stopping,
            on_reconciled=lambda: self._watch_queues.unblock_native_scopes(),
            on_pending_removal=lambda sources: self._watch_queues.recheck_native_removals(sources),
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
        # Workspaces whose served admission receipt another policy decided:
        # 'requested' until a rebuild publishes them, then 'published' until a
        # receipt check settles them. The dispatch set holds requests the
        # maintenance tick has not yet handed to the configuration observer.
        self._readmission: dict[str, str] = {}
        self._readmission_dispatch: set[str] = set()
        self._readmission_lock = threading.Lock()
        # Workspaces whose repository ignore files changed: each is re-checked by
        # an ordinary rebuild, as after a configuration edit, once the
        # maintenance tick hands it to the configuration observer.
        self._ignore_rescans: set[str] = set()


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
                self._corpus_wait = 'configuration'
                return {}
            served_exists = index_exists(Path(routing_cfg.index_path))
            if served_exists and not self._serving.index_build_in_progress():
                try:
                    revision_applied = corpus_revision_is_applied(routing_cfg)
                except Exception:  # noqa: BLE001 - unreadable serving state fails closed
                    revision_applied = False
                if not revision_applied:
                    self._corpus_wait = 'index_rebuild'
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
            self._corpus_wait = None
        # Each build reads the served receipts, at boot and after every
        # publication, so a stale receipt is found without waiting for an edit.
        try:
            self._check_admission_receipts(resolved)
        except Exception as exc:  # noqa: BLE001 - routing must not depend on the receipt check
            stderr_note(f'daecore live-reindex: admission receipt check skipped ({exc})')
        return resolved

    def _check_admission_receipts(self, configs: dict[str, Config]) -> None:
        """Request re-admission of each workspace whose served receipt another policy decided.

        A receipt whose recorded repository ignore files have changed since,
        as after an edit made while the daemon was stopped, asks for a rescan.
        """
        from daecore.retrieval.build.discovery import admission_identity_drift, ignore_files_drift

        for config in configs.values():
            report = getattr(config, 'admission_report', None)
            if report is None:
                continue
            changed = ignore_files_drift(report.discovery_inventory)
            if changed:
                self._request_ignore_rescan(config, ', '.join(sorted(changed)))
            drifted = admission_identity_drift(report, config.embedder_model)
            if drifted:
                self.readmission_needed(config, drifted)
            else:
                self.readmission_settled(str(config.workspace_id))

    def readmission_needed(self, config: Config, drifted) -> bool | None:
        """Ask once for background re-admission of a workspace whose receipt another policy decided.

        ``None`` defers the caller's event until the rebuild publishes. When a
        published rebuild still leaves a drifted receipt, the scope pauses until
        an operator refresh rather than rebuilding in a loop, and ``True`` drops
        the event.
        """
        from daecore.retrieval.build.discovery import DiscoveryPolicyDriftError

        scope = str(config.workspace_id)
        detail = str(DiscoveryPolicyDriftError(drifted))
        with self._readmission_lock:
            state = self._readmission.get(scope)
            if state is None:
                self._readmission[scope] = 'requested'
                self._readmission_dispatch.add(scope)
        if state is None:
            stderr_note(
                f'daecore live-reindex: workspace {scope} was admitted under another '
                f'admission policy; admitting it again in the background ({detail})'
            )
            return None
        if state == 'requested':
            return None
        # The rebuild published; the caller may have read the receipt it replaced.
        paused = self._pause_if_still_drifted(config, reason='admission_policy_drift', detail=detail)
        return True if paused else None

    def readmission_failed(self, scope: str, attempts: int) -> bool:
        """Pause a workspace whose admission rebuild failed ``attempts`` times, unless it no longer drifts.

        The configuration observer calls this at its last attempt; False asks it
        to try again later.
        """
        try:
            registry = self._cached_registry()
            entry = registry.get(scope) if registry is not None else None
            routing = (
                watch_routing.automatic_corpus_config(self._serving.config(), registry)
                if entry is not None else None
            )
        except Exception:  # noqa: BLE001 - a policy that cannot be read now is judged again later
            return False
        if entry is None:
            # A workspace that left the registry has nothing served to admit.
            self.readmission_settled(scope)
            return True
        if routing is None:
            return False
        config = SimpleNamespace(
            workspace_id=scope, index_path=routing.index_path,
            repo_root=Path(entry.root_path), embedder_model=routing.embedder_model,
        )
        detail = (
            f'background admission of workspace {scope!r} under the current admission '
            f'policy did not publish after {attempts} attempts'
        )
        return self._pause_if_still_drifted(config, reason='admission_rebuild_failed', detail=detail) is not None

    def _pause_if_still_drifted(self, config, *, reason: str, detail: str) -> bool | None:
        """Pause a workspace whose served receipt still drifts.

        The read and the pause hold the lease publication flips under, so no newer
        receipt lands between them. True: paused. False: the served receipt is
        current and the workspace settles. None: try later, because a publication
        holds the lease or a receipt or pause could not be read or written.
        """
        from daecore.storage.index.generations import GenerationLeaseHeldError, generation_lease

        scope = str(config.workspace_id)
        newly_latched = False
        try:
            with generation_lease(config.index_path):
                still_drifted = self._served_receipt_drifts(config)
                if still_drifted:
                    newly_latched = watch_routing._latch_corpus_pause_guarded(
                        scope=scope, reason=reason, detail=detail, required_action='daecore refresh',
                    )
        except GenerationLeaseHeldError:
            return None
        except Exception:  # noqa: BLE001 - an unreadable manifest fails the next delta visibly
            return None
        if not still_drifted:
            self.readmission_settled(scope)
            return False
        if newly_latched is None:
            return None
        if newly_latched:
            stderr_note(
                f'daecore live-reindex: automatic updates of workspace {scope} are paused '
                f'until `daecore refresh` completes ({detail})'
            )
            watch_events.append_reindex_event({
                'kind': 'watcher_paused',
                'scope': scope,
                'reason': reason,
                'detail': detail,
                'required_action': 'daecore refresh',
                'pid': os.getpid(),
            })
        return True

    def _served_receipt_drifts(self, config: Config) -> bool:
        from daecore.admission.report_codec import report_from_payload
        from daecore.retrieval.build.discovery import admission_identity_drift
        from daecore.retrieval.workspace_resolution import workspace_manifest_envelope

        envelope = workspace_manifest_envelope(str(config.workspace_id), config.index_path)
        report = (
            report_from_payload(envelope.get('admission_report'), root=Path(config.repo_root))
            if envelope is not None else None
        )
        return report is not None and bool(admission_identity_drift(report, config.embedder_model))

    def readmission_settled(self, scope: str) -> None:
        """The served receipt of ``scope`` matches this runtime's admission policy."""
        with self._readmission_lock:
            self._readmission.pop(scope, None)
            self._readmission_dispatch.discard(scope)

    def workspaces_republished(self, scopes: tuple[str, ...] | None) -> None:
        """A rebuild published ``scopes`` (``None``: every workspace) under the current policy."""
        with self._readmission_lock:
            for scope in tuple(self._readmission) if scopes is None else scopes:
                if self._readmission.get(scope) == 'requested':
                    self._readmission[scope] = 'published'
                    self._readmission_dispatch.discard(scope)
        self._watch_queues.clear_given_up(scopes)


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
        owed = self._watch_queues.pending_replays()
        if owed:
            # Paths found in a given-up record the start could not read, or owed
            # a retry after a publication. Routing them may walk a workspace
            # root, which this tick never does.
            self._serving.run_background('daecore-given-up-replay', lambda: self._deliver_replays(owed))
        # The configuration observer exists from the second tick on; a request
        # made before then waits here for it. Marked as admission, a failing
        # rebuild pauses only its own workspace.
        if on_available is not None:
            with self._readmission_lock:
                rescans = sorted(self._ignore_rescans)
            for scope in rescans:
                try:
                    on_available(scope)
                except Exception:  # noqa: BLE001 - the request stays pending; the next tick retries
                    return
                with self._readmission_lock:
                    self._ignore_rescans.discard(scope)
                watch_events.append_reindex_event({
                    'kind': 'config_rebuild_queued', 'scope': scope, 'trigger': 'ignore-files',
                })
            with self._readmission_lock:
                scopes = sorted(self._readmission_dispatch)
            for scope in scopes:
                try:
                    on_available(scope, readmission=True)
                except Exception:  # noqa: BLE001 - the request stays pending and visible; the next tick retries
                    return
                with self._readmission_lock:
                    self._readmission_dispatch.discard(scope)
                watch_events.append_reindex_event({
                    'kind': 'config_rebuild_queued', 'scope': scope, 'trigger': 'admission-drift',
                })

    def _deliver_replays(self, owed) -> None:
        for path, token in owed:
            try:
                accepted = self._enqueue_event(str(path), replay=True)
            except Exception as exc:  # noqa: BLE001 - retain this and remaining delivery for the next tick
                watch_events._queue_error('corpus-change', str(path), exc)
                return
            if accepted:
                self._watch_queues.acknowledge_replay(path, token)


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


    def rebuild_workspace(self, scope: str) -> bool | None:
        """Republish one workspace; True when finished, None when an expected fence deferred it."""
        return self._corpus_mutation.rebuild_workspace(scope)

    def rebuild_all(self) -> bool | None:
        """Republish every workspace in one generation; None when an expected fence deferred it.

        While it runs, health reports when it started and its latest measured stage.
        """
        from daecore import term

        def observe(label, done, total, note):
            self._index_rebuild = {**rebuild, 'stage': label, 'done': done, 'total': total, 'note': note or None}

        rebuild = {'started_at': time.time(), 'stage': None, 'done': None, 'total': None, 'note': None}
        self._index_rebuild = rebuild
        try:
            with term.observe_progress(observe):
                return self._corpus_mutation.rebuild_all()
        finally:
            self._index_rebuild = None

    def _remember_workspace_config(self, workspace_id: str, config: Config) -> None:
        """Route later events for a discovered workspace through its resolved config."""
        with self._config_lock:
            if self._watcher_workspace_configs is not None:
                self._watcher_workspace_configs[workspace_id] = config


    def _enqueue_event(self, abs_path: str, *, replay: bool = False) -> bool:
        """Route one filesystem event into a bounded domain-specific queue.

        A path the startup sweep claimed as replay work reaches the delta worker
        only through the corpus queue. Every other outcome here is terminal for
        that claim, so it is released at once rather than left to tag a later
        live edit of the same path.
        """
        accepted = self._route_event(abs_path, replay=replay)
        if not accepted:
            self._watch_queues.consume_replay_claim(abs_path)
        return accepted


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
            self._watch_queues.consume_replay_claim(abs_path)
            return bool(queue.enqueue(str(path), scope=scope, payload=corpus_config))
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
            # A workspace since removed or disabled has nothing left to apply.
            serving = {entry.workspace_id for entry in self._cached_registry().serving_workspaces()}
        except Exception:  # noqa: BLE001 - health must stay serializable
            serving = None
        with self._readmission_lock:
            readmitting = sorted(
                scope for scope, state in self._readmission.items()
                if state == 'requested' and (serving is None or scope in serving)
            )
        given_up = self._watch_queues.given_up_paths(serving)
        try:
            from daecore.config import inspect_config_application

            configuration = inspect_config_application(
                daemon_running=True,
            ).as_dict()
        except Exception as exc:  # noqa: BLE001 - health must stay serializable
            configuration = {
                'valid': False,
                'error': exception_text.reason(exc),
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
        elif self._corpus_wait is not None:
            corpus_state = 'waiting'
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
                # What a 'waiting' watcher waits for, and any installation-wide
                # rebuild in progress: start time and latest measured stage.
                'waiting_for': self._corpus_wait if corpus_state == 'waiting' else None,
                'index_rebuild': self._index_rebuild,
                'policy_error': policy_error,
                'watch_count': self._watcher_watch_count,
                'requested_watch_count': self._watcher_requested_watch_count,
                'pause': asdict(wildcard_pause) if wildcard_pause is not None else None,
                'pauses': [asdict(item) for item in pauses],
                'paused_scopes': len(pauses),
                **_queue_fields(queues['corpus']),
                # Workspaces being admitted again under the current policy.
                'readmission_pending': readmitting[:_SKIPPED_SHOWN],
                'readmission_pending_count': len(readmitting),
                # Paths that failed two recovery passes in a row; each retries
                # on its next change, and a workspace rebuild clears them.
                'given_up_paths': given_up[:_SKIPPED_SHOWN],
                'given_up_count': len(given_up),
                # A record of given-up paths this daemon could not read yet; the
                # paths it names stay owed while the tick retries it.
                'given_up_record_unreadable': self._watch_queues.given_up_record_unreadable(),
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


    def _ignore_file_changed(self, path: Path) -> None:
        """Re-check a workspace after one of its ignore files changed.

        The cached rules are dropped so later events read the new file, and the
        workspace is rescanned unless the file sits in a folder discovery never
        enters, so tool caches full of `.gitignore` files cost nothing.
        """
        try:
            match_cfg = self._config_for_event_path(path)
        except Exception:  # noqa: BLE001 - an unmatched path changes no workspace's rules
            return
        if match_cfg is None:
            return
        watch_routing.forget_ignore_rules(Path(match_cfg.repo_root))
        if getattr(match_cfg, 'admission_report', None) is None:
            return
        try:
            matters = watch_routing.ignore_file_matters(match_cfg, path)
        except Exception:  # noqa: BLE001 - an unreadable answer rescans rather than misses
            matters = True
        if matters:
            self._request_ignore_rescan(match_cfg, str(path))

    def _request_ignore_rescan(self, config: Config, detail: str) -> None:
        scope = str(config.workspace_id)
        with self._readmission_lock:
            new = scope not in self._ignore_rescans
            self._ignore_rescans.add(scope)
        if new:
            stderr_note(
                f'daecore live-reindex: ignore files of workspace {scope} changed; '
                f'rescanning it in the background ({detail})'
            )

    def _accept_corpus_event(self, path: str) -> bool:
        config = self._serving.config()
        candidate = Path(path)
        if watch_routing.is_ignore_file_event(candidate):
            self._ignore_file_changed(candidate)
            return False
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
        if watch_routing.is_ignore_file_event(candidate):
            self._ignore_file_changed(candidate)
            return False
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
        return candidate.suffix.lower() in CONVENTION_DOCUMENT_SUFFIXES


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
        the second, retire obsolete watches and add uncovered roots, replaying
        edits made before each new root's watch existed; a failed replay is
        retried by later passes, at most three times. Calling this before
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
                stderr_note(
                    'daecore live-reindex: refreshed watch coverage could not be '
                    f'resolved ({exc})'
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
                    stderr_note(f'daecore live-reindex: cannot retire watch {key} ({exc})')
                else:
                    scheduled.pop(key)
            started = set()
            for path, recursive in specs:
                key = root_key(path)
                if key in scheduled:
                    continue
                try:
                    watch = observer.schedule(handler, str(path), recursive=recursive)
                except Exception as exc:  # noqa: BLE001 - one root cannot stop others
                    stderr_note(
                        f'daecore live-reindex: cannot watch {path} ({exc}); skipping'
                    )
                else:
                    scheduled[key] = watch
                    started.add(key)
            self._watcher_watch_count = len(scheduled)
            covered = set(scheduled) == desired
            for key in set(self._watcher_unswept) - set(scheduled):
                del self._watcher_unswept[key]
            roots = started | set(self._watcher_unswept)
        if not roots:
            return covered
        # Edits made before a root's watch existed, such as during `add`,
        # have no event; replay them as the startup sweep does.
        try:
            sweep = self._startup_changed_paths(config, roots=roots)
            self._deliver_sweep(sweep)
            swept = not (sweep.skipped or sweep.degraded)
        except Exception as exc:  # noqa: BLE001 - retried below
            stderr_note(f'daecore: new workspace sweep skipped ({exc})')
            swept = False
        with self._watcher_started_lock:
            for key in roots:
                failures = 0 if swept else self._watcher_unswept.get(key, 0) + 1
                if 0 < failures <= _NEW_ROOT_SWEEP_RETRIES:
                    self._watcher_unswept[key] = failures
                else:
                    # Swept, or retried enough: the next start sweeps every root again.
                    self._watcher_unswept.pop(key, None)
            retry = bool(self._watcher_unswept)
        lifecycle = self._workspace_lifecycle
        if retry and lifecycle is not None:
            # A publication callback ignores this result; the lifecycle repeats
            # incomplete coverage every five seconds.
            lifecycle.queue_coverage()
        return covered and not retry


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
            self._native_failed(str(exc))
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
                self._native_failed(f'cannot stop obsolete native-memory watch {key}: {exc}')
            else:
                del watches[key]
        for path, recursive in specs:
            key = root_key(path)
            if key in watches:
                continue
            try:
                watch = observer.schedule(handler, str(path), recursive=recursive)
            except Exception as exc:  # noqa: BLE001 - one source cannot stop others
                self._native_failed(f'cannot watch {path}: {exc}')
            else:
                watches[key] = watch
        self._native_watcher_watch_count = len(desired & set(watches))
        if set(watches) == desired:
            self._native_failures_cleared()


    def _native_failed(self, error: str) -> None:
        """Record a native-observer failure once until native coverage is whole again."""
        with self._native_failures_lock:
            if error in self._native_failures:
                return
            self._native_failures.add(error)
        watch_events._append_native_watcher_failed(error)

    def _native_failures_cleared(self) -> None:
        with self._native_failures_lock:
            self._native_failures.clear()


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


    def _startup_changed_paths(self, config: Config, *, roots=None) -> watch_routing._StartupSweep:
        """Paths changed while offline across every watched corpus config.

        Global mode watches registered workspaces, not the daemon's inert global
        source list. The synthetic race-window sweep must use the same configs or
        it reports success while replaying none of those workspaces. One broken
        workspace stays local to that workspace; it must not suppress replay for
        the others, and it is counted rather than folded into a healthy-looking
        total. Substage costs sum across workspaces. ``roots`` limits the sweep
        to workspaces whose watch just started.
        """
        from daecore.retrieval.freshness import files_changed_since_indexed
        from daecore.workspace.identity import root_key

        ws_map = self._workspace_config_map()
        configs = list(ws_map.values()) if ws_map else [config]
        if roots is not None:
            configs = [item for item in configs if root_key(item.repo_root) in roots]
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
                stderr_note(
                    'daecore: synthetic mtime sweep skipped one workspace '
                    f'({exc})'
                )
                continue
            if report.degraded:
                degraded += 1
                stderr_note(
                    'daecore: synthetic mtime sweep degraded for one workspace '
                    f'(unreadable: {", ".join(report.degraded)})'
                )
            enumerated += report.enumerated
            for stage, elapsed in report.substages.items():
                substages[stage] = substages.get(stage, 0.0) + elapsed
            for path in report.paths:
                resolved = Path(path).resolve()
                key = os.path.normcase(str(resolved))
                modified[key] = resolved
        # A path given up before this start is owed a retry even when a later
        # publication moved the index-wide watermark past its edit.
        for given_up in self._watch_queues.given_up_paths() if roots is None else ():
            resolved = Path(given_up).resolve()
            modified.setdefault(os.path.normcase(str(resolved)), resolved)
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
            stderr_note(
                f"daecore: native memory sync boot skipped ({exc})"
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
            stderr_note(
                f"daecore: native memory startup sync skipped ({exc})"
            )
        for start in (self._native_sync.start, self._start_native_memory_watcher):
            try:
                start(config)
            except Exception as exc:  # noqa: BLE001 - one native service failing must not stop the other
                stderr_note(f"daecore: native memory service start failed ({exc})")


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
                observer = file_watch.create_observer()
                handler = self._make_native_watcher_handler()
            except Exception as exc:  # noqa: BLE001 - periodic reconciliation remains alive
                self._native_failed(f'native watcher could not be constructed: {exc}')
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
                self._native_failed('every native-memory watch failed to schedule')
                return
            self._native_watcher_observer = observer
            try:
                observer.start()
            except Exception as exc:  # noqa: BLE001 - a failed start is reported and cleaned up
                self._native_failed(str(exc))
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
                supervisor=True,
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
                import watchdog.observers  # noqa: F401 - distinguish dependency failure from construction
            except Exception as exc:  # noqa: BLE001 — a broken import is a boot outcome
                stderr_note(
                    "daecore: automatic source sync requested but the active runtime is "
                    "unable to load its `watchdog` dependency. Repair it with "
                    "`daecore update`. "
                    "Use `daecore sync` for a one-time catch-up until then."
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
                wait = self._corpus_wait
                if wait is not None:
                    # Routing stays empty on purpose until the served index
                    # carries the current policy; coverage retries quietly.
                    if wait != self._corpus_wait_recorded:
                        self._corpus_wait_recorded = wait
                        watch_events.append_reindex_event({
                            'kind': 'watcher_deferred', 'reason': wait,
                            'workspace_count': len(entries), 'pid': os.getpid(),
                        })
                    return
                stderr_note(
                    "daecore: automatic sync is on but no source dirs resolved; "
                    "skipping watcher."
                )
                watch_events._append_watcher_failed('no source directories resolved to watch')
                return

            try:
                observer = file_watch.create_observer()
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
                    stderr_note(
                        f"daecore live-reindex: cannot watch {path} ({e}); skipping"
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
            self._corpus_wait_recorded = None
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
            stderr_note(
                f"daecore: automatic source sync active (quiet={config.live_reindex.quiet_window_ms}ms "
                f"max-wait={config.live_reindex.max_wait_ms}ms, "
                f"watching: {watch_summary})"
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
                    supervisor=True,
                )
                # Replay edits/deletions made while no observer was registered,
                # through the same queue as live events and with replay telemetry.
                sweep = self._startup_changed_paths(config)
                if self._lifecycle_stopping.is_set():
                    return
                if sweep.paths:
                    from daecore import term

                    stderr_note(
                        f"daecore: replaying {term.count(len(sweep.paths), 'edit')} made between "
                        "warmup and watcher start"
                    )
                self._deliver_sweep(sweep)
        except ServingClosed:
            return  # Shutdown owns the already-published observer.
        except Exception as e:  # noqa: BLE001 - the next sweep retries
            stderr_note(f"daecore: synthetic mtime sweep skipped ({e})")


    def _deliver_sweep(self, sweep: watch_routing._StartupSweep) -> None:
        """Queue a sweep's paths as replays and record its receipt."""
        t_enqueue = time.perf_counter()
        self._deliver_replays(self._watch_queues.pending_replays(sweep.paths))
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
                'enqueue_ms': round((time.perf_counter() - t_enqueue) * 1000.0, 3),
            },
        })


    def _watcher_supervisor(self, observer) -> None:
        """Detect watchdog Observer death and surface via SSE-bound event log."""
        while observer.is_alive():
            if self._lifecycle_stopping.wait(5.0):
                return
        if self._lifecycle_stopping.is_set():
            return
        stderr_note("daecore: live reindex watcher stopped; it starts again automatically", bounded=True)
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
        self._native_failed('observer thread terminated')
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
            report = watch_events._append_watcher_failed if lane == 'corpus' else self._native_failed
            report(f'observer cleanup incomplete: {exception_text.reason(exc)}')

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
                watch_events._append_watcher_failed(f'shutdown incomplete: {exception_text.reason(exc)}')
            raise ExceptionGroup('file watcher shutdown is incomplete', failures)
