"""The watcher's bounded change queues, startup replay claims and blocked-scope recovery."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from daecore.config import Config
from daecore.server import watch_events, watch_routing

if TYPE_CHECKING:
    from daecore.server.corpus_mutation import CorpusMutation
    from daecore.server.native_sync import NativeSync
    from daecore.server.watcher import WatcherService

CORPUS_CHANGE_QUEUE_LIMIT = 2048

NATIVE_CHANGE_QUEUE_LIMIT = 256

# How long a scope that exhausted its recovery attempts stays blocked before a
# new change to it re-arms recovery.
BLOCKED_SCOPE_COOLDOWN_SECONDS = 60.0


class WatchQueues:
    """Own the corpus and native-memory change queues and the recovery of their scopes.

    Each lane has one bounded coalescing queue, created on first use and never
    once shutdown has begun. The corpus lane also records scopes blocked against
    a served generation and the startup sweep's replay claims. Routing stays with
    the watcher: recovery asks it for the registry and workspace configurations.
    """

    def __init__(
        self, watcher: WatcherService, serving, *, stopping: threading.Event,
        native_sync: NativeSync, mutation: CorpusMutation,
    ) -> None:
        self._watcher = watcher
        self._serving = serving
        self._lifecycle_stopping = stopping
        self._native_sync = native_sync
        self._mutation = mutation
        self._change_queues_lock: threading.Lock = threading.Lock()
        self._corpus_queue = None
        self._native_queue = None
        self._corpus_blocked_identities: dict = {}
        self._startup_replay_pending: dict[str, str] = {}
        self._startup_replay_lock: threading.Lock = threading.Lock()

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

    def claim_replay(self, path: Path, scope: str) -> None:
        """Mark a startup-sweep path as replay work owned by its routing ``scope``."""
        with self._startup_replay_lock:
            self._startup_replay_pending[os.path.normcase(str(path))] = scope

    def consume_replay_claim(self, abs_path: Path | str) -> bool:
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
        # the scope (see maybe_unblock_corpus_scope), which is what makes the
        # advertised remedy actually restore live updates without a restart.
        with self._change_queues_lock:
            self._corpus_blocked_identities[scope] = self._corpus_index_identity()
        self._release_replay_claims(scope)
        watch_events._queue_exhausted(
            scope,
            attempts,
            reason,
            resumes=(
                'it resumes on its next change after a short cooldown or after the next '
                'index publication, such as `daecore refresh`'
            ),
        )

    def maybe_unblock_corpus_scope(self, queue, scope: str) -> None:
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
            watch_events.append_reindex_event({
                'kind': 'watcher_unblocked',
                'scope': scope,
                'recovery': 'workspace-inventory-rescan',
            })

    def _corpus_scope_rearmed(self, scope: str) -> None:
        with self._change_queues_lock:
            queue = self._corpus_queue
            # The queue re-armed the scope itself, so a later publication has
            # nothing to unblock, unless the scope has already blocked again.
            if queue is None or scope not in queue.snapshot().blocked_scopes:
                self._corpus_blocked_identities.pop(scope, None)
        watch_events._scope_rearmed(scope)

    def unblock_native_scopes(self) -> None:
        """Re-arm every blocked native scope after a full native-memory sync completed."""
        with self._change_queues_lock:
            native_queue = self._native_queue
        if native_queue is None:
            return
        for scope in native_queue.snapshot().blocked_scopes:
            if native_queue.unblock_scope(scope):
                watch_events.append_reindex_event({
                    'kind': 'watcher_unblocked',
                    'scope': scope,
                    'recovery': 'native-full-sync',
                })

    def unblock_recovered_scopes(self) -> None:
        """Re-arm every blocked corpus scope whose served generation has since changed."""
        with self._change_queues_lock:
            blocked_scopes = tuple(self._corpus_blocked_identities)
            corpus_queue = self._corpus_queue
        if corpus_queue is not None:
            for scope in blocked_scopes:
                self.maybe_unblock_corpus_scope(corpus_queue, scope)

    def corpus_scope_blocked(self, scope: str) -> bool:
        with self._change_queues_lock:
            return scope in self._corpus_blocked_identities

    def corpus_queue(self, config: Config):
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
                    on_overflow=watch_events._on_corpus_queue_overflow,
                    on_error=watch_events._queue_error,
                    on_exhausted=self._corpus_queue_exhausted,
                    on_rearmed=self._corpus_scope_rearmed,
                    merge_scope_retry=watch_routing._merge_corpus_scope_retry,
                    blocked_cooldown_seconds=BLOCKED_SCOPE_COOLDOWN_SECONDS,
                )
                self._corpus_queue = queue
            return queue

    def native_queue(self, config: Config):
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
                    on_overflow=watch_events._on_native_queue_overflow,
                    on_error=watch_events._queue_error,
                    on_exhausted=watch_events._native_queue_exhausted,
                    on_rearmed=watch_events._scope_rearmed,
                    blocked_cooldown_seconds=BLOCKED_SCOPE_COOLDOWN_SECONDS,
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
            reg = self._watcher._cached_registry()
            entry = reg.get(scope) if reg is not None else None
        except Exception:  # noqa: BLE001 - fail open on registry read faults
            return False
        return entry is not None and entry.disabled

    def _apply_delta(self, abs_path: Path, config: Config | None):
        # A path the startup sweep enqueued is a replay. The claim is consumed
        # here, on the first attempt that reaches the worker, so it can never
        # outlive the sweep and tag a later live edit of the same path as replay
        # work; the price is that a retried sweep path counts as live work on its
        # retry, which undercounts the cold-start rule rather than corrupting it.
        # A live edit coalesced onto the same key before that first attempt is
        # attributed to the replay, the conservative reading for the same rule.
        replay = self.consume_replay_claim(abs_path)
        return self._mutation.apply_delta_event(abs_path, config, replay=replay)

    def _apply_corpus_queued_event(self, abs_path: str, scope: str, config: Config):
        """Apply one corpus path under the workspace config resolved at enqueue."""
        from daecore.corpus_pause import read_corpus_pause
        from daecore.server.change_queue import QueueOutcome

        if self._scope_workspace_disabled(scope):
            self.consume_replay_claim(abs_path)
            return QueueOutcome.DROP
        # A pause is a temporary admission fence. Retain the event so a repaired
        # configuration applies every edit observed while convergence was paused.
        pause = read_corpus_pause(scope=scope)
        if pause is not None:
            if watch_routing._pause_retains_corpus_work(pause):
                return QueueOutcome.DEFER
            self.consume_replay_claim(abs_path)
            return QueueOutcome.DROP
        from daecore.daemon.quiescence import background_mutation_unit

        with background_mutation_unit('live-reindex-watcher') as admitted:
            if not admitted:
                outcome = watch_routing.refused_queue_outcome()
                if outcome is QueueOutcome.DROP:
                    self.consume_replay_claim(abs_path)
                return outcome
            applied = self._apply_delta(Path(abs_path), config)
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
                return watch_routing.refused_queue_outcome()
            return (
                QueueOutcome.APPLIED
                if self._native_sync.apply_event(Path(abs_path), source)
                else QueueOutcome.RETRY
            )

    def _recover_corpus_scope(self, scope: str, payload: Config | watch_routing._CorpusRecoveryRequest):
        from daecore.corpus_pause import read_corpus_pause
        from daecore.daemon.quiescence import background_mutation_unit
        from daecore.server.change_queue import QueueOutcome, QueueRetry

        if self._scope_workspace_disabled(scope):
            self._release_replay_claims(scope)
            return QueueOutcome.DROP
        if payload is None:
            entry = self._watcher._cached_registry().get(scope)
            if entry is None or entry.disabled or entry.availability != 'available':
                return QueueOutcome.DROP
            if self._watcher._unverified_workspace(Path(entry.root_path)) is not None:
                return QueueOutcome.DEFER
            payload = self._watcher._workspace_config_map().get(scope)
            if payload is None:
                return QueueOutcome.DEFER
        pause = read_corpus_pause(scope=scope)
        if pause is not None:
            if not watch_routing._pause_retains_corpus_work(pause):
                self._release_replay_claims(scope)
                return QueueOutcome.DROP
            return QueueOutcome.DEFER
        if isinstance(payload, watch_routing._CorpusRecoveryRequest):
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
                    return watch_routing.refused_queue_outcome()
                t_enumerate = time.perf_counter()
                paths = watch_routing._workspace_inventory_paths(config)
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
                    return watch_routing.refused_queue_outcome()
                applied = self._apply_delta(path, config)
                if applied is None:
                    return QueueOutcome.DEFER
                if not applied:
                    failed.append(path)
            pause = read_corpus_pause(scope=scope)
            if pause is not None:
                # A config pause that lands during the pass retains the whole
                # dirty scope. A hard-refresh pause consumes it because its
                # required authoritative inventory covers every path.
                if not watch_routing._pause_retains_corpus_work(pause):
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
                if isinstance(payload, watch_routing._CorpusRecoveryRequest)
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
                watch_events.append_reindex_event({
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
            return QueueRetry(watch_routing._CorpusRecoveryRequest(
                config=config,
                paths=remaining,
                inventory_count=inventory_count,
                retried=remaining,
            ))
        watch_events.append_reindex_event({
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
                return watch_routing.refused_queue_outcome()
            # ``scope`` is one consented physical root, not a changed file:
            # overflow collapsed the per-file observations, so no positive-removal
            # evidence exists to pass. The route scan is authoritative only for
            # that root; sibling roots in the same consent unit remain untouched.
            # Missing records withdraw through multi-epoch absence confirmation —
            # one recovery pass must not fabricate deletion evidence it never saw.
            if not self._native_sync.apply_event(Path(scope), sources):
                return QueueOutcome.RETRY
        watch_events.append_reindex_event({
            'kind': 'native_watcher_recovered',
            'scope': scope,
            'recovery': 'native-source-reconciliation',
        })
        return QueueOutcome.APPLIED

    def snapshot(self) -> dict[str, object]:
        with self._change_queues_lock:
            corpus = self._corpus_queue
            native = self._native_queue
        return {
            'corpus': corpus.snapshot() if corpus is not None else None,
            'native': native.snapshot() if native is not None else None,
        }

    def close(self, *, drain: bool = False, timeout: float = 2.0) -> None:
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
            except Exception as exc:  # noqa: BLE001 - collected and raised with the other shutdown failures
                failures.append(exc)
            else:
                with self._change_queues_lock:
                    if lane == 'corpus':
                        self._corpus_queue = None
                    else:
                        self._native_queue = None
        if failures:
            raise ExceptionGroup('change queues have not finished draining', failures)
