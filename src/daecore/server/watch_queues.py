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

# A record missing from a readable source leaves only on a second readable
# look at least the quiet window later. Without another file event, that look
# comes this long after the first instead of at the daily discovery pass.
NATIVE_REMOVAL_RECHECK_SECONDS = 3 * 60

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
        self._pending_replays: dict[str, tuple[Path, object]] = {}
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


    def pending_replays(self, paths=()) -> list[tuple[Path, object]]:
        """Keep a separate token for each new delivery of a path that routing deferred."""
        with self._change_queues_lock:
            for path in paths:
                self._pending_replays[os.path.normcase(str(path))] = path, object()
            return list(self._pending_replays.values())

    def acknowledge_replay(self, path: Path, token: object) -> None:
        key = os.path.normcase(str(path))
        with self._change_queues_lock:
            current = self._pending_replays.get(key)
            if current is not None and current[1] is token:
                self._pending_replays.pop(key)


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
                    path_batch=self._serving.file_turns.drain_index,
                    recover=self._recover_corpus_scope,
                    on_overflow=self._corpus_overflow,
                    on_error=watch_events._queue_error,
                    on_exhausted=self._corpus_queue_exhausted,
                    on_rearmed=self._corpus_scope_rearmed,
                    merge_scope_retry=watch_routing._merge_corpus_scope_retry,
                    blocked_cooldown_seconds=BLOCKED_SCOPE_COOLDOWN_SECONDS,
                )
                self._corpus_queue = queue
            return queue

    def _corpus_overflow(self, scope, dropped):
        watch_events._on_corpus_queue_overflow(scope, dropped)
        config = self._watcher._workspace_config_map().get(scope)
        if config is not None:
            self._watcher._files_lost(config.repo_root, 'queue-overflow')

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

    def recheck_native_removals(self, sources) -> None:
        """Queue the second look at each source a record awaits removal in.

        Keyed by the source folder, which still exists, the look rereads the
        source and never counts as a deletion by itself.
        """
        queue = self.native_queue(self._serving.config())
        if queue is None:
            return
        for source in sources:
            queue.enqueue(str(source.path), scope=str(source.path), payload=(source,),
                          delay_seconds=NATIVE_REMOVAL_RECHECK_SECONDS)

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
        key = os.path.normcase(str(abs_path))
        # Success settles only the retry owed when this apply began. A
        # publication during the apply owes a newer retry, which must survive.
        with self._change_queues_lock:
            owed = self._pending_replays.get(key)
        applied = self._mutation.apply_delta_event(abs_path, config, replay=replay)
        if applied:
            with self._change_queues_lock:
                if owed is not None and self._pending_replays.get(key) is owed:
                    self._pending_replays.pop(key)
        return applied

    def _apply_corpus_queued_event(self, abs_path: str, scope: str, config: Config):
        """Apply one corpus path under the workspace config resolved at enqueue."""
        from daecore.corpus_pause import read_corpus_pause
        from daecore.server.change_queue import QueueOutcome

        if self._scope_workspace_disabled(scope) or self._serving.document_write_withheld(scope):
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

    def _recover_corpus_scope(self, scope: str, payload):
        from daecore.daemon.quiescence import background_mutation_unit
        from daecore.server.change_queue import QueueOutcome

        del payload  # Re-resolve the scope in the current registry.
        if self._scope_workspace_disabled(scope):
            return QueueOutcome.DROP
        with background_mutation_unit('live-reindex-watcher') as admitted:
            if not admitted:
                return watch_routing.refused_queue_outcome()
            config = self._watcher._workspace_config_map().get(scope)
            if config is None:
                return QueueOutcome.DEFER
            outcome = self._mutation.reconcile(config, trigger='overflow')
            if outcome in {'contract', 'index-fault'}:
                return QueueOutcome.DROP
            if outcome in {'complete', 'held', 'waiting'}:
                self._release_replay_claims(scope)
                return QueueOutcome.APPLIED
            return QueueOutcome.DEFER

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
