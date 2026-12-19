"""File-system event pipeline for live index updates.

Watchdog monitors source directories resolved from the configuration authority. Each
file-system event routes into a bounded coalescing change queue
(``server.watch.change_queue``) that collapses repeat edits behind a quiet window,
retries transient failures with bounded attempts, escalates overload to an
authoritative workspace rescan, and defers fenced work without consuming its
retry budget. The served file-turn dispatcher applies document edits to the
current generation. Applied events are emitted to a JSONL log for downstream
consumers.

WatcherService owns both observers and queues within one serving lifetime.
It reports observer failures, reconciles coverage on maintenance ticks, and
drains accepted work before releasing its resources at shutdown.
"""

from __future__ import annotations

import threading
import time

from daecore import exception_text
from daecore.server.watch import event_log, health, update_policy
from daecore.server.watch.corpus_mutation import CorpusMutation
from daecore.server.watch.corpus_watch import CorpusWatch
from daecore.server.watch.intake import EventIntake
from daecore.server.watch.native_sources import NativeSources
from daecore.server.watch.native_sync import NativeSync
from daecore.server.watch.native_watch import NativeWatch
from daecore.server.watch.observer_lifetime import WatcherAutomation
from daecore.server.watch.queues import WatchQueues
from daecore.server.watch.rescans import Rescans
from daecore.server.watch.settings_updates import SettingsUpdates
from daecore.server.watch.workspaces import WatchedWorkspaces


class WatcherService:
    """Own event admission, both queues, observer workers, and shutdown."""

    def __init__(self, serving) -> None:
        self._serving = serving
        self._stopping = stopping = threading.Event()
        workspaces, sources = WatchedWorkspaces(serving), NativeSources()
        # A full native-memory sync covers every scope a failure blocked.
        self._native_sync = NativeSync(
            serving, stopping,
            on_reconciled=lambda: self._queues.unblock_native_scopes(),
            on_pending_removal=lambda sources: self._queues.recheck_native_removals(sources),
        )
        self._workspaces = workspaces
        self._rescans = Rescans(serving, workspaces, stopping)
        self._mutation = CorpusMutation(workspaces, serving, stopping=stopping)
        self._queues = WatchQueues(
            workspaces, serving, stopping=stopping,
            native_sync=self._native_sync, mutation=self._mutation, rescans=self._rescans,
        )
        self._intake = EventIntake(
            serving, workspaces, sources, queues=self._queues, mutation=self._mutation, rescans=self._rescans,
        )
        self._corpus = CorpusWatch(
            serving, workspaces, self._intake, self._rescans, stopping=stopping,
            compare=self.reconcile_documents, catch_up=self._catch_up,
        )
        self._native = NativeWatch(serving, sources, self._intake, self._native_sync, stopping=stopping)
        self._settings = SettingsUpdates(serving, workspaces, self._mutation, cover=self._corpus.ensure_coverage)
        self._lifecycle = None

    def start_corpus(self) -> None:
        """Watch the registered workspaces and replay what changed before."""
        self._corpus.start()

    def start_native(self) -> None:
        """Synchronize consented agent memory and keep it current. Never raises into boot."""
        self._native.start()

    def _catch_up(self) -> None:
        self.reconcile_documents('startup')
        self._intake.deliver_owed(self._queues.pending_replays())

    def reconcile_corpus(self, *, on_available=None) -> None:
        """Wake bounded availability checks without touching source roots on this tick.

        ``on_available`` rescans one workspace. It is given once the settings observer runs, from the second tick on."""
        if self._stopping.is_set():
            return
        automatic = update_policy.automatic_sync_enabled()
        if automatic:
            # A quiet workspace has no new event after a manual refresh. The
            # daemon's existing maintenance tick owns recovery; health only
            # reports the queue and never schedules index changes.
            self._queues.unblock_recovered_scopes()
        if automatic and self._corpus.lifetime.running:
            self._serving.run_background('daecore-file-turns', lambda: self.reconcile_documents('timer'))
        else:
            self._serving.file_turns.close()
        self._wake_lifecycle(on_available)
        owed = self._queues.pending_replays()
        if owed:
            # Route deferred hints on the worker so a slow workspace cannot block the tick.
            self._serving.run_background('daecore-watch-hint-replay', lambda: self._intake.deliver_owed(owed))
        if on_available is not None:
            self._rescans.hand_over(on_available)

    def _wake_lifecycle(self, on_available) -> None:
        if self._lifecycle is None:
            from daecore.server.workspace_lifecycle import WorkspaceLifecycle

            self._lifecycle = lifecycle = WorkspaceLifecycle(
                self._serving, on_change=self._workspaces.invalidate, on_watch=self._corpus.refresh,
            )
            self._workspaces.verify_with(lifecycle.verified_for_watching)
            self._corpus.retry_through(lifecycle.queue_coverage)
        self._lifecycle.wake(on_available=on_available)

    def reconcile_native_coverage(self) -> None:
        """Reconcile native watches after consent changes without a restart."""
        self._native.ensure_coverage()

    def reconcile_documents(self, trigger: str, *, roots=None) -> dict[str, object]:
        """Compare each watched workspace, or only those at ``roots``, and read what is owed. Answers how each ended."""
        return self._mutation.reconcile_watched(trigger, roots=roots)

    def apply_workspace_policy(self, scope: str) -> bool | None:
        """Apply the policy of one workspace; True when finished, None when an expected fence deferred it.

        While it runs, health reports its progress."""
        return self._settings.apply(scope)

    def apply_all_workspace_policies(self) -> bool | None:
        """Apply the policy of every enabled workspace; None when an expected fence deferred it.

        While it runs, health reports its progress."""
        return self._settings.apply_all()

    def native_sync_failure_count(self) -> int:
        """The count visible to an agent, without private paths or error text."""
        return self._native_sync.sync_failures()[1]

    def snapshot(self) -> dict[str, object]:
        """Cheap JSON-ready watcher coverage, backlog, and durable pause state."""
        automation = WatcherAutomation(*update_policy.automatic_sync_state(), self._stopping.is_set())
        queues = self._queues.snapshot()
        return {
            'corpus': health.corpus(
                automation, self._corpus.lifetime.status(), queues['corpus'], self._settings.progress),
            'native_memory': health.native_memory(
                automation, self._native.lifetime.status(), queues['native'], self._native_sync),
            'configuration': health.configuration(),
            'workspace_lifecycle': (
                self._lifecycle.snapshot() if self._lifecycle is not None else {'errors': {}, 'pending': []}
            ),
        }

    def close(self, *, timeout: float = 10.0) -> None:
        """Fence startup, stop both observers, and close bounded queues."""
        deadline = time.monotonic() + max(0.0, timeout)
        self._stopping.set()

        def remaining() -> float:
            return max(0.0, deadline - time.monotonic())

        lifecycle = self._lifecycle
        steps = [] if lifecycle is None else [lambda: lifecycle.close(timeout=remaining())]
        steps += [
            lambda: self._corpus.lifetime.close(deadline),
            lambda: self._native.lifetime.close(deadline),
            lambda: self._queues.close(drain=True, timeout=remaining()),
        ]
        failures = []
        for step in steps:
            try:
                step()
            except Exception as exc:  # noqa: BLE001 - collected and raised with the other shutdown failures
                failures.append(exc)
        if failures:
            for exc in failures:
                event_log.watcher_failed(f'shutdown incomplete: {exception_text.reason(exc)}')
            raise ExceptionGroup('file watcher shutdown is incomplete', failures)
