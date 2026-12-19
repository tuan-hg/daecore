"""The observer of consented agent-memory folders, independent of the workspaces' one."""
from __future__ import annotations

import os
import threading

from daecore.config import Config
from daecore.relay_support.diagnostics import stderr_note
from daecore.server.watch import event_log, update_policy
from daecore.server.watch.intake import EventIntake
from daecore.server.watch.native_sources import NativeSources
from daecore.server.watch.native_sync import NativeSync
from daecore.server.watch.observer_lifetime import (
    ObserverLifetime,
    ObserverPlan,
    StartedObservation,
)

# Seconds between retries of a stopped native observer's failed cleanup.
_RETIRE_RETRY_SECONDS = 30.0


class NativeWatch:
    """Watch the consented memory sources. A problem with the workspaces' observer must not strand them."""

    def __init__(self, serving, sources: NativeSources, intake: EventIntake, native_sync: NativeSync, *,
                 stopping: threading.Event) -> None:
        self._serving = serving
        self._sources = sources
        self._intake = intake
        self._native_sync = native_sync
        self._stopping = stopping
        self.lifetime = ObserverLifetime('native', stopping, self._report_failure)
        # Failures recorded since coverage was last whole. The one-second
        # tick retries a failing start or watch, and each records once.
        self._recorded: set[str] = set()
        self._recorded_lock = threading.Lock()

    def start(self) -> None:
        """Boot native-memory reconciliation: one startup pass, then a daily loop.

        Deliberately independent of the corpus file watcher. Behind its early returns,
        such as no resolved corpus watch specs or a failed ``Observer.start()``, each
        corpus-side problem would silently take native memory down with it.

        Idempotent and best-effort: never raises into boot.
        """
        if self._stopping.is_set():
            return
        try:
            config = self._serving.config()
        except Exception as exc:  # noqa: BLE001 — native sync must not fail boot
            stderr_note(
                f"daecore: native memory sync boot skipped ({exc})"
            )
            return
        if not update_policy.automatic_sync_enabled():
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
        for start in (self._native_sync.start, self._start_observer):
            try:
                start(config)
            except Exception as exc:  # noqa: BLE001 - one native service failing must not stop the other
                stderr_note(f"daecore: native memory service start failed ({exc})")

    def _start_observer(self, config: Config) -> None:
        """Start the consented observer under its existing independent policy."""
        if self._stopping.is_set() or not update_policy.automatic_sync_enabled():
            return
        self.lifetime.start(
            lambda: ObserverPlan(config, self._sources.watch_specs(config), self._intake.memory_handler),
            self._started,
        )

    def _started(self, started: StartedObservation) -> None:
        observer = started.observer
        event_log.append_reindex_event({
            'kind': 'native_watcher_started', 'pid': os.getpid(),
            'watch_count': started.count, 'requested_watch_count': started.requested,
        })
        self._serving.run_background(
            f'daecore-native-watcher-supervisor-{id(observer)}',
            lambda: self.lifetime.supervise(observer), supervisor=True,
        )

    def ensure_coverage(self) -> None:
        """Reconcile native watches after consent changes without a restart."""
        if self._stopping.is_set() or not update_policy.automatic_sync_enabled():
            return
        if not self.lifetime.running:
            try:
                config = self._serving.config()
            except Exception:  # noqa: BLE001 - the next lifecycle tick retries
                return
            if self.lifetime.retire_stopped(_RETIRE_RETRY_SECONDS):
                self._start_observer(config)
            return
        if self.lifetime.native_coverage(self._sources.watch_specs):
            with self._recorded_lock:
                self._recorded.clear()

    def _report_failure(self, stage: str, detail=None, path=None) -> None:
        """Record a failure once until native coverage is whole again."""
        if stage == 'schedule_start':
            return  # Partial initial coverage is reported by its count.
        error = {
            'construct': f'native watcher could not be constructed: {detail}',
            'empty': 'every native-memory watch failed to schedule',
            'cleanup': f'observer cleanup incomplete: {detail}',
            'exit': 'observer thread terminated',
            'remove': f'cannot stop obsolete native-memory watch {path}: {detail}',
            'schedule': f'cannot watch {path}: {detail}',
        }.get(stage, str(detail))
        with self._recorded_lock:
            if error in self._recorded:
                return
            self._recorded.add(error)
        event_log.native_watcher_failed(error)
