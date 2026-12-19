"""The observer of workspace folders: start it, keep its roots current and find what changed before it watched."""
from __future__ import annotations

import os
import threading
from collections.abc import Callable

from daecore.relay_support.diagnostics import stderr_note
from daecore.server.watch import event_log, update_policy
from daecore.server.watch.intake import EventIntake
from daecore.server.watch.observer_lifetime import (
    ObserverLifetime,
    ObserverPlan,
    StartedObservation,
)
from daecore.server.watch.rescans import Rescans
from daecore.server.watch.workspaces import WatchedWorkspaces

# Retries of a newly watched root's failed catch-up sweep before the next start.
_NEW_ROOT_SWEEP_RETRIES = 3


class CorpusWatch:
    """Watch every serving workspace's root with one observer.

    ``compare`` compares the watched workspaces, or only those at ``roots``, and
    ``catch_up`` does so and delivers the events still owed. ``retry_through``
    gives what asks for coverage again later.
    """

    def __init__(self, serving, workspaces: WatchedWorkspaces, intake: EventIntake, rescans: Rescans, *,
                 stopping: threading.Event, compare: Callable, catch_up: Callable[[], None]) -> None:
        self._serving = serving
        self._workspaces = workspaces
        self._intake = intake
        self._rescans = rescans
        self._stopping = stopping
        self._compare, self._catch_up = compare, catch_up
        self._retry_later: Callable[[], None] = lambda: None
        self.lifetime = ObserverLifetime('corpus', stopping, self._report_failure)

    def retry_through(self, retry_later: Callable[[], None]) -> None:
        self._retry_later = retry_later

    def start(self) -> None:
        """Start one owned observer, then replay the gap outside its startup lock."""
        started = self.lifetime.start(self._plan, self._started)
        if started is None:
            return
        observer = started.observer
        # The observer is published. Its shutdown lock must not cover the disk
        # sweep; serving ownership keeps resources alive even for direct callers.
        from daecore.server.work import ServingClosed

        try:
            with self._serving.request():
                # Each observer has its own supervisor: a stopped one's may
                # still be returning when its replacement starts.
                self._serving.run_background(
                    f'daecore-watcher-supervisor-{id(observer)}',
                    lambda: self.lifetime.supervise(observer, lambda: self._retry_later()),
                    supervisor=True,
                )
                self._catch_up()
        except ServingClosed:
            return  # Shutdown owns the already-published observer.
        except Exception as e:  # noqa: BLE001 - the next sweep retries
            stderr_note(f"daecore: startup file comparison deferred ({e})")

    def _plan(self) -> ObserverPlan | None:
        config = self._serving.config()
        if not update_policy.automatic_sync_enabled():
            return None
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
            event_log.watcher_failed(f'watchdog dependency could not be loaded: {exc}')
            return None
        try:
            # Decide before resolving/caching the routing view. A root can
            # finish verification during this check; its owner will retry
            # coverage after this startup lock is released.
            entries = self._workspaces.registry().serving_workspaces()
            if entries and not any(self._workspaces.verified(entry) for entry in entries):
                event_log.append_reindex_event({
                    'kind': 'watcher_deferred', 'reason': 'workspace_verification',
                    'workspace_count': len(entries), 'pid': os.getpid(),
                })
                return None
            specs = self._workspaces.watch_specs(config)
        except Exception as exc:  # noqa: BLE001 — record the enabled boot failure
            event_log.watcher_failed(f'watch directories could not be resolved: {exc}')
            return None
        return ObserverPlan(config, specs, self._intake.workspace_handler, _nothing_to_watch,
                            on_lost=self._rescans.events_lost)

    def _started(self, started: StartedObservation) -> None:
        config, scheduled_specs = started.config, started.specs
        # The lifecycle availability monitor owns the boot-time baseline.
        # Do not reseed it here: this watcher may start after a config rebuild
        # discovered a returned root, and folding that transition into a new
        # baseline would lose the pending workspace catch-up.
        # Recovery marker for doctor's event-log view: a successful start clears
        # any prior watcher_failed. After a failed start or the observer
        # thread's death, workspace coverage re-enters this path every 5 s
        # until a start succeeds.
        event_log.append_reindex_event({
            'kind': 'watcher_started',
            'pid': os.getpid(),
            'watch_count': len(scheduled_specs),
            'requested_watch_count': started.requested,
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

    def refresh(self) -> bool:
        """Reconcile coverage after a workspace's root or availability changed; False asks for another try."""
        if not update_policy.automatic_sync_enabled() or self._stopping.is_set():
            return True
        if self._serving.index_build_in_progress():
            return False
        if not self.lifetime.running and not self._workspaces.registry().serving_workspaces():
            return True
        return self.ensure_coverage()

    def ensure_coverage(self) -> bool:
        """Reconcile corpus watches with the fully published routing view.

        Config reconciliation may finish before the file watcher starts, or may
        make a previously unavailable workspace routable while an observer is
        already running. In the first case the ordinary start path owns setup; in
        the second, retire obsolete watches and add uncovered roots, replaying
        edits made before each new root's watch existed; a failed replay is
        retried by later passes, at most three times. Calling this before
        publication would race live policy against the served generation, so only
        a finished policy change and a workspace's lifecycle call it.
        """
        change = self.lifetime.corpus_coverage(self._workspaces.watch_specs, self._workspaces.roots_to_keep, self.start)
        if not change.roots:
            return change.covered
        retry = self.lifetime.finish_sweep(change.roots, self._looked_at(change.roots), _NEW_ROOT_SWEEP_RETRIES)
        if retry:
            # A publication callback ignores this result; the lifecycle repeats
            # incomplete coverage every five seconds.
            self._retry_later()
        return change.covered and not retry

    def _looked_at(self, roots) -> bool:
        """Compare workspaces whose roots are newly watched. Edits made before a root's watch existed, such as during
        `add`, have no event; find them as the startup sweep does. Only a walk that may succeed soon, one put off and
        one that failed are repeated. A workspace another walk holds is owed a sweep, which a later walk answers, and
        any other next step belongs to someone else."""
        from daecore.retrieval.file_turns import NextStep, Walked

        try:
            ends = self._compare('startup', roots=roots).values()
        except Exception as exc:  # noqa: BLE001 - the caller retries
            stderr_note(f'daecore: new workspace sweep skipped ({exc})')
            return False
        return all(isinstance(end, Walked) and end.next_step not in {NextStep.RETRY_SOON, NextStep.LATER} for end in ends)

    def _report_failure(self, stage: str, detail=None, path=None) -> None:
        notes = {
            'schedule': f'daecore live-reindex: cannot watch {path} ({detail}); skipping',
            'schedule_start': f'daecore live-reindex: cannot watch {path} ({detail}); skipping',
            'remove': f'daecore live-reindex: cannot retire watch {path} ({detail})',
            'resolve': f'daecore live-reindex: refreshed watch coverage could not be resolved ({detail})',
            'empty': 'daecore live-reindex: no watch could be scheduled; it is tried again automatically',
            'start': f'daecore live-reindex: Observer.start failed ({detail}); it is tried again automatically',
            'exit': 'daecore: live reindex watcher stopped; it starts again automatically',
        }
        failures = {
            'empty': 'every watch failed to schedule',
            'start': str(detail),
            'exit': 'observer thread terminated',
            'construct': f'watcher could not be constructed: {detail}',
            'cleanup': f'observer cleanup incomplete: {detail}',
        }
        if stage in notes:
            stderr_note(notes[stage], bounded=stage == 'exit')
        if stage in failures:
            event_log.watcher_failed(failures[stage])


def _nothing_to_watch() -> None:
    stderr_note(
        "daecore: automatic sync is on but no source dirs resolved; "
        "skipping watcher."
    )
    event_log.watcher_failed('no source directories resolved to watch')
