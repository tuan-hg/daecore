"""Bring workspaces under changed settings in the background: what waits, its one worker and when it tries again."""
from __future__ import annotations

import threading
import time

from daecore import exception_text
from daecore.relay_support.diagnostics import stderr_note

_POLICY_UNIT = 'live-reindex-watcher'
# The scope that stands for every workspace.
EVERY_WORKSPACE = '*'
_LONGEST_WAIT_SECONDS = 60.0


def automatic_sync() -> bool:
    """Whether Daecore may update workspaces by itself. A policy that cannot be read says no."""
    from daecore.daemon.sync_policy import SyncPolicyError, read_sync_policy

    try:
        return read_sync_policy().automatic
    except SyncPolicyError:
        return False


def _paused() -> bool:
    from daecore.corpus_pause import read_corpus_pause

    try:
        return read_corpus_pause(scope=EVERY_WORKSPACE) is not None
    except OSError:
        return True


class PolicyDispatch:
    """The workspaces whose changed settings are still to be applied. While ``held``, they wait for a refresh to build
    an index that this release can update."""

    def __init__(self, *, serving, apply_workspace_policy, apply_all_workspace_policies, synchronous: bool, held: bool,
                 clock=time.monotonic, retry_base_seconds: float = 1.0) -> None:
        self._serving = serving
        self._apply_workspace_policy = apply_workspace_policy
        self._apply_all_workspace_policies = apply_all_workspace_policies
        self._synchronous = synchronous
        self._clock = clock
        self._retry_base_seconds = retry_base_seconds
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._retry_after = 0.0
        self.held = held
        self.pending: set[str] = set()
        self.failures = 0

    def queue(self, scope: str) -> None:
        """Apply the settings of one workspace, or of every workspace, as soon as possible."""
        with self._lock:
            self._add(scope)
            self.failures, self._retry_after = 0, 0.0
        if not self.held:
            self._start_worker()

    def park(self, scope: str) -> None:
        """Remember ``scope`` for :meth:`resume`."""
        with self._lock:
            self._add(scope)

    def forget(self) -> None:
        with self._lock:
            self.pending.clear()

    def resume(self) -> None:
        if not self.held and automatic_sync():
            self._start_worker()

    def retry_if_due(self) -> None:
        if self.held or not automatic_sync():
            return
        with self._lock:
            due = bool(self.pending) and self._clock() >= self._retry_after
        if due:
            self._start_worker()

    def wait_idle(self, timeout: float = 30.0) -> None:
        """Join any work in flight (test synchronization)."""
        worker = self._worker
        if worker is not None:
            worker.join(timeout)

    def _add(self, scope: str) -> None:
        if scope == EVERY_WORKSPACE:
            self.pending = {EVERY_WORKSPACE}
        elif EVERY_WORKSPACE not in self.pending:
            self.pending.add(scope)

    def _start_worker(self) -> None:
        from daecore.security.lock_state import snapshot as lock_snapshot

        # Locked diagnostic mode serves health without opening encrypted content. The work waits until content
        # access returns instead of failing again and again.
        if self._serving.snapshot().stopping or lock_snapshot().locked or _paused():
            return
        if self._synchronous:
            self._run()
            return
        with self._lock:
            if not self.pending or (self._worker is not None and self._worker.is_alive()):
                return
            self._worker = threading.Thread(target=self._run, name='daecore-config-rebuild', daemon=True)
            self._worker.start()

    def _run(self) -> None:
        """Keep the whole dispatch alive through its last receipt."""
        from daecore.server.work import ServingClosed

        try:
            with self._serving.request():
                self._drain()
        except ServingClosed:
            # Shutdown won before the work began. The next start compares the settings with the index again.
            with self._lock:
                self._worker = None

    def _drain(self) -> None:
        while (scope := self._next()) is not None:
            applied = self._apply(scope)
            if not applied:
                self._put_back(scope, failed=applied is False)
                return
            with self._lock:
                self.failures, self._retry_after = 0, 0.0

    def _next(self) -> str | None:
        """Take the next scope. The worker ends without one, also when ``sync --off`` has parked what is left."""
        automatic = automatic_sync()
        with self._lock:
            if not automatic or not self.pending:
                self._worker = None
                return None
            return self.pending.pop()

    def _put_back(self, scope: str, *, failed: bool) -> None:
        """Try ``scope`` again later. Only a failure makes the wait grow: maintenance or another operation can refuse
        the work without anything being wrong with it."""
        with self._lock:
            self._add(scope)
            wait = self._retry_base_seconds
            if failed:
                self.failures += 1
                wait = min(_LONGEST_WAIT_SECONDS, wait * 2 ** min(self.failures - 1, 6))
            self._retry_after = self._clock() + wait
            self._worker = None

    def _apply(self, scope: str) -> bool | None:
        """Apply one scope: False when it failed, and None when it was refused for now."""
        from daecore.daemon.quiescence import background_mutation_unit

        try:
            with background_mutation_unit(_POLICY_UNIT, trace_routine_lifecycle=False) as admitted:
                if not admitted:
                    return None
                applied = (self._apply_all_workspace_policies() if scope == EVERY_WORKSPACE
                           else self._apply_workspace_policy(scope))
        except Exception as exc:  # noqa: BLE001 - a failed scope must not end the dispatch
            stderr_note(f'daecore config-observer: rebuild for {scope!r} failed ({exception_text.reason(exc)})')
            return False
        if applied is None:
            return None
        if not applied:
            stderr_note(f'daecore config-observer: rebuild for {scope!r} was not published; it remains pending')
        return bool(applied)


__all__ = ['EVERY_WORKSPACE', 'PolicyDispatch', 'automatic_sync']
