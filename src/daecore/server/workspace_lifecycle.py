"""Observe roots independently of sync; serialize admitted move/removal work.

The daemon tick only wakes this owner. Filesystem calls live in bounded helper
processes; generation work runs separately so a busy index never stops root
observation. Durable registry states, not this queue, own restart recovery.

Health names a failed move or removal until it succeeds. When the workspace no
longer needs that action, the failure clears once recovery finds nothing left
unfinished; a healthy root alone cannot prove that.
"""
from __future__ import annotations

import threading
import time

from daecore import exception_text
from daecore.relay_support.diagnostics import stderr_note
from daecore.workspace.availability import record_observation, removal_due
from daecore.workspace.identity import root_key
from daecore.workspace.probes import RootProbePool, probe_workspaces
from daecore.workspace.registry import load_registry_cached


def _other_fault(faults: dict, source: str) -> dict:
    """What a report from ``source`` leaves alone: a probe keeps the action fault, an action the probe fault."""
    return {key: value for key, value in faults.items() if (key == 'probe') != (source == 'probe')}


class WorkspaceLifecycle:
    def __init__(self, serving, *, on_change, on_watch=None, clock=time.time):
        self._serving = serving
        self._on_change = on_change
        self._on_watch = on_watch
        self._clock = clock
        self._on_available = None
        self._stop = threading.Event()
        self._action_wake = threading.Event()
        self._lock = threading.Lock()
        self._poll_lock = threading.Lock()
        self._pool = RootProbePool()
        self._observed = {}
        self._action_thread = None
        self._actions = {}
        self._inflight = set()
        self._retry_after = {}
        self._dispatched = set()
        self._errors = {}
        self._coverage_pending = False
        self._coverage_after = 0.0
        self._automatic = None

    def wake(self, *, on_available=None) -> None:
        if self._stop.is_set() or not self._poll_lock.acquire(blocking=False):
            return
        try:
            self._on_available = on_available
            registry = load_registry_cached()
            for entry, observation in self._pool.poll(registry.workspaces, interval=5.0):
                try:
                    self._observe(entry, observation)
                except Exception as exc:  # noqa: BLE001 - one workspace cannot discard the rest of the batch
                    self._error(entry.workspace_id, exception_text.reason(exc), source='probe')
            registry = load_registry_cached()
            self._schedule_ready_work(registry)
            with self._lock:
                self._errors.pop('registry', None)
                live_ids = {entry.workspace_id for entry in registry.workspaces}
                for mapping in (self._observed, self._actions, self._retry_after, self._errors):
                    for key in set(mapping) - live_ids - {'watch-coverage', 'registry'}:
                        mapping.pop(key, None)
        except Exception as exc:  # noqa: BLE001 - the next tick retries; health retains the fault
            self._error('registry', exception_text.reason(exc))
        finally:
            self._poll_lock.release()

    def _error(self, workspace_id: str, error: object, *, source: str = 'action') -> None:
        """Keep the probe fault and the latest action's fault, named by that action."""
        detail = str(error)
        with self._lock:
            previous = self._errors.get(workspace_id, {})
            self._errors[workspace_id] = {**_other_fault(previous, source), source: detail}
        if previous.get(source) != detail:
            stderr_note(f'daecore workspace lifecycle: {workspace_id}: {detail}')

    def _clear_error(self, workspace_id: str, source: str) -> None:
        with self._lock:
            remaining = _other_fault(self._errors.get(workspace_id, {}), source)
            if remaining:
                self._errors[workspace_id] = remaining
            else:
                self._errors.pop(workspace_id, None)

    def snapshot(self) -> dict:
        from daecore.workspace.availability import status_rows

        with self._lock:
            result = {'errors': dict(self._errors), 'pending': sorted(set(self._actions) | self._inflight)}
        try:
            result['workspaces'] = status_rows(load_registry_cached())
        except (OSError, ValueError) as exc:
            result['workspaces'] = ()
            result['errors']['registry'] = {'action': str(exc)}
        return result

    def verified_for_watching(self, entry) -> bool:
        """Watch startup never walks a root this daemon has not yet checked."""
        with self._lock:
            sample = self._observed.get(entry.workspace_id)
        return (sample is not None
                and sample[1].state == 'present'
                and sample[1].identity == entry.root_identity
                and root_key(sample[1].path) == root_key(entry.root_path))

    def _observe(self, entry, observation) -> None:
        from daecore.daemon.quiescence import background_mutation_unit

        with background_mutation_unit('workspace-availability', trace_routine_lifecycle=False) as admitted:
            if not admitted or self._stop.is_set():
                return
            updated = record_observation(entry, observation, now=self._clock())
        if updated is None:
            return
        with self._lock:
            prior = self._observed.get(entry.workspace_id)
            self._observed[entry.workspace_id] = (updated, observation)
        if updated != entry or prior != (updated, observation):
            self._on_change()
            self.queue_coverage()
        if observation.detail:
            self._error(entry.workspace_id, observation.detail, source='probe')
        elif root_key(observation.path) == root_key(updated.root_path):
            self._clear_error(entry.workspace_id, 'probe')
        if (updated.availability != 'removing' and observation.state == 'present'
                and root_key(observation.path) != root_key(updated.root_path)):
            self._queue(updated, observation)
        elif removal_due(updated, observation, now=self._clock()):
            self._queue(updated, None)
        elif updated.availability != 'removing':
            self._settle(updated)

    def _settle(self, entry) -> None:
        """Queue the recovery check that clears a failed action no longer needed."""
        with self._lock:
            failed = next((key for key in self._errors.get(entry.workspace_id, {}) if key != 'probe'), None)
        if failed is not None:
            self._queue(entry, None, settles=failed)

    def _schedule_ready_work(self, registry) -> None:
        from daecore.daemon.sync_policy import read_sync_policy

        # Disabled workspaces may track a verified move, but never enqueue
        # catchup, begin expiry or enable themselves.
        callback = self._on_available
        automatic = read_sync_policy().automatic
        if automatic != self._automatic:
            self._automatic = automatic
            self.queue_coverage()
        current = {(entry.workspace_id, entry.availability_revision) for entry in registry.workspaces}
        self._dispatched.intersection_update(current)
        for entry in registry.workspaces:
            if entry.availability == 'removing':
                self._queue(entry, None)
            elif entry.availability == 'catchup' and not entry.disabled and automatic and callback is not None:
                key = (entry.workspace_id, entry.availability_revision)
                if key not in self._dispatched:
                    callback(entry.workspace_id)
                    self._dispatched.add(key)

    def _queue(self, entry, observation, *, settles: str | None = None) -> None:
        """Queue a move to the observed root, or with no observation a removal.

        ``settles`` names a failed action to clear instead of acting.
        """
        with self._lock:
            if (self._stop.is_set() or entry.workspace_id in self._inflight
                    or time.monotonic() < self._retry_after.get(entry.workspace_id, 0)):
                return
            self._actions[entry.workspace_id] = (entry, observation, settles)
            self._start_actions()
        self._action_wake.set()

    def _start_actions(self) -> None:
        if self._action_thread is None or not self._action_thread.is_alive():
            self._action_thread = threading.Thread(target=self._run_actions, name='daecore-workspace-lifecycle', daemon=True)
            self._action_thread.start()

    def queue_coverage(self) -> None:
        """Reconcile watch coverage on the action thread, every 5 s until it completes."""
        if self._on_watch is None or self._stop.is_set():
            return
        with self._lock:
            self._coverage_pending = True
            self._coverage_after = 0.0
            self._start_actions()
        self._action_wake.set()

    def _confirm_absence(self, entry) -> bool:
        observation = probe_workspaces((entry,))[entry.workspace_id]
        if observation.state != 'missing':
            record_observation(entry, observation, now=self._clock())
            self._on_change()
            return False
        from daecore.workspace.availability import MISSING_GRACE_SECONDS

        current = load_registry_cached().get(entry.workspace_id)
        return (current == entry and not entry.disabled and entry.missing_since > 0
                and self._clock() >= entry.missing_since + MISSING_GRACE_SECONDS)

    def _run_actions(self) -> None:
        from daecore.daemon.quiescence import background_mutation_unit
        from daecore.retrieval.workspace_withdrawal import finish_removal
        from daecore.server.work import ServingClosed
        from daecore.workspace.availability import request_removal
        from daecore.workspace.reattach import plan_reattach, run_reattach
        from daecore.workspace.recovery import recover_workspace_configuration

        while not self._stop.is_set():
            with self._lock:
                coverage = False
                kind = 'action'
                workspace_id = next((key for key in self._actions
                                     if time.monotonic() >= self._retry_after.get(key, 0)), None)
                if workspace_id is not None:
                    entry, observation, settles = self._actions.pop(workspace_id)
                    kind = settles or ('removal' if observation is None else 'move')
                    self._inflight.add(workspace_id)
                elif self._coverage_pending and time.monotonic() >= self._coverage_after:
                    workspace_id = 'watch-coverage'
                    coverage = True
                    self._coverage_pending = False
                else:
                    workspace_id = None
            if workspace_id is None:
                self._action_wake.wait(1.0)
                self._action_wake.clear()
                continue
            try:
                with self._serving.request(), background_mutation_unit(
                    'workspace-lifecycle', trace_routine_lifecycle=False,
                ) as admitted:
                    if not admitted or self._stop.is_set():
                        if coverage:
                            with self._lock:
                                self._coverage_pending = True
                        elif not self._stop.is_set():
                            with self._lock:
                                self._actions.setdefault(workspace_id, (entry, observation, settles))
                        continue
                    if coverage:
                        completed = self._on_watch()
                        if not completed:
                            with self._lock:
                                self._coverage_pending = True
                        else:
                            self._clear_error(workspace_id, kind)
                        continue
                    recover_workspace_configuration()
                    registry = load_registry_cached()
                    if registry.get(workspace_id) != entry:
                        continue
                    if settles:
                        # Recovery finished, so the action that failed left
                        # nothing behind and nothing needs it any more.
                        self._clear_error(workspace_id, kind)
                        continue
                    if observation is not None:
                        plan = plan_reattach(registry, workspace_id, observation.path,
                                             verified_identity=observation.identity)
                        run_reattach(plan)
                    else:
                        if entry.availability != 'removing':
                            from daecore.workspace.availability import MISSING_GRACE_SECONDS

                            if self._clock() < entry.missing_since + MISSING_GRACE_SECONDS:
                                continue
                            entry = request_removal(entry, automatic=True)
                        # Use the daemon's existing writer turn as well as the
                        # cross-process generation lease inside withdrawal.
                        # A steady stream of file deltas cannot steal every
                        # fail-fast attempt to remove a workspace.
                        with self._serving.index_updates():
                            finish_removal(entry, confirm_absence=self._confirm_absence)
                    self._on_change()
                    self._clear_error(workspace_id, kind)
            except ServingClosed:
                return
            except Exception as exc:  # noqa: BLE001 - durable state remains pending for retry
                self._error(workspace_id, exception_text.reason(exc), source=kind)
                if coverage:
                    with self._lock:
                        self._coverage_pending = True
            finally:
                with self._lock:
                    self._inflight.discard(workspace_id)
                    if coverage:
                        self._coverage_after = time.monotonic() + 5.0
                    else:
                        self._retry_after[workspace_id] = time.monotonic() + 5.0

    def close(self, *, timeout: float = 5.0) -> None:
        self._stop.set()
        self._action_wake.set()
        deadline = time.monotonic() + max(0.0, timeout)
        errors = []
        # Pool scheduling has its own short lock. A registry writer blocked in
        # _observe must never prevent us from terminating filesystem helpers.
        try:
            self._pool.close(timeout=max(0.0, deadline - time.monotonic()))
        except TimeoutError as exc:
            errors.append(str(exc))
        if not self._poll_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            errors.append('workspace availability publication has not stopped')
        else:
            self._poll_lock.release()
        if self._action_thread is not None:
            self._action_thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if self._action_thread.is_alive():
                errors.append('workspace lifecycle action has not stopped')
        if errors:
            raise TimeoutError('; '.join(errors))
