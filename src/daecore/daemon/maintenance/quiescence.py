"""Cooperative quiescence gate for daemon-owned background mutation."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class QuiescenceSnapshot:
    """One diagnostic view of background-mutation admission."""

    requested: bool
    durable_blocked: bool
    reason: str | None
    active_units: tuple[tuple[str, int], ...]


def _durable_gate_closed() -> bool:
    """Treat either valid or undecidable maintenance artifact as closed."""
    from daecore.daemon.spawn_guard import maintenance_artifact_spawn_refusal

    return maintenance_artifact_spawn_refusal() is not None


# The background units that contend for the generation lifecycle. A manual
# refresh's priority fence defers exactly these: the daemon's automatic full
# build takes the generation lease outright, and the live-reindex watcher's
# policy-change path rebuilds whole workspaces through the same leased
# kernel. Store-side units (native memory sync, forget sweeps) and MCP tool
# execution do not contend for the generation lifecycle and must keep
# flowing while the operator's build runs.
_INDEX_MUTATION_UNITS = frozenset({
    "automatic-index-build",
    "live-reindex-watcher",
})


def _manual_priority_blocks(name: str) -> bool:
    """True when a live manual refresh holds build priority over ``name``.

    Refusal here rides the existing maintenance-refusal retry semantics: the
    deferred work retries after the fence clears — automatic synchronization
    resumes by itself, nothing is toggled. An unreadable or future-schema
    fence keeps admission closed: it may belong to a side-by-side runtime, so
    uncertainty cannot authorize a competing mutation.
    """
    if name not in _INDEX_MUTATION_UNITS:
        return False
    try:
        from daecore.storage import index_generations as gens
    except Exception:  # noqa: BLE001 - unavailable optional probe is no fence
        return False
    try:
        return gens.manual_build_priority_requested_by_other()
    except gens.BuildPriorityFenceError:
        return True
    except Exception:  # noqa: BLE001 - process probes remain best-effort
        return False


class MaintenanceQuiescenceController:
    """Admit units before a fence and count them through completion."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._requested = False
        self._reason: str | None = None
        self._active: dict[str, int] = {}

    def request_quiescence(self, reason: str) -> None:
        normalized = str(reason).strip()
        if not normalized:
            raise ValueError("maintenance quiescence reason must be non-empty")
        with self._condition:
            self._requested = True
            self._reason = normalized
            self._condition.notify_all()

    def reopen_after_failed_maintenance(self) -> bool:
        """Reopen background admission after a safely aborted fence entry."""
        with self._condition:
            if not self._requested:
                return False
            self._requested = False
            self._reason = None
            self._condition.notify_all()
            return True

    def _try_enter(self, name: str, *, drain_step: bool = False) -> bool:
        normalized = str(name).strip()
        if not normalized:
            raise ValueError("background mutation name must be non-empty")
        # A drain step runs while the drain's own durable maintenance artifact
        # already exists, so the durable gate would refuse the drain's own
        # work; only a quiescence already requested refuses it.
        durable_blocked = not drain_step and _durable_gate_closed()
        priority_blocked = _manual_priority_blocks(normalized)
        with self._condition:
            if self._requested or durable_blocked or priority_blocked:
                return False
            self._active[normalized] = self._active.get(normalized, 0) + 1
            return True

    def _leave(self, name: str) -> None:
        with self._condition:
            remaining = self._active.get(name, 0) - 1
            if remaining > 0:
                self._active[name] = remaining
            else:
                self._active.pop(name, None)
            self._condition.notify_all()

    def wait_for_quiescence(
        self,
        *,
        timeout_sec: float,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        """Wait until no background unit is active, or the budget expires.

        ``cancel_event`` lets a cancellation request pre-empt the wait so a
        reopen does not queue behind the full quiescence timeout; a
        cancelled wait reports ``False`` like a timeout.
        """
        if timeout_sec < 0:
            raise ValueError("maintenance quiescence timeout must be non-negative")
        deadline = time.monotonic() + timeout_sec
        with self._condition:
            while self._active:
                if cancel_event is not None and cancel_event.is_set():
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(
                    timeout=(
                        min(remaining, 0.25)
                        if cancel_event is not None
                        else remaining
                    )
                )
            return True

    def snapshot(self) -> QuiescenceSnapshot:
        durable_blocked = _durable_gate_closed()
        with self._condition:
            return QuiescenceSnapshot(
                requested=self._requested,
                durable_blocked=durable_blocked,
                reason=self._reason,
                active_units=tuple(sorted(self._active.items())),
            )

    @contextmanager
    def _unit(self, name: str, *, drain_step: bool) -> Iterator[bool]:
        normalized = str(name).strip()
        admitted = self._try_enter(normalized, drain_step=drain_step)
        try:
            yield admitted
        finally:
            if admitted:
                self._leave(normalized)

    @contextmanager
    def mutation_unit(self, name: str) -> Iterator[bool]:
        with self._unit(name, drain_step=False) as admitted:
            yield admitted

    @contextmanager
    def drain_step_unit(self, name: str) -> Iterator[bool]:
        """Enrol one unit of work that a planned drain admits itself.

        Counted exactly like any other unit, so the quiescence wait that
        follows the drain's settlement window covers it; refused only once
        quiescence has been requested, never on the durable gate the drain's
        own maintenance artifact has already closed.
        """
        with self._unit(name, drain_step=True) as admitted:
            yield admitted


_controller: MaintenanceQuiescenceController | None = None
_controller_lock = threading.Lock()


def get_quiescence_controller() -> MaintenanceQuiescenceController:
    global _controller
    with _controller_lock:
        if _controller is None:
            _controller = MaintenanceQuiescenceController()
        return _controller


@contextmanager
def background_mutation_unit(
    name: str,
    *,
    trace_routine_lifecycle: bool = True,
) -> Iterator[bool]:
    """Admit one registered background operation and track it to completion."""
    from daecore.operations.context import current_operation_context
    from daecore.operations.contract import Initiator
    from daecore.operations.errors import OperationRefusedError
    from daecore.operations.registry import (
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES,
        descriptor_for,
    )
    from daecore.operations.runtime import operation_scope

    operation_type = BACKGROUND_ENTRYPOINT_OPERATION_TYPES.get(name)
    if operation_type is None:
        raise RuntimeError(f"unregistered background mutation unit: {name}")

    # A user-wide lifecycle sentinel can appear while the singleton daemon is
    # already running.  Spawn/CLI gates are too late for its resident watcher,
    # scheduler, and convergence threads: every new background mutation must
    # re-check the durable kill switch at its own admission boundary.  An
    # unreadable sentinel fails closed for the same reason as CLI dispatch.
    try:
        from daecore.sentinel.lifecycle import sentinel_state

        lifecycle_state = sentinel_state(scope='user')
    except Exception:  # noqa: BLE001 - an unreadable kill switch reads as indeterminate
        lifecycle_state = 'indeterminate'

    # The MCP execution unit is quiescence accounting around an already
    # admitted tool operation. Replacing that tool context with a generic
    # wrapper would erase its store/index authority at low-level checks.
    # Its kill-switch posture also differs from the resident background
    # units: only a positively observed disable refuses an interactive tool
    # call (the daemon is exiting anyway), while an indeterminate sentinel
    # read must not turn every recall into a false maintenance error.
    if name == "mcp-tool-execution" and current_operation_context() is not None:
        if lifecycle_state == 'disabled':
            yield False
            return
        with get_quiescence_controller().mutation_unit(name) as admitted:
            yield admitted
        return

    if lifecycle_state != 'enabled':
        yield False
        return

    descriptor = descriptor_for(operation_type)
    if descriptor is None or len(descriptor.initiators) != 1:
        raise RuntimeError(f"background operation descriptor is invalid: {operation_type}")
    initiator = next(iter(descriptor.initiators))
    if initiator not in {Initiator.SCHEDULER, Initiator.WATCHER, Initiator.CONVERGENCE}:
        raise RuntimeError(f"background operation initiator is invalid: {operation_type}")
    current = current_operation_context()
    if current is not None and current.descriptor.operation_type == operation_type:
        with get_quiescence_controller().mutation_unit(name) as admitted:
            yield admitted
        return
    entered = False
    try:
        # Cadence deferral is expected control flow, not an operator-facing
        # refusal. Suppressing that trace prevents a paused cadence worker
        # from growing daemon_events.jsonl (and consuming CPU) every tick;
        # foreground refusals keep the default audited behavior.
        with operation_scope(
            operation_type,
            initiator=initiator,
            trace_expected_refusals=False,
            trace_routine_lifecycle=trace_routine_lifecycle,
        ):
            entered = True
            with get_quiescence_controller().mutation_unit(name) as admitted:
                yield admitted
    except OperationRefusedError as exc:
        if entered:
            raise
        if exc.refusal.code not in {
            "operation.maintenance_active",
            "operation.admission_busy",
            "operation.uninstall_pending",
        }:
            raise
        yield False


def reset_quiescence_controller_for_tests() -> None:
    global _controller
    with _controller_lock:
        _controller = None


__all__ = [
    "MaintenanceQuiescenceController",
    "QuiescenceSnapshot",
    "background_mutation_unit",
    "get_quiescence_controller",
    "reset_quiescence_controller_for_tests",
]
