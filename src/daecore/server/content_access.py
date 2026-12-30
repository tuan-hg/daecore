"""The gates every content-reading tool call passes, the wait before them, and the report of what they refuse now.

The order is fixed here: the store lock (health stays available), the breach gate, the index fault, content
readiness, the store's filesystem, then due erasure.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from mcp.shared.exceptions import MCPError

from daecore.server import tool_refusals
from daecore.server.lifecycle import get_context
from daecore.server.tool_refusals import content_error, lock_fault_refusal

# The part of the tool deadline kept for the recall itself. The other 20 of 30 seconds cover an ordinary warm-up from
# models already on disk.
_WARM_WAIT_RESERVE_SEC = 10.0


def _pending_readiness(serving, tool_timeout_sec: float):
    """The begun coordinator's snapshot and wait budget while warm-up is still pending, else None.

    A coordinator nobody began never completes, so no caller may wait for it.
    """
    coordinator = serving.readiness
    coordinator.begin()
    snap = coordinator.snapshot()
    if snap.terminal or not coordinator.begun or serving.is_warm():
        return None
    return coordinator, snap, max(0.0, tool_timeout_sec - _WARM_WAIT_RESERVE_SEC)


def wait_content_path_ready(tool_timeout_sec: float) -> None:
    """Wait, within a limit, for the search models before a worker slot is taken.

    Recalls that waited in slots during a cold start would leave none for ``health`` or ``remember``.
    """
    serving = get_context()
    if not serving.readiness.begun:
        return
    try:
        pending = _pending_readiness(serving, tool_timeout_sec)
        if pending is not None:
            coordinator, _snap, budget = pending
            coordinator.wait(budget)
    except Exception:  # noqa: BLE001 — fail-open availability gate
        return


async def wait_content_path_ready_async(tool_timeout_sec: float) -> None:
    """Wait for daemon readiness without occupying the SDK thread pool."""
    serving = get_context()
    if not serving.readiness.begun:
        return
    try:
        pending = _pending_readiness(serving, tool_timeout_sec)
        if pending is None:
            return
        coordinator, snap, budget = pending
        deadline = asyncio.get_running_loop().time() + budget
        while not snap.terminal and not serving.is_warm():
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return
            await asyncio.sleep(min(0.1, remaining))
            snap = coordinator.snapshot()
    except Exception:  # noqa: BLE001 — fail-open availability gate
        return


def check_content_access(tool_name: str, *, breach_check: bool = False, content_readiness: bool = False) -> None:
    """Apply the same content guards in each transport's admitted operation."""
    _assert_tool_store_unlocked(tool_name)
    if breach_check:
        _assert_recall_breach_gate(tool_name)
    serving = get_context()
    coordinator = serving.readiness
    if coordinator.begun:
        coordinator.begin()  # A repaired generation may now be ready.
    _assert_no_index_fault(tool_name, coordinator)
    if content_readiness:
        _assert_content_path_warm(tool_name)
    from daecore.storage.database import ensure_active_config_filesystems

    config = serving.config()
    ensure_active_config_filesystems(config)
    _dispatch_autonomous_forget_sweep(serving, config)


def check_frozen_content_access(tool_name: str, config) -> None:
    """Read live safety evidence without warming, repairing or running forgets."""
    from daecore.storage.database import ensure_active_config_filesystems

    _assert_tool_store_unlocked(tool_name, allow_locked_health=False)
    _assert_recall_breach_gate(tool_name)
    ensure_active_config_filesystems(config)


def _assert_tool_store_unlocked(tool_name: str, *, allow_locked_health: bool = True) -> None:
    """Keep health available and refuse all content before any other probe."""
    if tool_name == 'health' and allow_locked_health:
        return
    from daecore.security.lock_state import StoreLockedError, assert_unlocked

    try:
        assert_unlocked()
    except StoreLockedError as exc:
        raise tool_refusals.store_locked(exc) from exc


def _assert_recall_breach_gate(tool_name: str) -> None:
    """Refuse recall while the breach sentinel ``~/.daecore/.breach_active`` exists or cannot be checked.

    A damaged installation must not serve recall past the check that would notice tampering. The plain file is read
    directly, so this also works when no watcher runs or the encrypted store is unreadable.
    """
    breach_error_type = None
    try:
        from daecore.assurance.integrity.breach import BreachRefusedError as breach_error_type
        from daecore.assurance.integrity.breach import BreachWatcher
        from daecore.paths import home as _home
        watcher = BreachWatcher(_home())
        watcher.assert_recall_allowed()
    except Exception as exc:  # Fail closed even if the integrity module cannot load.
        if breach_error_type is not None and isinstance(exc, breach_error_type):
            raise tool_refusals.breach_active(tool_name, exc.state) from exc
        raise tool_refusals.breach_undecidable(tool_name, exc) from exc


def _assert_no_index_fault(tool_name: str, coordinator) -> None:
    """Refuse every content call while the published index is known to be unusable.

    Exact reads never open the index themselves, yet they refuse too once the fault is known.
    """
    snap = coordinator.snapshot()
    if snap.index_faulted:
        raise tool_refusals.index_fault(tool_name, snap.detail or '')


def _assert_content_path_warm(tool_name: str) -> None:
    """Refuse or admit a recall from the settled readiness state, without waiting.

    An unknown state admits: this gate is about availability, unlike ``_assert_recall_breach_gate``.
    """
    serving = get_context()
    if not serving.readiness.begun:
        return
    try:
        from daecore.server.readiness import PHASE_FAILED

        snap = serving.readiness.snapshot()
    except Exception:  # noqa: BLE001 — fail-open availability gate
        return
    refusal = (_failed_readiness_error(tool_name, snap) if snap.phase == PHASE_FAILED
               else _cold_path_error(tool_name, serving, snap))
    if refusal is not None:
        raise refusal


def _failed_readiness_error(tool_name: str, snap) -> MCPError | None:
    """The refusal a failed warm-up gives a search, or None when it refuses nothing here."""
    from daecore.server.readiness import FAILURE_LOCKED, FAILURE_MODELS_MISSING, PHASE_FAILED

    if snap.phase != PHASE_FAILED:
        return None
    if snap.failure_class == FAILURE_MODELS_MISSING:
        return tool_refusals.models_missing(tool_name, detail=snap.detail, repair=snap.repair)
    if snap.failure_class == FAILURE_LOCKED:
        # Locked-store failures are refused by the store gate before this
        # one, whose error vocabulary is more specific.
        return None
    return tool_refusals.readiness_failed(
        tool_name, failure_class=snap.failure_class, detail=snap.detail, repair=snap.repair,
    )


def _cold_path_error(tool_name: str, serving, snap) -> MCPError | None:
    """The refusal a search gets while its models or index are cold, or None when it may run."""
    from daecore.server.readiness import PHASE_READY, POSTURE_MODEL_FREE

    ready = snap.phase == PHASE_READY
    if ready and snap.posture == POSTURE_MODEL_FREE:
        # Without prepared models, memory and keyword evidence still serve; a search that needs a model refuses itself.
        return None
    try:
        cold_component = serving.cold_component()
    except Exception:  # noqa: BLE001 — fail-open availability observation
        return None
    if cold_component is None:
        # Warm, or the reranker failed and searches go on without it. A reranker that is not loaded yet counts as cold,
        # because `_rerank` would load it inside the call.
        return None
    if ready:
        _start_warm(serving)
    # Warm-up names why it has not finished, such as a model waiting for free memory.
    return tool_refusals.warming(tool_name, cold_component, detail=None if ready else snap.detail)


def _start_warm(serving) -> None:
    """Warm again in the background after an index swap or a torn-down session made a ready path cold."""
    try:
        serving.start_warm()
    except Exception:  # noqa: BLE001 — refusal still owns availability
        pass


def _dispatch_autonomous_forget_sweep(serving, config) -> None:
    """Converge due erasure before the current MCP tool may read content."""
    from daecore.memory.forget import (
        due_forget_mutation_unit,
        ensure_erasure_ready,
        erasure_convergence_required,
    )

    store = serving.memory_store(prepare=False)
    if not erasure_convergence_required(config, store=store):
        return
    with due_forget_mutation_unit() as admitted:
        if not admitted:
            raise RuntimeError(
                'permanent erasure cannot converge while content mutation is paused'
            )
        swept = ensure_erasure_ready(config, store=store)
    if swept:
        serving.notify_projection()


@dataclass(frozen=True)
class RefusalCause:
    """One reason memory and document tools refuse now, as the gate decides it."""

    code: str
    # The calls it refuses: every memory and document tool ('all'), every read of
    # memory and documents ('reads'), or recall and search ('search').
    refuses: str
    reason: str
    fix: str

    def payload(self) -> dict:
        return {'code': self.code, 'refuses': self.refuses, 'reason': self.reason, 'fix': self.fix}


def read_refusals() -> tuple[RefusalCause, ...]:
    """Why memory and document tools refuse now, in the gate's order and from the gate's own checks.

    A warm-up in progress or a failed index that a newer one replaced is not listed: a call waits or retries.
    """
    causes = [_lock_cause(), _breach_cause()]
    # Reads pinned for an update check only the lock and the breach: see check_frozen_content_access.
    coordinator = getattr(get_context(), 'readiness', None)
    if coordinator is not None and not coordinator.retry_pending():
        causes.append(_index_cause(coordinator) or _readiness_cause(coordinator))
    return tuple(cause for cause in causes if cause is not None)


def _refusal_of(gate, *args, **options) -> MCPError | None:
    """What ``gate`` refuses a call with now, or None when it lets the call through."""
    try:
        gate(*args, **options)
    except MCPError as exc:
        return exc
    return None


def _lock_cause() -> RefusalCause | None:
    from daecore.security.lock_state import snapshot as lock_snapshot

    refusal = _refusal_of(_assert_tool_store_unlocked, 'health', allow_locked_health=False)
    if refusal is None:
        return None
    return RefusalCause('store_locked', 'all', lock_snapshot().reason or 'The memory store is locked.',
                        refusal.data['recovery'].replace('`', ''))


def _breach_cause() -> RefusalCause | None:
    refusal = _refusal_of(_assert_recall_breach_gate, 'health')
    if refusal is None:
        return None
    if refusal.data.get('breach_active'):
        return RefusalCause('breach_active', 'reads', 'An integrity check is refusing reads of memory and documents.',
                            'daecore doctor')
    return RefusalCause('breach_gate_undecidable', 'reads',
                        'The integrity check could not be read, so reads of memory and documents are refused.',
                        'daecore doctor')


def _index_cause(coordinator) -> RefusalCause | None:
    refusal = _refusal_of(_assert_no_index_fault, 'health', coordinator)
    if refusal is None:
        return None
    return RefusalCause('index_fault', 'all', refusal.data.get('detail') or 'The search index cannot be used.',
                        refusal.data['repair'])


def _readiness_cause(coordinator) -> RefusalCause | None:
    refusal = _failed_readiness_error('recall', coordinator.snapshot()) if coordinator.begun else None
    if refusal is None:
        return None
    if refusal.data.get('models_missing'):
        code, reason = 'models_missing', 'Required model files are missing or failed verification.'
    else:
        code, reason = 'readiness_failed', f"Daecore did not finish starting ({refusal.data['failure_class']})."
    return RefusalCause(code, 'search', refusal.data.get('detail') or reason, refusal.data['repair'])


__all__ = [
    'RefusalCause',
    'check_content_access',
    'check_frozen_content_access',
    'content_error',
    'lock_fault_refusal',
    'read_refusals',
    'wait_content_path_ready',
    'wait_content_path_ready_async',
]
