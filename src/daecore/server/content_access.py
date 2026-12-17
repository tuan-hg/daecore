"""The gates every content-reading tool call passes, and the refusals they and the execution path return.

Order matters and is fixed here: the store lock first (health stays available), then the recall breach gate,
then the index-fault gate, then content readiness, then the active store's filesystem, then due erasure. Each
transport's admitted operation calls :func:`check_content_access`; :func:`content_error` maps a known execution
failure to its structured refusal. :func:`read_refusals` lists what these gates refuse now, for the reports.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from mcp.shared.exceptions import MCPError

from daecore import exception_text
from daecore._exclusive_lock import LockFault, lock_fault
from daecore.relay_support import protocol
from daecore.server import tool_audit
from daecore.server.lifecycle import ServingWarming, get_context
from daecore.server.tool_codes import (
    MCP_TOOL_ACCELERATOR_ERROR_CODE,
    MCP_TOOL_CONFIG_ERROR_CODE,
    MCP_TOOL_LOCK_FAULT_ERROR_CODE,
    MCP_TOOL_STORE_LOCKED_ERROR_CODE,
    MCP_TOOL_WARMING_ERROR_CODE,
)
from daecore.server.work import ServingClosed

# Retry hint for a first-run bundle download. Deliberately far above the warm
# hint: a client polling every few seconds against a multi-minute download
# burns the rate limit and learns nothing new.
_STAGING_RETRY_AFTER_SEC = 30
# Execution reserve subtracted from the tool deadline to size the readiness
# wait: enough of the budget must remain for the recall body itself. Cached
# session opens measure in the low seconds on CPU/Vulkan/CUDA, so the
# 30 s deadline leaves a 20 s wait that covers an ordinary cached warm-up
# without ever hiding a download (daemon model opens are read-only).
_WARM_WAIT_RESERVE_SEC = 10.0


def _pending_readiness(serving, tool_timeout_sec: float):
    """The begun coordinator's snapshot and wait budget while warm-up is still pending, else None.

    A coordinator nobody began will never complete, so callers wait only on one the boot path began, and
    never once readiness is terminal or the content path is warm.
    """
    coordinator = serving.readiness
    coordinator.begin()
    snap = coordinator.snapshot()
    if snap.terminal or not coordinator.begun or serving.is_warm():
        return None
    return coordinator, snap, max(0.0, tool_timeout_sec - _WARM_WAIT_RESERVE_SEC)


def wait_content_path_ready(tool_timeout_sec: float) -> None:
    """Pre-slot bounded wait on the one readiness completion event.

    Runs in ``run_mcp_tool`` BEFORE the timed-worker slot is acquired and
    before any operation admission: a cold-start convoy of recalls must
    park here without occupying the four worker slots, or four waiting
    recalls would starve every other tool (`health`, `remember`) into the
    busy refusal for the length of the warm-up. The wait consumes no
    budget once readiness is terminal.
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


def _assert_no_index_fault(tool_name: str, coordinator) -> None:
    """Refuse every content call while the published index is known to be unusable.

    Opening a faulty generation records the fault in readiness: warm-up does
    at boot, and so does any read that needs the index. Exact reads never open
    it themselves, yet still refuse once the fault is known.
    """
    snap = coordinator.snapshot()
    if snap.index_faulted:
        raise _index_fault_error(tool_name, snap.detail or '')


def _index_fault_error(tool_name: str, detail: str) -> MCPError:
    """The refusal every content call returns while the published index is unusable."""
    from daecore.server.readiness import FAILURE_INDEX_FAULT, INDEX_FAULT_REPAIR

    return _readiness_failed_error(
        tool_name, failure_class=FAILURE_INDEX_FAULT, detail=detail, repair=INDEX_FAULT_REPAIR,
    )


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
        raise MCPError(
            code=MCP_TOOL_STORE_LOCKED_ERROR_CODE,
            message=str(exc),
            data={
                'store_locked': True,
                'recovery': 'check the OS keychain, then run `daecore doctor`',
            },
        ) from exc


def _assert_recall_breach_gate(tool_name: str) -> None:
    """Refuse recall when the daemon-global breach sentinel is active.

    Reads the sentinel directly so this gate works even if the daemon
    has not yet wired a BreachWatcher into its main loop. The sentinel
    file (``~/.daecore/.breach_active``) is plaintext by design so it
    survives encrypted-store unreadability.

    Fail-CLOSED on every exception path. If the breach module cannot be
    imported, the home path cannot be resolved, or the watcher raises
    an unexpected error, recall is refused via a structured
    :class:`MCPError` rather than bypassed. Bypassing the gate when its
    state is undecidable would let a corrupt-venv or partial-install
    state silently serve recall past tamper detection — the exact
    failure mode the gate exists to prevent.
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
            from daecore.time_utils import calendar, parse_time

            # Raised before any tool body runs, so the refusal shows its time itself.
            detected = parse_time(exc.state.detected_at)
            raise MCPError(
                code=MCP_TOOL_CONFIG_ERROR_CODE,
                message=(
                    f'{tool_name}: recall refused — integrity breach active. '
                    'Run `daecore doctor` to review it. '
                    f'Detail: {exc.state.detail!r}'
                ),
                data={
                    'breach_active': True,
                    'kind': exc.state.kind,
                    'stream': exc.state.stream,
                    'detected_at': exc.state.detected_at if detected is None else calendar().show(detected),
                },
            ) from exc
        raise MCPError(
            code=MCP_TOOL_CONFIG_ERROR_CODE,
            message=(
                f'{tool_name}: recall refused — breach gate could not be '
                f'evaluated ({exception_text.reason(exc)}). Refusing to '
                f'serve recall while the gate is undecidable.'
            ),
            data={
                'breach_gate_undecidable': True,
                'reason': exception_text.type_name(exc),
            },
        ) from exc


def _assert_content_path_warm(tool_name: str) -> None:
    """Refuse or admit a recall from the settled readiness state — no waiting.

    The bounded wait itself happened pre-slot (``wait_content_path_ready``),
    so an ordinary cached warm-up can serve the first recall without a client
    retry and this check decides from the snapshot alone. When warm-up remains
    incomplete past that budget, the caller receives the structured retryable
    ``models_warming`` refusal. A failed readiness
    (missing required model bytes) is a terminal integrity refusal naming
    the exact repair — never a cold-start mode.

    Fail-OPEN on every introspection error: this is an availability gate, not
    a security gate (contrast ``_assert_recall_breach_gate``) — an
    undecidable warm state must degrade to admission, never block recall.
    """
    serving = get_context()
    if not serving.readiness.begun:
        return
    try:
        from daecore.server.readiness import PHASE_FAILED, PHASE_READY, POSTURE_MODEL_FREE

        snap = serving.readiness.snapshot()
    except Exception:  # noqa: BLE001 — fail-open availability gate
        return
    if snap.phase == PHASE_FAILED:
        refusal = _failed_readiness_error(tool_name, snap)
        if refusal is not None:
            raise refusal
        return
    if snap.phase == PHASE_READY and snap.posture == POSTURE_MODEL_FREE:
        # Never-prepared installation: memory and lexical evidence serve
        # without model sessions; a dense-path execution surfaces its own
        # structured models-missing refusal.
        return
    try:
        cold_component = serving.cold_component()
    except Exception:  # noqa: BLE001 — fail-open availability observation
        return
    if cold_component is None:
        # Warm, or a FAILED reranker in its qualified fusion-only fallback
        # (the predicate reports neither as cold): admit. An UNPRIMED reranker
        # stays a refusal because `_rerank` would prime it inline.
        return
    if snap.phase == PHASE_READY:
        # Post-readiness cold state (an index swap window, a torn-down
        # session): attempt a background warm. Failure to allocate that helper must not turn a
        # known-cold path into an admitted request; the refusal below remains
        # the truthful result.
        try:
            serving.start_warm()
        except Exception:  # noqa: BLE001 — refusal still owns availability
            pass
    # Warm-up names why it has not finished, such as a model waiting for free memory.
    raise _warming_error(tool_name, cold_component, detail=None if snap.phase == PHASE_READY else snap.detail)


def _failed_readiness_error(tool_name: str, snap) -> MCPError | None:
    """The refusal a failed warm-up gives a search, or None when it refuses nothing here."""
    from daecore.server.readiness import FAILURE_LOCKED, FAILURE_MODELS_MISSING, PHASE_FAILED

    if snap.phase != PHASE_FAILED:
        return None
    if snap.failure_class == FAILURE_MODELS_MISSING:
        return _models_missing_error(tool_name, detail=snap.detail, repair=snap.repair)
    if snap.failure_class == FAILURE_LOCKED:
        # Locked-store failures are refused by the store gate before this
        # one, whose error vocabulary is more specific.
        return None
    return _readiness_failed_error(
        tool_name,
        failure_class=snap.failure_class,
        detail=snap.detail,
        repair=snap.repair,
    )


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
    """Why memory and document tools refuse now, in the gate's order, for every report that says so.

    Each comes from the check the gate itself runs, so a report names a refusal
    exactly when a call meets it. Reading starts no warm-up and runs no erasure.
    A warm-up still in progress is not listed: a call waits for it or retries,
    and so does a failed index that a newer one has replaced.
    """
    from daecore.security.lock_state import snapshot as lock_snapshot

    refusals: list[RefusalCause] = []
    try:
        _assert_tool_store_unlocked('health', allow_locked_health=False)
    except MCPError as exc:
        refusals.append(RefusalCause('store_locked', 'all', lock_snapshot().reason or 'The memory store is locked.',
                                    exc.data['recovery'].replace('`', '')))
    try:
        _assert_recall_breach_gate('health')
    except MCPError as exc:
        refusals.append(RefusalCause(
            'breach_active', 'reads', 'An integrity check is refusing reads of memory and documents.',
            'daecore doctor',
        ) if exc.data.get('breach_active') else RefusalCause(
            'breach_gate_undecidable', 'reads',
            'The integrity check could not be read, so reads of memory and documents are refused.',
            'daecore doctor',
        ))
    # Reads pinned for an update check only the lock and the breach: see check_frozen_content_access.
    coordinator = getattr(get_context(), 'readiness', None)
    if coordinator is None or coordinator.retry_pending():
        return tuple(refusals)
    try:
        _assert_no_index_fault('health', coordinator)
    except MCPError as exc:
        refusals.append(RefusalCause('index_fault', 'all', exc.data.get('detail') or 'The search index cannot be used.',
                                    exc.data['repair']))
        return tuple(refusals)
    if not coordinator.begun:
        return tuple(refusals)
    failed = _failed_readiness_error('recall', coordinator.snapshot())
    if failed is not None:
        missing = bool(failed.data.get('models_missing'))
        refusals.append(RefusalCause(
            'models_missing' if missing else 'readiness_failed', 'search',
            failed.data.get('detail') or ('Required model files are missing or failed verification.' if missing
                                          else f"Daecore did not finish starting ({failed.data['failure_class']})."),
            failed.data['repair'],
        ))
    return tuple(refusals)


def _warming_error(tool_name: str, cold_component: str, *, detail: str | None = None) -> MCPError:
    if cold_component == 'index':
        return MCPError(
            code=MCP_TOOL_WARMING_ERROR_CODE,
            message=f'{tool_name}: the index is building; retry shortly',
            data={'index_building': True, 'retryable': True, 'retry_after_sec': 5},
        )
    if _models_staging():
        return _staging_refusal_error(tool_name, cold_component=cold_component)
    return MCPError(
        code=MCP_TOOL_WARMING_ERROR_CODE,
        message=(
            f'{tool_name}: models are warming ({cold_component} cold'
            + (f': {detail}' if detail else '')
            + '); retry shortly — warm-up continues in the background'
        ),
        data={
            'models_warming': True,
            'cold_component': cold_component,
            'retryable': True,
            'retry_after_sec': 5,
            **({'detail': detail} if detail else {}),
        },
    )


def _models_missing_error(
    tool_name: str,
    *,
    detail: str | None,
    repair: str | None,
) -> MCPError:
    """Terminal integrity refusal: required model bytes are absent or broken."""
    repair_command = repair or protocol.MODEL_REPAIR_COMMAND
    return MCPError(
        code=MCP_TOOL_WARMING_ERROR_CODE,
        message=(
            f'{tool_name}: required model assets are missing or failed '
            f'verification; run `{repair_command}`'
            + (f' ({detail})' if detail else '')
        ),
        data={
            'models_missing': True,
            'retryable': False,
            'repair': repair_command,
            **({'detail': detail} if detail else {}),
        },
    )


def _readiness_failed_error(
    tool_name: str,
    *,
    failure_class: str | None,
    detail: str | None,
    repair: str | None,
) -> MCPError:
    """Terminal non-model readiness refusal with its owning repair."""
    failure = failure_class or 'readiness-failed'
    repair_command = repair or 'daecore doctor'
    return MCPError(
        code=MCP_TOOL_WARMING_ERROR_CODE,
        message=(
            f'{tool_name}: Daecore is not ready ({failure}); '
            f'run `{repair_command}`'
            + (f' ({detail})' if detail else '')
        ),
        data={
            'readiness_failed': True,
            'failure_class': failure,
            'retryable': False,
            'repair': repair_command,
            **({'detail': detail} if detail else {}),
        },
    )


def _models_staging() -> bool:
    """True while a model bundle download holds the staging lock.

    Probed only after the gate has already decided to refuse, so the ordinary
    warm admission path never pays for it. Unknown reads as False: this only
    picks the wording and the retry hint, and an unavailable registry must not
    turn an availability signal into a failure."""
    try:
        from daecore.inference.model_status import models_staging_in_progress
        return bool(models_staging_in_progress())
    except Exception:  # noqa: BLE001 — advisory detail only
        return False


def _staging_refusal_error(
    tool_name: str,
    *,
    cold_component: str | None = None,
    detail: str | None = None,
) -> MCPError:
    """The one structured "models staging" refusal, from either entry point.

    The admission gate raises it before any singleton is touched (and knows
    which component is cold); the error mapper raises it for a call that
    reached staging anyway (and carries the raised detail). Same code, same
    retry contract, so a client handles one shape.
    """
    scope = f', {cold_component} cold' if cold_component else ''
    return MCPError(
        code=MCP_TOOL_WARMING_ERROR_CODE,
        message=(
            f'{tool_name}: models staging (first-run model download in '
            f'progress{scope}); retry shortly — staging continues in the '
            'background'
        ),
        data={
            'tool': tool_name,
            'models_staging': True,
            'models_warming': True,
            'retryable': True,
            'retry_after_sec': _STAGING_RETRY_AFTER_SEC,
            **({'cold_component': cold_component} if cold_component else {}),
            **({'detail': detail} if detail else {}),
        },
    )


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


def lock_fault_refusal(tool_name: str | None, fault: LockFault) -> dict:
    """MCP error fields for a failed coordination lock: Daecore's own fault, which only the operator can repair.

    It is never a busy or maintenance refusal. ``tool_name`` is None when the failure came before a tool
    was chosen.
    """
    return {
        'code': MCP_TOOL_LOCK_FAULT_ERROR_CODE, 'message': str(fault),
        'data': {'tool': tool_name, 'code': fault.code, 'retryable': fault.retryable, 'action_by': 'operator',
                 'action': fault.action},
    }


def content_error(tool_name: str, client_id: str, exc: Exception) -> MCPError | None:
    """The structured refusal for a known execution failure, or None for any other."""
    from daecore.inference.failures import AcceleratorError

    if (fault := lock_fault(exc)) is not None:
        return MCPError(**lock_fault_refusal(tool_name, fault))
    if isinstance(exc, AcceleratorError):
        return MCPError(
            code=MCP_TOOL_ACCELERATOR_ERROR_CODE, message=str(exc),
            data={'tool': tool_name, 'code': exc.code, 'provider': exc.provider,
                  'operation': exc.operation, 'retryable': exc.fault_kind != 'non_retryable',
                  'action_hint': exc.recovery},
        )
    if isinstance(exc, MCPError):
        return exc
    if isinstance(exc, ServingClosed):
        return MCPError(
            code=protocol.MCP_TOOL_MAINTENANCE_ERROR_CODE, message=str(exc),
            data={'daemon_stopping': True, 'retryable': True},
        )
    if isinstance(exc, ServingWarming):
        return _warming_error(tool_name, exc.component)
    try:
        from daecore.inference.model.assets import ModelAssetsReadOnly
        from daecore.inference.model.registry import ModelStagingInProgress
        from daecore.storage.database import StoreFsUnsafeError
        from daecore.storage.index import errors
    except Exception:  # noqa: BLE001 - an unloadable mapper leaves the failure as the SDK reports it
        return None

    if isinstance(exc, ModelAssetsReadOnly):
        # An execution path needed a model this installation has not
        # prepared. Daemon opens are read-only by construction, so the
        # answer is the terminal repair-naming refusal, never a download.
        return _models_missing_error(tool_name, detail=str(exc), repair=None)

    if isinstance(exc, ModelStagingInProgress):
        # Reached staging anyway — an ungated tool, or a stage that started
        # between the admission check and the model getter. Same structured,
        # retryable answer either way; never a bare 500 or a blown deadline.
        return _staging_refusal_error(tool_name, detail=str(exc))

    if isinstance(exc, StoreFsUnsafeError):
        detail = ' '.join(str(exc).splitlines())
        return MCPError(
                code=MCP_TOOL_CONFIG_ERROR_CODE,
                message=f'{tool_name}: {detail}',
                data={
                    'tool': tool_name,
                    'client_id': client_id,
                    'error_type': exception_text.type_name(exc),
                    'detail': detail,
                    'action_hint': (
                        'Relocate the store with `daecore relocate '
                        '--to <local path>`, then retry the tool.'
                    ),
                },
            )

    if isinstance(exc, errors.SchemaMismatchError | errors.EmbedderMismatchError):
        # A fault found mid-call gets the same refusal as the gate gives later
        # calls; one serving found opening or reading its index is recorded.
        tool_audit.emit_config_error(tool_name, client_id, exc)
        return _index_fault_error(tool_name, str(exc))
    return None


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
