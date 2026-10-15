"""Runtime guardrails for MCP tool handlers: the tool guard and the execution lifetime.

IDE clients are inconsistent about request deadlines. Codex currently has a
client-side timeout; Claude Code can wait indefinitely. Daecore therefore owns
the tool deadline at the server boundary so a slow retrieval/write path returns
a structured MCP error instead of hanging the client forever.

This module owns worker slots, the one deadline, cancellation and the timeout
hard exit. The request screen lives in ``tool_requests``, the content gates in
``content_access`` and the call audit and tool events in ``tool_audit``.
"""
from __future__ import annotations

import functools
import math
import os
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar

from mcp.shared.exceptions import MCPError

from daecore import envconf, exception_text, read_posture
from daecore.relay_support import protocol
from daecore.relay_support.diagnostics import stderr_note
from daecore.server import content_access, tool_audit
from daecore.server.lifecycle import get_context
from daecore.server.tool_codes import (
    MCP_TOOL_BUSY_ERROR_CODE,
    MCP_TOOL_OPERATION_REFUSED_ERROR_CODE,
    MCP_TOOL_TIMEOUT_ERROR_CODE,
    MCP_TOOL_TIMEOUT_HARD_EXIT_CODE,
)
from daecore.server.tool_inventory import write_audit_tools

_T = TypeVar('_T')

_MAX_ACTIVE_TIMED_WORKERS = 4

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_TIMED_WORKERS = 0
# Override text already reported as unusable; guarded by _ACTIVE_LOCK.
_UNUSABLE_TIMEOUTS_NOTED: set[str] = set()

_TOOL_REQUEST: ContextVar[tuple[float, float] | None] = ContextVar(
    'daecore_tool_request', default=None,
)


@contextmanager
def request_deadline(started: float, timeout_sec: float) -> Iterator[None]:
    """Run one call under the deadline its request layer started before readiness and SDK scheduling."""
    token = _TOOL_REQUEST.set((started, timeout_sec))
    try:
        yield
    finally:
        _TOOL_REQUEST.reset(token)


def mcp_tool_guard(
    tool_name: str,
    *,
    breach_check: bool = False,
    content_readiness: bool = False,
) -> Callable[[Callable[..., _T]], Callable[..., _T]]:
    """Wrap a synchronous MCP tool with a Daecore-owned execution timeout.

    Evidence-reading tools pass ``breach_check=True`` so an active
    ``~/.daecore/.breach_active`` sentinel refuses the call BEFORE any
    cache or search work runs. Without this gate the assurance monitor could
    detect a breach while the read path still served suspect rows. Tools that
    need query embedding additionally pass ``content_readiness=True``; exact
    inspection and recency browsing remain available without model sessions.
    """

    def _decorate(fn: Callable[..., _T]) -> Callable[..., _T]:
        @functools.wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> _T:
            from daecore.server.packets import PendingToolResult

            request = _TOOL_REQUEST.get()
            started = request[0] if request is not None else time.perf_counter()
            audit = tool_audit.current_call_audit()
            if audit is not None:
                audit.ran = True
                audit.frozen = read_posture.active()
            ctx = _extract_ctx(args, kwargs)
            frozen = read_posture.current()
            frozen_reply = None

            def finalize_frozen(result):
                nonlocal frozen_reply
                if isinstance(result, PendingToolResult):
                    result.validate(fn)
                    frozen_reply = result.serialize(started)
                return result

            mutating = tool_name in write_audit_tools()
            outcome = 'completed'
            try:
                def execute():
                    if mutating:
                        from daecore.server.mutations import run_memory_mutation

                        return run_memory_mutation(fn, args, kwargs, tool_name=tool_name, ctx=ctx)
                    return fn(*args, **kwargs)

                result = run_mcp_tool(
                    tool_name,
                    ctx,
                    execute,
                    breach_check=breach_check,
                    content_readiness=content_readiness,
                    finalize=finalize_frozen if frozen is not None else None,
                )
                if frozen is None and isinstance(result, PendingToolResult):
                    result.validate(fn)
                try:
                    outcome = tool_audit.result_outcome(result)
                except Exception:  # noqa: BLE001 - observability cannot alter a completed tool result
                    outcome = 'outcome_unavailable'
            except BaseException as exc:
                # Every refusal the runtime raises is an `MCPError`; its code
                # is what tells a throttled or fenced call from a failure.
                code = getattr(getattr(exc, 'error', None), 'code', None)
                outcome = f'error:{exception_text.type_name(exc)}' + (
                    f':{code}' if code is not None else ''
                )
                if audit is not None:
                    audit.failed(exc)
                raise
            finally:
                tool_audit.record_call(tool_name, outcome, (time.perf_counter() - started) * 1000)
            if not isinstance(result, PendingToolResult):
                return result
            try:
                if frozen is None:
                    reply = result.serialize(started)
                else:
                    # Serialization and the final live proof already ran in
                    # the timed worker. Never queue a second, unbounded wait.
                    frozen.admit(tool_name)
                    reply = frozen_reply
            except BaseException as exc:
                if audit is not None:
                    audit.failed(exc)
                raise
            if audit is not None:
                # Only a reply that exists reports its packet's outcome.
                audit.outcome = result.packet['outcome']
                audit.code = None if result.packet['ok'] else result.packet.get('code')
                audit.facts.update(result.audit or {})
            return reply

        # Census marker: the public-tool guard test proves every registered
        # tool passes through this one guard (and so through its rate limiter)
        # by construction rather than by per-tool call sites.
        _wrapped._daecore_tool_guard = tool_name
        _wrapped._daecore_content_readiness = content_readiness
        return _wrapped

    return _decorate


def _enforce_public_tool_rate_limit(tool_name: str, ctx: Any | None) -> None:
    """Protective back-pressure for every public tool, before any other gate.

    Env > config > default precedence; the config is best-effort here because
    the limiter must keep protecting the daemon even when the authority
    cannot load.
    """
    config = None
    try:
        config = get_context().config()
    except Exception:  # noqa: BLE001 — the cap still applies with the default
        config = None
    get_context().tool_limits.check(tool_name, ctx, config=config)


def run_mcp_tool(
    tool_name: str,
    ctx: Any | None,
    fn: Callable[[], _T],
    *,
    breach_check: bool = False,
    content_readiness: bool = False,
    finalize: Callable[[_T], _T] | None = None,
) -> _T:
    """Run ``fn`` under the configured native MCP tool deadline.

    Every registered public tool passes through this guard, so the rate
    limiter below applies to the whole public surface by construction —
    no tool body carries its own enforcement call.
    """
    _enforce_public_tool_rate_limit(tool_name, ctx)
    call_audit = tool_audit.current_call_audit()
    frozen = read_posture.current()
    if frozen is not None:
        frozen.admit(tool_name)
    prewait = _TOOL_REQUEST.get()
    timeout_sec = prewait[1] if prewait is not None else resolve_tool_timeout_seconds()
    deadline_started = prewait[0] if prewait is not None else time.perf_counter()
    if frozen is None and content_readiness and prewait is None:
        # Recall-class only: park on the readiness completion event BEFORE
        # taking a timed-worker slot, so warm-up waits never occupy the
        # slots the rest of the tool surface needs. The wait still consumes
        # this call's one deadline: the relay sizes its HTTP timeout from the
        # same published cap, so a second full execution budget would let the
        # relay give up while the daemon later completed the call.
        content_access.wait_content_path_ready(timeout_sec)
    elif frozen is None and tool_name == 'remember' and prewait is None:
        remaining = (
            max(0.0, timeout_sec - (time.perf_counter() - deadline_started)) if timeout_sec > 0 else None
        )
        content_access.wait_similarity_ready(remaining)

    serving = get_context()
    execution_started_at: list[float] = []

    def _run_body() -> _T:
        # Admission, lazy imports and worker scheduling precede execution.
        now = time.perf_counter()
        if timeout_sec > 0 and now >= deadline_started + timeout_sec:
            raise _timeout_error(tool_name, client_id, timeout_sec, (now - deadline_started) * 1000)
        execution_started_at.append(time.perf_counter())
        return fn()

    def _run_guarded() -> _T:
        from daecore.inference.execution import inference_request
        from daecore.operations.contract import Initiator
        from daecore.operations.errors import OperationRefusedError
        from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES
        from daecore.operations.runtime import operation_scope

        operation_type = MCP_ENTRYPOINT_OPERATION_TYPES.get(
            tool_name,
            f'daecore.mcp.unknown.{tool_name}',
        )
        try:
            admission_timeout = max(0.0, deadline_started + timeout_sec - time.perf_counter()) if timeout_sec > 0 else 0.0
            with (serving.request(), operation_scope(operation_type, initiator=Initiator.MCP,
                                                    timeout_sec=admission_timeout),
                  inference_request(deadline=deadline_started + timeout_sec if timeout_sec > 0 else None)):
                if call_audit is not None and read_posture.active():
                    call_audit.frozen = True
                if tool_name == 'health':
                    return _run_body()

                from daecore.daemon.quiescence import (
                    background_mutation_unit,
                )

                with background_mutation_unit("mcp-tool-execution") as admitted:
                    if not admitted:
                        raise _mcp_admission_refused_error()
                    content_access.check_content_access(
                        tool_name, breach_check=breach_check, content_readiness=content_readiness,
                    )
                    return _run_body()
        except OperationRefusedError as exc:
            raise _operation_refusal_error(exc) from exc

    client_id = tool_audit.client_id(ctx)
    if timeout_sec <= 0:
        try:
            if frozen is not None:
                return frozen.submit(tool_name, _run_body, finalize=finalize).result()
            return _run_guarded()
        except Exception as exc:
            if isinstance(exc, MCPError):
                raise
            known_error = content_access.content_error(tool_name, client_id, exc)
            if known_error is not None:
                raise known_error from exc
            raise

    elapsed_before_execution = time.perf_counter() - deadline_started
    if elapsed_before_execution >= timeout_sec:
        elapsed_ms = elapsed_before_execution * 1000
        tool_audit.emit_timeout(
            tool_name,
            client_id,
            timeout_sec,
            elapsed_ms,
            hard_exit_after_sec=None,
            active_timed_workers=_active_worker_count(),
        )
        raise _timeout_error(tool_name, client_id, timeout_sec, elapsed_ms)

    if not _acquire_worker_slot():
        tool_audit.emit_busy(tool_name, client_id, _MAX_ACTIVE_TIMED_WORKERS)
        raise _busy_error(tool_name, client_id)

    remaining_sec = max(
        0.001,
        timeout_sec - (time.perf_counter() - deadline_started),
    )
    executor = None
    try:
        if frozen is not None:
            # The snapshot worker owns its SQLite transactions. Waiting in an
            # extra executor would hide queued work from cancellation and arm
            # containment for a body that has not started.
            future = frozen.submit(tool_name, _run_body, finalize=finalize,
                                   deadline=deadline_started + timeout_sec)
        else:
            executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f'daecore-mcp-{_safe_thread_name(tool_name)}',
            )
            future = executor.submit(_run_guarded)
    except BaseException:
        # Thread creation can fail under process resource exhaustion. The
        # slot was already reserved, so unwind it here or every later tool
        # call can be refused as permanently saturated even though no worker
        # exists.
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        _release_worker_slot()
        raise
    # A worker that raises TimeoutError itself has finished: since Python 3.11 that class is also the futures
    # timeout, so the deadline is decided by whether the future is done, never by the exception type.
    try:
        finished = future in wait((future,), timeout=remaining_sec).done
        result = future.result() if finished else None
    except Exception as exc:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        _release_slot_once_stopped(
            future, tool_name, client_id, execution_started_at,
            timeout_sec - (time.perf_counter() - deadline_started),
        )
        if isinstance(exc, MCPError):
            raise
        known_error = content_access.content_error(tool_name, client_id, exc)
        if known_error is not None:
            raise known_error from exc
        raise
    except BaseException:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        _release_slot_once_stopped(
            future, tool_name, client_id, execution_started_at,
            timeout_sec - (time.perf_counter() - deadline_started),
        )
        raise
    if not finished:
        elapsed_ms = (time.perf_counter() - deadline_started) * 1000
        # A future that never reached the worker can be cancelled cleanly and
        # owns no late native work. Only a genuinely running callable needs
        # the hard-exit watchdog and deferred slot release.
        cancelled_before_start = future.cancel()
        hard_exit_after_sec = (
            None
            if cancelled_before_start
            else _resolve_timeout_hard_exit_seconds()
        )
        tool_audit.emit_timeout(
            tool_name,
            client_id,
            timeout_sec,
            elapsed_ms,
            hard_exit_after_sec=hard_exit_after_sec,
            active_timed_workers=_active_worker_count(),
        )
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        if cancelled_before_start:
            _release_worker_slot()
            raise _timeout_error(
                tool_name, client_id, timeout_sec, elapsed_ms,
            )
        _contain_running_body(future, tool_name, client_id, execution_started_at, hard_exit_after_sec)
        raise _timeout_error(tool_name, client_id, timeout_sec, elapsed_ms)

    if executor is not None:
        executor.shutdown(wait=False, cancel_futures=True)
    _release_worker_slot()
    return result


def _mcp_admission_refused_error() -> MCPError:
    """Name the actual cause of a refused MCP admission.

    The mutation unit yields a bare False for a disabled or unreadable
    lifecycle sentinel, or a genuine maintenance fence. The
    re-probe is advisory (a race can misattribute one message), but telling
    an operator who ran `daecore disable` that "maintenance is in progress"
    sends them chasing a maintenance run that does not exist.
    """
    try:
        from daecore.enablement import sentinel_state

        lifecycle_state = sentinel_state(scope='user')
    except Exception:  # noqa: BLE001 - the message probe must not mask the refusal
        lifecycle_state = 'indeterminate'
    if lifecycle_state == 'indeterminate':
        return MCPError(
            code=protocol.MCP_TOOL_MAINTENANCE_ERROR_CODE,
            message='Daecore cannot read its enable/disable state; repair access and retry',
            data={'lifecycle_indeterminate': True, 'retryable': True},
        )
    if lifecycle_state == 'disabled':
        return MCPError(
            code=protocol.MCP_TOOL_MAINTENANCE_ERROR_CODE,
            message=(
                'Daecore is disabled by the operator; run `daecore enable` '
                'to resume'
            ),
            data={
                'disabled': True,
                'retryable': False,
            },
        )
    return MCPError(
        code=protocol.MCP_TOOL_MAINTENANCE_ERROR_CODE,
        message='Daecore content work is paused for installation maintenance',
        data={
            'maintenance_active': True,
            'retryable': True,
        },
    )


def _operation_refusal_error(exc) -> MCPError:
    refusal = exc.refusal
    code = (
        protocol.MCP_TOOL_MAINTENANCE_ERROR_CODE
        if refusal.code in {"operation.maintenance_active", "operation.admission_busy"}
        else MCP_TOOL_OPERATION_REFUSED_ERROR_CODE
    )
    return MCPError(
        code=code,
        message=refusal.reason,
        data=refusal.as_dict(),
    )


def resolve_tool_timeout_seconds() -> float:
    """Resolve timeout with env > config > default precedence; 0.0 sets no deadline.

    A deadline runs from 0 to ``protocol.MAX_TOOL_TIMEOUT_SEC``, the longest the relay can outwait. The
    configuration loader refuses any other value. An override outside that range, or not a number,
    keeps the default deadline with one note per value, never the absence of one. The daemon publishes
    the result, so both sides hold the same deadline.
    """
    default = float(envconf.REGISTRY['DAECORE_MCP_TOOL_TIMEOUT_SEC'].default)
    configured = default
    if 'DAECORE_MCP_TOOL_TIMEOUT_SEC' in os.environ:
        try:
            configured = float(envconf.get('DAECORE_MCP_TOOL_TIMEOUT_SEC'))
        except Exception:  # noqa: BLE001 - malformed text is checked as not a number below
            configured = math.nan
        if not 0 <= configured <= protocol.MAX_TOOL_TIMEOUT_SEC:
            raw = os.environ['DAECORE_MCP_TOOL_TIMEOUT_SEC']
            with _ACTIVE_LOCK:
                first = raw not in _UNUSABLE_TIMEOUTS_NOTED
                _UNUSABLE_TIMEOUTS_NOTED.add(raw)
            if first:
                stderr_note(
                    f'daecore: DAECORE_MCP_TOOL_TIMEOUT_SEC={raw!r} is not from 0 to '
                    f'{protocol.MAX_TOOL_TIMEOUT_SEC:g} seconds; keeping the {default:g}-second deadline',
                    bounded=True,
                )
            return default
    else:
        try:
            config = get_context().config()
            mcp_section = getattr(config, 'mcp', None)
            cfg_timeout = getattr(mcp_section, 'tool_timeout_sec', None)
            if cfg_timeout is not None:
                configured = float(cfg_timeout)
        except Exception:  # noqa: BLE001 - no readable served config: the default applies
            pass
    return configured if 0 <= configured <= protocol.MAX_TOOL_TIMEOUT_SEC else default


def _resolve_timeout_hard_exit_seconds() -> float:
    """Resolve post-timeout daemon hard-exit grace.

    A Python thread cannot be force-cancelled safely. If a native MCP tool
    exceeds its server deadline, the response returns promptly, but the worker
    may keep burning CPU. The daemon therefore gives late finishers a short
    grace period and then lets the OS terminate the process.
    """
    try:
        grace = float(envconf.get('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC'))
        if math.isnan(grace):
            raise ValueError('the hard-exit grace is not a number')
        # Bounded by the longest deadline the server holds, so one platform wait covers it.
        return min(max(0.0, grace), protocol.MAX_TOOL_TIMEOUT_SEC)
    except ValueError:
        return float(
            envconf.REGISTRY['DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC'].default
        )


def _extract_ctx(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any | None:
    if 'ctx' in kwargs:
        return kwargs['ctx']
    for value in reversed(args):
        if hasattr(value, 'session'):
            return value
    return None


def _acquire_worker_slot() -> bool:
    global _ACTIVE_TIMED_WORKERS
    with _ACTIVE_LOCK:
        if _ACTIVE_TIMED_WORKERS >= _MAX_ACTIVE_TIMED_WORKERS:
            return False
        _ACTIVE_TIMED_WORKERS += 1
        return True


def _release_worker_slot() -> None:
    global _ACTIVE_TIMED_WORKERS
    with _ACTIVE_LOCK:
        _ACTIVE_TIMED_WORKERS = max(0, _ACTIVE_TIMED_WORKERS - 1)


def _release_slot_once_stopped(
    future: Future, tool_name: str, client_id: str, execution_started_at: list[float], deadline_left: float,
) -> None:
    """Release a slot whose wait failed; a body still running keeps its deadline, then is contained.

    The one exception: when the containment watchdog itself cannot be created, the daemon exits at
    once, as it does for a timed-out body, rather than leave the body unbounded.
    """
    if future.done() or future.cancel():
        _release_worker_slot()
        return
    _contain_running_body(
        future, tool_name, client_id, execution_started_at,
        max(0.0, deadline_left) + _resolve_timeout_hard_exit_seconds(),
    )


def _contain_running_body(
    future: Future,
    tool_name: str,
    client_id: str,
    execution_started_at: list[float],
    hard_exit_after_sec: float,
) -> None:
    """Hold a running body's slot until it ends, and exit the daemon if it outlives the grace.

    Completion is wired to the watchdog's cancel event before the watchdog starts, so a body that
    ends in between never triggers an exit.
    """
    frozen = read_posture.active()
    cancel = None
    settled = False

    def _settle(_future: Future) -> None:
        nonlocal settled

        # The waiting caller owns the body's outcome; this observes only its end.
        if cancel is not None:
            cancel.set()
        # Failed callback registration can have registered or even run the
        # callback already. Completion and setup failure share one release.
        with _ACTIVE_LOCK:
            if settled:
                return
            settled = True
        _release_worker_slot()
        # The deadline can expire while admission is still running. Read
        # the worker's timestamp only after completion; capturing a value
        # at timeout would invent a start for a body that had not run yet.
        elapsed_ms = ((time.perf_counter() - execution_started_at[0]) * 1000
                      if execution_started_at else 0.0)
        if not frozen:
            tool_audit.emit_late_finish(tool_name, client_id, elapsed_ms)

    def _exit_if_running() -> None:
        if future.done():
            _settle(future)
            return
        try:
            if not frozen:
                tool_audit.emit_timeout_hard_exit(tool_name, client_id, hard_exit_after_sec)
        finally:
            if future.done():
                _settle(future)
            else:
                _hard_exit(MCP_TOOL_TIMEOUT_HARD_EXIT_CODE)

    def _watchdog() -> None:
        try:
            if cancel.wait(timeout=hard_exit_after_sec):
                return
        except Exception:  # noqa: BLE001 - a failed wait still owes containment
            pass
        _exit_if_running()

    try:
        cancel = threading.Event()
        # Future already owns completion; no second waiter thread is needed.
        future.add_done_callback(_settle)
        watchdog = threading.Thread(
            target=_watchdog,
            name=f'daecore-timeout-hard-exit-{_safe_thread_name(tool_name)}',
            daemon=True,
        )
        watchdog.start()
    except Exception:  # noqa: BLE001 - failed containment must not leave native work unbounded
        # Allocation, callback registration and thread startup are one setup
        # boundary. A body already ended can settle; a live body must exit.
        _exit_if_running()


def _hard_exit(code: int) -> None:
    os._exit(code)  # noqa: SLF001 - intentional process containment boundary


def _safe_thread_name(tool_name: str) -> str:
    safe = ''.join(ch if ch.isalnum() or ch in {'-', '_'} else '-' for ch in tool_name)
    return safe[:40] or 'tool'


def _timeout_error(
    tool_name: str,
    client_id: str,
    timeout_sec: float,
    elapsed_ms: float,
) -> MCPError:
    return MCPError(
            code=MCP_TOOL_TIMEOUT_ERROR_CODE,
            message='Daecore MCP tool timed out',
            data={
                'tool': tool_name,
                'client_id': client_id,
                'timeout_sec': timeout_sec,
                'duration_ms': round(elapsed_ms, 1),
                'action_hint': (
                    'Retry once. If the timeout repeats, run `daecore restart`; '
                    'inspect ~/.daecore/mcp_events.jsonl '
                    'for mcp_tool_timed_out records.'
                ),
            },
        )


def _busy_error(tool_name: str, client_id: str) -> MCPError:
    # Saturation is an immediate structured refusal (never a wait or an
    # automatic repost); the honest retry class for a full worker pool is a
    # short backoff, distinct from maintenance/build refusals.
    return MCPError(
            code=MCP_TOOL_BUSY_ERROR_CODE,
            message='Daecore MCP tool worker pool is saturated',
            data={
                'tool': tool_name,
                'client_id': client_id,
                'active_timed_workers': _MAX_ACTIVE_TIMED_WORKERS,
                'retryable': True,
                'retry_after_class': 'short_backoff',
                'action_hint': (
                    'Previous timed-out tool calls are still running. Restart the '
                    'Daecore daemon if this persists.'
                ),
            },
        )


def _active_worker_count() -> int:
    with _ACTIVE_LOCK:
        return _ACTIVE_TIMED_WORKERS


__all__ = [
    'mcp_tool_guard',
    'request_deadline',
    'resolve_tool_timeout_seconds',
    'run_mcp_tool',
]
