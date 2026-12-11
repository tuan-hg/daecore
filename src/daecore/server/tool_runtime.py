"""Shared execution lifetime for MCP tools and authenticated HTTP retrieval.

IDE clients are inconsistent about request deadlines. Codex currently has a
client-side timeout; Claude Code can wait indefinitely. Daecore therefore owns
the tool deadline at the server boundary so a slow retrieval/write path returns
a structured MCP error or HTTP failure envelope.

This module owns worker slots, the one deadline, cancellation and the timeout
hard exit. The request screen lives in ``tool_requests``, the content gates in
``content_access`` and the call audit and tool events in ``tool_audit``.
"""
from __future__ import annotations

import asyncio
import functools
import math
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, TypeVar

from mcp.shared.exceptions import MCPError

from daecore import envconf, exception_text, read_posture
from daecore.relay_support import protocol
from daecore.request_deadline import RequestDeadline, RequestDeadlineExceeded, bind_deadline
from daecore.server import content_access, tool_audit
from daecore.server.lifecycle import get_context
from daecore.server.tool_codes import (
    MCP_TOOL_OPERATION_REFUSED_ERROR_CODE,
    MCP_TOOL_TIMEOUT_ERROR_CODE,
    MCP_TOOL_TIMEOUT_HARD_EXIT_CODE,
)
from daecore.server.tool_inventory import write_audit_tools
from daecore.stage_timings import CallTimings, bind_timings, current_timings, stage

_T = TypeVar('_T')

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_TIMED_WORKERS = 0
_WAITING_WORKERS: deque[Future] = deque()
# How long a late worker may finish before the daemon exits. A late read changes
# nothing and holds one worker slot, while an exit drops every session and its
# warm models, so only a write keeps the short leash.
_WRITE_GRACE_SEC = 5.0
_READ_GRACE_SEC = 60.0
# The longest post-timeout grace: within the 1e6-second wait Daecore supports
# on every platform.
_LONGEST_GRACE_SEC = 999_985.0
# How long a due hard exit waits for its own diagnostic record.
_EXIT_RECORD_WAIT_SEC = 1.0
# How much of a stalled worker's stack its timeout record keeps.
_STUCK_FRAMES = 8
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
            # Imported before the call's clock starts, so loading the module never counts as the call's time.
            from daecore.server.packets import PendingToolResult

            request = _TOOL_REQUEST.get()
            started = request[0] if request is not None else time.perf_counter()
            with bind_timings(CallTimings(started)):
                call = _GuardedCall(tool_name, fn, args, kwargs, started=started, pending_type=PendingToolResult)
                return call.run(breach_check=breach_check, content_readiness=content_readiness)

        # Census marker: the public-tool guard test proves every registered
        # tool passes through this one guard (and so through its rate policy)
        # by construction rather than by per-tool call sites.
        _wrapped._daecore_tool_guard = tool_name
        _wrapped._daecore_content_readiness = content_readiness
        return _wrapped

    return _decorate


class _GuardedCall:
    """One public tool call, from its audit record to the reply its client receives.

    The request thread builds it, runs it through ``run_mcp_tool`` and records how it ended. The timed worker
    calls ``execute`` and then ``finalize``, so the reply is prepared under the call's deadline.
    """

    def __init__(self, tool_name: str, fn: Callable[..., Any], args: tuple, kwargs: dict, *,
                 started: float, pending_type: type) -> None:
        self.tool_name = tool_name
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.started = started
        self.pending_type = pending_type
        self.audit = tool_audit.current_call_audit()
        if self.audit is not None:
            self.audit.ran = True
            self.audit.frozen = read_posture.active()
        self.ctx = _extract_ctx(args, kwargs)
        self.frozen = read_posture.current()
        self.reply = None
        self.mutating = tool_name in write_audit_tools()

    def run(self, *, breach_check: bool, content_readiness: bool) -> Any:
        """Run the call under the tool deadline, record it once however it ends, and return its reply."""
        try:
            result = run_mcp_tool(
                self.tool_name,
                self.ctx,
                self.execute,
                breach_check=breach_check,
                content_readiness=content_readiness,
                finalize=self.finalize,
            )
            if self.frozen is not None and isinstance(result, self.pending_type):
                # The final live proof already ran in the timed worker. Never queue a second,
                # unbounded wait.
                self.frozen.admit(self.tool_name)
            outcome = _completed_outcome(result)
        except BaseException as exc:
            outcome = _failed_outcome(exc)
            if self.audit is not None:
                self.audit.failed(exc)
            raise
        finally:
            tool_audit.record_call(self.tool_name, outcome, (time.perf_counter() - self.started) * 1000)
        if not isinstance(result, self.pending_type):
            return result
        if self.audit is not None:
            # Only a reply that exists reports its packet's outcome.
            self.audit.outcome = result.packet['outcome']
            self.audit.code = None if result.packet['ok'] else result.packet.get('code')
            self.audit.facts.update(result.audit or {})
        return self.reply

    def execute(self) -> Any:
        """The tool body, run by the timed worker inside the store's publication preparation."""
        from daecore.memory.publication import current_stamp, preparation_scope

        serving = get_context()
        publication = (preparation_scope(serving.config(), serving.memory_store(prepare=False))
                       if self.tool_name != 'health' else nullcontext())
        with publication:
            if self.mutating:
                from daecore.server.mutations import run_memory_mutation

                result = run_memory_mutation(self.fn, self.args, self.kwargs, tool_name=self.tool_name, ctx=self.ctx)
            else:
                result = self.fn(*self.args, **self.kwargs)
            if isinstance(result, self.pending_type):
                result.publication_stamp = current_stamp()
            return result

    @stage("reply")
    def finalize(self, result: Any) -> Any:
        """Check a pending packet and produce its one JSON body.

        That is the call's work too, so the timed worker does it under the call's deadline, before its slot is
        released.
        """
        if isinstance(result, self.pending_type):
            result.validate(self.fn)
            self.reply = result.serialize(self.started)
        return result


def _completed_outcome(result: Any) -> str:
    try:
        return tool_audit.result_outcome(result)
    except Exception:  # noqa: BLE001 - observability cannot alter a completed tool result
        return 'outcome_unavailable'


def _failed_outcome(exc: BaseException) -> str:
    # Every refusal the runtime raises is an `MCPError`; its code
    # is what tells a throttled or fenced call from a failure.
    code = getattr(getattr(exc, 'error', None), 'code', None)
    return f'error:{exception_text.type_name(exc)}' + (f':{code}' if code is not None else '')


def _enforce_public_tool_rate_limit(tool_name: str, ctx: Any | None) -> None:
    """Apply the shared rate policy before any other gate."""
    get_context().tool_limits.check(tool_name, ctx)


def run_mcp_tool[T](
    tool_name: str,
    ctx: Any | None,
    fn: Callable[[], T],
    *,
    breach_check: bool = False,
    content_readiness: bool = False,
    finalize: Callable[[T], T] | None = None,
) -> T:
    """Run ``fn`` under the configured native MCP tool deadline.

    Every registered public tool passes through this guard, so the rate
    policy below selects recall and writes for a per-minute cap — no tool
    body carries its own enforcement call. ``finalize`` prepares the
    reply of a body that finished in time, in the same worker and deadline.
    """
    _enforce_public_tool_rate_limit(tool_name, ctx)
    # Resolved before any worker runs: a timed-out body may hold the import lock.
    writes = tool_name in write_audit_tools()
    call_audit = tool_audit.current_call_audit()
    frozen = read_posture.current()
    if frozen is not None:
        frozen.admit(tool_name)
    prewait = _TOOL_REQUEST.get()
    timeout_sec = prewait[1] if prewait is not None else protocol.TOOL_TIMEOUT_SEC
    deadline_started = prewait[0] if prewait is not None else time.perf_counter()
    if frozen is None and prewait is None:
        _wait_until_ready(content_readiness, timeout_sec)

    serving = get_context()
    from daecore.agent_use.features import bind_features, current_features

    features = current_features()
    client_id = tool_audit.client_id(ctx)
    call = _TimedExecution(tool_name, client_id, deadline_started, timeout_sec, check_wait=serving.check_wait,
                           search=tool_name == 'recall')
    work = _ToolWork(call, fn, finalize, serving, call_audit, presentation=functools.partial(bind_features, features),
                     breach_check=breach_check, content_readiness=content_readiness)
    return _settled(call, work.run if frozen is not None else work.admit_and_run, frozen=frozen, writes=writes)


def _wait_until_ready(content_readiness: bool, timeout_sec: float) -> None:
    """Wait, before taking a timed-worker slot, for what the tool's body needs to be ready."""
    if content_readiness:
        # Recall-class only: park on the readiness completion event BEFORE
        # taking a timed-worker slot, so warm-up waits never occupy the
        # slots the rest of the tool surface needs. The wait still consumes
        # this call's one deadline: the relay sizes its HTTP timeout from the
        # same published cap, so a second full execution budget would let the
        # relay give up while the daemon later completed the call.
        content_access.wait_content_path_ready(timeout_sec)


@dataclass(frozen=True)
class _ToolWork:
    """What the timed worker runs for one call: its admission and gates, then the body and its reply.

    The gates run in this order: the serving lease, operation admission, the inference deadline, the pause
    check (``background_mutation_unit``, which health skips), content access, and the body. A frozen read
    runs only the body, inside the snapshot's own worker.
    """

    call: _TimedExecution
    fn: Callable[[], Any]
    finalize: Callable[[Any], Any] | None
    serving: Any
    call_audit: Any
    presentation: Callable[[], Any]
    breach_check: bool
    content_readiness: bool

    def run(self) -> Any:
        """The body and, for a body that finished in time, its reply."""
        # Admission, lazy imports and worker scheduling precede execution.
        self.call.begin_execution()
        # Native worker threads do not inherit request ContextVars. Carry only
        # the selected presentation contract; worker admission owns authority.
        # The frozen-read worker uses this same body and must reset it too.
        with self.presentation():
            result = self.fn()
            if self.finalize is None:
                return result
            self.call.check_complete()
            return self.finalize(result)

    def admit_and_run(self) -> Any:
        """Pass the gates in order, then run the body."""
        from daecore.inference.execution import inference_request
        from daecore.operations.contract import Initiator
        from daecore.operations.errors import OperationRefusedError
        from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES
        from daecore.operations.runtime import operation_scope

        tool_name = self.call.name
        operation_type = MCP_ENTRYPOINT_OPERATION_TYPES.get(
            tool_name,
            f'daecore.mcp.unknown.{tool_name}',
        )
        try:
            admission_timeout = max(0.0, self.call.deadline - time.perf_counter())
            with (self.serving.request(), operation_scope(operation_type, initiator=Initiator.MCP,
                                                         timeout_sec=admission_timeout),
                  inference_request(deadline=self.call.deadline)):
                if self.call_audit is not None and read_posture.active():
                    self.call_audit.frozen = True
                if tool_name == 'health':
                    return self.run()

                from daecore.daemon.quiescence import (
                    background_mutation_unit,
                )

                with background_mutation_unit("mcp-tool-execution") as admitted:
                    if not admitted:
                        raise _mcp_admission_refused_error()
                    content_access.check_content_access(
                        tool_name, breach_check=self.breach_check, content_readiness=self.content_readiness,
                    )
                    return self.run()
        except OperationRefusedError as exc:
            self.call.check_admission_refusal(exc)
            raise _operation_refusal_error(exc) from exc


def _settled[T](call: _TimedExecution, work: Callable[[], T], *, frozen: Any, writes: bool) -> T:
    """Start the worker and wait for it, turning what it raised into the error its client can act on."""
    try:
        try:
            call.start(work, frozen=frozen)
            return call.result()
        except Exception as exc:
            if isinstance(exc, MCPError):
                raise
            known_error = content_access.content_error(call.name, call.client_id, exc)
            if known_error is not None:
                raise known_error from exc
            raise
    except RequestDeadlineExceeded as exc:
        raise _timeout_error(call.name, call.client_id, exc.timeout_sec, exc.elapsed_ms,
                             writes=writes and not call.execution_prevented,
                             search=call.search, timeouts=exc.search_timeouts) from None


class _TimedExecution(RequestDeadline):
    """Own one actual worker future through completion or process containment."""

    def __init__(self, name: str, client_id: str, started: float, timeout_sec: float, *, check_wait=None,
                 search: bool = False) -> None:
        super().__init__(started, timeout_sec, check_wait=check_wait)
        self.name = name
        self.client_id = client_id
        # A search, by an agent's recall or the search command: its timeouts are counted together.
        self.search = search
        # Resolved before any worker runs: a timed-out body may hold the import lock.
        self.grace = _resolve_timeout_hard_exit_seconds(name)
        self.worker: int | None = None
        self.execution_started_at: list[float] = []
        self.execution_prevented = False
        self._execution_lock = threading.Lock()
        self.executor = None
        self.timings = None
        self.future: Future

    def begin_execution(self):
        """Grant body execution or revoke it atomically with timeout settlement."""
        with self._execution_lock:
            if self.execution_prevented or self.remaining() <= 0:
                self.execution_prevented = True
                raise self.deadline_error()
            self.execution_started_at.append(time.perf_counter())

    def observe_timeout(self, error: RequestDeadlineExceeded, grace: float | None, *, active: int | None = None,
                        stuck_at: str | None = None) -> None:
        _runtime_observation(self.name, self.client_id, 'timed_out', timeout_sec=self.timeout_sec,
                             elapsed_ms=error.elapsed_ms, hard_exit_after_sec=grace,
                             active_timed_workers=_active_worker_count() if active is None else active,
                             stuck_at=stuck_at)
        if self.search:
            try:
                from daecore.observability.rolling import record_search_timeout

                timings = self.timings
                error.search_timeouts = record_search_timeout(
                    timings.snapshot(min(time.perf_counter(), self.deadline)) if timings is not None else None)
            except Exception:  # noqa: BLE001 - a diagnostic must never replace the timeout it describes
                pass

    def settled_in_time(self) -> None:
        """A search whose body replied, finished in time, ends a run of search timeouts; a refusal does not."""
        if self.search and self.answered:
            from daecore.observability.rolling import record_search_answered

            record_search_answered()

    def stuck_at(self) -> str | None:
        """The code a running worker has reached, innermost first; names and lines only, never values.

        Only a timeout record uses this, so a stack that cannot be read costs that detail and nothing else.
        """
        if self.future.done():
            return None
        try:
            frame = sys._current_frames().get(self.worker)  # noqa: SLF001 - the one view of another thread's stack
            steps = []
            while frame is not None and len(steps) < _STUCK_FRAMES:
                steps.append(f'{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno} {frame.f_code.co_qualname}')
                frame = frame.f_back
            return ' < '.join(steps) or None
        except Exception:  # noqa: BLE001 - a diagnostic must never replace the timeout it describes
            return None

    def check_complete(self) -> None:
        # Called before a finished body's reply is prepared, so a late read is
        # never serialized, and again after the worker's final steps.
        # A delayed waiter alone cannot invalidate timely work. Completed writes
        # retain their durable outcome and retry identity.
        if self.name not in write_audit_tools() and self.remaining() <= 0:
            raise self.deadline_error()

    def check_admission_refusal(self, exc) -> None:
        if (exc.refusal.code == 'operation.admission_busy' and not self.execution_started_at
                and self.remaining() <= 0):
            raise self.deadline_error() from exc

    @contextmanager
    def _admission(self):
        self.timings = current_timings()
        self.waiting = self.timings.begin('worker_wait') if self.timings is not None else None
        reservation = None
        try:
            self.check()
            reservation = _reserve_worker_slot()
            yield reservation
            self.check()
        except BaseException as exc:
            self.execution_prevented = True
            if reservation is not None:
                _abandon_worker_slot(reservation)
            if self.timings is not None:
                self.timings.end(self.waiting)
            if isinstance(exc, RequestDeadlineExceeded):
                self.observe_timeout(exc, None)
            raise

    def start(self, fn: Callable[[], _T], *, frozen=None) -> None:
        with self._admission() as reservation:
            self.wait_future(reservation)
        self._launch(fn, frozen=frozen)

    async def start_async(self, fn: Callable[[], _T]) -> None:
        with self._admission() as reservation:
            await self.wait_future_async(reservation)
        self._launch(fn)

    def _launch(self, fn, *, frozen=None):
        timings, waiting = self.timings, self.waiting

        def timed_fn():
            self.worker = threading.get_ident()
            if timings is not None:
                timings.end(waiting)
            with bind_timings(timings), bind_deadline(self):
                return fn()

        try:
            if frozen is not None:
                # Keep the snapshot's actual future: no second worker may hide queued cancellation.
                with bind_deadline(self):
                    self.future = frozen.submit(self.name, timed_fn, deadline=self.deadline,
                                                 check_complete=self.check_complete)
            else:
                transport = 'http' if self.name.startswith('/') else 'mcp'
                self.executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix=f'daecore-{transport}-{_safe_thread_name(self.name)}',
                )
                def execute():
                    result = timed_fn()
                    self.check_complete()
                    return result

                self.future = self.executor.submit(execute)
        except BaseException:
            if timings is not None:
                timings.end(waiting)
            self.shutdown()
            _release_worker_slot()
            raise

    def shutdown(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)

    def failed(self, exc: BaseException) -> None:
        """End a wait that raised: release or contain first, then record a worker's own deadline failure."""
        active = _active_worker_count()
        self.shutdown()
        _release_slot_once_stopped(self.future, self.name, self.client_id,
                                   self.execution_started_at, self.remaining(), self.grace)
        if isinstance(exc, RequestDeadlineExceeded):
            self.observe_timeout(exc, None, active=active)

    def expired(self) -> RequestDeadlineExceeded:
        error = self.deadline_error()
        with self._execution_lock:
            if not self.execution_started_at:
                self.execution_prevented = True
        cancelled = self.future.cancel()
        grace = None if cancelled else self.grace
        active = _active_worker_count()
        self.shutdown()
        # Contain before recording: a record that stalls must never leave a running body unbounded.
        if cancelled:
            _release_worker_slot()
        else:
            _contain_running_body(self.future, self.name, self.client_id, self.execution_started_at, grace)
        self.observe_timeout(error, grace, active=active, stuck_at=None if cancelled else self.stuck_at())
        return error

    def result(self):
        try:
            # Only future completion distinguishes a deadline from a worker's TimeoutError.
            while True:
                finished = self.future in wait((self.future,), timeout=max(0.001, self.remaining())).done
                if finished or self.remaining() <= 0:
                    break
            result = self.future.result() if finished else None
        except BaseException as exc:
            self.failed(exc)
            raise
        if not finished:
            raise self.expired()
        self.shutdown()
        _release_worker_slot()
        self.settled_in_time()
        return result

    async def async_result(self):
        try:
            future = asyncio.wrap_future(self.future)
            # The HTTP caller may leave first. Consume a later exception without cancelling running work.
            future.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            while True:
                finished, _ = await asyncio.wait((future,), timeout=max(0.001, self.remaining()))
                if finished or self.remaining() <= 0:
                    break
            result = self.future.result() if finished else None
        except BaseException as exc:
            self.failed(exc)
            raise
        if not finished:
            raise self.expired()
        self.shutdown()
        _release_worker_slot()
        self.settled_in_time()
        return result


async def run_http_tool[T](path: str, fn: Callable[[], T], *, search: bool = False) -> T:
    """Run an authenticated, validated HTTP body under the shared tool deadline; ``search`` counts its timeout
    with an agent's recall."""
    started = time.perf_counter()
    serving = get_context()
    call = _TimedExecution(path, 'cli', started, protocol.TOOL_TIMEOUT_SEC,
                           check_wait=serving.check_wait, search=search)
    if search:
        # Measured as an agent's recall is, so a timeout names the step that used most of its time.
        with bind_timings(CallTimings(started)):
            return await _run_http_call(call, serving, fn)
    return await _run_http_call(call, serving, fn)


async def _run_http_call(call, serving, fn):
    """Admit and run ``fn`` as ``call``'s worker, then wait for its result within the deadline."""

    def guarded():
        from daecore.inference.execution import inference_request
        from daecore.operations.errors import OperationRefusedError
        from daecore.server.http.admission import _run_http_operation

        def execute():
            with inference_request(deadline=call.deadline):
                call.begin_execution()
                return fn()

        with serving.request():
            try:
                result = _run_http_operation(call.name, execute, timeout_sec=call.remaining())
            except OperationRefusedError as exc:
                call.check_admission_refusal(exc)
                raise
        return result

    await call.start_async(guarded)
    return await call.async_result()


def _runtime_observation(name: str, client_id: str, outcome: str, **fields) -> None:
    if not name.startswith('/'):
        if outcome == 'timed_out':
            tool_audit.emit_timeout(name, client_id, fields['timeout_sec'], fields['elapsed_ms'],
                                    hard_exit_after_sec=fields['hard_exit_after_sec'],
                                    active_timed_workers=fields['active_timed_workers'],
                                    stuck_at=fields['stuck_at'])
        elif outcome == 'late_finished':
            tool_audit.emit_late_finish(name, client_id, fields['elapsed_ms'])
        else:
            tool_audit.emit_timeout_hard_exit(name, client_id, fields['hard_exit_after_sec'])
        return
    try:
        from daecore.observability.event_log import append_daemon_event

        fields = {key: value for key, value in fields.items() if value is not None}
        if 'elapsed_ms' in fields:
            fields['duration_ms'] = round(fields.pop('elapsed_ms'), 1)
        if outcome == 'hard_exit':
            fields['exit_code'] = MCP_TOOL_TIMEOUT_HARD_EXIT_CODE
        append_daemon_event('retrieval.runtime', 'warn' if outcome == 'late_finished' else 'error',
                            route=name, outcome=outcome, **fields)
    except Exception:  # noqa: BLE001 - observation must not change worker ownership or its result
        pass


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


def _resolve_timeout_hard_exit_seconds(name: str) -> float:
    """Resolve the post-timeout daemon hard-exit grace for tool or route ``name``.

    A Python thread cannot be force-cancelled safely. If an MCP tool or HTTP retrieval
    exceeds its server deadline, the response returns promptly, but the worker
    may keep burning CPU. The daemon therefore gives late finishers a grace
    period and then lets the OS terminate the process. A configured grace applies
    to reads and writes alike.
    """
    default = _WRITE_GRACE_SEC if name in write_audit_tools() else _READ_GRACE_SEC
    try:
        grace = envconf.get('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC')
        if grace is None:
            return default
        if math.isnan(grace):
            raise ValueError('the hard-exit grace is not a number')
        # Bounded by the longest deadline the server holds, so one platform wait covers it.
        return min(max(0.0, grace), _LONGEST_GRACE_SEC)
    except ValueError:
        return default


def _extract_ctx(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any | None:
    if 'ctx' in kwargs:
        return kwargs['ctx']
    for value in reversed(args):
        if hasattr(value, 'session'):
            return value
    return None


def _reserve_worker_slot() -> Future:
    global _ACTIVE_TIMED_WORKERS
    reservation = Future()
    with _ACTIVE_LOCK:
        if _ACTIVE_TIMED_WORKERS < protocol.MAX_INFLIGHT_REQUESTS:
            _ACTIVE_TIMED_WORKERS += 1
            reservation.set_running_or_notify_cancel()
            reservation.set_result(None)
        else:
            _WAITING_WORKERS.append(reservation)
    return reservation


def _abandon_worker_slot(reservation: Future) -> None:
    with _ACTIVE_LOCK:
        if reservation.cancel():
            _WAITING_WORKERS.remove(reservation)
            return
    # Admission won the race. It owns a slot even if its result has not yet
    # reached the caller; release it exactly once when that grant completes.
    reservation.add_done_callback(lambda _future: _release_worker_slot())


def _release_worker_slot() -> None:
    global _ACTIVE_TIMED_WORKERS
    next_waiter = None
    with _ACTIVE_LOCK:
        _ACTIVE_TIMED_WORKERS = max(0, _ACTIVE_TIMED_WORKERS - 1)
        if _WAITING_WORKERS:
            next_waiter = _WAITING_WORKERS.popleft()
            next_waiter.set_running_or_notify_cancel()
            _ACTIVE_TIMED_WORKERS += 1
    if next_waiter is not None:
        next_waiter.set_result(None)


def _release_slot_once_stopped(
    future: Future, tool_name: str, client_id: str, execution_started_at: list[float], deadline_left: float,
    grace: float,
) -> None:
    """Release a slot whose wait failed; a body still running keeps its deadline, then is contained.

    The one exception: when the containment watchdog itself cannot be created, the daemon exits at
    once, as it does for a timed-out body, rather than leave the body unbounded.
    """
    if future.done() or future.cancel():
        _release_worker_slot()
        return
    _contain_running_body(future, tool_name, client_id, execution_started_at, max(0.0, deadline_left) + grace)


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
            _runtime_observation(tool_name, client_id, 'late_finished', elapsed_ms=elapsed_ms)

    def _exit_if_running() -> None:
        if future.done():
            _settle(future)
            return
        try:
            if not frozen:
                _record_before_exit(tool_name, client_id, hard_exit_after_sec)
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


def _record_before_exit(tool_name: str, client_id: str, hard_exit_after_sec: float) -> None:
    """Record the coming exit, waiting at most ``_EXIT_RECORD_WAIT_SEC``: a stalled write never postpones it."""
    recorder = threading.Thread(
        target=_runtime_observation, args=(tool_name, client_id, 'hard_exit'),
        kwargs={'hard_exit_after_sec': hard_exit_after_sec},
        name='daecore-hard-exit-record', daemon=True,
    )
    recorder.start()
    recorder.join(_EXIT_RECORD_WAIT_SEC)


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
    *,
    writes: bool,
    search: bool = False,
    timeouts: dict | None = None,
) -> MCPError:
    """``timeouts``: for a search, the run of search timeouts its record left, or None when none was recorded."""
    # Hosts show the message, so it says what happened and who does what next.
    after = f'{timeout_sec:g} second{"" if timeout_sec == 1 else "s"}'
    if writes:
        happened = (f'{tool_name} timed out after {after}; its write may or may not have committed. An identical '
                    'retry within the hour is safe: it reports the earlier commit if there was one and never '
                    'writes twice.')
    else:
        happened = f'{tool_name} timed out after {after}; nothing was changed.'
    retryable, action_by = True, 'agent'
    if search:
        from daecore.observability.rolling import describe_search_timeouts

        if timeouts is not None and timeouts['repeating']:
            # The same search keeps running out of time: only the operator can change why.
            retryable, action_by = False, 'operator'
            action = (f'{describe_search_timeouts(timeouts)}, so retrying will not help; the operator runs '
                      '`daecore doctor`.')
        else:
            action = 'Retry the identical call once. If it times out again, the operator runs `daecore doctor`.'
    else:
        action = ('Retry the identical call once. If timeouts repeat, the operator runs `daecore restart` and '
                  'checks ~/.daecore/mcp_events.jsonl for mcp_tool_timed_out records.')
    return MCPError(
            code=MCP_TOOL_TIMEOUT_ERROR_CODE,
            message=f'{happened} {action}',
            data={
                'tool': tool_name,
                'client_id': client_id,
                'timeout_sec': timeout_sec,
                'duration_ms': round(elapsed_ms, 1),
                'retryable': retryable,
                'action': action,
                'action_by': action_by,
            },
        )


def _active_worker_count() -> int:
    with _ACTIVE_LOCK:
        return _ACTIVE_TIMED_WORKERS


__all__ = [
    'mcp_tool_guard',
    'request_deadline',
    'run_mcp_tool',
    'run_http_tool',
    'RequestDeadlineExceeded',
]
