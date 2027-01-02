"""The guard around every MCP tool and the runner of HTTP searches: the gates, a worker and one deadline for each call.

Some agent apps wait without limit, so Daecore owns the deadline and a slow call ends in a structured error.
"""
from __future__ import annotations

import functools
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, TypeVar

from daecore import exception_text, read_posture
from daecore.relay_support import protocol
from daecore.request_deadline import RequestDeadlineExceeded
from daecore.server.lifecycle import get_context
from daecore.server.refusals import unconfirmed_error
from daecore.server.tool_inventory import write_audit_tools
from daecore.stage_timings import CallTimings, ProcessorUse, bind_timings, stage

from . import audit, content_access, refusals
from .refusals import Change
from .worker import RouteCaller, TimedExecution, ToolCaller

_T = TypeVar('_T')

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
    """Wrap an MCP tool with Daecore's own deadline. ``breach_check`` refuses a tool that reads evidence during a
    breach, before any cache or search work; ``content_readiness`` first waits for the search models."""

    def _decorate(fn: Callable[..., _T]) -> Callable[..., _T]:
        @functools.wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> _T:
            # Imported before the call's clock starts, so loading the module never counts as the call's time.
            from daecore.server.packets import PendingToolResult

            request = _TOOL_REQUEST.get()
            started = request[0] if request is not None else time.perf_counter()
            with bind_timings(CallTimings(started, processor=ProcessorUse())):
                call = _GuardedCall(tool_name, fn, args, kwargs, started=started, pending_type=PendingToolResult)
                return call.run(breach_check=breach_check, content_readiness=content_readiness)

        # Lets a test prove that every registered tool passes this guard, and so its rate limit.
        _wrapped._daecore_tool_guard = tool_name
        _wrapped._daecore_content_readiness = content_readiness
        return _wrapped

    return _decorate


@dataclass
class _GuardedCall:
    """One public tool call, from its audit record to the reply its client receives.

    The timed worker calls ``execute`` and ``finalize``; the request thread does the rest.
    """

    tool_name: str
    fn: Callable[..., Any]
    args: tuple
    kwargs: dict
    started: float
    pending_type: type
    reply: Any = None

    def __post_init__(self) -> None:
        self.audit = audit.current_call_audit()
        if self.audit is not None:
            self.audit.ran = True
            self.audit.frozen = read_posture.active()
        self.ctx = _extract_ctx(self.args, self.kwargs)
        self.frozen = read_posture.current()
        self.mutating = self.tool_name in write_audit_tools()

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
                arguments=self.kwargs,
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
            audit.record_call(self.tool_name, outcome, (time.perf_counter() - self.started) * 1000)
        if not isinstance(result, self.pending_type):
            return result
        if self.audit is not None:
            self._report(result)
        return self.reply

    def _report(self, result: Any) -> None:
        # Only a reply that exists reports its packet's outcome.
        self.audit.outcome = result.packet['outcome']
        self.audit.code = None if result.packet['ok'] else result.packet.get('code')
        self.audit.facts.update(result.audit or {})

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
        """Check a pending packet and produce its one JSON body, in the worker and under the call's deadline."""
        if isinstance(result, self.pending_type):
            result.validate(self.fn)
            self.reply = result.serialize(self.started)
        return result


def _possible_change(tool_name: str, arguments: dict) -> Change:
    """What a call may have done to memory if it ends without an answer."""
    if tool_name not in write_audit_tools():
        return Change.NONE
    from daecore.memory.canonical.retry_outcomes import runs_again

    return Change.MAYBE_AND_RUNS_AGAIN if runs_again(tool_name, arguments) else Change.MAYBE


def _completed_outcome(result: Any) -> str:
    try:
        return audit.result_outcome(result)
    except Exception:  # noqa: BLE001 - observability cannot alter a completed tool result
        return 'outcome_unavailable'


def _failed_outcome(exc: BaseException) -> str:
    # Every refusal the runtime raises is an `MCPError`; its code
    # is what tells a throttled or fenced call from a failure.
    code = getattr(getattr(exc, 'error', None), 'code', None)
    return f'error:{exception_text.type_name(exc)}' + (f':{code}' if code is not None else '')


def _extract_ctx(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any | None:
    if 'ctx' in kwargs:
        return kwargs['ctx']
    for value in reversed(args):
        if hasattr(value, 'session'):
            return value
    return None


def run_mcp_tool[T](
    tool_name: str,
    ctx: Any | None,
    fn: Callable[[], T],
    *,
    breach_check: bool = False,
    content_readiness: bool = False,
    finalize: Callable[[T], T] | None = None,
    arguments: dict | None = None,
) -> T:
    """Run ``fn`` under the tool deadline, after the rate limit that covers every public tool.

    ``finalize`` prepares the reply of a body that finished in time, in the same worker and deadline. ``arguments``
    are the call's own, which decide what an error can promise about its change.
    """
    get_context().tool_limits.check(tool_name, ctx)
    # Resolved before any worker runs: a timed-out body may hold the import lock.
    change = _possible_change(tool_name, arguments or {})
    call_audit = audit.current_call_audit()
    frozen = read_posture.current()
    if frozen is not None:
        frozen.admit(tool_name)
    prewait = _TOOL_REQUEST.get()
    deadline_started, timeout_sec = prewait if prewait is not None else (time.perf_counter(), protocol.TOOL_TIMEOUT_SEC)
    if frozen is None and prewait is None:
        _wait_until_ready(content_readiness, timeout_sec)

    serving = get_context()
    call = TimedExecution(ToolCaller(tool_name, audit.client_id(ctx)), deadline_started, timeout_sec,
                          check_wait=serving.check_wait, search=tool_name == 'recall')
    work = _ToolWork(call, fn, finalize, serving, call_audit, breach_check=breach_check,
                     content_readiness=content_readiness)
    return _settled(call, work.run if frozen is not None else work.admit_and_run, frozen=frozen, change=change,
                    call_audit=call_audit)


def _wait_until_ready(content_readiness: bool, timeout_sec: float) -> None:
    """Wait, before taking a timed-worker slot, for what the tool's body needs to be ready."""
    if content_readiness:
        # Waiting before a slot is taken keeps a warm-up from holding the slots other tools need. The wait counts
        # against the call's one deadline, because the relay sizes its own timeout from that deadline.
        content_access.wait_content_path_ready(timeout_sec)


@dataclass(frozen=True)
class _ToolWork:
    """What the timed worker runs for one call: its admission and gates, then the body and its reply.

    A frozen read runs only the body, inside the snapshot's own worker.
    """

    call: TimedExecution
    fn: Callable[[], Any]
    finalize: Callable[[Any], Any] | None
    serving: Any
    call_audit: Any
    breach_check: bool
    content_readiness: bool

    def run(self) -> Any:
        """The body and, for a body that finished in time, its reply."""
        # Admission, lazy imports and worker scheduling precede execution.
        self.call.begin_execution()
        with stage('work'):
            result = self.fn()
        if self.finalize is None:
            return result
        self.call.check_complete()
        return self.finalize(result)

    @stage('admission')
    def admit_and_run(self) -> Any:
        """Pass the gates in order, then run the body."""
        from daecore.inference.execution import inference_request
        from daecore.operations.contract import Initiator
        from daecore.operations.errors import OperationRefusedError
        from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES
        from daecore.operations.runtime import operation_scope

        tool_name = self.call.caller.name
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
                        raise refusals.admission_refused()
                    content_access.check_content_access(
                        tool_name, breach_check=self.breach_check, content_readiness=self.content_readiness,
                    )
                    return self.run()
        except OperationRefusedError as exc:
            self.call.check_admission_refusal(exc)
            raise refusals.operation_refused(exc) from exc


def _settled[T](call: TimedExecution, work: Callable[[], T], *, frozen: Any, change: Change, call_audit: Any) -> T:
    """Start the worker and wait for it, turning what it raised into the error its client can act on."""
    try:
        call.start(work, frozen=frozen)
        return call.result()
    except RequestDeadlineExceeded as exc:
        # A body that still runs may save its change after this answer.
        raise refusals.timed_out(call.caller, exc, search=call.search,
                                 change=Change.NONE if call.execution_prevented else change) from None
    except Exception as exc:
        known_error = refusals.content_error(call.caller.name, call.caller.client_id, exc)
        if known_error is None:
            raise
        if call.saving:
            known_error = unconfirmed_error(known_error, runs_again=change is Change.MAYBE_AND_RUNS_AGAIN)
        if known_error is exc:
            raise
        raise known_error from exc
    finally:
        if call_audit is not None:
            # The reply to a crash, here or later in the request, learns from it what the call may have done.
            call_audit.saving = call.saving


async def run_http_tool[T](path: str, fn: Callable[[], T], *, search: bool = False) -> T:
    """Run an authenticated, validated HTTP body under the shared tool deadline; ``search`` counts its timeout
    with an agent's recall."""
    started = time.perf_counter()
    serving = get_context()
    call = TimedExecution(RouteCaller(path), started, protocol.TOOL_TIMEOUT_SEC,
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
                result = _run_http_operation(call.caller.name, execute, timeout_sec=call.remaining())
            except OperationRefusedError as exc:
                call.check_admission_refusal(exc)
                raise
        return result

    await call.start_async(guarded)
    return await call.async_result()


__all__ = [
    'mcp_tool_guard',
    'request_deadline',
    'run_mcp_tool',
    'run_http_tool',
    'RequestDeadlineExceeded',
]
