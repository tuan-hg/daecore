"""The request layer that every request passes before the SDK dispatches it.

Only this layer sees every call: the SDK refuses wrong arguments before a tool's body runs, and a reply's size is
known only once it is serialized. It is also where a failure that the SDK words by itself gets the fields that every
other failure has.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from daecore import read_posture
from daecore.operations.frozen_read import FrozenReadRefused
from daecore.relay_support import protocol
from daecore.server.lifecycle import get_context
from daecore.server.refusals import (
    frozen_read_error,
    next_step,
    once_saving,
    protocol_error,
    unconfirmed_text,
)
from daecore.server.tool_codes import MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE

from . import content_access, refusals, runtime
from .arguments import ToolArguments, serve
from .audit import CallAudit, call_audit, emit_call_audit, reply_text

# What a host may still ask of an update's frozen view, beside its read tools.
_FROZEN_METHODS = frozenset({'server/discover', 'tools/list', 'ping'})
# How much of a tool name nobody registered an answer repeats.
_UNKNOWN_NAME_CHARS = 64


@dataclass(frozen=True)
class _Call:
    """One ``tools/call`` as it arrived, with its clock, its audit record and the update's frozen view, if one serves it."""

    params: Mapping
    arguments: Any
    started: float
    audit: CallAudit
    frozen: Any

    @property
    def tool(self) -> str:
        return self.audit.tool


@contextmanager
def _errors_completed() -> Iterator[None]:
    """Give an error that lacks them the fields that every refusal carries."""
    try:
        yield
    except Exception as exc:
        completed = refusals.completed(exc)
        if completed is exc:
            raise
        raise completed from exc


class ToolRequestMiddleware:
    """Start every tool's clock before readiness and SDK worker scheduling,
    and write each ``tools/call``'s one audit row once its reply exists."""

    def __init__(self, arguments: ToolArguments | None = None):
        self.arguments = arguments if arguments is not None else ToolArguments()

    async def __call__(self, ctx: Any, call_next: Callable[[Any], Any]) -> Any:
        frozen = read_posture.current()
        if ctx.method != 'tools/call':
            with _errors_completed():
                return await _other_request(ctx, call_next, frozen)

        params = ctx.params if isinstance(ctx.params, Mapping) else {}
        # A missing or malformed name is the SDK's to refuse; the call is still
        # audited, as an unregistered tool.
        tool_name = params.get('name') if isinstance(params.get('name'), str) else ''
        arguments = params.get('arguments')
        started = time.perf_counter()
        result = failure = None
        with call_audit(tool_name, arguments if isinstance(arguments, Mapping) else None) as audit:
            audit.frozen = frozen is not None
            try:
                with _errors_completed():
                    result = await self._run(_Call(params, arguments, started, audit, frozen), ctx, call_next)
                return result
            except BaseException as exc:
                failure = exc
                raise
            finally:
                emit_call_audit(audit, ctx, result=result, failure=failure,
                                duration_ms=(time.perf_counter() - started) * 1000,
                                registered=self.arguments.registers(audit.tool))

    async def _run(self, call: _Call, ctx: Any, call_next: Callable[[Any], Any]) -> Any:
        if call.frozen is not None:
            _admit_frozen(call)
        # Before the readiness wait and worker scheduling: a call that
        # cannot validate should not first pay for a model load.
        refusal = self._argument_refusal(call)
        if refusal is not None:
            return refusal
        timeout_sec = _timeout(call.params)
        if call.frozen is None and call.tool in self.arguments.content_readiness:
            await content_access.wait_content_path_ready_async(
                max(0.0, timeout_sec - (time.perf_counter() - call.started)),
            )
        with runtime.request_deadline(call.started, timeout_sec):
            result = await call_next(ctx)
        return self._sdk_failure(call) if _failed_in_words(result) else result

    def _sdk_failure(self, call: _Call) -> Any:
        """The reply to a call that the SDK ended with a sentence: nobody registered its tool, or the body crashed."""
        if call.audit.ran:
            return _crashed(call)
        if self.arguments.registers(call.tool):
            return _refused(call, 'invalid_arguments', 'The arguments do not fit this tool.',
                            f'Correct the named arguments. {self.arguments.reminder(call.tool)}'.rstrip())
        name = call.tool[:_UNKNOWN_NAME_CHARS]
        return _refused(call, 'unknown_tool',
                        f"Unknown tool: {name}. Daecore's tools are: {', '.join(sorted(self.arguments.schemas))}.")

    def _argument_refusal(self, call: _Call) -> Any | None:
        """The reply to arguments the tool cannot take, or None. An unknown name is raised as an error instead."""
        if call.arguments is not None and not isinstance(call.arguments, Mapping):
            return None  # Not an object at all, which the SDK refuses.
        arguments = call.arguments or {}
        unknown = self.arguments.unknown(call.tool, arguments)
        if unknown:
            call.audit.rejected = tuple(unknown)
            raise self.arguments.unknown_refusal(call.tool, unknown)
        problem = self.arguments.problem(call.tool, arguments)
        if problem is None:
            return None
        return _refused(call, 'invalid_arguments', problem,
                        f'Correct the named arguments. {self.arguments.reminder(call.tool)}'.rstrip())


async def _other_request(ctx: Any, call_next: Callable[[Any], Any], frozen: Any) -> Any:
    if frozen is not None and ctx.method not in _FROZEN_METHODS:
        raise frozen_read_error(FrozenReadRefused(frozen.capability.retry_after_sec))
    if ctx.method == 'resources/read':
        with get_context().request():
            return await call_next(ctx)
    return await call_next(ctx)


def _admit_frozen(call: _Call) -> None:
    try:
        call.frozen.admit(call.tool)
    except FrozenReadRefused as exc:
        raise frozen_read_error(exc) from exc


def _timeout(params: Mapping) -> float:
    try:
        return protocol.tool_timeout(params)
    except ValueError as exc:
        raise protocol_error(MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE, 'invalid_request', str(exc),
                             field=f'_meta.{protocol.TOOL_TIMEOUT_META_KEY}') from exc


def _failed_in_words(result: Any) -> bool:
    """Whether a reply is a failure that the SDK worded. Daecore's own replies are one JSON object."""
    failed = result.get('isError') if isinstance(result, Mapping) else getattr(result, 'is_error', False)
    return failed is True and not (reply_text(result) or '').startswith('{')


def _refused(call: _Call, code: str, message: str, action: str | None = None) -> Any:
    """The reply to a call that the request layer turned away, recorded as such."""
    call.audit.outcome, call.audit.code = 'refused', code
    return _failed(call, code, message, outcome='refused', action=action)


def _crashed(call: _Call) -> Any:
    """The reply to a call whose body raised an error that Daecore does not know. Only the log keeps its class."""
    from daecore.memory.canonical.retry_outcomes import runs_again

    message, step = f'Error executing tool {call.tool}', next_step('internal_error')
    if call.audit.saving:
        message, step = unconfirmed_text(message), once_saving(step, runs_again=runs_again(call.tool, call.arguments))
    return _failed(call, 'internal_error', message, outcome='error', action=step.action, by=step.by,
                   retryable=step.retryable, unconfirmed=step.unconfirmed)


def _failed(call: _Call, code: str, message: str, **answers: Any) -> Any:
    from daecore.server.packets import PendingToolResult, envelope

    return PendingToolResult(envelope(call.tool, ok=False, code=code, error=message, duration_ms=0.0,
                                      **answers)).serialize(call.started)


def harden_registered_tool_arguments(fastmcp: Any) -> ToolArguments:
    """Make every registered tool reject unknown arguments, and check each later call against what hosts are served."""
    tools = getattr(getattr(fastmcp, '_tool_manager', None), '_tools', None)
    if not isinstance(tools, dict):
        raise RuntimeError('MCPServer tool registry is unavailable')
    contract = serve(tools)
    fastmcp.tool_arguments = contract
    for layer in fastmcp.middleware:
        if isinstance(layer, ToolRequestMiddleware):
            layer.arguments = contract
    return contract


__all__ = ['ToolRequestMiddleware', 'harden_registered_tool_arguments']
