"""The request layer every ``tools/call`` passes before the SDK dispatches it.

Only this layer sees every call: the SDK refuses wrong arguments before a tool's body runs, and a reply's size is
known only once it is serialized.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from mcp.shared.exceptions import MCPError

from daecore import read_posture
from daecore.operations.frozen_read import FrozenReadRefused
from daecore.relay_support import protocol
from daecore.server import content_access, tool_arguments, tool_audit, tool_runtime
from daecore.server.lifecycle import get_context
from daecore.server.tool_arguments import ToolArguments
from daecore.server.tool_codes import MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE

# What a host may still ask of an update's frozen view, beside its read tools.
_FROZEN_METHODS = frozenset({'server/discover', 'tools/list', 'ping'})


@dataclass(frozen=True)
class _Call:
    """One ``tools/call`` as it arrived, with its clock, its audit record and the update's frozen view, if one serves it."""

    params: Mapping
    arguments: Any
    started: float
    audit: tool_audit.CallAudit
    frozen: Any

    @property
    def tool(self) -> str:
        return self.audit.tool


class ToolRequestMiddleware:
    """Start every tool's clock before readiness and SDK worker scheduling,
    and write each ``tools/call``'s one audit row once its reply exists."""

    def __init__(self, arguments: ToolArguments | None = None):
        self.arguments = arguments if arguments is not None else ToolArguments()

    async def __call__(self, ctx: Any, call_next: Callable[[Any], Any]) -> Any:
        frozen = read_posture.current()
        if ctx.method != 'tools/call':
            return await _other_request(ctx, call_next, frozen)

        params = ctx.params if isinstance(ctx.params, Mapping) else {}
        # A missing or malformed name is the SDK's to refuse; the call is still
        # audited, as an unregistered tool.
        tool_name = params.get('name') if isinstance(params.get('name'), str) else ''
        arguments = params.get('arguments')
        started = time.perf_counter()
        result = failure = None
        with tool_audit.call_audit(tool_name, arguments if isinstance(arguments, Mapping) else None) as audit:
            audit.frozen = frozen is not None
            try:
                result = await self._run(_Call(params, arguments, started, audit, frozen), ctx, call_next)
                return result
            except BaseException as exc:
                failure = exc
                raise
            finally:
                tool_audit.emit_call_audit(audit, ctx, result=result, failure=failure,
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
        with tool_runtime.request_deadline(call.started, timeout_sec):
            return await call_next(ctx)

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
        call.audit.outcome, call.audit.code = 'refused', 'invalid_arguments'
        return _invalid_arguments(call, problem, self.arguments.reminder(call.tool))


async def _other_request(ctx: Any, call_next: Callable[[Any], Any], frozen: Any) -> Any:
    if frozen is not None and ctx.method not in _FROZEN_METHODS:
        raise MCPError(**FrozenReadRefused(frozen.capability.retry_after_sec).error)
    if ctx.method == 'resources/read':
        with get_context().request():
            return await call_next(ctx)
    return await call_next(ctx)


def _admit_frozen(call: _Call) -> None:
    try:
        call.frozen.admit(call.tool)
    except FrozenReadRefused as exc:
        raise MCPError(**exc.error) from exc


def _timeout(params: Mapping) -> float:
    try:
        return protocol.tool_timeout(params)
    except ValueError as exc:
        raise MCPError(code=MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE, message=str(exc)) from exc


def _invalid_arguments(call: _Call, problem: str, reminder: str):
    from daecore.server.packets import PendingToolResult, envelope

    return PendingToolResult(envelope(
        call.tool, outcome='refused', ok=False, code='invalid_arguments', error=problem,
        action=f'Correct the named arguments. {reminder}'.rstrip(),
        duration_ms=0.0,
    )).serialize(call.started)


def harden_registered_tool_arguments(fastmcp: Any) -> ToolArguments:
    """Make every registered tool reject unknown arguments, and check each later call against what hosts are served."""
    tools = getattr(getattr(fastmcp, '_tool_manager', None), '_tools', None)
    if not isinstance(tools, dict):
        raise RuntimeError('MCPServer tool registry is unavailable')
    contract = tool_arguments.serve(tools)
    fastmcp.tool_arguments = contract
    for layer in fastmcp.middleware:
        if isinstance(layer, ToolRequestMiddleware):
            layer.arguments = contract
    return contract


__all__ = ['ToolArguments', 'ToolRequestMiddleware', 'harden_registered_tool_arguments']
