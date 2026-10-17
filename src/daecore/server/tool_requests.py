"""The request layer every ``tools/call`` passes before the SDK dispatches it.

Only this layer sees every call: a refusal for an unknown argument name or an invalid value never reaches a tool
body, and the reply's size is known only after serialization. It screens argument names against the published
schemas, starts the tool's one deadline before readiness and SDK worker scheduling, and writes each call's audit
row once its reply exists.
"""
from __future__ import annotations

import inspect
import time
from collections.abc import Callable, Mapping
from typing import Any

from mcp.shared.exceptions import MCPError

from daecore import read_posture
from daecore.operations.frozen_read import FrozenReadRefused
from daecore.relay_support import protocol
from daecore.server import content_access, tool_audit, tool_runtime
from daecore.server.lifecycle import get_context
from daecore.server.tool_codes import MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE

# Armed ONLY by the daemon serve path (boot.common_boot). CLI, direct
# in-process, and test callers run tools against stubbed or fast-loading
# state where a cold singleton is not a multi-second ONNX load, so the gate
# must never fire for them.
_CONTENT_READINESS_TOOLS: set[str] = set()
# Accepted argument names per tool, copied from the published schema when the
# registry is hardened. Unknown names are screened against this before
# dispatch; see `_refuse_unknown_arguments` for why that screen exists here
# rather than being left to the SDK's own validation.
_TOOL_ARGUMENT_NAMES: dict[str, frozenset[str]] = {}


def _refuse_unknown_arguments(tool_name: str, arguments: Mapping, audit: tool_audit.CallAudit | None = None) -> None:
    """Refuse an unknown argument name with the set the tool does accept.

    Every registered model forbids unknown fields, but that rejection is
    raised inside the SDK's argument validation and converted to an error
    result before the tool body or `mcp_tool_guard` runs, and it never tells
    the caller what IS accepted. Screening names here makes that one failure
    instructive; the call's audit row records the rejected names.

    Only names are screened. A missing or wrong-typed field already names the
    field it is about, so the SDK's validation stays the single owner of
    those. No replacement is suggested: the nearest string is not the
    intended argument often enough to be worth the confident wrong answer.
    """
    accepted = _TOOL_ARGUMENT_NAMES.get(tool_name)
    if accepted is None:
        return
    unknown = sorted(set(arguments) - accepted)
    if not unknown:
        return
    accepted_list = sorted(accepted)
    if audit is not None:
        audit.rejected = tuple(unknown)
    raise MCPError(
        code=MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE,
        message=(
            f"{tool_name} received unknown argument(s): {', '.join(unknown)}. "
            f"It accepts: {', '.join(accepted_list) or 'no arguments'}."
        ),
        data={
            'tool': tool_name,
            'unknown_arguments': unknown,
            'accepted_arguments': accepted_list,
            'recovery': 're-read the tool schema; argument names are not interchangeable',
        },
    )


def _registered(tool: str) -> bool:
    return not _TOOL_ARGUMENT_NAMES or tool in _TOOL_ARGUMENT_NAMES


class ToolRequestMiddleware:
    """Start every tool's clock before readiness and SDK worker scheduling,
    and write each ``tools/call``'s one audit row once its reply exists."""

    async def __call__(self, ctx: Any, call_next: Callable[[Any], Any]) -> Any:
        frozen = read_posture.current()
        if ctx.method != 'tools/call':
            if frozen is not None:
                if ctx.method not in {'server/discover', 'tools/list', 'ping'}:
                    raise MCPError(**FrozenReadRefused(frozen.capability.retry_after_sec).error)
                return await call_next(ctx)
            if ctx.method == 'resources/read':
                with get_context().request():
                    return await call_next(ctx)
            return await call_next(ctx)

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
                if frozen is not None:
                    try:
                        frozen.admit(tool_name)
                    except FrozenReadRefused as exc:
                        raise MCPError(**exc.error) from exc
                if isinstance(arguments, Mapping):
                    # Before the readiness wait and worker scheduling: a call that
                    # cannot validate should not first pay for a model load.
                    _refuse_unknown_arguments(tool_name, arguments, audit)
                timeout_sec = protocol.TOOL_TIMEOUT_SEC
                if frozen is None and tool_name in _CONTENT_READINESS_TOOLS:
                    await content_access.wait_content_path_ready_async(timeout_sec)
                elif frozen is None and tool_name == 'remember':
                    await content_access.wait_similarity_ready_async(
                        max(0.0, timeout_sec - (time.perf_counter() - started)),
                    )
                with tool_runtime.request_deadline(started, timeout_sec):
                    result = await call_next(ctx)
                return result
            except BaseException as exc:
                failure = exc
                raise
            finally:
                tool_audit.emit_call_audit(audit, ctx, result=result, failure=failure,
                                duration_ms=(time.perf_counter() - started) * 1000,
                                registered=_registered(audit.tool))


def harden_registered_tool_arguments(fastmcp: Any) -> None:
    """Make every registered MCPServer argument model reject unknown fields,
    and serve each description without its source indentation: hosts cut
    long descriptions (Claude Code at 2,048 characters by default), and
    leading spaces would spend that allowance on nothing."""
    manager = getattr(fastmcp, '_tool_manager', None)
    if manager is None:
        return
    tools = getattr(manager, '_tools', None)
    if not isinstance(tools, dict):
        raise RuntimeError('MCPServer tool registry is unavailable')
    content_readiness_tools: set[str] = set()
    argument_names: dict[str, frozenset[str]] = {}
    for name, tool in tools.items():
        metadata = getattr(tool, 'fn_metadata', None)
        model = getattr(metadata, 'arg_model', None)
        if model is None:
            raise RuntimeError(f'MCPServer tool {name!r} has no argument model')
        model.model_config['extra'] = 'forbid'
        model.model_rebuild(force=True)
        parameters = model.model_json_schema(by_alias=True)
        if parameters.get('additionalProperties') is not False:
            raise RuntimeError(
                f'MCPServer tool {name!r} did not reject unknown arguments'
            )
        tool.parameters = parameters
        tool.description = inspect.cleandoc(tool.description or '')
        # Arm the pre-dispatch name screen from the schema clients are served,
        # so the accepted set can never drift from the published contract.
        argument_names[name] = frozenset(parameters.get('properties', {}))
        if getattr(tool.fn, '_daecore_content_readiness', False):
            content_readiness_tools.add(name)
    _CONTENT_READINESS_TOOLS.clear()
    _CONTENT_READINESS_TOOLS.update(content_readiness_tools)
    _TOOL_ARGUMENT_NAMES.clear()
    _TOOL_ARGUMENT_NAMES.update(argument_names)


__all__ = ['ToolRequestMiddleware', 'harden_registered_tool_arguments']
