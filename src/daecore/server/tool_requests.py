"""The request layer every ``tools/call`` passes before the SDK dispatches it.

Only this layer sees every call: a refusal for an unknown argument name or an invalid value never reaches a tool
body, and the reply's size is known only after serialization. It screens argument names and values against the
published schemas, starts the tool's one deadline before readiness and SDK worker scheduling, and writes each
call's audit row once its reply exists.
"""
from __future__ import annotations

import inspect
import json
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from mcp.shared.exceptions import MCPError
from pydantic import ValidationError

from daecore import read_posture
from daecore.agent_use.features import AgentFeatures, bind_features
from daecore.operations.frozen_read import FrozenReadRefused
from daecore.relay_support import protocol
from daecore.server import content_access, tool_audit, tool_runtime
from daecore.server.lifecycle import get_context
from daecore.server.tool_codes import MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE
from daecore.server.tool_inventory import KEEP_NULL


@dataclass(frozen=True)
class ToolArguments:
    """The hardened registry of one application, never shared with another."""

    # Each tool's argument schema as hosts are served it: the one source of the
    # accepted names and of the schema a refusal repeats.
    schemas: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    validation: Mapping[str, Callable[[dict[str, Any]], Any]] = field(default_factory=dict)
    content_readiness: frozenset[str] = frozenset()


def _current_arguments(contract: ToolArguments, tool_name: str) -> str:
    """One sentence giving the tool's served argument schema, or nothing for an unregistered tool.

    A host can keep showing the tool description a session started with after an
    update replaced the server. That caller's only current copy of the schema is
    the refusal itself, so every argument refusal carries it whole: enough to
    build a valid call without the description.
    """
    schema = contract.schemas.get(tool_name)
    if schema is None:
        return ''
    return (f'{tool_name} takes these arguments now, whatever an older description shows: '
            + json.dumps(schema, ensure_ascii=False, separators=(',', ':')))


def _refuse_unknown_arguments(contract: ToolArguments, tool_name: str, arguments: Mapping,
                              audit: tool_audit.CallAudit | None = None) -> None:
    """Refuse an unknown argument name with the arguments the tool does accept.

    Every registered model forbids unknown fields, but that rejection is
    raised inside the SDK's argument validation and converted to an error
    result before the tool body or `mcp_tool_guard` runs, and it never tells
    the caller what IS accepted. Screening names here makes that one failure
    instructive; the call's audit row records the rejected names.

    Values are checked next, by `_argument_problem`. No replacement name is
    suggested: the nearest string is not the intended argument often enough
    to be worth the confident wrong answer.
    """
    schema = contract.schemas.get(tool_name)
    if schema is None:
        return
    accepted_list = sorted(schema.get('properties', {}))
    unknown = sorted(set(arguments).difference(accepted_list))
    if not unknown:
        return
    if audit is not None:
        audit.rejected = tuple(unknown)
    raise MCPError(
        code=MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE,
        # Hosts show the model the message and not always the data, so the schema is in both.
        message=(
            f"{tool_name} received unknown argument(s): {', '.join(unknown)}. "
            f"It accepts: {', '.join(accepted_list) or 'no arguments'}. "
            f"{_current_arguments(contract, tool_name)}"
        ),
        data={
            'tool': tool_name,
            'unknown_arguments': unknown,
            'accepted_arguments': accepted_list,
            'arguments_schema': schema,
            'recovery': 'build the call from arguments_schema; argument names are not interchangeable',
        },
    )


def _argument_problem(contract: ToolArguments, tool_name: str, arguments: Mapping) -> str | None:
    """Each invalid argument value, by field and rule, else None.

    The tool's own validation runs here before the SDK runs it again: the
    SDK's error text repeats every rejected value, and a reply never echoes
    the agent's input, which can be long or private.
    """
    validate = contract.validation.get(tool_name)
    if validate is None:
        return None
    try:
        validate(dict(arguments))
    except ValidationError as exc:
        return '; '.join(
            f"{'.'.join(str(part) for part in error['loc']) or 'arguments'}: {error['msg']}"
            for error in exc.errors(include_url=False, include_context=False, include_input=False)
        )
    return None


def _argument_refusal(contract: ToolArguments, tool_name: str, problem: str, started: float):
    from daecore.server.packets import PendingToolResult, envelope

    return PendingToolResult(envelope(
        tool_name, outcome='refused', ok=False, code='invalid_arguments', error=problem,
        action=f'Correct the named arguments. {_current_arguments(contract, tool_name)}'.rstrip(),
        duration_ms=0.0,
    )).serialize(started)


class ToolRequestMiddleware:
    """Start every tool's clock before readiness and SDK worker scheduling,
    and write each ``tools/call``'s one audit row once its reply exists."""

    def __init__(self, arguments: ToolArguments | None = None, *, features: AgentFeatures | None = None):
        self.arguments = arguments if arguments is not None else ToolArguments()
        self.features = features

    async def __call__(self, ctx: Any, call_next: Callable[[Any], Any]) -> Any:
        with bind_features(self.features):
            return await self._dispatch(ctx, call_next)

    async def _dispatch(self, ctx: Any, call_next: Callable[[Any], Any]) -> Any:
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
                if isinstance(arguments, Mapping) or arguments is None:
                    # Before the readiness wait and worker scheduling: a call that
                    # cannot validate should not first pay for a model load.
                    if arguments is not None:
                        _refuse_unknown_arguments(self.arguments, tool_name, arguments, audit)
                    problem = _argument_problem(self.arguments, tool_name, arguments or {})
                    if problem is not None:
                        audit.outcome, audit.code = 'refused', 'invalid_arguments'
                        result = _argument_refusal(self.arguments, tool_name, problem, started)
                        return result
                try:
                    timeout_sec = protocol.tool_timeout(params)
                except ValueError as exc:
                    raise MCPError(code=MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE, message=str(exc)) from exc
                if frozen is None and tool_name in self.arguments.content_readiness:
                    await content_access.wait_content_path_ready_async(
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
                                registered=not self.arguments.schemas or audit.tool in self.arguments.schemas)


# Keywords whose values are data rather than schemas, copied as they are.
_DATA_KEYWORDS = frozenset({'default', 'enum', 'const', 'examples', 'required'})
_NULL = {'type': 'null'}
(_KEEP_NULL_KEY,) = KEEP_NULL


def _without_null(node: dict) -> dict:
    """``node`` with a null branch, and the null default that goes with it, left out."""
    branches = node.get('anyOf')
    if not isinstance(branches, list) or _NULL not in branches:
        return node
    kept = [branch for branch in branches if branch != _NULL]
    shown = {key: value for key, value in node.items()
             if key != 'anyOf' and not (key == 'default' and value is None)}
    return {**kept[0], **shown} if len(kept) == 1 else {**shown, 'anyOf': kept}


def _served_schema(schema: dict, *, compact_choices: bool = False) -> dict:
    """``schema`` as hosts receive it: each local ``$ref`` replaced by its
    definition, without the titles that only repeat a property's name, and
    without a null that only means "not given" (see ``KEEP_NULL``).

    Several hosts resolve references poorly or not at all, some reject
    nullable unions, and every byte of a tool list is sent with each model
    request. No argument type refers to itself; one that did would have no
    finite inline form and fails construction here.
    """
    definitions = schema.get('$defs', {})

    def resolve(node, path: tuple[str, ...]):
        if isinstance(node, list):
            return [resolve(item, path) for item in node]
        if not isinstance(node, dict):
            return node
        shown = {}
        for key, value in node.items():
            if key in ('$defs', '$ref', 'title'):
                continue
            if key == 'properties':
                shown[key] = {name: resolve(child, path) for name, child in value.items()}
            else:
                shown[key] = value if key in _DATA_KEYWORDS else resolve(value, path)
        reference = node.get('$ref')
        if reference is not None:
            name = reference.removeprefix('#/$defs/')
            if name == reference or name not in definitions or name in path:
                raise RuntimeError(f'argument schema reference {reference!r} cannot be inlined')
            # Keys beside the reference, such as its description, describe this use.
            shown = {**resolve(definitions[name], (*path, name)), **shown}
        if compact_choices and path and shown.get('type') == 'string' and ('enum' in shown or 'const' in shown):
            # Exact queries inline many closed string choices. Their literal values already enforce the type.
            # Only compact nested definitions, so shared top-level arguments still publish the same schema.
            shown.pop('type')
        return shown if shown.pop(_KEEP_NULL_KEY, False) else _without_null(shown)

    return resolve(schema, ())


# A description line that starts a list item keeps its own line.
_LIST_ITEM = re.compile(r'(?:[-*+]|\d+[.)]) ')


def _served_description(docstring: str) -> str:
    """A tool's docstring as hosts are served it: without its source
    indentation, and with each paragraph or list item on one line. A line
    break inside a paragraph costs an agent about one more token than a
    space and says nothing more."""
    lines: list[str] = []
    for line in inspect.cleandoc(docstring).split('\n'):
        text = line.strip()
        if lines and lines[-1] and text and not _LIST_ITEM.match(text):
            lines[-1] += ' ' + text
        else:
            lines.append(text)
    return '\n'.join(lines)


def harden_registered_tool_arguments(fastmcp: Any) -> ToolArguments:
    """Make every registered MCPServer argument model reject unknown fields,
    and serve each description without its source indentation or line
    wrapping: hosts cut long descriptions (Claude Code 2.1.296 shows 4,096
    characters up front), and leading spaces would spend that allowance on
    nothing."""
    manager = getattr(fastmcp, '_tool_manager', None)
    if manager is None:
        raise RuntimeError('MCPServer tool registry is unavailable')
    tools = getattr(manager, '_tools', None)
    if not isinstance(tools, dict):
        raise RuntimeError('MCPServer tool registry is unavailable')
    content_readiness_tools: set[str] = set()
    argument_schemas: dict[str, Mapping[str, Any]] = {}
    argument_validation: dict[str, Callable[[dict[str, Any]], Any]] = {}
    for name, tool in tools.items():
        metadata = getattr(tool, 'fn_metadata', None)
        model = getattr(metadata, 'arg_model', None)
        if model is None:
            raise RuntimeError(f'MCPServer tool {name!r} has no argument model')
        model.model_config['extra'] = 'forbid'
        model.model_rebuild(force=True)
        parameters = _served_schema(model.model_json_schema(by_alias=True), compact_choices=name in ('browse', 'fetch_stats'))
        if parameters.get('additionalProperties') is not False:
            raise RuntimeError(
                f'MCPServer tool {name!r} did not reject unknown arguments'
            )
        tool.parameters = parameters
        tool.description = _served_description(tool.description or '')
        # Arm the pre-dispatch name screen and its refusals from the schema clients
        # are served, so neither can drift from the published contract.
        argument_schemas[name] = parameters
        argument_validation[name] = metadata.validate_arguments
        if getattr(tool.fn, '_daecore_content_readiness', False):
            content_readiness_tools.add(name)
    contract = ToolArguments(MappingProxyType(argument_schemas), MappingProxyType(argument_validation),
                             frozenset(content_readiness_tools))
    fastmcp.tool_arguments = contract
    for layer in fastmcp.middleware:
        if isinstance(layer, ToolRequestMiddleware):
            layer.arguments = contract
    return contract


__all__ = ['ToolArguments', 'ToolRequestMiddleware', 'harden_registered_tool_arguments']
