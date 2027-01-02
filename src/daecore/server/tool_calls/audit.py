"""Content-free records of MCP tool calls: each call's audit row and the runtime's tool events.

The request middleware opens one :class:`CallAudit` per ``tools/call``; the tool guard, running in the request's
context, adds the reply's outcome and the facts only the tool body knows, and the middleware writes the row once
the reply exists. Names are recorded, never values. Telemetry never changes a tool's result.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from mcp.shared.jsonrpc_dispatcher import handler_exception_to_error_data
from mcp_types.jsonrpc import INVALID_PARAMS

from daecore import exception_text, read_posture
from daecore.relay_support import protocol
from daecore.server.attribution import extract_agent_attribution, telemetry_client_id
from daecore.server.rate_limit import RATE_LIMIT_ERROR_CODE
from daecore.server.tool_codes import (
    MCP_TOOL_ACCELERATOR_ERROR_CODE,
    MCP_TOOL_CONFIG_ERROR_CODE,
    MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE,
    MCP_TOOL_LOCK_FAULT_ERROR_CODE,
    MCP_TOOL_OPERATION_REFUSED_ERROR_CODE,
    MCP_TOOL_STORE_LOCKED_ERROR_CODE,
    MCP_TOOL_TIMEOUT_ERROR_CODE,
    MCP_TOOL_TIMEOUT_HARD_EXIT_CODE,
    MCP_TOOL_WARMING_ERROR_CODE,
)
from daecore.server.tool_inventory import write_audit_tools


@dataclass
class CallAudit:
    """What one ``tools/call`` contributes to its single audit row."""

    tool: str
    arguments: Mapping | None
    ran: bool = False
    frozen: bool = False
    outcome: str | None = None
    code: str | None = None
    rejected: tuple[str, ...] = ()
    facts: dict = field(default_factory=dict)

    def failed(self, exc: BaseException) -> None:
        # The SDK answers any exception but an MCP error with an error reply
        # the middleware cannot trace back to its class.
        self.outcome, self.code = 'error', exception_text.type_name(exc)


_CALL_AUDIT: ContextVar[CallAudit | None] = ContextVar('daecore_call_audit', default=None)
# Names are recorded, never values; both stay bounded whatever a client sends.
_AUDIT_NAME_CHARS = 64
_AUDIT_NAMES_MAX = 32
# The writes whose `operation` argument chooses what a call does, with the operation an omitted one means.
_OPERATION_DEFAULTS = {'annotate_memory': 'add', 'correct_memory': None}
# Runtime refusals arrive as MCP errors; the row names them, not their text.
_MCP_ERROR_NAMES = {
    RATE_LIMIT_ERROR_CODE: 'rate_limited',
    MCP_TOOL_TIMEOUT_ERROR_CODE: 'timeout',
    MCP_TOOL_CONFIG_ERROR_CODE: 'configuration',
    MCP_TOOL_STORE_LOCKED_ERROR_CODE: 'store_locked',
    protocol.MCP_TOOL_MAINTENANCE_ERROR_CODE: 'maintenance',
    MCP_TOOL_OPERATION_REFUSED_ERROR_CODE: 'operation_refused',
    MCP_TOOL_WARMING_ERROR_CODE: 'warming',
    MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE: 'invalid_arguments',
    MCP_TOOL_ACCELERATOR_ERROR_CODE: 'accelerator',
    MCP_TOOL_LOCK_FAULT_ERROR_CODE: 'lock_fault',
    INVALID_PARAMS: 'invalid_params',
}
# The caller's own malformed request, refused before any tool ran.
_REFUSAL_CODES = frozenset({MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE, INVALID_PARAMS})


@contextmanager
def call_audit(tool: str, arguments: Mapping | None) -> Iterator[CallAudit]:
    """Open the one audit record of a ``tools/call`` for the request's context."""
    audit = CallAudit(tool, arguments)
    token = _CALL_AUDIT.set(audit)
    try:
        yield audit
    finally:
        _CALL_AUDIT.reset(token)


def current_call_audit() -> CallAudit | None:
    """The open call's audit record, or None outside a ``tools/call``."""
    return _CALL_AUDIT.get()


def _audit_names(names: Iterable[Any]) -> list[str]:
    return sorted(str(name)[:_AUDIT_NAME_CHARS] for name in names)[:_AUDIT_NAMES_MAX]


def _reply_text(result: Any) -> str | None:
    """The reply's text body. Middleware receives the SDK's wire dict; a
    caller below the SDK hands over the result model itself."""
    if isinstance(result, Mapping):
        content = result.get('content')
        first = content[0] if isinstance(content, list) and content else None
        if isinstance(first, Mapping) and first.get('type') == 'text' and isinstance(first.get('text'), str):
            return first['text']
        return None
    content = getattr(result, 'content', None)
    if content and getattr(content[0], 'type', None) == 'text':
        return content[0].text
    return None


def _is_error_reply(result: Any) -> bool:
    if isinstance(result, Mapping):
        return result.get('isError') is True
    return getattr(result, 'is_error', False) is True


def _call_outcome(audit: CallAudit, result: Any, failure: BaseException | None, *,
                  registered: bool) -> tuple[str, str | None]:
    """How a call ended, as an outcome and an optional content-free code."""
    if failure is not None:
        # The SDK's own mapping names the wire error: an MCP error carries its
        # code, and its request validation answers invalid parameters.
        error = handler_exception_to_error_data(failure)
        if error is not None:
            return ('refused' if error.code in _REFUSAL_CODES else 'error',
                    _MCP_ERROR_NAMES.get(error.code, str(error.code)))
        return 'error', exception_text.type_name(failure)
    if audit.outcome is not None:
        return audit.outcome, audit.code
    if _is_error_reply(result):
        if audit.ran:
            return 'error', 'unrecognized_result'
        # The SDK answered before any tool body ran: the tool name is not
        # registered, or a server never hardened left value checks to the SDK.
        return 'refused', 'invalid_arguments' if registered else 'unknown_tool'
    return 'completed', None


def emit_call_audit(audit: CallAudit, ctx: Any | None, *, result: Any, failure: BaseException | None,
                    duration_ms: float, registered: bool) -> None:
    """Write the call's one content-free row; telemetry never changes a result."""
    if audit.frozen or read_posture.active():
        return
    try:
        from mcp.server.mcpserver import Context

        from daecore.observability.event_log import append_mcp_event

        tool = audit.tool if registered else 'unregistered'
        # Middleware receives the low-level SDK context. Preserve its metadata
        # through the same Context interface the tool-body attribution uses.
        runtime, session = extract_agent_attribution(Context(request_context=ctx) if ctx is not None else None)
        outcome, code = _call_outcome(audit, result, failure, registered=registered)
        row: dict[str, Any] = {
            'tool': tool, 'requester': runtime or 'unknown', 'client_id': telemetry_client_id(runtime, session),
            'outcome': outcome, 'duration_ms': round(duration_ms, 1),
        }
        if code is not None:
            row['code'] = str(code)[:_AUDIT_NAME_CHARS]
        reply = _reply_text(result)
        if reply is not None:
            row['response_bytes'] = len(reply.encode('utf-8'))
        if registered and audit.arguments is not None:
            rejected = frozenset(audit.rejected)
            row['arguments'] = _audit_names(name for name in audit.arguments if name not in rejected)
            if audit.rejected:
                row['rejected_arguments'] = _audit_names(audit.rejected)
            # An exact read's query: its keys, and the fields its conditions name.
            query = audit.arguments.get('query')
            if isinstance(query, Mapping):
                row['query_keys'] = _audit_names(query)
                if isinstance(query.get('where'), Mapping):
                    row['filter_keys'] = _audit_names(query['where'])
            if tool in _OPERATION_DEFAULTS:
                row['operation'] = _operation(tool, audit.arguments)
        row.update(audit.facts)
        append_mcp_event('write_audit' if tool in write_audit_tools() else 'read_audit',
                         'info' if failure is None and outcome not in {'refused', 'error'} else 'warn', **row)
        if 'attribution_source' in row:
            from daecore.observability.rolling import record_write_attribution

            record_write_attribution(row['requester'], row['attribution_source'])
    except Exception:  # noqa: BLE001 — audit failure cannot surface to the caller; health counts it
        from daecore.observability.rolling import FAULTS

        FAULTS.record('call_audit:failed')


def _operation(tool: str, arguments: Mapping) -> str:
    """The operation a call named, from the tool's own choices, or ``invalid``; never the value sent."""
    from typing import get_args

    from daecore.server.tools._arguments import AnnotationOperation, CorrectionOperation

    choices = get_args(AnnotationOperation if tool == 'annotate_memory' else CorrectionOperation)
    operation = arguments.get('operation', _OPERATION_DEFAULTS[tool])
    return operation if isinstance(operation, str) and operation in choices else 'invalid'


def result_outcome(result: Any) -> str:
    """The content-free outcome a returned tool result reports.

    A tool result that carries ``isError`` is a refusal or failure the tool
    answered itself (validation, authority, a busy store); its packet names
    the code, so the rolling window and the write audit count it as such
    instead of as a completed write.
    """
    from daecore.server.packets import PendingToolResult

    if isinstance(result, PendingToolResult):
        if result.packet['ok']:
            return 'completed'
        outcome, code = result.packet['outcome'], result.packet.get('code')
    else:
        if not getattr(result, 'is_error', False):
            return 'completed'
        # A rendered reply carries its failure as one error object.
        body = json.loads(result.content[0].text)
        outcome, code = body.get('outcome'), (body.get('error') or {}).get('code')
    kind = 'refused' if outcome == 'refused' else 'error'
    return f'{kind}:{code}' if code else kind


def record_call(tool_name: str, outcome: str, elapsed_ms: float) -> None:
    """Record the guarded call's stages and processor time for its audit row, and the stages for the rolling window."""
    try:
        from daecore.observability.rolling import record_mcp_call, stage_times
        from daecore.stage_timings import current_timings

        timing = current_timings()
        stages = timing.snapshot(timing.started + elapsed_ms / 1000) if timing is not None else None
        audit = current_call_audit()
        if stages is not None and audit is not None:
            audit.facts['call_stages'] = stage_times(stages)
            if timing.processor is not None:
                audit.facts['processor'] = timing.processor.snapshot()
        record_mcp_call(tool_name, outcome, elapsed_ms, stages=stages)
    except Exception:  # noqa: BLE001 - a counter never breaks a tool; health counts the loss
        _count_lost('call_count:failed')


def client_id(ctx: Any | None) -> str:
    """Stable telemetry identity: ``runtime:session`` (see server.attribution)."""
    return telemetry_client_id(*extract_agent_attribution(ctx))


def _append_event(event: str, level: str, **fields: Any) -> None:
    try:
        from daecore.observability.event_log import append_mcp_event

        append_mcp_event(event, level, **fields)
    except Exception:  # noqa: BLE001 - a lost event record never changes the call it describes; health counts it
        _count_lost('call_event:failed')


def _count_lost(kind: str) -> None:
    """Count a lost telemetry record as a health fault, without failing the call."""
    try:
        from daecore.observability.rolling import FAULTS

        FAULTS.record(kind)
    except Exception:  # noqa: BLE001 - nothing is left to report a broken fault counter to
        pass


def emit_timeout(tool_name: str, client: str, timeout_sec: float, elapsed_ms: float, *,
                 hard_exit_after_sec: float | None, active_timed_workers: int, stuck_at: str | None) -> None:
    fields: dict[str, Any] = {
        'tool': tool_name,
        'client_id': client,
        'timeout_sec': timeout_sec,
        'duration_ms': round(elapsed_ms, 1),
        'active_timed_workers': active_timed_workers,
    }
    if stuck_at is not None:
        fields['stuck_at'] = stuck_at
    if hard_exit_after_sec is None:
        fields['action_hint'] = (
            'native MCP deadline expired before any worker remained '
            'running; no hard-exit watchdog was needed'
        )
    else:
        fields['hard_exit_after_sec'] = hard_exit_after_sec
        fields['action_hint'] = (
            'native MCP tool deadline fired; daemon will hard-exit if the '
            'worker does not finish within the hard-exit grace'
        )
    _append_event('mcp_tool_timed_out', 'error', **fields)


def emit_timeout_hard_exit(tool_name: str, client: str, hard_exit_after_sec: float) -> None:
    _append_event(
        'mcp_tool_timeout_hard_exit',
        'error',
        tool=tool_name,
        client_id=client,
        hard_exit_after_sec=hard_exit_after_sec,
        exit_code=MCP_TOOL_TIMEOUT_HARD_EXIT_CODE,
        action_hint='MCP tool worker exceeded hard-exit grace; launcher should respawn daemon',
    )


def emit_config_error(tool_name: str, client: str, exc: Exception) -> None:
    _append_event(
        'mcp_tool_config_error',
        'error',
        tool=tool_name,
        client_id=client,
        error_type=exception_text.type_name(exc),
        detail=str(exc),
        action_hint='run `daecore refresh --all`',
    )


def emit_late_finish(tool_name: str, client: str, elapsed_ms: float) -> None:
    _append_event(
        'mcp_tool_late_finished',
        'warn',
        tool=tool_name,
        client_id=client,
        duration_ms=round(elapsed_ms, 1),
        action_hint='a tool finished after its native timeout; inspect prior timeout event',
    )


__all__ = [
    'CallAudit',
    'call_audit',
    'client_id',
    'current_call_audit',
    'emit_call_audit',
    'emit_config_error',
    'emit_late_finish',
    'emit_timeout',
    'emit_timeout_hard_exit',
    'record_call',
    'result_outcome',
]
