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

from mcp.shared.exceptions import MCPError

from daecore import exception_text, read_posture
from daecore.server.attribution import extract_agent_attribution, from_program, telemetry_client_id
from daecore.server.tool_codes import MCP_TOOL_TIMEOUT_HARD_EXIT_CODE
from daecore.server.tool_inventory import write_audit_tools


@dataclass
class CallAudit:
    """What one ``tools/call`` contributes to its single audit row."""

    tool: str
    arguments: Mapping | None
    ran: bool = False
    # Whether the body had begun to save its change when it ended.
    saving: bool = False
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
# The caller's own malformed request, refused before any tool ran.
_REFUSAL_CODES = frozenset({'invalid_arguments', 'invalid_request'})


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


def reply_text(result: Any) -> str | None:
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


def _call_outcome(audit: CallAudit, failure: BaseException | None) -> tuple[str, str | None]:
    """How a call ended, as an outcome and an optional content-free code."""
    if isinstance(failure, MCPError) and failure.data['code'] != 'internal_error':
        code = failure.data['code']
        return 'refused' if code in _REFUSAL_CODES else 'error', code
    if failure is not None:
        # A crash is recorded by its class, which the answer does not show.
        failure = failure.__cause__ or failure
        return 'error', exception_text.type_name(failure)
    return ('completed', None) if audit.outcome is None else (audit.outcome, audit.code)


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
        context = Context(request_context=ctx) if ctx is not None else None
        runtime, session = extract_agent_attribution(context)
        outcome, code = _call_outcome(audit, failure)
        row: dict[str, Any] = {
            'tool': tool, 'requester': runtime or 'unknown', 'client_id': telemetry_client_id(runtime, session),
            'outcome': outcome, 'duration_ms': round(duration_ms, 1),
        }
        if code is not None:
            row['code'] = str(code)[:_AUDIT_NAME_CHARS]
        if from_program(context):
            # A reading of speed for agents can leave programs out.
            row['program'] = True
        reply = reply_text(result)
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
    'reply_text',
    'result_outcome',
]
