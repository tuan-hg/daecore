"""Runtime guardrails for MCP tool handlers.

IDE clients are inconsistent about request deadlines. Codex currently has a
client-side timeout; Claude Code can wait indefinitely. Daecore therefore owns
the tool deadline at the server boundary so a slow retrieval/write path returns
a structured MCP error instead of hanging the client forever.
"""
from __future__ import annotations

import asyncio
import functools
import inspect
import json
import os
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, TypeVar

from mcp.shared.exceptions import MCPError
from mcp.shared.jsonrpc_dispatcher import handler_exception_to_error_data
from mcp_types.jsonrpc import INVALID_PARAMS

from daecore import envconf  # noqa: E402
from daecore.server.attribution import (  # noqa: E402
    extract_agent_attribution,
    telemetry_client_id,
)
from daecore.server.lifecycle import ServingWarming, get_context
from daecore.server.rate_limit import RATE_LIMIT_ERROR_CODE
from daecore.server.work import ServingClosed

_T = TypeVar('_T')

MCP_TOOL_TIMEOUT_ERROR_CODE = -32030
MCP_TOOL_BUSY_ERROR_CODE = -32031
MCP_TOOL_CONFIG_ERROR_CODE = -32032
MCP_TOOL_STORE_LOCKED_ERROR_CODE = -32033
MCP_TOOL_MAINTENANCE_ERROR_CODE = -32035
MCP_TOOL_OPERATION_REFUSED_ERROR_CODE = -32036
MCP_TOOL_WARMING_ERROR_CODE = -32037
MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE = -32038
MCP_TOOL_ACCELERATOR_ERROR_CODE = -32039
MCP_TOOL_TIMEOUT_HARD_EXIT_CODE = 124
# Retry hint for a first-run bundle download. Deliberately far above the warm
# hint: a client polling every few seconds against a multi-minute download
# burns the rate limit and learns nothing new.
_STAGING_RETRY_AFTER_SEC = 30
_MAX_ACTIVE_TIMED_WORKERS = 4

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_TIMED_WORKERS = 0

# Armed ONLY by the daemon serve path (transport._common_boot). CLI, direct
# in-process, and test callers run tools against stubbed or fast-loading
# state where a cold singleton is not a multi-second ONNX load, so the gate
# must never fire for them.
_CONTENT_READINESS_TOOLS: set[str] = set()
# Accepted argument names per tool, copied from the published schema when the
# registry is hardened. Unknown names are screened against this before
# dispatch; see `_refuse_unknown_arguments` for why that screen exists here
# rather than being left to the SDK's own validation.
_TOOL_ARGUMENT_NAMES: dict[str, frozenset[str]] = {}
_TOOL_REQUEST: ContextVar[tuple[float, float] | None] = ContextVar(
    'daecore_tool_request', default=None,
)


@dataclass
class _CallAudit:
    """What one ``tools/call`` contributes to its single audit row.

    The middleware opens it; the tool guard, which runs in the request's
    context, adds the reply's outcome and the facts only the tool body knows.
    """

    tool: str
    arguments: Mapping | None
    ran: bool = False
    outcome: str | None = None
    code: str | None = None
    rejected: tuple[str, ...] = ()
    facts: dict = field(default_factory=dict)

    def failed(self, exc: BaseException) -> None:
        # The SDK answers any exception but an MCP error with an error reply
        # the middleware cannot trace back to its class.
        self.outcome, self.code = 'error', type(exc).__name__


_CALL_AUDIT: ContextVar[_CallAudit | None] = ContextVar('daecore_call_audit', default=None)
# Names are recorded, never values; both stay bounded whatever a client sends.
_AUDIT_NAME_CHARS = 64
_AUDIT_NAMES_MAX = 32
_ANNOTATION_OPERATIONS = frozenset({'add', 'edit', 'withdraw'})


def _readiness_wait_budget(tool_timeout_sec: float) -> float:
    if tool_timeout_sec <= 0:
        return _UNLIMITED_DEADLINE_WARM_WAIT_SEC
    return max(0.0, tool_timeout_sec - _WARM_WAIT_RESERVE_SEC)


async def _wait_content_path_ready_async(tool_timeout_sec: float) -> None:
    """Wait for daemon readiness without occupying the SDK thread pool."""
    serving = get_context()
    if not serving.readiness.begun:
        return
    try:
        coordinator = serving.readiness
        coordinator.begin()
        snap = coordinator.snapshot()
        if snap.terminal or not coordinator.begun or serving.is_warm():
            return
        budget = _readiness_wait_budget(tool_timeout_sec)
        deadline = asyncio.get_running_loop().time() + budget
        while not snap.terminal and not serving.is_warm():
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return
            await asyncio.sleep(min(0.1, remaining))
            snap = coordinator.snapshot()
    except Exception:  # noqa: BLE001 — fail-open availability gate
        return


def _refuse_unknown_arguments(tool_name: str, arguments: Mapping, audit: _CallAudit | None = None) -> None:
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


class ToolRequestMiddleware:
    """Start every tool's clock before readiness and SDK worker scheduling,
    and write each ``tools/call``'s one audit row once its reply exists.

    Only this layer sees every call: a refusal for an unknown argument name
    or an invalid value never reaches a tool body, and the reply's size is
    known only after serialization.
    """

    async def __call__(self, ctx: Any, call_next: Callable[[Any], Any]) -> Any:
        if ctx.method != 'tools/call':
            if ctx.method == 'resources/read':
                with get_context().request():
                    return await call_next(ctx)
            return await call_next(ctx)

        params = ctx.params if isinstance(ctx.params, Mapping) else {}
        # A missing or malformed name is the SDK's to refuse; the call is still
        # audited, as an unregistered tool.
        tool_name = params.get('name') if isinstance(params.get('name'), str) else ''
        arguments = params.get('arguments')
        if isinstance(arguments, Mapping) and '__daecore_authoring' in arguments:
            from daecore.relay import stamp_authoring_meta

            # A stable relay deliberately survives runtime updates. Its old
            # process may still forward the hook envelope as an argument;
            # normalize it here before the unchanged public schema guard.
            frame = {'method': 'tools/call', 'params': {**params, 'arguments': dict(arguments)}}
            stamp_authoring_meta(frame)
            params = ctx.params = frame['params']
            ctx.meta = params.get('_meta')
            arguments = params['arguments']

        started = time.perf_counter()
        audit = _CallAudit(tool_name, arguments if isinstance(arguments, Mapping) else None)
        audit_token = _CALL_AUDIT.set(audit)
        result = failure = None
        try:
            if isinstance(arguments, Mapping):
                # Before the readiness wait and worker scheduling: a call that
                # cannot validate should not first pay for a model load.
                _refuse_unknown_arguments(tool_name, arguments, audit)
            timeout_sec = resolve_tool_timeout_seconds()
            if tool_name in _CONTENT_READINESS_TOOLS:
                await _wait_content_path_ready_async(timeout_sec)
            token = _TOOL_REQUEST.set((started, timeout_sec))
            try:
                result = await call_next(ctx)
            finally:
                _TOOL_REQUEST.reset(token)
            return result
        except BaseException as exc:
            failure = exc
            raise
        finally:
            _CALL_AUDIT.reset(audit_token)
            _emit_call_audit(audit, ctx, result=result, failure=failure,
                             duration_ms=(time.perf_counter() - started) * 1000)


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


@functools.cache
def write_audit_tools() -> frozenset[str]:
    """The public tools whose operations mutate memory.

    A call to one of them is audited as `write_audit` and runs through the
    memory-mutation path; every other tool's call is a `read_audit` row, so
    a session's Daecore use can be counted on both sides from one plaintext
    log. Derived from the operation registry, the one owner of which
    entrypoints mutate, so a new mutating tool needs no second list; a test
    pins the expected set. Resolved lazily and once: the registry is not
    needed to import this module, and no guarded call walks it again.
    """
    from daecore.operations.registry import (
        MCP_ENTRYPOINT_OPERATION_TYPES,
        OPERATION_REGISTRY,
    )

    return frozenset(
        name
        for name, operation_type in MCP_ENTRYPOINT_OPERATION_TYPES.items()
        if any(
            claim.effect.value != 'observe'
            for claim in OPERATION_REGISTRY[operation_type].authorities
        )
    )


# Runtime refusals arrive as MCP errors; the row names them, not their text.
_MCP_ERROR_NAMES = {
    RATE_LIMIT_ERROR_CODE: 'rate_limited',
    MCP_TOOL_TIMEOUT_ERROR_CODE: 'timeout',
    MCP_TOOL_BUSY_ERROR_CODE: 'busy',
    MCP_TOOL_CONFIG_ERROR_CODE: 'configuration',
    MCP_TOOL_STORE_LOCKED_ERROR_CODE: 'store_locked',
    MCP_TOOL_MAINTENANCE_ERROR_CODE: 'maintenance',
    MCP_TOOL_OPERATION_REFUSED_ERROR_CODE: 'operation_refused',
    MCP_TOOL_WARMING_ERROR_CODE: 'warming',
    MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE: 'invalid_arguments',
    MCP_TOOL_ACCELERATOR_ERROR_CODE: 'accelerator',
    INVALID_PARAMS: 'invalid_params',
}
# The caller's own malformed request, refused before any tool ran.
_REFUSAL_CODES = frozenset({MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE, INVALID_PARAMS})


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


def _call_outcome(audit: _CallAudit, result: Any, failure: BaseException | None) -> tuple[str, str | None]:
    """How a call ended, as an outcome and an optional content-free code."""
    if failure is not None:
        # The SDK's own mapping names the wire error: an MCP error carries its
        # code, and its request validation answers invalid parameters.
        error = handler_exception_to_error_data(failure)
        if error is not None:
            return ('refused' if error.code in _REFUSAL_CODES else 'error',
                    _MCP_ERROR_NAMES.get(error.code, str(error.code)))
        return 'error', type(failure).__name__
    if audit.outcome is not None:
        return audit.outcome, audit.code
    if _is_error_reply(result):
        if audit.ran:
            return 'error', 'unrecognized_result'
        # The SDK answered before any tool body ran: an argument value failed
        # validation, or the tool name is not registered.
        return 'refused', 'invalid_arguments' if _registered(audit.tool) else 'unknown_tool'
    return 'completed', None


def _registered(tool: str) -> bool:
    return not _TOOL_ARGUMENT_NAMES or tool in _TOOL_ARGUMENT_NAMES


def _emit_call_audit(audit: _CallAudit, ctx: Any | None, *, result: Any, failure: BaseException | None,
                     duration_ms: float) -> None:
    """Write the call's one content-free row; telemetry never changes a result."""
    try:
        from mcp.server.mcpserver import Context

        from daecore.observability.event_log import append_mcp_event

        registered = _registered(audit.tool)
        tool = audit.tool if registered else 'unregistered'
        # Middleware receives the low-level SDK context. Preserve its metadata
        # through the same Context interface the tool-body attribution uses.
        runtime, session = extract_agent_attribution(Context(request_context=ctx) if ctx is not None else None)
        outcome, code = _call_outcome(audit, result, failure)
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
            row['arguments'] = _audit_names(name for name in audit.arguments if name not in audit.rejected)
            if audit.rejected:
                row['rejected_arguments'] = _audit_names(audit.rejected)
            filters = audit.arguments.get('filters')
            if isinstance(filters, Mapping):
                row['filter_keys'] = _audit_names(filters)
            if tool == 'recall':
                as_of = audit.arguments.get('as_of')
                row['as_of'] = isinstance(as_of, str) and bool(as_of.strip())
            elif tool == 'annotate_memory':
                operation = audit.arguments.get('operation', 'add')
                row['operation'] = (operation if isinstance(operation, str) and operation in _ANNOTATION_OPERATIONS
                                    else 'invalid')
        row.update(audit.facts)
        append_mcp_event('write_audit' if tool in write_audit_tools() else 'read_audit',
                         'info' if failure is None and outcome not in {'refused', 'error'} else 'warn', **row)
    except Exception:  # noqa: BLE001 — audit failure cannot surface to the caller
        pass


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
            audit = _CALL_AUDIT.get()
            if audit is not None:
                audit.ran = True
            ctx = _extract_ctx(args, kwargs)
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
                )
                if isinstance(result, PendingToolResult):
                    result.validate(fn)
                try:
                    outcome = _result_outcome(result)
                except Exception:  # noqa: BLE001 untriaged - Observability cannot alter the completed tool result.
                    outcome = 'outcome_unavailable'
            except BaseException as exc:
                # Every refusal the runtime raises is an `MCPError`; its code
                # is what tells a throttled or fenced call from a failure.
                code = getattr(getattr(exc, 'error', None), 'code', None)
                outcome = f'error:{type(exc).__name__}' + (
                    f':{code}' if code is not None else ''
                )
                if audit is not None:
                    audit.failed(exc)
                raise
            finally:
                elapsed_ms = (time.perf_counter() - started) * 1000
                try:
                    from daecore.observability.rolling import record_mcp_call

                    record_mcp_call(tool_name, outcome, elapsed_ms)
                except Exception:  # noqa: BLE001 - a counter never breaks a tool
                    pass
            if not isinstance(result, PendingToolResult):
                return result
            try:
                reply = result.serialize(started)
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


def check_content_access(tool_name: str, *, breach_check: bool = False, content_readiness: bool = False) -> None:
    """Apply the same content guards in each transport's admitted operation."""
    _assert_tool_store_unlocked(tool_name)
    if breach_check:
        _assert_recall_breach_gate(tool_name)
    if content_readiness:
        coordinator = get_context().readiness
        if coordinator.begun:
            coordinator.begin()  # A repaired initial generation may now be ready.
        _assert_content_path_warm(tool_name)
    from daecore.storage.database import ensure_active_config_filesystems

    ensure_active_config_filesystems(get_context().config())
    _dispatch_autonomous_forget_sweep()


def _assert_tool_store_unlocked(tool_name: str) -> None:
    """Keep health available and refuse all content before any other probe."""
    if tool_name == 'health':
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
            raise MCPError(
                code=MCP_TOOL_CONFIG_ERROR_CODE,
                message=(
                    f'{tool_name}: recall refused — integrity breach active. '
                    'Run `daecore doctor --deep` to review it. '
                    f'Detail: {exc.state.detail!r}'
                ),
                data={
                    'breach_active': True,
                    'kind': exc.state.kind,
                    'stream': exc.state.stream,
                    'detected_at': exc.state.detected_at,
                },
            ) from exc
        raise MCPError(
            code=MCP_TOOL_CONFIG_ERROR_CODE,
            message=(
                f'{tool_name}: recall refused — breach gate could not be '
                f'evaluated ({type(exc).__name__}: {exc!s}). Refusing to '
                f'serve recall while the gate is undecidable.'
            ),
            data={
                'breach_gate_undecidable': True,
                'reason': type(exc).__name__,
            },
        ) from exc


# Execution reserve subtracted from the tool deadline to size the readiness
# wait: enough of the budget must remain for the recall body itself. Cached
# session opens measure in the low seconds on CPU/Vulkan/CUDA, so a default
# 30 s deadline leaves a 20 s wait that covers an ordinary cached warm-up
# without ever hiding a download (daemon model opens are read-only).
_WARM_WAIT_RESERVE_SEC = 10.0
# Even when the operator disables the tool-body deadline, the stable relay's
# HTTP transport retains a finite 90-second read bound so one hung POST cannot
# freeze the host forever. Settle readiness before that bound; otherwise the
# relay can report an unconfirmed timeout while the daemon remains parked and
# later executes the same call invisibly.
_UNLIMITED_DEADLINE_WARM_WAIT_SEC = 60.0


def _wait_content_path_ready(tool_timeout_sec: float) -> None:
    """Pre-slot bounded wait on the one readiness completion event.

    Runs in ``run_mcp_tool`` BEFORE the timed-worker slot is acquired and
    before any operation admission: a cold-start convoy of recalls must
    park here without occupying the four worker slots, or four waiting
    recalls would starve every other tool (`health`, `remember`) into the
    busy refusal for the length of the warm-up. The wait consumes no
    budget once readiness is terminal, and waits only on a coordinator the
    boot path actually began — one nobody began will never complete.
    """
    serving = get_context()
    if not serving.readiness.begun:
        return
    try:
        coordinator = serving.readiness
        coordinator.begin()
        snap = coordinator.snapshot()
        if not snap.terminal and coordinator.begun and not serving.is_warm():
            budget = _readiness_wait_budget(tool_timeout_sec)
            coordinator.wait(budget)
    except Exception:  # noqa: BLE001 — fail-open availability gate
        return


def _assert_content_path_warm(tool_name: str) -> None:
    """Refuse or admit a recall from the settled readiness state — no waiting.

    The bounded wait itself happened pre-slot (``_wait_content_path_ready``),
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
    if not get_context().readiness.begun:
        return
    try:
        from daecore.server.readiness import (
            FAILURE_LOCKED,
            FAILURE_MODELS_MISSING,
            PHASE_FAILED,
            PHASE_READY,
            POSTURE_MODEL_FREE,
        )

        coordinator = get_context().readiness
        snap = coordinator.snapshot()
    except Exception:  # noqa: BLE001 — fail-open availability gate
        return
    if snap.phase == PHASE_FAILED:
        if snap.failure_class == FAILURE_MODELS_MISSING:
            raise _models_missing_error(tool_name, detail=snap.detail, repair=snap.repair)
        if snap.failure_class == FAILURE_LOCKED:
            # Locked-store failures are refused by the store gate before this
            # one, whose error vocabulary is more specific.
            return
        raise _readiness_failed_error(
            tool_name,
            failure_class=snap.failure_class,
            detail=snap.detail,
            repair=snap.repair,
        )
    if snap.phase == PHASE_READY and snap.posture == POSTURE_MODEL_FREE:
        # Never-prepared installation: memory and lexical evidence serve
        # without model sessions; a dense-path execution surfaces its own
        # structured models-missing refusal.
        return
    try:

        cold_component = get_context().cold_component()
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
            get_context().start_warm()
        except Exception:  # noqa: BLE001 — refusal still owns availability
            pass
    raise _warming_error(tool_name, cold_component)


def _warming_error(tool_name: str, cold_component: str) -> MCPError:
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
            f'{tool_name}: models are warming ({cold_component} cold); '
            'retry shortly — warm-up continues in the background'
        ),
        data={
            'models_warming': True,
            'cold_component': cold_component,
            'retryable': True,
            'retry_after_sec': 5,
        },
    )


def _models_missing_error(
    tool_name: str,
    *,
    detail: str | None,
    repair: str | None,
) -> MCPError:
    """Terminal integrity refusal: required model bytes are absent or broken."""
    repair_command = repair or 'daecore models prepare'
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
            f'{tool_name}: daemon readiness failed ({failure}); '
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


def _dispatch_autonomous_forget_sweep() -> None:
    """Converge due erasure before the current MCP tool may read content."""


    from daecore.memory.forget import (
        due_forget_mutation_unit,
        forget_watermark,
        maybe_sweep_due,
    )

    config = get_context().config()
    if not forget_watermark(config):
        return
    with due_forget_mutation_unit() as admitted:
        if not admitted:
            raise RuntimeError(
                'permanent erasure cannot converge while content mutation is paused'
            )
        swept = maybe_sweep_due(
            config,
            store_factory=get_context().memory_store,
        )
    if swept:
        get_context().notify_projection()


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
) -> _T:
    """Run ``fn`` under the configured native MCP tool deadline.

    Every registered public tool passes through this guard, so the rate
    limiter below applies to the whole public surface by construction —
    no tool body carries its own enforcement call.
    """
    _enforce_public_tool_rate_limit(tool_name, ctx)
    prewait = _TOOL_REQUEST.get()
    timeout_sec = prewait[1] if prewait is not None else resolve_tool_timeout_seconds()
    deadline_started = prewait[0] if prewait is not None else time.perf_counter()
    if content_readiness and prewait is None:
        # Recall-class only: park on the readiness completion event BEFORE
        # taking a timed-worker slot, so warm-up waits never occupy the
        # slots the rest of the tool surface needs. The wait still consumes
        # this call's one deadline: the relay sizes its HTTP timeout from the
        # same published cap, so a second full execution budget would let the
        # relay give up while the daemon later completed the call.
        _wait_content_path_ready(timeout_sec)

    serving = get_context()
    execution_started_at: list[float] = []

    def _run_body() -> _T:
        # Admission, lazy imports and worker scheduling precede execution.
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
            with (serving.request(), operation_scope(operation_type, initiator=Initiator.MCP),
                  inference_request(deadline=deadline_started + timeout_sec if timeout_sec > 0 else None)):
                if tool_name == 'health':
                    return _run_body()

                from daecore.daemon.quiescence import (
                    background_mutation_unit,
                )

                with background_mutation_unit("mcp-tool-execution") as admitted:
                    if not admitted:
                        raise _mcp_admission_refused_error()
                    check_content_access(
                        tool_name, breach_check=breach_check, content_readiness=content_readiness,
                    )
                    return _run_body()
        except OperationRefusedError as exc:
            raise _operation_refusal_error(exc) from exc

    client_id = _client_id(ctx)
    if timeout_sec <= 0:
        try:
            return _run_guarded()
        except Exception as exc:
            if isinstance(exc, MCPError):
                raise
            known_error = content_error(tool_name, client_id, exc)
            if known_error is not None:
                raise known_error from exc
            raise

    elapsed_before_execution = time.perf_counter() - deadline_started
    if elapsed_before_execution >= timeout_sec:
        elapsed_ms = elapsed_before_execution * 1000
        _emit_tool_timeout_event(
            tool_name,
            client_id,
            timeout_sec,
            elapsed_ms,
            hard_exit_after_sec=None,
        )
        raise _timeout_error(tool_name, client_id, timeout_sec, elapsed_ms)

    if not _acquire_worker_slot():
        _emit_tool_busy_event(tool_name, client_id)
        raise _busy_error(tool_name, client_id)

    remaining_sec = max(
        0.001,
        timeout_sec - (time.perf_counter() - deadline_started),
    )
    executor = None
    try:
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
    try:
        result = future.result(timeout=remaining_sec)
    except FutureTimeout as exc:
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
        _emit_tool_timeout_event(
            tool_name,
            client_id,
            timeout_sec,
            elapsed_ms,
            hard_exit_after_sec=hard_exit_after_sec,
        )
        executor.shutdown(wait=False, cancel_futures=True)
        if cancelled_before_start:
            _release_worker_slot()
            raise _timeout_error(
                tool_name, client_id, timeout_sec, elapsed_ms,
            ) from exc
        hard_exit_cancel = _schedule_timeout_hard_exit(
            tool_name,
            client_id,
            hard_exit_after_sec,
        )
        _release_slot_when_done(
            future,
            tool_name,
            client_id,
            execution_started_at,
            hard_exit_cancel=hard_exit_cancel,
        )
        raise _timeout_error(tool_name, client_id, timeout_sec, elapsed_ms) from exc
    except Exception as exc:
        executor.shutdown(wait=False, cancel_futures=True)
        _release_worker_slot()
        if isinstance(exc, MCPError):
            raise
        known_error = content_error(tool_name, client_id, exc)
        if known_error is not None:
            raise known_error from exc
        raise
    except BaseException:
        executor.shutdown(wait=False, cancel_futures=True)
        _release_worker_slot()
        raise

    executor.shutdown(wait=False, cancel_futures=True)
    _release_worker_slot()
    return result


def _mcp_admission_refused_error() -> MCPError:
    """Name the actual cause of a refused MCP admission.

    The mutation unit yields a bare False for two distinct causes: the
    operator's durable kill switch, and a genuine maintenance fence. The
    re-probe is advisory (a race can misattribute one message), but telling
    an operator who ran `daecore disable` that "maintenance is in progress"
    sends them chasing a maintenance run that does not exist.
    """
    try:
        from daecore.enablement import sentinel_state

        disabled = sentinel_state(scope='user') == 'disabled'
    except Exception:  # noqa: BLE001 - the message probe must not mask the refusal
        disabled = False
    if disabled:
        return MCPError(
            code=MCP_TOOL_MAINTENANCE_ERROR_CODE,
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
        code=MCP_TOOL_MAINTENANCE_ERROR_CODE,
        message='Daecore content work is paused for installation maintenance',
        data={
            'maintenance_active': True,
            'retryable': True,
        },
    )


def _operation_refusal_error(exc) -> MCPError:
    refusal = exc.refusal
    code = (
        MCP_TOOL_MAINTENANCE_ERROR_CODE
        if refusal.code in {"operation.maintenance_active", "operation.admission_busy"}
        else MCP_TOOL_OPERATION_REFUSED_ERROR_CODE
    )
    return MCPError(
        code=code,
        message=refusal.reason,
        data=refusal.as_dict(),
    )


def resolve_tool_timeout_seconds() -> float:
    """Resolve timeout with env > config > default precedence."""
    if 'DAECORE_MCP_TOOL_TIMEOUT_SEC' in os.environ:
        try:
            return max(0.0, float(envconf.get('DAECORE_MCP_TOOL_TIMEOUT_SEC')))
        except Exception:  # noqa: BLE001 - a malformed override falls back to the default
            return float(envconf.REGISTRY['DAECORE_MCP_TOOL_TIMEOUT_SEC'].default)

    try:


        config = get_context().config()
        mcp_section = getattr(config, 'mcp', None)
        cfg_timeout = getattr(mcp_section, 'tool_timeout_sec', None)
        if cfg_timeout is not None:
            return max(0.0, float(cfg_timeout))
    except Exception:  # noqa: BLE001 - no readable served config: the default applies
        pass
    return float(envconf.REGISTRY['DAECORE_MCP_TOOL_TIMEOUT_SEC'].default)


def _resolve_timeout_hard_exit_seconds() -> float:
    """Resolve post-timeout daemon hard-exit grace.

    A Python thread cannot be force-cancelled safely. If a native MCP tool
    exceeds its server deadline, the response returns promptly, but the worker
    may keep burning CPU. The daemon therefore gives late finishers a short
    grace period and then lets the OS terminate the process.
    """
    try:
        return max(
            0.0,
            float(envconf.get('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC')),
        )
    except Exception:  # noqa: BLE001 untriaged
        return float(
            envconf.REGISTRY['DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC'].default
        )


def _result_outcome(result: Any) -> str:
    """The content-free outcome a returned tool result reports.

    A tool result that carries ``isError`` is a refusal or failure the tool
    answered itself (validation, authority, a busy store); its packet names
    the code, so the rolling window and the write audit count it as such
    instead of as a completed write.
    """
    from daecore.server.packets import PendingToolResult

    if isinstance(result, PendingToolResult):
        packet = result.packet
        if packet['ok']:
            return 'completed'
    else:
        if not getattr(result, 'is_error', False):
            return 'completed'
        packet = json.loads(result.content[0].text)
    kind = 'refused' if packet.get('outcome') == 'refused' else 'error'
    code = packet.get('code')
    return f'{kind}:{code}' if code else kind


def _extract_ctx(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any | None:
    if 'ctx' in kwargs:
        return kwargs['ctx']
    for value in reversed(args):
        if hasattr(value, 'session'):
            return value
    return None


def _client_id(ctx: Any | None) -> str:
    """Stable telemetry identity: ``runtime:session`` (see server.attribution)."""
    return telemetry_client_id(*extract_agent_attribution(ctx))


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


def _release_slot_when_done(
    future: Future,
    tool_name: str,
    client_id: str,
    execution_started_at: list[float],
    *,
    hard_exit_cancel: threading.Event | None = None,
) -> None:
    def _settle(_future: Future) -> None:
        try:
            _future.result()
        except BaseException:  # noqa: BLE001 untriaged
            pass
        finally:
            if hard_exit_cancel is not None:
                hard_exit_cancel.set()
            # The deadline can expire while admission is still running. Read
            # the worker's timestamp only after completion; capturing a value
            # at timeout would invent a start for a body that had not run yet.
            elapsed_ms = ((time.perf_counter() - execution_started_at[0]) * 1000
                          if execution_started_at else 0.0)
            _release_worker_slot()
            _emit_late_finish_event(tool_name, client_id, elapsed_ms)

    # Future owns its completion notification already; a second waiter thread
    # wastes the very thread resource this cleanup path is meant to protect.
    future.add_done_callback(_settle)


def _schedule_timeout_hard_exit(
    tool_name: str,
    client_id: str,
    hard_exit_after_sec: float,
) -> threading.Event:
    cancel = threading.Event()

    def _watchdog() -> None:
        if cancel.wait(timeout=hard_exit_after_sec):
            return
        _emit_tool_timeout_hard_exit_event(tool_name, client_id, hard_exit_after_sec)
        _hard_exit(MCP_TOOL_TIMEOUT_HARD_EXIT_CODE)

    watchdog = threading.Thread(
        target=_watchdog,
        name=f'daecore-timeout-hard-exit-{_safe_thread_name(tool_name)}',
        daemon=True,
    )
    try:
        watchdog.start()
    except RuntimeError:
        # A timed-out native worker is already outside cancellation. If the
        # containment watchdog cannot be created, failing open would leave the
        # daemon running unbounded and the reserved worker slot occupied. Exit
        # immediately; tests replace `_hard_exit` so the caller can still
        # observe and release the future normally.
        _emit_tool_timeout_hard_exit_event(
            tool_name, client_id, hard_exit_after_sec,
        )
        _hard_exit(MCP_TOOL_TIMEOUT_HARD_EXIT_CODE)
    return cancel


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


def content_error(tool_name: str, client_id: str, exc: Exception) -> MCPError | None:
    from daecore.inference.execution import AcceleratorError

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
            code=MCP_TOOL_MAINTENANCE_ERROR_CODE, message=str(exc),
            data={'daemon_stopping': True, 'retryable': True},
        )
    if isinstance(exc, ServingWarming):
        return _warming_error(tool_name, exc.component)
    try:
        from daecore.inference.model.assets import ModelAssetsReadOnly
        from daecore.inference.model.registry import ModelStagingInProgress
        from daecore.storage.database import StoreFsUnsafeError
        from daecore.storage.index import errors
    except Exception:  # noqa: BLE001 untriaged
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
                    'error_type': exc.__class__.__name__,
                    'detail': detail,
                    'action_hint': (
                        'Relocate the store with `daecore store relocate '
                        '--to <local path>`, then retry the tool.'
                    ),
                },
            )

    if isinstance(exc, errors.SchemaMismatchError | errors.EmbedderMismatchError):
        _emit_tool_config_error_event(tool_name, client_id, exc)
        return MCPError(
                code=MCP_TOOL_CONFIG_ERROR_CODE,
                message='Daecore MCP tool cannot use the current index',
                data={
                    'tool': tool_name,
                    'client_id': client_id,
                    'error_type': exc.__class__.__name__,
                    'detail': str(exc),
                    'action_hint': (
                        'Run `daecore refresh` under the active config, or align '
                        'the configured embedder with the existing index.'
                    ),
                },
            )
    return None


def _emit_tool_timeout_event(
    tool_name: str,
    client_id: str,
    timeout_sec: float,
    elapsed_ms: float,
    *,
    hard_exit_after_sec: float | None,
) -> None:
    try:
        from daecore.observability.event_log import append_mcp_event

        fields = {
            'tool': tool_name,
            'client_id': client_id,
            'timeout_sec': timeout_sec,
            'duration_ms': round(elapsed_ms, 1),
            'active_timed_workers': _active_worker_count(),
        }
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
        append_mcp_event(
            'mcp_tool_timed_out',
            'error',
            **fields,
        )
    except Exception:  # noqa: BLE001 untriaged
        pass


def _emit_tool_timeout_hard_exit_event(
    tool_name: str,
    client_id: str,
    hard_exit_after_sec: float,
) -> None:
    try:
        from daecore.observability.event_log import append_mcp_event

        append_mcp_event(
            'mcp_tool_timeout_hard_exit',
            'error',
            tool=tool_name,
            client_id=client_id,
            hard_exit_after_sec=hard_exit_after_sec,
            exit_code=MCP_TOOL_TIMEOUT_HARD_EXIT_CODE,
            action_hint='MCP tool worker exceeded hard-exit grace; launcher should respawn daemon',
        )
    except Exception:  # noqa: BLE001 untriaged
        pass


def _emit_tool_config_error_event(tool_name: str, client_id: str, exc: Exception) -> None:
    try:
        from daecore.observability.event_log import append_mcp_event

        append_mcp_event(
            'mcp_tool_config_error',
            'error',
            tool=tool_name,
            client_id=client_id,
            error_type=exc.__class__.__name__,
            detail=str(exc),
            action_hint='run `daecore refresh` under the active config',
        )
    except Exception:  # noqa: BLE001 untriaged
        pass


def _emit_tool_busy_event(tool_name: str, client_id: str) -> None:
    try:
        from daecore.observability.event_log import append_mcp_event

        append_mcp_event(
            'mcp_tool_busy',
            'error',
            tool=tool_name,
            client_id=client_id,
            active_timed_workers=_MAX_ACTIVE_TIMED_WORKERS,
            action_hint='restart the daemon; timed-out workers are still running',
        )
    except Exception:  # noqa: BLE001 untriaged
        pass


def _emit_late_finish_event(tool_name: str, client_id: str, elapsed_ms: float) -> None:
    try:
        from daecore.observability.event_log import append_mcp_event

        append_mcp_event(
            'mcp_tool_late_finished',
            'warn',
            tool=tool_name,
            client_id=client_id,
            duration_ms=round(elapsed_ms, 1),
            action_hint='a tool finished after its native timeout; inspect prior timeout event',
        )
    except Exception:  # noqa: BLE001 untriaged
        pass


def _active_worker_count() -> int:
    with _ACTIVE_LOCK:
        return _ACTIVE_TIMED_WORKERS


__all__ = [
    'MCP_TOOL_ACCELERATOR_ERROR_CODE',
    'MCP_TOOL_BUSY_ERROR_CODE',
    'MCP_TOOL_CONFIG_ERROR_CODE',
    'MCP_TOOL_MAINTENANCE_ERROR_CODE',
    'MCP_TOOL_OPERATION_REFUSED_ERROR_CODE',
    'MCP_TOOL_TIMEOUT_HARD_EXIT_CODE',
    'MCP_TOOL_TIMEOUT_ERROR_CODE',
    'check_content_access',
    'content_error',
    'mcp_tool_guard',
    'resolve_tool_timeout_seconds',
    'run_mcp_tool',
]
