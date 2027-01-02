"""The protocol errors around a tool's body: which cause each refusal or timeout names and how it is worded."""
from __future__ import annotations

from enum import Enum

from mcp.shared.exceptions import MCPError
from mcp.shared.jsonrpc_dispatcher import handler_exception_to_error_data
from mcp_types.jsonrpc import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    ErrorData,
)

from daecore import exception_text
from daecore._exclusive_lock import LockFault, lock_fault
from daecore.operations.errors import OperationRefusedError
from daecore.relay_support import protocol
from daecore.server.lifecycle import ServingWarming
from daecore.server.refusals import NextStep, next_step, once_saving, protocol_error
from daecore.server.tool_codes import (
    MCP_TOOL_ACCELERATOR_ERROR_CODE,
    MCP_TOOL_CONFIG_ERROR_CODE,
    MCP_TOOL_LOCK_FAULT_ERROR_CODE,
    MCP_TOOL_OPERATION_REFUSED_ERROR_CODE,
    MCP_TOOL_STORE_LOCKED_ERROR_CODE,
    MCP_TOOL_TIMEOUT_ERROR_CODE,
    MCP_TOOL_WARMING_ERROR_CODE,
)
from daecore.server.work import ServingClosed

from . import audit

# Far above the usual wait: a client that asks every few seconds during a download of minutes uses up its rate limit
# and learns nothing new.
_DOWNLOAD_RETRY_MS = 30_000
# The repair of a service that is not ready and names no other.
READINESS_REPAIR = 'daecore doctor'
# Why the mutation gate admits no work, by the state of the on/off setting. Any other state means maintenance.
_PAUSED_CODES = {'indeterminate': 'on_off_unreadable', 'disabled': 'turned_off'}
_PAUSED_TEXT = {
    'on_off_unreadable': 'Daecore cannot read its enable/disable state; repair access and retry',
    'turned_off': 'Daecore is disabled by the operator; run `daecore enable` to resume',
    'maintenance_active': 'Daecore content work is paused for installation maintenance',
}
# The causes an operation's admission names as `operation.<code>` and a call can meet.
_ADMISSION_CODES = frozenset({
    'maintenance_active', 'admission_busy', 'home_set_aside', 'control_unsafe', 'uninstall_pending',
})
# What the MCP library refuses by itself. Its other errors are faults.
_LIBRARY_CODES = {METHOD_NOT_FOUND: 'unknown_method', INVALID_PARAMS: 'invalid_request',
                  INVALID_REQUEST: 'invalid_request'}


class Change(Enum):
    """What a call that ended in an error may have done to memory, as a timeout words it."""

    NONE = 'nothing was changed.'
    MAYBE = ('its write may or may not have committed. An identical retry within the hour is safe: it reports the '
             'earlier commit if there was one and never writes twice.')
    # An acknowledgment of code references: an identical call makes the change once more.
    MAYBE_AND_RUNS_AGAIN = 'its write may or may not have committed.'


def content_error(tool_name: str, client_id: str, exc: Exception) -> MCPError | None:
    """The structured refusal for a known execution failure, or None for any other."""
    from daecore.inference.failures import AcceleratorError

    if (fault := lock_fault(exc)) is not None:
        return lock_fault_refusal(tool_name, fault)
    if isinstance(exc, AcceleratorError):
        retryable = exc.fault_kind != 'non_retryable'
        return protocol_error(
            MCP_TOOL_ACCELERATOR_ERROR_CODE, exc.code, str(exc),
            step=NextStep(exc.recovery, 'agent' if retryable else 'operator', retryable=retryable),
            tool=tool_name, provider=exc.provider, operation=exc.operation,
        )
    if isinstance(exc, MCPError):
        return exc
    if isinstance(exc, OperationRefusedError):
        return operation_refused(exc)
    if isinstance(exc, ServingClosed):
        return _stopping(exc, tool=tool_name)
    if isinstance(exc, ServingWarming):
        return warming(tool_name, exc.component)
    return _model_or_store_error(tool_name, client_id, exc)


def _stopping(exc: ServingClosed, **facts) -> MCPError:
    return protocol_error(protocol.MCP_TOOL_MAINTENANCE_ERROR_CODE, 'service_stopping', str(exc),
                          retry_after_ms=protocol.RETRY_AFTER_MS, **facts)


def _model_or_store_error(tool_name: str, client_id: str, exc: Exception) -> MCPError | None:
    try:
        from daecore.inference.model.assets import ModelAssetsReadOnly
        from daecore.inference.model.registry import ModelStagingInProgress
        from daecore.storage.database import StoreFsUnsafeError
        from daecore.storage.index import errors
    except Exception:  # noqa: BLE001 - an unloadable mapper leaves the failure as the SDK reports it
        return None

    if isinstance(exc, ModelAssetsReadOnly):
        # The daemon never downloads a model for a call, so the refusal is final and names the repair.
        return models_missing(tool_name, detail=str(exc), repair=None)
    if isinstance(exc, ModelStagingInProgress):
        # Reached staging anyway: an ungated tool, or a stage that started
        # between the admission check and the model getter.
        return staging(tool_name, detail=str(exc))
    if isinstance(exc, StoreFsUnsafeError):
        return _unsafe_filesystem(tool_name, client_id, exc)
    if isinstance(exc, errors.SchemaMismatchError | errors.EmbedderMismatchError):
        # A fault found mid-call gets the same refusal as the gate gives later
        # calls; one serving found opening or reading its index is recorded.
        audit.emit_config_error(tool_name, client_id, exc)
        return index_fault(tool_name, str(exc))
    return None


def _unsafe_filesystem(tool_name: str, client_id: str, exc: Exception) -> MCPError:
    detail = ' '.join(str(exc).splitlines())
    return protocol_error(MCP_TOOL_CONFIG_ERROR_CODE, 'unsafe_filesystem', f'{tool_name}: {detail}',
                          tool=tool_name, client_id=client_id, error_type=exception_text.type_name(exc), detail=detail)


def lock_fault_refusal(tool_name: str | None, fault: LockFault) -> MCPError:
    """The error of a failed coordination lock: Daecore's own fault, never a busy or maintenance refusal.

    ``tool_name`` is None when the failure came before a tool was chosen.
    """
    return protocol_error(MCP_TOOL_LOCK_FAULT_ERROR_CODE, fault.code, str(fault), tool=tool_name)


def store_locked(tool_name: str, exc: Exception) -> MCPError:
    return protocol_error(MCP_TOOL_STORE_LOCKED_ERROR_CODE, 'store_locked', str(exc), tool=tool_name)


def breach_active(tool_name: str, state) -> MCPError:
    from daecore.time_utils import calendar, parse_time

    # Raised before any tool body runs, so the refusal shows its time itself.
    detected = parse_time(state.detected_at)
    return protocol_error(
        MCP_TOOL_CONFIG_ERROR_CODE, 'breach_active',
        f'{tool_name}: recall refused — integrity breach active. Run `daecore doctor` to review it. '
        f'Detail: {state.detail!r}',
        tool=tool_name, kind=state.kind, stream=state.stream,
        detected_at=state.detected_at if detected is None else calendar().show(detected),
    )


def breach_undecidable(tool_name: str, exc: Exception) -> MCPError:
    return protocol_error(
        MCP_TOOL_CONFIG_ERROR_CODE, 'breach_gate_undecidable',
        f'{tool_name}: recall refused — breach gate could not be evaluated ({exception_text.reason(exc)}). Refusing to '
        'serve recall while the gate is undecidable.',
        tool=tool_name, reason=exception_text.type_name(exc),
    )


def index_fault(tool_name: str, detail: str) -> MCPError:
    """The refusal every content call returns while the published index is unusable."""
    from daecore.server.readiness import FAILURE_INDEX_FAULT, INDEX_FAULT_REPAIR

    return readiness_failed(
        tool_name, failure_class=FAILURE_INDEX_FAULT, detail=detail, repair=INDEX_FAULT_REPAIR,
    )


def readiness_failed(tool_name: str, *, failure_class: str | None, detail: str | None, repair: str | None) -> MCPError:
    """Terminal non-model readiness refusal with its owning repair."""
    from daecore.server.readiness import FAILURE_INDEX_FAULT

    failure = failure_class or 'readiness-failed'
    repair_command = repair or READINESS_REPAIR
    return protocol_error(
        MCP_TOOL_WARMING_ERROR_CODE, 'index_fault' if failure == FAILURE_INDEX_FAULT else 'readiness_failed',
        f'{tool_name}: Daecore is not ready ({failure}); run `{repair_command}`{_in_brackets(detail)}',
        step=_repaired_by(repair_command), tool=tool_name, failure_class=failure, **_detail(detail),
    )


def models_missing(tool_name: str, *, detail: str | None, repair: str | None) -> MCPError:
    """Terminal integrity refusal: required model bytes are absent or broken."""
    repair_command = repair or protocol.MODEL_REPAIR_COMMAND
    return protocol_error(
        MCP_TOOL_WARMING_ERROR_CODE, 'models_missing',
        f'{tool_name}: required model assets are missing or failed verification; run `{repair_command}`'
        f'{_in_brackets(detail)}',
        step=_repaired_by(repair_command), tool=tool_name, **_detail(detail),
    )


def _repaired_by(command: str) -> NextStep:
    return NextStep(f'The operator runs `{command}`.', 'operator')


def warming(tool_name: str, cold_component: str, *, detail: str | None = None) -> MCPError:
    if cold_component == 'index':
        return protocol_error(MCP_TOOL_WARMING_ERROR_CODE, 'index_building',
                              f'{tool_name}: the index is building; retry shortly',
                              retry_after_ms=protocol.RETRY_AFTER_MS, tool=tool_name)
    if _models_staging():
        return staging(tool_name, cold_component=cold_component)
    return protocol_error(
        MCP_TOOL_WARMING_ERROR_CODE, 'models_warming',
        f'{tool_name}: models are warming ({cold_component} cold' + (f': {detail}' if detail else '')
        + '); retry shortly — warm-up continues in the background',
        retry_after_ms=protocol.RETRY_AFTER_MS, tool=tool_name, cold_component=cold_component, **_detail(detail),
    )


def _models_staging() -> bool:
    """True while a model bundle download holds the staging lock.

    It only picks the wording and the retry hint, so an unreadable registry counts as no download.
    """
    try:
        from daecore.inference.model_status import models_staging_in_progress
        return bool(models_staging_in_progress())
    except Exception:  # noqa: BLE001 — advisory detail only
        return False


def staging(tool_name: str, *, cold_component: str | None = None, detail: str | None = None) -> MCPError:
    """The one "models staging" refusal, for the gate that knows the cold component and for a call that reached
    staging anyway and brings the raised detail."""
    scope = f', {cold_component} cold' if cold_component else ''
    return protocol_error(
        MCP_TOOL_WARMING_ERROR_CODE, 'models_downloading',
        f'{tool_name}: models staging (first-run model download in progress{scope}); retry shortly — staging continues '
        'in the background',
        retry_after_ms=_DOWNLOAD_RETRY_MS, tool=tool_name,
        **({'cold_component': cold_component} if cold_component else {}), **_detail(detail),
    )


def _detail(detail: str | None) -> dict:
    return {'detail': detail} if detail else {}


def _in_brackets(detail: str | None) -> str:
    return f' ({detail})' if detail else ''


def admission_refused() -> MCPError:
    """Why the mutation gate admitted no work.

    The gate gives the same bare no when Daecore is disabled, and "maintenance" would send the user after a run that
    does not exist.
    """
    try:
        from daecore.enablement import sentinel_state

        state = sentinel_state(scope='user')
    except Exception:  # noqa: BLE001 - the message probe must not mask the refusal
        state = 'indeterminate'
    code = _PAUSED_CODES.get(state, 'maintenance_active')
    return protocol_error(protocol.MCP_TOOL_MAINTENANCE_ERROR_CODE, code, _PAUSED_TEXT[code],
                          retry_after_ms=protocol.RETRY_AFTER_MS if next_step(code).retryable else None)


def operation_refused(exc) -> MCPError:
    """What a call is told when an operation's admission turned it away."""
    refusal = exc.refusal
    code = refusal.code.removeprefix('operation.')
    if code not in _ADMISSION_CODES:
        code = 'operation_refused'
    paused = code in {'maintenance_active', 'admission_busy'}
    step = next_step(code)._replace(retryable=refusal.retryable, by='agent' if refusal.retryable else 'operator')
    if refusal.recovery_action:
        step = step._replace(action=_sentence(refusal.recovery_action))
    return protocol_error(
        protocol.MCP_TOOL_MAINTENANCE_ERROR_CODE if paused else MCP_TOOL_OPERATION_REFUSED_ERROR_CODE,
        code, refusal.reason, step=step, retry_after_ms=protocol.RETRY_AFTER_MS if refusal.retryable else None,
        operation=refusal.requested_operation, blocked_by=refusal.blocked_by,
    )


def _sentence(text: str) -> str:
    return f'{text[:1].upper()}{text[1:].rstrip(".")}.'


def timed_out(caller, expired, *, search: bool, change: Change) -> MCPError:
    """``caller`` ran out of time, and ``change`` says what it may have done to memory before it did."""
    # Hosts show the message, so it says what happened and who does what next.
    after = f'{expired.timeout_sec:g} second{"" if expired.timeout_sec == 1 else "s"}'
    step = _after_timeout(search, expired.search_timeouts)
    if change is not Change.NONE:
        step = once_saving(step, runs_again=change is Change.MAYBE_AND_RUNS_AGAIN)
    return protocol_error(
        MCP_TOOL_TIMEOUT_ERROR_CODE, 'timed_out',
        f'{caller.name} timed out after {after}; {change.value} {step.action}', step=step,
        tool=caller.name, client_id=caller.client_id, timeout_sec=expired.timeout_sec,
        duration_ms=round(expired.elapsed_ms, 1),
    )


def _after_timeout(search: bool, timeouts: dict | None) -> NextStep:
    """``timeouts``: for a search, the run of search timeouts its record left, or None when none was recorded."""
    if not search:
        return next_step('timed_out')
    from daecore.observability.rolling import describe_search_timeouts

    if timeouts is not None and timeouts['repeating']:
        # The same search keeps running out of time: only the operator can change why.
        return NextStep(f'{describe_search_timeouts(timeouts)}, so retrying will not help; the operator runs '
                        '`daecore doctor`.', 'operator')
    return NextStep('Retry the identical call once. If it times out again, the operator runs `daecore doctor`.',
                    'agent', retryable=True)


def completed(exc: Exception) -> MCPError:
    """What ended a request outside a tool's body, as an error with the fields that every refusal carries."""
    if isinstance(exc, ServingClosed):
        return _stopping(exc)
    # The library words its own errors, and any other as this one.
    error = handler_exception_to_error_data(exc) or ErrorData(code=INTERNAL_ERROR, message='Internal server error')
    facts = error.data if isinstance(error.data, dict) else {'detail': error.data} if error.data else {}
    if 'action_by' in facts:
        return exc
    return protocol_error(error.code, _LIBRARY_CODES.get(error.code, 'internal_error'), error.message, **facts)
