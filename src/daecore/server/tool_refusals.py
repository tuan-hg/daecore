"""The protocol errors around a tool's body: how each refusal or timeout is worded, whether to retry and who acts."""
from __future__ import annotations

from mcp.shared.exceptions import MCPError

from daecore import exception_text
from daecore._exclusive_lock import LockFault, lock_fault
from daecore.relay_support import protocol
from daecore.server import tool_audit
from daecore.server.lifecycle import ServingWarming
from daecore.server.refusals import NextStep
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

# Far above the warm hint: a client that asks every few seconds during a download of minutes uses up its rate limit
# and learns nothing new.
_STAGING_RETRY_AFTER_SEC = 30
_WARM_RETRY_AFTER_SEC = 5
_PAUSED = {
    'indeterminate': ('Daecore cannot read its enable/disable state; repair access and retry',
                      {'lifecycle_indeterminate': True, 'retryable': True}),
    'disabled': ('Daecore is disabled by the operator; run `daecore enable` to resume',
                 {'disabled': True, 'retryable': False}),
}
_MAINTENANCE = ('Daecore content work is paused for installation maintenance',
                {'maintenance_active': True, 'retryable': True})


def content_error(tool_name: str, client_id: str, exc: Exception) -> MCPError | None:
    """The structured refusal for a known execution failure, or None for any other."""
    from daecore.inference.failures import AcceleratorError

    if (fault := lock_fault(exc)) is not None:
        return MCPError(**lock_fault_refusal(tool_name, fault))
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
            code=protocol.MCP_TOOL_MAINTENANCE_ERROR_CODE, message=str(exc),
            data={'daemon_stopping': True, 'retryable': True},
        )
    if isinstance(exc, ServingWarming):
        return warming(tool_name, exc.component)
    return _model_or_store_error(tool_name, client_id, exc)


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
        tool_audit.emit_config_error(tool_name, client_id, exc)
        return index_fault(tool_name, str(exc))
    return None


def _unsafe_filesystem(tool_name: str, client_id: str, exc: Exception) -> MCPError:
    detail = ' '.join(str(exc).splitlines())
    return MCPError(
        code=MCP_TOOL_CONFIG_ERROR_CODE,
        message=f'{tool_name}: {detail}',
        data={
            'tool': tool_name,
            'client_id': client_id,
            'error_type': exception_text.type_name(exc),
            'detail': detail,
            'action_hint': (
                'Relocate the store with `daecore relocate '
                '--to <local path>`, then retry the tool.'
            ),
        },
    )


def lock_fault_refusal(tool_name: str | None, fault: LockFault) -> dict:
    """MCP error fields for a failed coordination lock: Daecore's own fault, never a busy or maintenance refusal.

    ``tool_name`` is None when the failure came before a tool was chosen.
    """
    return {
        'code': MCP_TOOL_LOCK_FAULT_ERROR_CODE, 'message': str(fault),
        'data': {'tool': tool_name, 'code': fault.code, 'retryable': fault.retryable, 'action_by': 'operator',
                 'action': fault.action},
    }


def store_locked(exc: Exception) -> MCPError:
    return MCPError(
        code=MCP_TOOL_STORE_LOCKED_ERROR_CODE,
        message=str(exc),
        data={
            'store_locked': True,
            'recovery': 'check the OS keychain, then run `daecore doctor`',
        },
    )


def breach_active(tool_name: str, state) -> MCPError:
    from daecore.time_utils import calendar, parse_time

    # Raised before any tool body runs, so the refusal shows its time itself.
    detected = parse_time(state.detected_at)
    return MCPError(
        code=MCP_TOOL_CONFIG_ERROR_CODE,
        message=(
            f'{tool_name}: recall refused — integrity breach active. '
            'Run `daecore doctor` to review it. '
            f'Detail: {state.detail!r}'
        ),
        data={
            'breach_active': True,
            'kind': state.kind,
            'stream': state.stream,
            'detected_at': state.detected_at if detected is None else calendar().show(detected),
        },
    )


def breach_undecidable(tool_name: str, exc: Exception) -> MCPError:
    return MCPError(
        code=MCP_TOOL_CONFIG_ERROR_CODE,
        message=(
            f'{tool_name}: recall refused — breach gate could not be '
            f'evaluated ({exception_text.reason(exc)}). Refusing to '
            f'serve recall while the gate is undecidable.'
        ),
        data={
            'breach_gate_undecidable': True,
            'reason': exception_text.type_name(exc),
        },
    )


def index_fault(tool_name: str, detail: str) -> MCPError:
    """The refusal every content call returns while the published index is unusable."""
    from daecore.server.readiness import FAILURE_INDEX_FAULT, INDEX_FAULT_REPAIR

    return readiness_failed(
        tool_name, failure_class=FAILURE_INDEX_FAULT, detail=detail, repair=INDEX_FAULT_REPAIR,
    )


def readiness_failed(tool_name: str, *, failure_class: str | None, detail: str | None, repair: str | None) -> MCPError:
    """Terminal non-model readiness refusal with its owning repair."""
    failure = failure_class or 'readiness-failed'
    repair_command = repair or 'daecore doctor'
    return MCPError(
        code=MCP_TOOL_WARMING_ERROR_CODE,
        message=(
            f'{tool_name}: Daecore is not ready ({failure}); '
            f'run `{repair_command}`'
            + (f' ({detail})' if detail else '')
        ),
        data={
            'readiness_failed': True,
            'failure_class': failure,
            'retryable': False,
            'repair': repair_command,
            **_detail(detail),
        },
    )


def models_missing(tool_name: str, *, detail: str | None, repair: str | None) -> MCPError:
    """Terminal integrity refusal: required model bytes are absent or broken."""
    repair_command = repair or protocol.MODEL_REPAIR_COMMAND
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
            **_detail(detail),
        },
    )


def warming(tool_name: str, cold_component: str, *, detail: str | None = None) -> MCPError:
    if cold_component == 'index':
        return MCPError(
            code=MCP_TOOL_WARMING_ERROR_CODE,
            message=f'{tool_name}: the index is building; retry shortly',
            data={'index_building': True, 'retryable': True, 'retry_after_sec': _WARM_RETRY_AFTER_SEC},
        )
    if _models_staging():
        return staging(tool_name, cold_component=cold_component)
    return MCPError(
        code=MCP_TOOL_WARMING_ERROR_CODE,
        message=(
            f'{tool_name}: models are warming ({cold_component} cold'
            + (f': {detail}' if detail else '')
            + '); retry shortly — warm-up continues in the background'
        ),
        data={
            'models_warming': True,
            'cold_component': cold_component,
            'retryable': True,
            'retry_after_sec': _WARM_RETRY_AFTER_SEC,
            **_detail(detail),
        },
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
            **_detail(detail),
        },
    )


def _detail(detail: str | None) -> dict:
    return {'detail': detail} if detail else {}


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
    message, data = _PAUSED.get(state, _MAINTENANCE)
    return MCPError(code=protocol.MCP_TOOL_MAINTENANCE_ERROR_CODE, message=message, data=dict(data))


def operation_refused(exc) -> MCPError:
    refusal = exc.refusal
    paused = refusal.code in {'operation.maintenance_active', 'operation.admission_busy'}
    return MCPError(
        code=protocol.MCP_TOOL_MAINTENANCE_ERROR_CODE if paused else MCP_TOOL_OPERATION_REFUSED_ERROR_CODE,
        message=refusal.reason,
        data=refusal.as_dict(),
    )


def timed_out(caller, expired, *, search: bool, writes: bool) -> MCPError:
    """``caller`` ran out of time. ``writes`` means that it may have changed memory before it did."""
    # Hosts show the message, so it says what happened and who does what next.
    after = f'{expired.timeout_sec:g} second{"" if expired.timeout_sec == 1 else "s"}'
    if writes:
        happened = (f'{caller.name} timed out after {after}; its write may or may not have committed. An identical '
                    'retry within the hour is safe: it reports the earlier commit if there was one and never '
                    'writes twice.')
    else:
        happened = f'{caller.name} timed out after {after}; nothing was changed.'
    step = _after_timeout(search, expired.search_timeouts)
    return MCPError(
        code=MCP_TOOL_TIMEOUT_ERROR_CODE,
        message=f'{happened} {step.action}',
        data={
            'tool': caller.name,
            'client_id': caller.client_id,
            'timeout_sec': expired.timeout_sec,
            'duration_ms': round(expired.elapsed_ms, 1),
            'retryable': step.retryable,
            'action': step.action,
            'action_by': step.by,
        },
    )


def _after_timeout(search: bool, timeouts: dict | None) -> NextStep:
    """``timeouts``: for a search, the run of search timeouts its record left, or None when none was recorded."""
    if not search:
        return NextStep('Retry the identical call once. If timeouts repeat, the operator runs `daecore restart` and '
                        'checks ~/.daecore/mcp_events.jsonl for mcp_tool_timed_out records.', 'agent', retryable=True)
    from daecore.observability.rolling import describe_search_timeouts

    if timeouts is not None and timeouts['repeating']:
        # The same search keeps running out of time: only the operator can change why.
        return NextStep(f'{describe_search_timeouts(timeouts)}, so retrying will not help; the operator runs '
                        '`daecore doctor`.', 'operator')
    return NextStep('Retry the identical call once. If it times out again, the operator runs `daecore doctor`.',
                    'agent', retryable=True)
