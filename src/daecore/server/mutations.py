"""The MCP boundary for explicit, caller-keyed memory retries."""
from __future__ import annotations

import inspect
from datetime import UTC, datetime

from daecore.memory.access_lock import StoreAccessBusyError
from daecore.memory.backend_errors import MemoryStoreWriteError
from daecore.memory.invocations import (
    MutationInvocation,
    MutationKey,
    MutationRetryError,
    current_invocation,
)
from daecore.server.attribution import request_cwd
from daecore.server.lifecycle import get_context
from daecore.server.packets import PendingToolResult, envelope
from daecore.server.scoping import resolve_request_workspace
from daecore.time_utils import format_time

# Only compact committed facts enter the durable replay ledger. Diagnostics and
# body text do not. A new result field requires an explicit disclosure decision.
_OUTCOME_FIELDS = frozenset({
    'tool', 'ok', 'outcome', 'id', 'citations_revision', 'added', 'removed', 'reasserted',
    'correction_id', 'retired', 'restored', 'citations_removed', 'annotation_event_id', 'annotation_revision',
})


def mutation_workspace(ctx) -> str | None:
    invocation = current_invocation()
    if invocation is not None:
        return invocation.workspace_id
    return _resolve_workspace(ctx)


def _resolve_workspace(ctx) -> str | None:
    scope = resolve_request_workspace(cwd=request_cwd(ctx))
    return scope.workspace_id if scope.resolved else None


def run_memory_mutation(function, args, kwargs, *, tool_name, ctx):
    """Run inside the admitted worker, before its timeout can obscure completion."""
    bound = inspect.signature(function).bind(*args, **kwargs)
    bound.apply_defaults()
    arguments = dict(bound.arguments)
    arguments.pop('ctx', None)
    raw_key = arguments.pop('idempotency_key')
    try:
        MutationKey.parse(raw_key)  # malformed keys cannot provision a store
        store = get_context().memory_store()
        with MutationInvocation(store, raw_key, tool_name, arguments) as invocation:
            replayed = invocation.replay is not None
            if replayed:
                replay = envelope(tool_name, outcome=invocation.replay['outcome'], duration_ms=0.0)
                replay.update({key: value for key, value in invocation.replay.items() if key not in replay})
                result = PendingToolResult(replay)
            else:
                if tool_name == 'remember':
                    invocation.workspace_id = _resolve_workspace(ctx)
                result = function(*args, **kwargs)
                if not isinstance(result, PendingToolResult):
                    raise TypeError('memory mutation did not return its typed packet')
                if not result.packet['ok']:
                    # The reservation still binds the request, but all attempted
                    # domain writes roll back. There is no committed outcome.
                    result.validate(function)
                    return result
            result.packet['retry'] = {
                'replayed': replayed,
                'expires_at': format_time(datetime.fromtimestamp(invocation.key.expires_ms / 1000, UTC)),
                'result_availability': invocation.availability,
            }
            result.validate(function)
            if replayed:
                return result
            unexpected = result.packet.keys() - _OUTCOME_FIELDS - {'duration_ms', 'notices', 'retry'}
            if unexpected:
                raise ValueError('mutation result has no approved replay disclosure for: ' + ', '.join(sorted(unexpected)))
            retained = {key: value for key, value in result.packet.items() if key in _OUTCOME_FIELDS}
            retained['duration_ms'] = 0.0
            references = set()
            if 'id' in retained:
                references.add(retained['id'])
            for name in ('retired', 'restored'):
                references.update(retained.get(name, ()))
            invocation.complete(retained, references)
            if invocation.availability == 'unavailable':
                retry = {**result.packet['retry'], 'result_availability': 'unavailable'}
                result = PendingToolResult(envelope(tool_name, outcome=result.packet['outcome'], duration_ms=0.0))
                result.packet['retry'] = retry
        # A notification is advisory and follows the authoritative commit. It
        # cannot change a successful write into an error or authorize replay.
        try:
            deferred = get_context().notify_projection() is False
        except Exception:  # noqa: BLE001 -- durable outbox remains authoritative
            deferred = True
        if deferred:
            from daecore.server.notices import tool_notices

            result.packet.setdefault('notices', []).extend(tool_notices(['projection_wakeup_deferred']))
        return result
    except MutationRetryError as exc:
        return PendingToolResult(envelope(tool_name, outcome='refused', ok=False, code=exc.code,
                                          error=str(exc), retryable=exc.retryable, duration_ms=0.0))
    except (MemoryStoreWriteError, StoreAccessBusyError, OSError):
        return PendingToolResult(envelope(
            tool_name, outcome='error', ok=False, code='mutation_outcome_unconfirmed', retryable=True,
            error='The write outcome could not be confirmed. Retry with the same idempotency_key and arguments; '
                  'this error does not establish that the mutation failed.', duration_ms=0.0,
        ))
