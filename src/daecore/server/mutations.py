"""The MCP boundary that recognizes repeated memory mutations."""
from __future__ import annotations

import errno
import inspect
from dataclasses import replace

from daecore.memory.canonical.access_lock import MEMORY_STORE_ACQUISITION_ERRORS
from daecore.memory.canonical.errors import (
    CancellationRecoveryPending,
    MemoryRecoveryRequired,
    MemoryStoreLockError,
    MemoryStoreWriteError,
)
from daecore.memory.canonical.retry_outcomes import (
    MutationInvocation,
    MutationRetryError,
    current_invocation,
)
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.revisions import (
    MemoryRevisionError,
)
from daecore.server.attribution import (
    InvalidModelDeclaration,
    declared_client,
    extract_agent_attribution,
    memory_producer_id,
    request_cwd,
    resolve_model_attribution,
)
from daecore.server.lifecycle import get_context
from daecore.server.packets import PendingToolResult, envelope, exception_outcome, memory_neighbors
from daecore.server.rendering import ReplyView
from daecore.server.scoping import resolve_request_workspace

# Only compact committed facts enter the durable replay ledger. Body text and
# general diagnostics do not. Bounded authoring notice codes are retained
# separately so replay cannot describe a different writer. A new result field
# requires an explicit disclosure decision.
_OUTCOME_FIELDS = frozenset({
    'removed_count',
    'tool', 'ok', 'outcome', 'id', 'citations_revision', 'added', 'removed', 'reasserted', 'edited',
    'correction_id', 'retired', 'restored', 'citations_removed', 'citations_carried', 'citations_dropped',
    'note_id', 'note_revision', 'active_notes', 'notes_left',
    # A count only: flagged names are fragments of the memory's text.
    'still_flagged',
    'memory_revision', 'memory_revisions',
    'adoption_event_id',
})


def mutation_workspace(ctx) -> str | None:
    invocation = current_invocation()
    if invocation is not None:
        return invocation.workspace_id
    return _resolve_workspace(ctx)


def mutation_author(ctx, model: str | None) -> MemoryAuthor:
    """Who this tool call writes as: what the host carried and the model the caller declared."""
    agent_runtime, agent_session = extract_agent_attribution(ctx)
    return MemoryAuthor(
        producer_id=memory_producer_id(agent_runtime), client=declared_client(agent_runtime), model=model,
        session=agent_session, workspace_id=mutation_workspace(ctx),
    )


def _resolve_workspace(ctx) -> str | None:
    scope = resolve_request_workspace(cwd=request_cwd(ctx))
    return scope.workspace_id if scope.resolved else None


def run_memory_mutation(function, args, kwargs, *, tool_name, ctx):
    """Run inside the admitted worker, before its timeout can obscure completion."""
    bound = inspect.signature(function).bind(*args, **kwargs)
    bound.apply_defaults()
    arguments = dict(bound.arguments)
    arguments.pop('ctx', None)
    runtime = extract_agent_attribution(ctx)[0]
    agent = memory_producer_id(runtime)
    try:
        effective_model, attribution, attribution_notices = resolve_model_attribution(arguments.get('model'), ctx)
    except InvalidModelDeclaration as exc:
        return PendingToolResult(envelope(tool_name, outcome='refused', ok=False, code='invalid_model',
                                          error=str(exc), duration_ms=0.0))

    def audited(result: PendingToolResult) -> PendingToolResult:
        # The call's audit row records where this call's model evidence came from.
        result.audit = {**(result.audit or {}), 'attribution_source': attribution['source']}
        result.view = replace(result.view or ReplyView(), calendar=calendar)
        return result

    from daecore.time_utils import calendar as process_calendar

    calendar = process_calendar()
    try:
        store = get_context().memory_store()
        with MutationInvocation(store, tool_name, arguments, agent=agent,
                                workspace_id=_resolve_workspace(ctx), model_attribution=attribution,
                                authoring_client=declared_client(runtime)) as invocation:
            replayed = invocation.replay is not None
            if replayed:
                result = PendingToolResult(_replayed_packet(tool_name, invocation.replay, store, calendar))
                # A retry reports the original write, including its unknown or
                # conflicting attribution. New host evidence cannot relabel it.
                attribution_notices = invocation.replay.get('_authoring_notices', [])
            else:
                bound.arguments['model'] = effective_model
                result = function(*bound.args, **bound.kwargs)
                if not isinstance(result, PendingToolResult):
                    raise TypeError('memory mutation did not return its typed packet')
                if not result.packet['ok']:
                    # The reservation still binds the request, but all attempted
                    # domain writes roll back. There is no committed outcome.
                    result.validate(function)
                    return audited(result)
            result.packet['retry'] = {'replayed': replayed, 'result_availability': invocation.availability}
            if replayed and invocation.availability == 'changed':
                result.packet['retry'].update(message=_changed_since_message(invocation.current),
                                              current=invocation.current)
            if attribution_notices:
                from daecore.server.notices import tool_notices

                result.packet.setdefault('notices', []).extend(tool_notices(attribution_notices))
            result.validate(function)
            if not replayed:
                invocation.complete(*_retained_outcome(result.packet, attribution_notices))
            if invocation.availability == 'unavailable':
                retry = {**result.packet['retry'], 'result_availability': 'unavailable'}
                result = PendingToolResult(envelope(tool_name, outcome=result.packet['outcome'], duration_ms=0.0))
                result.packet['retry'] = retry
        # A notification is advisory and follows the authoritative commit. It
        # cannot change a successful write into an error or authorize replay.
        if not replayed and _projection_wakeup_deferred():
            from daecore.server.notices import tool_notices

            result.packet.setdefault('notices', []).extend(tool_notices(['projection_wakeup_deferred']))
        from daecore.server.reads.link_upkeep import add_mutation_link_summary

        add_mutation_link_summary(result.packet, store=store, context=get_context(), cwd=request_cwd(ctx))
        return audited(result)
    except _FAILURES as exc:
        return audited(PendingToolResult(_failure_packet(tool_name, exc, calendar)))


def _replayed_packet(tool_name: str, saved: dict, store, calendar) -> dict:
    """The reply an identical earlier call left in the replay ledger, with its neighbors as they read now."""
    packet = envelope(tool_name, outcome=saved['outcome'], duration_ms=0.0)
    packet.update({key: value for key, value in saved.items() if key not in packet and key != '_authoring_notices'})
    if packet.get('neighbors'):
        # The ledger keeps neighbors by id; show those still current as they read now.
        from daecore.memory.policy import may_earn_lifecycle_events

        current = [store.observe(memory_id) for memory_id in packet.pop('neighbors')]
        if shown := memory_neighbors(
                (item for item in current if item is not None and may_earn_lifecycle_events(item.record)),
                calendar=calendar):
            packet['neighbors'] = shown
    return packet


def _changed_since_message(current: list[dict]) -> str:
    """What a retry says when the write it repeats succeeded earlier and its memories changed since."""
    message = ('The original call succeeded earlier; this call wrote nothing. '
               'The current state is shown below. Inspect the replacement where one is listed, '
               'otherwise inspect the memory.')
    if any(item.get('correction_action') == 'applied' for item in current):
        message += ' Revert the named correction if it was mistaken.'
    if any(item.get('correction_action') == 'reverted' for item in current):
        message += ' A named correction has already been reverted.'
    return message + ' To save new information, save a materially different statement.'


def _retained_outcome(packet: dict, attribution_notices: list) -> tuple[dict, set[str]]:
    """What the replay ledger keeps of a committed write, and the records whose loss makes that unavailable."""
    unexpected = packet.keys() - _OUTCOME_FIELDS - {'duration_ms', 'notices', 'retry', 'neighbors'}
    if unexpected:
        raise ValueError('mutation result has no approved replay disclosure for: ' + ', '.join(sorted(unexpected)))
    retained = {key: value for key, value in packet.items() if key in _OUTCOME_FIELDS}
    retained['_authoring_notices'] = attribution_notices
    retained['duration_ms'] = 0.0
    references = set()
    if 'id' in retained:
        references.add(retained['id'])
    for name in ('retired', 'restored'):
        references.update(retained.get(name, ()))
    references.update(retained.get('memory_revisions', ()))
    # A carried or dropped memory is disclosed like a retired one: forgetting
    # it makes the saved result unavailable. A source target is no record.
    for name in ('citations_carried', 'citations_dropped'):
        references.update(target for target in retained.get(name, ()) if target.startswith(('mem_', 'imp_')))
    if packet.get('neighbors'):
        # An excerpt is body text, so only the ids enter the ledger. They
        # are not references: forgetting one removes its id from the
        # saved result and never hides the save itself.
        retained['neighbors'] = [item['id'] for item in packet['neighbors']]
    return retained, references


def _projection_wakeup_deferred() -> bool:
    try:
        return get_context().notify_projection() is False
    except Exception:  # noqa: BLE001 -- durable outbox remains authoritative
        return True


# The replies to a write that failed, by the kind of failure; the first kind that matches answers.

def _cancellation_pending(tool_name: str, exc, _calendar) -> dict:
    return envelope(
        tool_name, outcome='error', ok=False, code=exc.code, error=str(exc), retryable=True,
        action='Retry the identical cancellation. If recovery fails again, the operator runs `daecore doctor`.',
        duration_ms=0.0,
    )


def _revision_conflict(tool_name: str, exc, _calendar) -> dict:
    # Only this boundary, after invocation rollback, can describe the
    # attempt's effects. An earlier identical action may have succeeded.
    return envelope(
        tool_name, outcome='refused', ok=False, code=exc.code, error=f'{exc} This attempt changed no memory.',
        action='Read the affected memories again before deciding on a new change.', duration_ms=0.0,
    )


def _retry_refused(tool_name: str, exc, _calendar) -> dict:
    # A busy retry slot or a window that closed mid-call asks for the identical call again.
    return envelope(tool_name, outcome=exception_outcome(exc), ok=False, code=exc.code,
                    error=str(exc), retryable=exc.retryable, duration_ms=0.0)


def _store_lock_failed(tool_name: str, exc, _calendar) -> dict:
    # The reply names the fault's kind only; its message holds a local path.
    cause = errno.errorcode.get(exc.errno) if exc.errno is not None else None
    return envelope(
        tool_name, outcome='error', ok=False, code='memory_store_lock_failed', retryable=False,
        error=('The memory store lock failed' + ('' if cause is None else f' ({cause})')
               + '. This attempt did not apply the requested change.'),
        action='The operator runs `daecore doctor` and repairs the storage or lock fault; then retry '
               'the identical call.',
        duration_ms=0.0,
    )


def _store_busy(tool_name: str, exc, calendar) -> dict:
    holder = getattr(exc, 'holder', None)
    busy = 'The memory store is busy' + (
        '' if holder is None else f' (last recorded holder: {holder.describe(calendar.show)})')
    return envelope(
        tool_name, outcome='error', ok=False, code='memory_store_busy', retryable=True,
        error=f'{busy}. This attempt did not apply the requested change. Retry the identical call.',
        action='Wait a few seconds, then retry the identical call. Another writer holds the store for '
               'now; if it stays busy for several minutes, the operator runs `daecore doctor`.',
        duration_ms=0.0,
    )


def _recovery_required(tool_name: str, exc, _calendar) -> dict:
    return envelope(
        tool_name, outcome='error', ok=False, code=exc.code, retryable=True, error=str(exc),
        action='Retry the identical call after recovery. If recovery fails again, the operator runs `daecore doctor`.',
        duration_ms=0.0,
    )


def _outcome_unconfirmed(tool_name: str, _exc, _calendar) -> dict:
    return envelope(
        tool_name, outcome='error', ok=False, code='mutation_outcome_unconfirmed', retryable=True,
        error='The write may or may not have committed. An identical retry within the hour is safe: it '
              'reports the earlier commit if there was one and never writes twice.',
        action='Retry the identical call once. If it fails again, the operator runs `daecore doctor`.',
        duration_ms=0.0,
    )


_FAILURE_REPLIES = (
    ((CancellationRecoveryPending,), _cancellation_pending),
    ((MemoryRevisionError,), _revision_conflict),
    ((MutationRetryError,), _retry_refused),
    ((MemoryStoreLockError,), _store_lock_failed),
    (tuple(MEMORY_STORE_ACQUISITION_ERRORS), _store_busy),
    ((MemoryRecoveryRequired,), _recovery_required),
    ((MemoryStoreWriteError, OSError), _outcome_unconfirmed),
)
_FAILURES = tuple(dict.fromkeys(kind for kinds, _reply in _FAILURE_REPLIES for kind in kinds))


def _failure_packet(tool_name: str, exc: BaseException, calendar) -> dict:
    for kinds, reply in _FAILURE_REPLIES:
        if isinstance(exc, kinds):
            return reply(tool_name, exc, calendar)
    raise exc
