"""The MCP boundary that recognizes repeated memory mutations."""
from __future__ import annotations

import errno
import inspect
from dataclasses import replace

from daecore.memory.canonical.access_lock import StoreAccessBusyError
from daecore.memory.canonical.errors import (
    CancellationRecoveryPending,
    MemoryRecoveryRequired,
    MemoryStoreLockError,
    MemoryStoreLockTimeout,
    MemoryStoreWriteError,
)
from daecore.memory.canonical.retry_outcomes import (
    MutationInvocation,
    MutationRetryError,
    current_invocation,
)
from daecore.memory.records.revisions import (
    MemoryRevisionError,
    require_exact_revisions,
    require_revision_token,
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

# Each is raised only when acquiring the store fails, before this attempt writes:
# the first two because another holder has it, the last because the lock itself
# failed. Tool bodies defer them to this boundary, which rolls back the
# invocation before describing the attempt as unapplied.
MEMORY_STORE_ACQUISITION_ERRORS = (StoreAccessBusyError, MemoryStoreLockTimeout, MemoryStoreLockError)

# Only compact committed facts enter the durable replay ledger. Body text and
# general diagnostics do not. Bounded authoring notice codes are retained
# separately so replay cannot describe a different writer. A new result field
# requires an explicit disclosure decision.
_OUTCOME_FIELDS = frozenset({
    'removed_count',
    'tool', 'ok', 'outcome', 'id', 'citations_revision', 'added', 'removed', 'reasserted',
    'correction_id', 'retired', 'restored', 'citations_removed', 'citations_carried', 'citations_dropped',
    'annotation_event_id', 'annotation_revision', 'active_notes', 'notes_left',
    'memory_revision', 'memory_revisions',
    'adoption_event_id',
})


def reviewed_targets(store, target_ids, values, *, replacement_id=None, replacement_revision=None):
    """Bind supplied observations before a compound mutation stages any writes.

    Short input references resolve once; their tokens are never refreshed. A
    replacement absent during preparation must still be absent at the first
    write, so a concurrent save cannot become an unreviewed reused winner.
    """
    from collections.abc import Mapping

    from daecore.evidence_identity import EvidenceIdentityError, EvidenceKind
    from daecore.memory.reference import resolve_record_reference

    if not isinstance(values, Mapping):
        return require_exact_revisions(target_ids, values)  # raises the public refusal
    normalized = {}
    for reference, token in values.items():
        try:
            record_id = resolve_record_reference(store, reference, expected={EvidenceKind.MEMORY, EvidenceKind.IMPORTED},
                                                 operation='reviewed memory change')
        except (EvidenceIdentityError, TypeError) as exc:
            raise MemoryRevisionError('memory_revision_targets', 'A reviewed-state token names an invalid target.') from exc
        if record_id in normalized:
            raise MemoryRevisionError('memory_revision_targets', 'Provide each reviewed target exactly once.')
        normalized[record_id] = token
    expected = require_exact_revisions(target_ids, normalized)
    absent = ()
    if replacement_id is not None:
        if store.get(replacement_id) is None:
            if replacement_revision is not None:
                raise MemoryRevisionError('memory_changed', 'The reviewed replacement is unavailable; inspect it again.')
            absent = (replacement_id,)
        else:
            try:
                expected[replacement_id] = require_revision_token(replacement_revision, field='replacement_revision')
            except MemoryRevisionError as exc:
                raise MemoryRevisionError(
                    exc.code, f'Replacement {replacement_id} already exists. Inspect it and copy its memory_revision '
                    'into replacement_revision before choosing to reuse it.',
                ) from exc
    elif replacement_revision is not None:
        raise MemoryRevisionError('memory_revision_targets', 'A retirement has no replacement to review.')
    invocation = current_invocation(store.backend)
    if invocation is None:
        raise RuntimeError('reviewed tool targets require the mutation transaction owner')
    invocation.expect_revisions(expected, absent=absent)
    return expected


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
                replay = envelope(tool_name, outcome=invocation.replay['outcome'], duration_ms=0.0)
                replay.update({key: value for key, value in invocation.replay.items()
                               if key not in replay and key != '_authoring_notices'})
                if replay.get('neighbors'):
                    # The ledger keeps neighbors by id; show those still current as they read now.
                    from daecore.memory.policy import may_earn_lifecycle_events

                    current = [store.observe(memory_id) for memory_id in replay.pop('neighbors')]
                    if shown := memory_neighbors(
                            (item for item in current if item is not None and may_earn_lifecycle_events(item.record)),
                            calendar=calendar):
                        replay['neighbors'] = shown
                # A retry reports the original write, including its unknown or
                # conflicting attribution. New host evidence cannot relabel it.
                attribution_notices = invocation.replay.get('_authoring_notices', [])
                result = PendingToolResult(replay)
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
                message = ('The original call succeeded earlier; this call wrote nothing. '
                           'The current state is shown below. Inspect the replacement where one is listed, '
                           'otherwise inspect the memory.')
                if any(item.get('correction_action') == 'applied' for item in invocation.current):
                    message += ' Revert the named correction if it was mistaken.'
                if any(item.get('correction_action') == 'reverted' for item in invocation.current):
                    message += ' A named correction has already been reverted.'
                message += ' To save new information, save a materially different statement.'
                result.packet['retry'].update(message=message, current=invocation.current)
            if attribution_notices:
                from daecore.server.notices import tool_notices

                result.packet.setdefault('notices', []).extend(tool_notices(attribution_notices))
            result.validate(function)
            if not replayed:
                unexpected = result.packet.keys() - _OUTCOME_FIELDS - {'duration_ms', 'notices', 'retry', 'neighbors'}
                if unexpected:
                    raise ValueError('mutation result has no approved replay disclosure for: ' + ', '.join(sorted(unexpected)))
                retained = {key: value for key, value in result.packet.items() if key in _OUTCOME_FIELDS}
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
                if result.packet.get('neighbors'):
                    # An excerpt is body text, so only the ids enter the ledger. They
                    # are not references: forgetting one removes its id from the
                    # saved result and never hides the save itself.
                    retained['neighbors'] = [item['id'] for item in result.packet['neighbors']]
                invocation.complete(retained, references)
            if invocation.availability == 'unavailable':
                retry = {**result.packet['retry'], 'result_availability': 'unavailable'}
                result = PendingToolResult(envelope(tool_name, outcome=result.packet['outcome'], duration_ms=0.0))
                result.packet['retry'] = retry
        # A notification is advisory and follows the authoritative commit. It
        # cannot change a successful write into an error or authorize replay.
        deferred = False
        if not replayed:
            try:
                deferred = get_context().notify_projection() is False
            except Exception:  # noqa: BLE001 -- durable outbox remains authoritative
                deferred = True
        if deferred:
            from daecore.server.notices import tool_notices

            result.packet.setdefault('notices', []).extend(tool_notices(['projection_wakeup_deferred']))
        from daecore.server.reads.link_upkeep import add_mutation_link_summary

        add_mutation_link_summary(result.packet, store=store, context=get_context(), cwd=request_cwd(ctx))
        return audited(result)
    except CancellationRecoveryPending as exc:
        return audited(PendingToolResult(envelope(
            tool_name, outcome='error', ok=False, code=exc.code, error=str(exc), retryable=True,
            action='Retry the identical cancellation. If recovery fails again, the operator runs `daecore doctor`.',
            duration_ms=0.0,
        )))
    except MemoryRevisionError as exc:
        # Only this boundary, after invocation rollback, can describe the
        # attempt's effects. An earlier identical action may have succeeded.
        return audited(PendingToolResult(envelope(
            tool_name, outcome='refused', ok=False, code=exc.code, error=f'{exc} This attempt changed no memory.',
            action='Read the affected memories again before deciding on a new change.', duration_ms=0.0,
        )))
    except MutationRetryError as exc:
        # A busy retry slot or a window that closed mid-call asks for the identical call again.
        return audited(PendingToolResult(envelope(tool_name, outcome=exception_outcome(exc), ok=False, code=exc.code,
                                                  error=str(exc), retryable=exc.retryable, duration_ms=0.0)))
    except MemoryStoreLockError as exc:
        # The reply names the fault's kind only; its message holds a local path.
        cause = errno.errorcode.get(exc.errno) if exc.errno is not None else None
        return audited(PendingToolResult(envelope(
            tool_name, outcome='error', ok=False, code='memory_store_lock_failed', retryable=False,
            error=('The memory store lock failed' + ('' if cause is None else f' ({cause})')
                   + '. This attempt did not apply the requested change.'),
            action='The operator runs `daecore doctor` and repairs the storage or lock fault; then retry '
                   'the identical call.',
            duration_ms=0.0,
        )))
    except MEMORY_STORE_ACQUISITION_ERRORS as exc:
        holder = getattr(exc, 'holder', None)
        busy = 'The memory store is busy' + (
            '' if holder is None else f' (last recorded holder: {holder.describe(calendar.show)})')
        return audited(PendingToolResult(envelope(
            tool_name, outcome='error', ok=False, code='memory_store_busy', retryable=True,
            error=f'{busy}. This attempt did not apply the requested change. Retry the identical call.',
            action='Retry the identical call once. If it fails again, the operator runs `daecore doctor`.',
            duration_ms=0.0,
        )))
    except MemoryRecoveryRequired as exc:
        return audited(PendingToolResult(envelope(
            tool_name, outcome='error', ok=False, code=exc.code, retryable=True, error=str(exc),
            action='Retry the identical call after recovery. If recovery fails again, the operator runs `daecore doctor`.',
            duration_ms=0.0,
        )))
    except (MemoryStoreWriteError, OSError):
        return audited(PendingToolResult(envelope(
            tool_name, outcome='error', ok=False, code='mutation_outcome_unconfirmed', retryable=True,
            error='The write may or may not have committed. An identical retry within the hour is safe: it '
                  'reports the earlier commit if there was one and never writes twice.',
            action='Retry the identical call once. If it fails again, the operator runs `daecore doctor`.',
            duration_ms=0.0,
        )))
