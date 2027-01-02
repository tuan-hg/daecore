"""The MCP boundary that recognizes repeated memory mutations."""
from __future__ import annotations

import errno
import inspect
from collections.abc import Mapping, Sequence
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
    runs_again,
)
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.correction_history.contracts import (
    CorrectionHistoryError,
)
from daecore.memory.records.revisions import (
    MemoryRevisionError,
    RepairedMemoryReview,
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
from daecore.server.packets import PendingToolResult, envelope, write_outcome
from daecore.server.refusals import LOOK_FIRST
from daecore.server.rendering import ReplyView
from daecore.server.scoping import resolve_request_workspace

# Public result fields that a retry may disclose. The receipt also retains authoring notice codes
# and the number of connected retirement repairs so the retry can report the original write.
_OUTCOME_FIELDS = frozenset({
    'removed_count',
    'tool', 'ok', 'outcome', 'id', 'added', 'removed', 'reasserted', 'edited',
    'correction_id', 'retired', 'restored', 'citations_removed', 'citations_carried', 'citations_dropped',
    'citations_refused',
    'note_id', 'active_notes', 'active_citations',
    # A count only: flagged names are fragments of the memory's text.
    'still_flagged',
    'memory_revision', 'memory_revisions',
    'adoption_event_id',
})


def mutation_workspace(ctx) -> str | None:
    invocation = current_invocation()
    if invocation is not None:
        return invocation.workspace_id
    return resolve_request_workspace(cwd=request_cwd(ctx)).workspace_id


def mutation_author(ctx, model: str | None) -> MemoryAuthor:
    """Who this tool call writes as: what the host carried and the model the caller declared."""
    agent_runtime, agent_session = extract_agent_attribution(ctx)
    return MemoryAuthor(
        producer_id=memory_producer_id(agent_runtime), client=declared_client(agent_runtime), model=model,
        session=agent_session, workspace_id=mutation_workspace(ctx),
    )


def _relative_citation_field(arguments: dict) -> str | None:
    """Check path authority before a checkout's successful retry can be replayed. Only a path needs a decision here; the
    tool still validates the full citation."""
    from daecore.documents.resolution import document_path

    for field in ('citations', 'add', 'edit'):
        entries = arguments.get(field)
        if not isinstance(entries, Sequence) or isinstance(entries, str | bytes):
            continue
        for index, entry in enumerate(entries):
            path = entry.get('target_path') if isinstance(entry, Mapping) else None
            if isinstance(path, str) and path.strip() and not document_path(path.strip().partition('#')[0])[1]:
                return f'{field}[{index}].target_path'
    return None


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
    invocation = None
    try:
        scope = resolve_request_workspace(cwd=request_cwd(ctx))
        if scope.from_worktree and (field := _relative_citation_field(arguments)):
            return audited(PendingToolResult(envelope(
                tool_name, outcome='refused', ok=False, code='invalid_request', field=field, duration_ms=0.0,
                error=f'{field} is relative to an unregistered worktree. Use target_id from the index or '
                      'the absolute path of the file in a registered checkout.',
            )))
        store = get_context().memory_store()
        with MutationInvocation(store, tool_name, arguments, agent=agent,
                                workspace_id=scope.workspace_id, model_attribution=attribution,
                                authoring_client=declared_client(runtime)) as invocation:
            if invocation.replay is None:
                bound.arguments['model'] = effective_model
                result = _carried_out(function, bound, invocation, attribution_notices)
            else:
                result = _replayed(function, invocation, calendar)
        _complete(result, store=store, scope=scope, cwd=request_cwd(ctx), calendar=calendar,
                  replayed=invocation.replay is not None)
        return audited(result)
    except _FAILURES as exc:
        packet = _failure_packet(tool_name, exc, calendar)
        if invocation is not None and invocation.finished:
            # The change is saved, so a reply saying that this attempt applied nothing would be wrong.
            packet = _outcome_unconfirmed(tool_name, exc, calendar)
        if packet.get('unconfirmed') and runs_again(tool_name, arguments):
            packet = _look_first(packet)
        return audited(PendingToolResult(packet))


def _carried_out(function, bound, invocation, notices: list) -> PendingToolResult:
    """What a new call did, with its outcome kept for a retry. A refused one keeps none: its reservation still binds the
    request, but every write it attempted rolls back."""
    result = function(*bound.args, **bound.kwargs)
    if not isinstance(result, PendingToolResult):
        raise TypeError('memory mutation did not return its typed packet')
    if not result.packet['ok']:
        result.validate(function)
        return result
    _describe_attempt(result.packet, invocation, notices)
    result.validate(function)
    invocation.complete(*_retained_outcome(result.packet, notices))
    return _disclosed(result, invocation)


def _replayed(function, invocation, calendar) -> PendingToolResult:
    """What an identical earlier call did, including its unknown or conflicting attribution, which new host evidence
    cannot relabel."""
    result = PendingToolResult(_replayed_packet(invocation.tool, invocation.replay, invocation.store, calendar))
    _describe_attempt(result.packet, invocation, invocation.replay.get('_authoring_notices', []))
    if invocation.availability == 'changed':
        result.packet['retry'].update(message=_changed_since_message(invocation.current), current=invocation.current)
    result.validate(function)
    return _disclosed(result, invocation)


def _describe_attempt(packet: dict, invocation, notices: list) -> None:
    packet['retry'] = {'replayed': invocation.replay is not None, 'result_availability': invocation.availability}
    if notices:
        from daecore.server.notices import tool_notices

        packet.setdefault('notices', []).extend(tool_notices(notices))


def _disclosed(result: PendingToolResult, invocation) -> PendingToolResult:
    """The result, or its outcome alone once a memory it names is gone."""
    if invocation.availability != 'unavailable':
        return result
    packet = envelope(invocation.tool, outcome=result.packet['outcome'], duration_ms=0.0)
    packet['retry'] = {**result.packet['retry'], 'result_availability': 'unavailable'}
    return PendingToolResult(packet)


def _complete(result: PendingToolResult, *, store, scope, cwd, calendar, replayed: bool) -> None:
    """Add to a reply what is read once its call has let go of the store. Related memories are read again on replay, but
    only a new commit wakes workers: when the lookup supplies an embedding, they index while the reply is assembled."""
    from daecore.server.notices import tool_notice, tool_notices
    from daecore.server.reads.write_reply import complete_write_reply

    packet, index_woken = result.packet, False

    def vector_ready():
        nonlocal index_woken
        if not index_woken:
            index_woken = not _projection_wakeup_deferred(early=True)

    complete_write_reply(packet, store=store, context=get_context(), cwd=cwd, calendar=calendar,
                         on_ready=None if replayed else vector_ready, refused=result.refused_citations)
    if not packet['ok']:
        return
    if scope.from_worktree and scope.resolved:
        packet.setdefault('notices', []).append(tool_notice('worktree_checkout', display_name=scope.display_name))
    if not replayed and not index_woken and _projection_wakeup_deferred():
        packet.setdefault('notices', []).extend(tool_notices(['projection_wakeup_deferred']))


def _replayed_packet(tool_name: str, saved: dict, store, calendar) -> dict:
    """The reply an identical earlier call left in the replay ledger, with only the fields the ledger discloses now, so
    one saved before an update retired a field still replays."""
    packet = envelope(tool_name, outcome=saved['outcome'], duration_ms=0.0)
    packet.update({key: value for key, value in saved.items() if key not in packet and key in _OUTCOME_FIELDS})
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
    unexpected = packet.keys() - _OUTCOME_FIELDS - {'duration_ms', 'notices', 'retry'}
    if unexpected:
        raise ValueError('mutation result has no approved replay disclosure for: ' + ', '.join(sorted(unexpected)))
    retained = {key: _kept(key, value) for key, value in packet.items() if key in _OUTCOME_FIELDS}
    retained['_authoring_notices'] = attribution_notices
    retained['duration_ms'] = 0.0
    return retained, _named_records(retained)


def _kept(field: str, value):
    """A field as the ledger keeps it. What says why a citation was refused can hold a source's words, so it goes."""
    if field != 'citations_refused':
        return value
    return [{'citation': item['citation'], 'code': item['code']} for item in value]


def _named_records(retained: dict) -> set[str]:
    references = {retained['id']} if 'id' in retained else set()
    for name in ('retired', 'restored', 'memory_revisions'):
        references.update(retained.get(name, ()))
    # A carried or dropped memory is disclosed like a retired one: forgetting it makes the saved result unavailable. A
    # source target is no record.
    cited = [*retained.get('citations_carried', ()),
             *(dropped['target_id'] for dropped in retained.get('citations_dropped', ()))]
    return references.union(target for target in cited if target.startswith(('mem_', 'imp_')))


def _projection_wakeup_deferred(*, early=False) -> bool:
    try:
        return get_context().notify_projection(early=early) is False
    except Exception:  # noqa: BLE001 -- durable outbox remains authoritative
        return True


# The replies to a write that failed, by the kind of failure; the first kind that matches answers.

def _cancellation_pending(tool_name: str, exc, _calendar) -> dict:
    return envelope(tool_name, outcome='error', ok=False, code=exc.code, error=str(exc), duration_ms=0.0)


def _revision_conflict(tool_name: str, exc, _calendar) -> dict:
    # Only this boundary, after invocation rollback, can describe the
    # attempt's effects. An earlier identical action may have succeeded.
    return envelope(tool_name, outcome='refused', ok=False, code=exc.code,
                    error=str(exc) if isinstance(exc, RepairedMemoryReview) else f'{exc} This attempt changed no memory.',
                    field=getattr(exc, 'field', None),
                    duration_ms=0.0)


def _history_refused(tool_name: str, exc, _calendar) -> dict:
    return envelope(tool_name, outcome='refused', ok=False, code=exc.code,
                    error='The stored correction history could not verify this change.', duration_ms=0.0)


def _retry_refused(tool_name: str, exc, _calendar) -> dict:
    # A busy retry slot or a window that closed mid-call asks for the identical call again.
    return envelope(tool_name, outcome=write_outcome(exc.code), ok=False, code=exc.code,
                    error=str(exc), field=getattr(exc, 'field', None), duration_ms=0.0)


def _store_lock_failed(tool_name: str, exc, _calendar) -> dict:
    # The reply names the fault's kind only; its message holds a local path.
    cause = errno.errorcode.get(exc.errno) if exc.errno is not None else None
    return envelope(
        tool_name, outcome='error', ok=False, code='memory_store_lock_failed',
        error=('The memory store lock failed' + ('' if cause is None else f' ({cause})')
               + '. This attempt did not apply the requested change.'),
        duration_ms=0.0,
    )


def _store_busy(tool_name: str, exc, calendar) -> dict:
    holder = getattr(exc, 'holder', None)
    busy = 'The memory store is busy' + (
        '' if holder is None else f' (last recorded holder: {holder.describe(calendar.show)})')
    return envelope(
        tool_name, outcome='error', ok=False, code='memory_store_busy',
        error=f'{busy}. This attempt did not apply the requested change. Retry the identical call.',
        duration_ms=0.0,
    )


def _recovery_required(tool_name: str, exc, _calendar) -> dict:
    return envelope(tool_name, outcome='error', ok=False, code=exc.code, error=str(exc), duration_ms=0.0)


def _outcome_unconfirmed(tool_name: str, _exc, _calendar) -> dict:
    return envelope(
        tool_name, outcome='error', ok=False, code='mutation_outcome_unconfirmed',
        error='The write may or may not have committed. An identical retry within the hour is safe: it '
              'reports the earlier commit if there was one and never writes twice.',
        duration_ms=0.0,
    )


def _look_first(packet: dict) -> dict:
    """The same failure of a change that an identical call makes once more, so that it does not call a retry safe."""
    return envelope(packet['tool'], outcome=packet['outcome'], ok=False, code=packet['code'],
                    error='The write may or may not have committed.', retryable=LOOK_FIRST.retryable,
                    action=LOOK_FIRST.action, by=LOOK_FIRST.by, duration_ms=0.0)


_FAILURE_REPLIES = (
    ((CancellationRecoveryPending,), _cancellation_pending),
    ((MemoryRevisionError,), _revision_conflict),
    ((MutationRetryError,), _retry_refused),
    ((CorrectionHistoryError,), _history_refused),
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
