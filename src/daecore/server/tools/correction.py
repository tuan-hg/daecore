"""The correct_memory and revert_correction MCP tools."""
from __future__ import annotations

import functools
from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore.memory.canonical.access_lock import MEMORY_STORE_ACQUISITION_ERRORS
from daecore.memory.canonical.errors import (
    CancellationRecoveryPending,
    MemoryStoreWriteError,
    MemoryWriteTimeError,
)
from daecore.memory.correction import CorrectionTargetChangedError
from daecore.memory.correction_dependencies import CorrectionIsolationError
from daecore.memory.records.contracts import CORRECTION_REASON_MAX

# mcp is bound before tools is imported
from daecore.server.lifecycle import get_context
from daecore.server.mutations import mutation_author
from daecore.server.packets import CorrectionPacket, PendingToolResult, correction_packet
from daecore.server.refusals import InvalidField
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import (
    WORK_NAMING,
    CarriedCitations,
    CorrectionOperation,
    CorrectionTarget,
    Model,
    ReplacementRevision,
    revision_problem,
)
from daecore.server.tools._evidence import (
    corpus_citation_resolver,
    judge_document_citations,
)
from daecore.server.tools._mutation_replies import (
    admit_model,
    failed,
    failed_from,
    finish,
    preflight_refusal,
)


def _carried(result):
    """What a correction that named no citations carried and dropped, as committed."""
    return (result['citations_carried'], result['citations_dropped']) if 'citations_carried' in result else None


def _citations_revision(store, memory_id: str | None) -> str | None:
    """A new memory's citation token, so update_citations needs no read first."""
    from daecore.memory.records.citations import citations_revision_for

    record = store.get(memory_id) if memory_id else None
    return citations_revision_for(record) if record is not None else None


def _admit_citations(factory, raw, *, name: str):
    """Normalize one citation list before any side effect; a bad value refuses."""
    from daecore.memory.records.citations import CitationError, normalize_citation_inputs

    try:
        return normalize_citation_inputs(raw, field=name), None
    except CitationError as exc:
        return None, failed(factory, exc.code, str(exc), refused=True, field=exc.field)


@mcp_tool_guard('correct_memory')
def correct_memory(
    operation: Annotated[CorrectionOperation, Field(description=(
        '`replace`: new text takes over one wrong or stale memory. `retire`: one wrong memory leaves recall '
        'with no replacement. `merge`: two or more owned memories that state one fact become one memory.'
    ))],
    targets: Annotated[list[CorrectionTarget], Field(description=(
        'The owned memories to correct, each with the memory_revision you reviewed: exactly one for `replace` '
        'and `retire`, two or more distinct ones for `merge`.'
    ))],
    correction_reason: Annotated[str, Field(description=(
        f'Why, in at most {CORRECTION_REASON_MAX} characters after trimming outer whitespace: what is wrong or '
        'duplicated and, ideally, what is true. Longer reasons are refused, never shortened.'
    ))],
    model: Model,
    new_content: Annotated[str | None, Field(description=(
        'The corrected body: required for `replace` and `merge`, refused for `retire`. '
        + WORK_NAMING
    ))] = None,
    replacement_revision: ReplacementRevision = None,
    citations: CarriedCitations = None,
    ctx: Context | None = None,
) -> CorrectionPacket:
    """Correct owned memory whose claim is wrong, stale or duplicated:
    `replace` one memory with new text, `retire` one from recall, or `merge`
    two or more that state one fact into one. Each call is one correction
    that `revert_correction` can undo whole.

    Use when checked evidence shows a stored claim is wrong or stale, not
    because of its age, low use or a hint alone, and not to revise a draft
    still being discussed. Not for a claim that still holds but needs context
    (`annotate_memory`), changed evidence behind a correct claim
    (`update_citations`), or imported `imp_` memory and `corp_` passages,
    which change at their source. Nothing is erased: targets stay retained
    for inspection and history, linked to their replacement.
    A correction clears the targets' code reference warnings; its replacement
    starts a new observation history. A note alone does not clear a warning.

    Effective use: read each target whole and keep its revision. Merge only
    one fact; similar headings or nearby passages are not duplicates. Keep
    independent decisions separate; workspace origins may differ. Target
    notes stay on the target: carry valid context into the replacement or
    a new note. Exact retained wording reuses that memory as a new decision
    with its dated context; any later replacement must also be a target.

    Arguments: `operation` (required): `replace`, `retire` or `merge`, never
    inferred. `targets` (required): owned `mem_` memories, each `id` with the
    `memory_revision` you reviewed: one for `replace` and `retire`, two or
    more distinct ones for `merge`. `correction_reason` (required): at most
    256 characters: what is wrong or duplicated and, ideally, what is true.
    `model` (required): the model making the change as named to you, or
    null. `new_content` (required for `replace` and
    `merge`, refused for `retire`): the corrected body.
    `replacement_revision` (default none): only when `new_content` exactly
    matches an existing memory, that memory's reviewed revision. `citations`
    (default omitted): omitted carries the targets' citations that still
    resolve, as they were made, up to 32; `[]` carries none; a list adds
    those, shaped as in `remember`. A reused memory keeps its own
    citations: remove unwanted ones with `update_citations`.

    Reading the reply: `outcome` is `replaced`, `retired` or `merged`, with
    `correction_id` (what `revert_correction` takes), the `retired` targets
    and, with a replacement, its short `id`, `memory_revision` and
    `citations_revision`. `citations_dropped` names stale citations, any
    citing a target and any past the limit; `notes_left` counts the notes
    left on targets. `referrers` shows up to five current citations or
    mentions of retired targets. An identical retry within an
    hour replays the committed result (`retry.replayed`).

    Refusals: a retired target (`target_retired`): `retirement` says how
    and names its current replacement when one exists; correct that one. An
    unknown id (`not_found`), one that is not a memory (`invalid_id`) or a
    prefix several share (`ambiguous_id`): use an id a read tool returned.
    One that re-syncs from a source document (`authority_denied`): change it
    at its source. An empty or over-long reason, a wrong target count, two
    ids naming one memory, or text missing or given against the operation
    (`invalid_request`): fix the call. A target changed since you read it
    (`memory_changed`): read it again and decide. Exact wording of an
    existing memory without its `replacement_revision`
    (`replacement_revision_required`): pass that memory's
    revision, and if it has a current replacement
    (`current_replacement_required` names it), make that replacement a
    target. Text identical to a target (`identical_content`): change the
    text, or retire instead.
    """
    packet = functools.partial(correction_packet, 'correct_memory')
    problem = _correction_shape_problem(operation, targets, new_content, replacement_revision)
    if problem is not None:
        return failed(packet, problem.code, str(problem), field=problem.field)
    request, refusal = _admit_correction(packet, operation, targets, new_content, reason=correction_reason, model=model,
                                         citations=citations, ctx=ctx)
    if refusal is not None:
        return refusal
    return _apply(packet, operation, targets, request, new_content=new_content, replacement_revision=replacement_revision)


def _correction_shape_problem(operation, targets, new_content, replacement_revision) -> InvalidField | None:
    """What this request's shape gets wrong, before anything is read: the number of targets, then their
    ids, then the reviewed tokens, then the new text."""
    return (_target_count_problem(operation, targets) or _target_ids_problem(targets)
            or _revision_tokens_problem(targets, replacement_revision)
            or _new_content_problem(operation, new_content))


def _target_count_problem(operation, targets) -> InvalidField | None:
    count = len(targets) if isinstance(targets, list) else 0
    if ((count >= 2) if operation == 'merge' else (count == 1)):
        return None
    return InvalidField('targets', 'merge takes two or more targets; replace or retire one.' if operation == 'merge'
                        else f'{operation} takes exactly one target; merge two or more duplicates.')


def _target_ids_problem(targets) -> InvalidField | None:
    named: dict[str, int] = {}
    for index, target in enumerate(targets):
        if not target.get('id') or not isinstance(target['id'], str):
            return InvalidField(f'targets[{index}].id', f'targets[{index}].id must be a non-empty string.')
        # A repeat would drop one of its reviewed revisions unchecked.
        reference = target['id'].strip()
        if reference in named:
            return InvalidField(f'targets[{index}].id',
                                f'targets[{index}].id repeats targets[{named[reference]}].id; name each memory once.')
        named[reference] = index
    return None


def _revision_tokens_problem(targets, replacement_revision) -> InvalidField | None:
    for index, target in enumerate(targets):
        if problem := revision_problem(target.get('memory_revision'), f'targets[{index}].memory_revision'):
            return problem
    return revision_problem(replacement_revision, 'replacement_revision') if replacement_revision is not None else None


def _new_content_problem(operation, new_content) -> InvalidField | None:
    if operation == 'retire' and new_content is not None:
        return InvalidField('new_content', 'retire takes no new_content; replace the memory to give it new text.')
    if operation != 'retire' and not (isinstance(new_content, str) and new_content.strip()):
        return InvalidField('new_content', f'{operation} needs new_content, the body that takes over.')
    return None


def _admit_correction(packet, operation, targets, new_content, *, reason, model, citations, ctx):
    """The request this call makes, or its refusal, before the store is opened."""
    from daecore.memory.correction_request import (
        CorrectionRefused,
        CorrectionRequest,
        require_citable,
        require_reason,
    )

    merge = operation == 'merge'
    try:
        require_reason(reason, merge=merge)
    except CorrectionRefused as refused:
        return None, failed(packet, refused.code, str(refused), refused=refused.refused, field=refused.field)
    model, refusal = admit_model(packet, model)
    if refusal is not None:
        return None, refusal
    carry = citations is None
    citations, refusal = _admit_citations(packet, citations, name='citations')
    if refusal is not None:
        return None, refusal
    try:
        require_citable(citations, new_content, merge=merge)
    except CorrectionRefused as refused:
        return None, failed(packet, refused.code, str(refused), refused=refused.refused, field=refused.field)
    return CorrectionRequest(
        reason=reason, expected_revisions={target['id']: target['memory_revision'] for target in targets},
        author=mutation_author(ctx, model), citations=citations,
        carry_citations=carry, corpus_resolver_for=corpus_citation_resolver, judge_documents=judge_document_citations,
    ), None


def _apply(packet, operation, targets, request, *, new_content, replacement_revision) -> PendingToolResult:
    """Apply one correction through the memory layer and describe it in the tool's reply."""
    from daecore.memory.correction_request import CorrectionRefused, apply_correction
    from daecore.memory.records.citations import CitationError

    store = get_context().memory_store()
    try:
        applied = apply_correction(store, operation, [target['id'] for target in targets], request,
                                   new_content=new_content, replacement_revision=replacement_revision)
    except CorrectionRefused as refusal:
        return failed(packet, refusal.code, str(refusal), refused=refusal.refused, retirement=refusal.retirement,
                      field=refusal.field)
    except (CitationError, MemoryWriteTimeError, CorrectionTargetChangedError, CorrectionIsolationError) as exc:
        return failed_from(packet, exc)
    winner = applied.winner_id
    return finish(packet, outcome=applied.outcome, correction_id=applied.result['correction_id'],
                  target_ids=applied.target_ids, memory_id=winner, notes_left=applied.result['notes_left'],
                  memory_revisions=applied.result['memory_revisions'],
                  citations_revision=_citations_revision(store, winner), carried=_carried(applied.result))


@mcp_tool_guard('revert_correction')
def revert_correction(
    correction_id: Annotated[str, Field(description=(
        'The `corr_` id correct_memory returned (short form or unique prefix of at least 8 '
        "characters), not a memory id; a memory id is refused with the correction that last changed it. If the "
        "result was lost, inspect a target's retained history for it."
    ))],
    model: Model,
    ctx: Context | None = None,
) -> CorrectionPacket:
    """Undo one mistaken correction by its `corr_` id: restore every memory it
    retired and remove the replacement it created, while later independent
    work stays.

    Use only for an accidental or mistaken `correct_memory` call. A genuine
    later change of mind, including a return to older wording, needs a new
    correction with its own reason. It cannot undo an erasure, remove a note,
    or undo another undo.

    Arguments: `correction_id` (required): the `corr_` id `correct_memory`
    returned; the short form or a unique prefix of at least 8 characters
    works. A memory id is refused with the correction that last changed it.
    If the result was lost, the `correction` events inspect shows on a target
    carry its id. `model` (required): the model making the change, as your
    request, session or instructions name it, or null when nothing names it.

    What it changes: every target of a merge returns; a created replacement
    is removed and cannot be inspected or revived by an old backup or
    transfer; a reopened older replacement returns to its prior retirement;
    a reused current replacement stays current. Only the selected
    correction's citations, provenance and attention effects are undone;
    independent later work and delivery history are preserved. There is no
    expiry time.

    Reading the reply: `outcome` `reverted`, the `restored` targets with their
    new `memory_revisions`, `removed_count`, any retained replacement returned
    to its prior retirement (`retired`), and `citations_removed`. An
    identical retry within an hour replays the committed result
    (`retry.replayed`).

    Refusals: a memory id or malformed id (`invalid_id`): the message names
    the correction that last changed that memory. An unknown id (`not_found`)
    or a prefix several share (`ambiguous_id`): check it against the
    correction's reply or a target's history. A correction already reverted,
    or whose targets are current again (`correction_inactive`): nothing is
    left to undo. Later corrections, authored edits, citations or
    written references that rely on the replacement
    (`correction_has_dependents`): make a new correction instead; reads and
    deliveries never block. A complete check covers retained memory, note
    history and indexed sources; incomplete or busy evidence refuses with
    `correction_isolation_unavailable` and a repair or retry action.
    """
    packet = functools.partial(correction_packet, 'revert_correction')
    if not correction_id or not isinstance(correction_id, str):
        return failed(packet, 'invalid_request', "correction_id must be a non-empty string.", field='correction_id')
    packet = functools.partial(packet, correction_id=correction_id)
    model, refusal = admit_model(packet, model)
    if refusal is not None:
        return refusal

    store = get_context().memory_store()
    resolved, refusal = _undoable_correction(packet, store, correction_id)
    if refusal is not None:
        return refusal
    return _undo(functools.partial(packet, correction_id=resolved), store, resolved, ctx=ctx, model=model)


def _undoable_correction(packet, store, correction_id: str):
    """The full id of the correction a short id or prefix names, or the refusal of one that cannot be undone."""
    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )

    prepared = prepare_memory_action(
        MemoryActionIntent.REVERT,
        store=store,
        correction_id=correction_id,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return None, preflight_refusal(packet, prepared)
    assert prepared.correction_id is not None
    return prepared.correction_id, None


def _undo(packet, store, correction_id: str, *, ctx, model) -> PendingToolResult:
    """Undo the correction and describe what it restored."""
    from daecore.memory.correction import CorrectionDependencyError, CorrectionError
    from daecore.memory.correction import revert_correction as undo_correction
    from daecore.memory.records.citations import CitationError

    try:
        result = undo_correction(store, correction_id, author=mutation_author(ctx, model))
    except CancellationRecoveryPending:
        raise
    except CorrectionDependencyError as exc:
        return failed(packet, exc.code, str(exc), refused=True)
    except (CitationError, MemoryWriteTimeError, CorrectionIsolationError) as exc:
        return failed_from(packet, exc)
    except MEMORY_STORE_ACQUISITION_ERRORS:
        raise
    except (CorrectionError, MemoryStoreWriteError, OSError) as e:
        return failed(packet, 'correction_failed', str(e), refused=False)

    restored_ids = result.get('target_ids') or [result['target_id']]
    return finish(packet, outcome='reverted', restored=list(restored_ids),
                 memory_revisions=result['memory_revisions'],
                 removed_count=result['removed_count'],
                 retired=[result['winner_id']] if result.get('replacement_retired') else [],
                 citations_removed=list(result.get('citations_removed') or []))
