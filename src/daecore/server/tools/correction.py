"""The correct_memory and revert_correction MCP tools."""
from __future__ import annotations

import dataclasses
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
    ExistingReplacement,
    Model,
    revision_problem,
)
from daecore.server.tools._evidence import (
    corpus_citation_resolver,
    judge_document_citations,
    text_names,
    watched_files,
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
        '`replace`: new text, or a memory already saved (`replacement`), takes over one wrong or stale memory. '
        '`retire`: one wrong memory leaves recall, and no memory states what is true in its place. `merge`: two '
        'or more owned memories that state one fact become one memory.'
    ))],
    targets: Annotated[list[CorrectionTarget], Field(description=(
        'The owned memories to correct, each with the memory_revision you reviewed: exactly one for `replace` '
        'and `retire`, two or more distinct ones for `merge`.'
    ))],
    correction_reason: Annotated[str, Field(description=(
        f'Why, in at most {CORRECTION_REASON_MAX} characters after trimming outer whitespace: what is wrong or '
        'duplicated and, ideally, what is true. Longer reasons are refused, never shortened. Write it in '
        'words: an id written here links nothing. Name the memory that takes over as `replacement`; put '
        'evidence in `citations`.'
    ))],
    model: Model,
    new_content: Annotated[str | None, Field(description=(
        'The corrected body, which as new text must fit one search passage (about 4,000 characters of '
        'prose): required for `replace` and `merge` unless `replacement` names an existing memory, '
        'refused for `retire`. '
        + WORK_NAMING
    ))] = None,
    replacement: ExistingReplacement = None,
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
    a new note. When the memory that states what is now true is already
    saved, name it as `replacement` instead of retiring the old one: only
    then are the two linked. It is asserted again as a new decision with its
    dated context; a retired one reopens only when its current replacement
    is a target.

    Reading the reply: `outcome` is `replaced`, `retired` or `merged`, with
    `correction_id` (what `revert_correction` takes), the `retired` targets
    and, with a replacement, its short `id` and `memory_revision`.
    `citations_dropped` groups dropped citations by `target_id` and `reason`:
    `cites_retired_memory`, `cites_replacement`, `quote_not_in_new_text`
    (its quoted words are not once in the new text), `stale` or
    `over_limit`. `notes_left` shows the notes each target keeps.
    `referrers` shows up to five current citations or mentions of retired
    targets. After a `retire` whose reason names a current memory, `next`
    says how to make that memory the replacement instead. An identical retry
    within an hour replays the committed result (`retry.replayed`).

    Refusals: a retired memory (`target_retired`): if the message names a
    citation, such as `citations[0]`, revise or drop that citation, citing
    the `current_id` in `retirement` or other current evidence; otherwise a
    target retired: `retirement` says how and names its current replacement
    when one exists; correct that one. An unknown id (`not_found`), one that
    is not an owned `mem_` memory (`invalid_id`) or a prefix several share
    (`ambiguous_id`): use an id a read tool returned.
    One that re-syncs from a source document (`authority_denied`): change it
    at its source. An empty or over-long reason, a wrong target count, two
    ids naming one memory, or text missing or given against the operation
    (`invalid_request`): fix the call. A named citation of a document, a
    passage or an imported memory without a `target_quote`
    (`quote_required`): quote the words the claim rests on. A target changed since you read it
    (`memory_changed`): read it again and decide. Retired wording whose
    current replacement is not a target (`current_replacement_required`
    names it): make that replacement a target. New text an existing memory
    already holds (`replacement_exists` names it): name that memory as
    `replacement`, or change the text. Text identical to a target
    (`identical_content`): change the text, or retire instead.
    """
    packet = functools.partial(correction_packet, 'correct_memory')
    problem = _correction_shape_problem(operation, targets, new_content, replacement)
    if problem is not None:
        return failed(packet, problem.code, str(problem), field=problem.field)
    watched: dict[str, str] = {}
    request, refusal = _admit_correction(packet, operation, targets, new_content, reason=correction_reason, model=model,
                                         citations=citations, watched=watched, ctx=ctx)
    if refusal is not None:
        return refusal
    return _apply(packet, operation, targets, request, new_content=new_content, replacement=replacement,
                  watched=watched)


def _correction_shape_problem(operation, targets, new_content, replacement):
    """What this request's shape gets wrong, before anything is read: the number of targets, then their
    ids, then the reviewed tokens, then what takes over."""
    from daecore.memory.correction_request import (
        CorrectionRefused,
        require_takeover,
        require_target_count,
    )

    try:
        require_target_count(operation, len(targets) if isinstance(targets, list) else 0)
    except CorrectionRefused as refused:
        return refused
    if problem := _target_ids_problem(targets) or _revision_tokens_problem(targets, replacement):
        return problem
    try:
        require_takeover(operation, new_content, _named(replacement))
    except CorrectionRefused as refused:
        return refused
    return None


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


def _revision_tokens_problem(targets, replacement) -> InvalidField | None:
    for index, target in enumerate(targets):
        if problem := revision_problem(target.get('memory_revision'), f'targets[{index}].memory_revision'):
            return problem
    if replacement is None:
        return None
    if not replacement.get('id') or not isinstance(replacement['id'], str):
        return InvalidField('replacement.id', 'replacement.id must be a non-empty string.')
    return revision_problem(replacement.get('memory_revision'), 'replacement.memory_revision')


def _named(replacement):
    """The existing memory a request names to take over, as the memory layer takes it."""
    from daecore.memory.correction_request import NamedReplacement

    return None if replacement is None else NamedReplacement(replacement['id'], replacement['memory_revision'])


def _named_text(store, replacement) -> str | None:
    """The body of the memory a request names to take over, when it can be read; the correction itself
    decides whether that memory can take over."""
    from daecore.evidence_identity import EvidenceIdentityError, EvidenceKind
    from daecore.memory.reference import resolve_record_reference

    try:
        record = store.get(resolve_record_reference(store, replacement['id'], expected=EvidenceKind.MEMORY,
                                                    operation='correction replacement'))
    except EvidenceIdentityError:
        return None
    return record.content if record is not None else None


def _admit_correction(packet, operation, targets, new_content, *, reason, model, citations, watched, ctx):
    """The request this call makes, or its refusal, before the store is opened; ``watched`` receives the
    files its citations name that no index holds."""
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
        require_citable(operation, citations)
    except CorrectionRefused as refused:
        return None, failed(packet, refused.code, str(refused), refused=refused.refused, field=refused.field)
    author = mutation_author(ctx, model)
    return CorrectionRequest(
        reason=reason, expected_revisions={target['id']: target['memory_revision'] for target in targets},
        author=author, citations=citations, carry_citations=carry, judge_documents=judge_document_citations,
        corpus_resolver_for=functools.partial(
            corpus_citation_resolver, home=author.workspace_id, watched=watched,
            names=text_names(new_content if isinstance(new_content, str) else None, citations or ())),
    ), None


def _apply(packet, operation, targets, request, *, new_content, replacement, watched) -> PendingToolResult:
    """Apply one correction through the memory layer and describe it in the tool's reply."""
    from daecore.memory.correction_request import CorrectionRefused, apply_correction
    from daecore.memory.records.citations import CitationError

    store = get_context().memory_store()
    if replacement is not None and request.citations:
        # A cited file no index holds is watched when the replacement's body names it: here the named memory's.
        request = dataclasses.replace(request, corpus_resolver_for=functools.partial(
            request.corpus_resolver_for, names=text_names(_named_text(store, replacement), request.citations)))
    try:
        applied = apply_correction(store, operation, [target['id'] for target in targets], request,
                                   new_content=new_content, replacement=_named(replacement))
    except CorrectionRefused as refusal:
        return failed(packet, refusal.code, str(refusal), refused=refusal.refused, retirement=refusal.retirement,
                      field=refusal.field)
    except (CitationError, MemoryWriteTimeError, CorrectionTargetChangedError, CorrectionIsolationError) as exc:
        return failed_from(packet, exc)
    winner = applied.winner_id
    return finish(packet, outcome=applied.outcome, correction_id=applied.result['correction_id'],
                  target_ids=applied.target_ids, memory_id=winner,
                  memory_revisions=applied.result['memory_revisions'], carried=_carried(applied.result),
                  watched_files=watched_files(request.citations, watched))


@mcp_tool_guard('revert_correction')
def revert_correction(
    correction_id: Annotated[str, Field(description=(
        'The `corr_` id correct_memory returned (short form or unique prefix of at least 8 '
        "characters), not a memory id; a memory id is refused with a hint about its latest change. If the "
        'result was lost, the `correction` events inspect shows on a target carry its id.'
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

    What it changes: every target of a merge returns; a created replacement
    is removed and cannot be inspected or revived by an old backup or
    transfer; a reopened older replacement returns to its prior retirement;
    a reused current replacement stays current. Only the selected
    correction's citations and provenance are undone;
    independent later work and delivery history are preserved. There is no
    expiry time.

    Reading the reply: `outcome` `reverted`, the `restored` targets with their
    new `memory_revisions`, `removed_count`, any retained replacement returned
    to its prior retirement (`retired`), and `citations_removed`. An
    identical retry within an hour replays the committed result
    (`retry.replayed`).

    Refusals: a malformed id or a memory id (`invalid_id`): pass the `corr_`
    id from the correction's reply or a target's inspected history; for a
    memory id, follow the message's hint about its latest change. An unknown
    id (`not_found`)
    or a prefix several share (`ambiguous_id`): check it against the
    correction's reply or a target's history. A correction already reverted,
    or whose targets are current again (`correction_inactive`): nothing is
    left to undo. One with no saved state to return to, or a target that
    cannot be read (`correction_unrecoverable`): make a new correction
    instead. Later corrections, authored edits, citations or
    written references that rely on the replacement
    (`correction_has_dependents`): `blockers` names up to five, with
    `blockers_total`, and `next` corrects the replacement forward instead;
    reads and deliveries never block. A complete check covers retained
    memory, note history and indexed sources; incomplete or busy evidence
    refuses with `correction_isolation_unavailable` and a repair or retry
    action.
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


def _dependents(store, refusal) -> dict:
    """The saved work a refused undo would invalidate, and the forward correction of the replacement instead."""
    from daecore.memory.evidence_inspection import dependents_shown

    if not refusal.dependents:
        return {}
    fields = dependents_shown(refusal.dependents)
    observed = store.observe(refusal.replacement) if refusal.replacement else None
    if observed is not None:
        fields['next_calls'] = [{
            'tool': 'correct_memory',
            'arguments': {'operation': 'replace', 'targets': [
                {'id': refusal.replacement, 'memory_revision': observed.memory_revision}]},
            'reason': ('Correct the replacement forward instead, adding new_content, correction_reason and '
                       'model, or retire it; the work above stays.'),
        }]
    return fields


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
        return failed(packet, exc.code, str(exc), refused=True, **_dependents(store, exc))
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
