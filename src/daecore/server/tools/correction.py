"""Governed memory correction and annotation MCP tools."""
from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Annotated, get_args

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
from daecore.server.attribution import (
    InvalidModelDeclaration,
    declared_client,
    declared_model,
    extract_agent_attribution,
    memory_producer_id,
)
from daecore.server.lifecycle import get_context
from daecore.server.mutations import mutation_workspace
from daecore.server.packets import (
    AnnotationPacket,
    CorrectionPacket,
    PendingToolResult,
    annotation_packet,
    correction_packet,
    exception_outcome,
    failure_text,
)
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import (
    AnnotationOperation,
    CarriedCitations,
    Citation,
    CorrectionOperation,
    CorrectionTarget,
    MemoryRevision,
    Model,
    ReplacementRevision,
)
from daecore.server.tools._evidence import (
    corpus_citation_resolver,
    judge_document_citations,
)


def _finish(factory, *, outcome: str, code: str | None = None,
            error: str | None = None, retryable: bool = False, **fields):
    """One correction package; ``isError`` when ``code`` is set."""
    return PendingToolResult(factory(outcome=outcome, ok=code is None, code=code, error=error, retryable=retryable,
                                     duration_ms=0, **fields))


def _failed(factory, code: str, message: str, *, refused: bool = True, **fields):
    """A refused request, or with ``refused=False`` Daecore's own failure, its text unchanged."""
    return _finish(factory,
                   outcome='refused' if refused else 'error', code=code, error=message, **fields)


def _failed_from(factory, exc, **fields):
    """A domain exception's failure, refused or Daecore's own by ``exception_outcome``.

    Its only shown time is in the clock refusal, so the reply takes the request
    calendar here.
    """
    from daecore.time_utils import calendar as process_calendar

    retryable = bool(getattr(exc, 'retryable', False))
    if isinstance(exc, CorrectionTargetChangedError):
        fields['action'] = 'Read the target and replacement again before choosing a correction.'
    if isinstance(exc, CorrectionIsolationError):
        return _failed(factory, exc.code, str(exc), refused=False, retryable=retryable,
                       action=str(exc), by='agent' if retryable else 'operator', **fields)
    return _failed(factory, exc.code, failure_text(exc, process_calendar()),
                   refused=exception_outcome(exc) == 'refused', retryable=retryable, **fields)


def _carried(result):
    """What a correction that named no citations carried and dropped, as committed."""
    return (result['citations_carried'], result['citations_dropped']) if 'citations_carried' in result else None


def _preflight_refusal(factory, refusal, **fields):
    return _finish(factory, outcome='refused', code=refusal.code,
                   error=refusal.message, **fields)


def _citations_revision(store, memory_id: str | None) -> str | None:
    """A new memory's citation token, so update_citations needs no read first."""
    from daecore.memory.records.citations import citations_revision_for

    record = store.get(memory_id) if memory_id else None
    return citations_revision_for(record) if record is not None else None


def _admit_model(factory, model):
    """Admit the declared model before any side effect; a bad value refuses."""
    try:
        return declared_model(model), None
    except InvalidModelDeclaration as exc:
        return None, _failed(factory, 'invalid_model', str(exc), refused=True)


def _admit_citations(factory, raw, *, name: str):
    """Normalize one citation list before any side effect; a bad value refuses."""
    from daecore.memory.records.citations import CitationError, normalize_citation_inputs

    try:
        return normalize_citation_inputs(raw, field=name), None
    except CitationError as exc:
        return None, _failed(factory, exc.code, str(exc), refused=True)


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
        'The corrected body: required for `replace` and `merge`, refused for `retire`.'
    ))] = None,
    replacement_revision: ReplacementRevision = None,
    citations: CarriedCitations = None,
    reason_citations: Annotated[Sequence[Citation], Field(description=(
        'Evidence for the correction reason itself, in the same shape as `citations`; a `source_quote` must '
        'occur once in the reason. Kept on the correction, never on the new body.'
    ))] = (),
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
    A correction clears the targets' missing-name warnings; its replacement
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
    `reason_citations` (default none): evidence for the reason, whose
    `source_quote` occurs once in the reason.

    Reading the reply: `outcome` is `replaced`, `retired` or `merged`, with
    `correction_id` (what `revert_correction` takes), the `retired` targets
    and, with a replacement, its short `id`, `memory_revision` and
    `citations_revision`. `citations_dropped` names stale citations, any
    citing a target and any past the limit; `notes_left` counts the notes
    left on targets. `referrers` shows up to five current citations or
    mentions of retired targets. An identical retry within an
    hour replays the committed result (`retry.replayed`).

    Refusals: an unknown, retired or replaced target
    (`action_preflight.target_missing`, `action_preflight.target_ineligible`):
    correct the current memory, such as inspect's `current_id`. An id that is
    not owned memory, or two ids naming one memory
    (`action_preflight.invalid_target`): fix the ids; one that re-syncs from
    a source document (`action_preflight.authority_denied`): change it at
    its source. An empty or over-long reason
    (`action_preflight.invalid_reason`), a merge naming fewer than two
    distinct memories (`action_preflight.invalid_target_count`), a wrong
    target count, a repeated target, or text missing or given against the
    operation (`invalid_request`): fix the call. A target changed since you
    read it (`memory_changed`, `correction_target_changed`): read it again
    and decide. Exact wording of an existing memory without its
    `replacement_revision` (`memory_revision_required`): pass that memory's
    revision, and if it has a current replacement
    (`current_replacement_required` names it), make that replacement a
    target. Text identical to a target (`identical_content`): change the
    text, or retire instead.
    """
    packet = functools.partial(correction_packet, 'correct_memory')
    count = len(targets) if isinstance(targets, list) else 0
    shaped = (count >= 2) if operation == 'merge' else (count == 1)
    if not shaped:
        return _failed(packet, 'invalid_request', (
            'merge takes two or more targets; replace or retire one.' if operation == 'merge'
            else f'{operation} takes exactly one target; merge two or more duplicates.'))
    named: dict[str, int] = {}
    for index, target in enumerate(targets):
        if not target.get('id') or not isinstance(target['id'], str):
            return _failed(packet, 'invalid_request', f'targets[{index}].id must be a non-empty string.')
        # A repeat would drop one of its reviewed revisions unchecked.
        reference = target['id'].strip()
        if reference in named:
            return _failed(packet, 'invalid_request',
                           f'targets[{index}].id repeats targets[{named[reference]}].id; name each memory once.')
        named[reference] = index
    has_text = isinstance(new_content, str) and bool(new_content.strip())
    if operation == 'retire' and new_content is not None:
        return _failed(packet, 'invalid_request', 'retire takes no new_content; replace the memory to give it new text.')
    if operation != 'retire' and not has_text:
        return _failed(packet, 'invalid_request', f'{operation} needs new_content, the body that takes over.')
    common = {'new_content': new_content, 'correction_reason': correction_reason, 'model': model,
              'replacement_revision': replacement_revision, 'citations': citations,
              'reason_citations': reason_citations, 'ctx': ctx}
    return _apply(packet, operation, targets, **common)


def _apply(packet, operation, targets, *, new_content, correction_reason, model, replacement_revision,
           citations, reason_citations, ctx) -> PendingToolResult:
    """Apply one correction through the memory layer and describe it in the tool's reply."""
    from daecore.memory.correction_request import (
        CorrectionAuthor,
        CorrectionRefused,
        apply_correction,
        require_citable,
        require_reason,
    )
    from daecore.memory.records.citations import CitationError

    try:
        require_reason(correction_reason, merge=operation == 'merge')
    except CorrectionRefused as refusal:
        return _failed(packet, refusal.code, str(refusal), refused=refusal.refused)
    model, refusal = _admit_model(packet, model)
    if refusal is not None:
        return refusal
    carry = citations is None
    citations, refusal = _admit_citations(packet, citations, name='citations')
    if refusal is not None:
        return refusal
    reason_citations, refusal = _admit_citations(
        packet, None if reason_citations is None else list(reason_citations), name='reason_citations')
    if refusal is not None:
        return refusal
    try:
        require_citable(citations, new_content, merge=operation == 'merge')
    except CorrectionRefused as refusal:
        return _failed(packet, refusal.code, str(refusal), refused=refusal.refused)

    agent_runtime, agent_session = extract_agent_attribution(ctx)
    author = CorrectionAuthor(producer_id=memory_producer_id(agent_runtime), client=declared_client(agent_runtime),
                              session=agent_session, model=model, workspace_id=mutation_workspace(ctx))
    store = get_context().memory_store()
    try:
        applied = apply_correction(
            store, operation, [target['id'] for target in targets],
            {target['id']: target['memory_revision'] for target in targets},
            new_content=new_content, reason=correction_reason, replacement_revision=replacement_revision,
            citations=citations, reason_citations=reason_citations, carry_citations=carry, author=author,
            corpus_resolver_for=corpus_citation_resolver, judge_documents=judge_document_citations,
        )
    except CorrectionRefused as refusal:
        return _failed(packet, refusal.code, str(refusal), refused=refusal.refused)
    except (CitationError, MemoryWriteTimeError, CorrectionTargetChangedError, CorrectionIsolationError) as exc:
        return _failed_from(packet, exc)
    winner = applied.winner_id
    return _finish(packet, outcome=applied.outcome, correction_id=applied.result['correction_id'],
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

    Refusals: a memory id or malformed id
    (`action_preflight.invalid_correction`): the message names the correction
    that last changed that memory. An unknown id
    (`action_preflight.correction_missing`): check it against the correction's
    reply or a target's history. A correction already reverted, or whose
    targets are current again (`action_preflight.correction_inactive`):
    nothing is left to undo. Later corrections, authored edits, citations or
    written references that rely on the replacement
    (`correction_has_dependents`): make a new correction instead; reads and
    deliveries never block. A complete check covers retained memory, note
    history and indexed sources; incomplete or busy evidence refuses with
    `correction_isolation_unavailable` and a repair or retry action.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.correction import CorrectionDependencyError, CorrectionError
    from daecore.memory.correction import revert_correction as _revert_correction

    # Aliased: this MCP tool is itself named `revert_correction`, so import the
    # core under a private name to keep the call unambiguous (not self-recursive).
    from daecore.memory.records.citations import CitationError

    packet = functools.partial(correction_packet, 'revert_correction')
    if not correction_id or not isinstance(correction_id, str):
        return _failed(packet, 'invalid_request', "correction_id must be a non-empty string.")
    packet = functools.partial(packet, correction_id=correction_id)
    model, refusal = _admit_model(packet, model)
    if refusal is not None:
        return refusal

    store = get_context().memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.REVERT,
        store=store,
        correction_id=correction_id,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return _preflight_refusal(packet, prepared)
    assert prepared.correction_id is not None
    correction_id = prepared.correction_id
    packet = functools.partial(packet, correction_id=correction_id)
    agent_runtime, agent_session = extract_agent_attribution(ctx)
    client = declared_client(agent_runtime)

    try:
        result = _revert_correction(
            store,
            correction_id,
            runtime=client,
            session=agent_session,
            model=model,
        )
    except CancellationRecoveryPending:
        raise
    except CorrectionDependencyError as exc:
        return _failed(packet, exc.code, str(exc), refused=True)
    except (CitationError, MemoryWriteTimeError, CorrectionIsolationError) as exc:
        return _failed_from(packet, exc)
    except MEMORY_STORE_ACQUISITION_ERRORS:
        raise
    except (CorrectionError, MemoryStoreWriteError, OSError) as e:
        return _failed(packet, 'correction_failed', str(e), refused=False)

    restored_ids = result.get('target_ids') or [result['target_id']]
    return _finish(packet, outcome='reverted', restored=list(restored_ids),
                   memory_revisions=result['memory_revisions'],
                   removed_count=result['removed_count'],
                   retired=[result['winner_id']] if result.get('replacement_retired') else [],
                   citations_removed=list(result.get('citations_removed') or []))


def _change_name_reviews(packet, store, memory_id, *, memory_revision, names, reason, withdraw, client, model):
    """Acknowledge flagged names, or withdraw acknowledgments, against the scans health reads."""
    from daecore.memory.records.schema import utc_now
    from daecore.retrieval.name_history import (
        NameReviewError,
        change_name_reviews,
        current_observation_epoch,
    )
    from daecore.storage.index import profiles

    config = get_context().config()
    profile = profiles.read_index_profile(config.index_path)
    try:
        result = change_name_reviews(
            store, profile.resolved_index_path if profile.exists else None, memory_id,
            memory_revision=memory_revision, names=names, reason=reason, withdraw=withdraw,
            client=client, model=model, config=config, boot_id=current_observation_epoch(), now=utc_now(),
        )
    except NameReviewError as exc:
        return _failed(packet, exc.code, str(exc), names=exc.names)
    return _finish(packet, outcome='withdrawn' if withdraw else 'acknowledged', memory_revision=memory_revision,
                   still_flagged=len(result['still_flagged']))


@mcp_tool_guard('annotate_memory')
def annotate_memory(
    id: Annotated[str, Field(description=(
        'The owned `mem_` or imported `imp_` memory the note belongs to; the short form shown or a unique '
        'prefix of at least 8 characters works.'
    ))],
    model: Model,
    memory_revision: MemoryRevision,
    content: Annotated[str | None, Field(description=(
        'The note, at most 512 characters, for add and edit, or for acknowledge the reason the memory still '
        'holds; omit it when withdrawing.'
    ))] = None,
    operation: Annotated[AnnotationOperation, Field(description=(
        '`add` (default), `edit`, `withdraw` or `acknowledge`.'
    ))] = 'add',
    note_id: Annotated[str | None, Field(description=(
        "For edit and withdraw: the note's `note_id`, as inspect's `notes` or its last result shows it."
    ))] = None,
    note_revision: Annotated[str | None, Field(description=(
        "For edit and withdraw: the note's full `note_revision`, as inspect's `notes` or its last result "
        "shows it."
    ))] = None,
    names: Annotated[list[str] | None, Field(description=(
        'For acknowledge, and for withdraw of an acknowledgment instead of a note: the disappeared names '
        'exactly as health or inspect shows them.'
    ))] = None,
    ctx: Context | None = None,
) -> AnnotationPacket:
    """Add, edit or withdraw a dated note on a memory whose core claim still
    holds: a scope, an exception or a later confirmation that future readers
    need, leaving the memory's text unchanged.

    Use when the memory is right but incomplete. A recall or inspection alone
    does not justify a note, and one that repeats the record adds nothing.
    Not for a wrong or stale claim: correct owned memory with
    `correct_memory` and imported text at its source; a note must never keep
    a wrong claim alive. Owned `mem_` and imported `imp_` memory take notes; a
    note on `imp_` is local context and never rewrites its source text.
    `corp_` passages take none; change their source.

    Effective use: note a memory you have read whole; inspect one a reply
    showed `shortened` first. A note carries no citations: to point at a
    memory, passage or document, write its id in the note (a mention, never
    evidence); evidence for the claim belongs in the memory's own citations
    (`update_citations`). A memory holds at most four notes; to refine one,
    edit it in place instead of adding another. A note is there or gone: an
    edit overwrites its text and a withdrawal deletes it, and neither keeps
    the earlier text.

    Acknowledge: when health or inspect flags written names that disappeared
    from the scanned files but the memory still holds, such as a dated report
    or a lesson about code that later moved, `acknowledge` those `names` with
    the reason in `content`, after checking the code. The flag then leaves
    every view until the text changes or a name is seen and disappears again.
    Correct a memory whose advice the change made wrong instead. `withdraw`
    with `names` undoes an acknowledgment. It needs no free note slot.

    Arguments: `id` (required): the owned `mem_` or imported `imp_` memory;
    the short form or a unique prefix of at least 8 characters works. `model`
    (required): the model making the change, as your request, session or
    instructions name it, or null when nothing names it. `memory_revision`
    (required): the token of the memory you reviewed. `operation` (default
    `add`): `add`, `edit`, `withdraw` or `acknowledge`. `content` (required
    for `add`, `edit` and `acknowledge`, omitted for `withdraw`): the note or
    the reason, at most 512 characters. `note_id` and `note_revision`
    (required for `edit` and for `withdraw` of a note): the note's handles,
    as inspect's `notes` or your last result show them. `names` (required for
    `acknowledge` and for `withdraw` of an acknowledgment): the flagged names.

    Reading the reply: `outcome` is `annotated`, `edited`, `withdrawn`,
    `acknowledged` or `unchanged` (a note with the same text, or no change),
    with the memory's short `id`, the note's `note_id`, unless withdrawn its
    new `note_revision`, and `active_notes`; an acknowledgment or its
    withdrawal instead counts the memory's names `still_flagged` and leaves
    `memory_revision` unchanged. Notes leave the memory's body,
    lifecycle, tier, classification and ranking unchanged; recall shows a
    bounded preview and inspect every note. An identical retry within an hour
    replays the committed result (`retry.replayed`); an acknowledgment or its
    withdrawal sets the names' state and runs again instead.

    Refusals: an unknown memory (`action_preflight.target_missing`) or a
    `corp_` passage (`action_preflight.invalid_target`): use an owned or
    imported memory id a read tool returned; a passage changes at its source.
    Four notes (`annotation_capacity`): the refusal lists them in `notes`
    with their handles; edit one, or withdraw one before adding. A note
    changed since you read it (`annotation_revision_stale`) or a changed
    memory (`memory_changed`): inspect again and decide again. An unknown
    note (`annotation_unknown`): copy its `note_id` from inspect's `notes`.
    Names the memory neither flags nor acknowledges now (`names_not_missing`)
    or unknown while scan coverage is (`names_unavailable`): the refusal lists
    them in `names`; inspect with include ["names"] again.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.correction import (
        CorrectionError,
        annotate_record,
        edit_annotation,
        is_annotate_denied,
        withdraw_annotation,
    )
    from daecore.memory.records.annotations import AnnotationError

    packet = annotation_packet
    if not id or not isinstance(id, str):
        return _failed(packet, 'invalid_request', "id must be a non-empty string.")
    if operation not in get_args(AnnotationOperation):
        return _failed(packet, 'invalid_request', "operation must be 'add', 'edit', 'withdraw', or 'acknowledge'.")
    if operation != 'withdraw' and (not content or not isinstance(content, str)):
        return _failed(packet, 'invalid_request', "content must be a non-empty annotation.")
    if operation == 'withdraw' and content is not None:
        return _failed(packet, 'invalid_request', "withdraw takes no content.")
    reviewing = operation == 'acknowledge' or (operation == 'withdraw' and names is not None)
    if names is not None and not (isinstance(names, list) and names
                                  and all(isinstance(name, str) and name for name in names)):
        return _failed(packet, 'invalid_request', "names must list flagged names as health or inspect shows them.")
    if operation == 'acknowledge' and names is None:
        return _failed(packet, 'invalid_request', "acknowledge needs the flagged names it covers.")
    if names is not None and operation in {'add', 'edit'}:
        return _failed(packet, 'invalid_request', "names applies only to acknowledge and withdraw.")
    if reviewing and (note_id is not None or note_revision is not None):
        return _failed(packet, 'invalid_request', "an acknowledgment takes names, not a note_id or note_revision.")
    if operation == 'add' and (note_id is not None or note_revision is not None):
        return _failed(packet, 'invalid_request', "add takes no note_id or note_revision; use edit or withdraw.")
    if operation != 'add' and not reviewing and not (
        isinstance(note_id, str) and note_id.strip() and isinstance(note_revision, str) and note_revision.strip()
    ):
        return _failed(packet, 'invalid_request', f"{operation} needs the note's note_id and current note_revision.")

    model, refusal = _admit_model(packet, model)
    if refusal is not None:
        return refusal

    store = get_context().memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.ANNOTATE,
        store=store,
        target_memory_ids=[id],
        content=content,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return _preflight_refusal(packet, prepared)
    target_memory_id = prepared.target_memory_ids[0]
    note_content = prepared.content
    packet = functools.partial(packet, memory_id=target_memory_id)
    target = store.get(target_memory_id)
    if target is None:
        return _failed(packet, 'not_found', f"memory record {target_memory_id!r} not found.")
    if is_annotate_denied(target):
        return _failed(packet, 'source_anchored', (
            f"`{target_memory_id}` is corpus-anchored "
            f"({target.origin.value}) — its content re-syncs from a source "
            "document, so an annotation would be lost on reindex. Cite the "
            "source from a note on owned memory instead."
        ), refused=True)

    agent_runtime, _agent_session = extract_agent_attribution(ctx)
    client = declared_client(agent_runtime)
    expected = {target_memory_id: memory_revision}

    if reviewing:
        return _change_name_reviews(packet, store, target_memory_id, memory_revision=memory_revision, names=names,
                                    reason=note_content, withdraw=operation == 'withdraw', client=client, model=model)
    try:
        if operation == 'add':
            result = annotate_record(store, target_memory_id, content=note_content, runtime=client, model=model,
                                     expected_revisions=expected)
        elif operation == 'edit':
            result = edit_annotation(
                store, target_memory_id, note_id=note_id.strip(), note_revision=note_revision.strip(),
                content=note_content, runtime=client, model=model, expected_revisions=expected,
            )
        else:
            result = withdraw_annotation(store, target_memory_id, note_id=note_id.strip(),
                                         note_revision=note_revision.strip(), expected_revisions=expected)
    except (AnnotationError, MemoryWriteTimeError) as exc:
        return _failed_from(packet, exc, notes=getattr(exc, 'notes', ()))
    except MEMORY_STORE_ACQUISITION_ERRORS:
        raise
    except (CorrectionError, MemoryStoreWriteError, OSError) as e:
        return _failed(packet, 'correction_failed', str(e), refused=False)

    return _finish(packet, outcome=result['outcome'],
                   memory_revision=result['memory_revisions'][target_memory_id],
                   note_id=result['note_id'],
                   note_revision=result['note_revision'],
                   active_notes=result['annotation_count'])
