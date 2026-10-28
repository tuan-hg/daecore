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
    Citations,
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
    """Correct owned memory: replace a wrong or stale claim, retire one, or merge duplicates.

    Use when checked evidence shows a stored claim is wrong or stale, not
    because of its age, low use or a hint alone, and not to revise a draft
    still being discussed. A claim that still holds but needs context takes
    `annotate_memory`. Only owned `mem_` memory: imported `imp_` memory and
    `corp_` passages change at their source.

    `replace` gives one target new text and `retire` removes one from recall.
    `merge` makes two or more memories stating one fact into one, as one
    correction that one `revert_correction` undoes whole. Similar headings or
    neighboring passages are not duplicates, and independent decisions stay
    separate, each correctable on its own; workspace origins may differ. A
    merge must include each target's current replacement. Nothing is erased:
    each target stays retained for inspection and history, linked to its
    replacement.

    Omitted `citations` carry the targets' citations that still resolve, as
    they were made, while the replacement has room (32 per memory);
    `citations_dropped` names the stale ones, any citing a target and any past
    that room. `[]` carries none; a reused replacement keeps its own. Exact
    wording of a retained memory reuses it, with its dated context, as a new
    decision and needs its `replacement_revision`; if it has a current
    replacement, target that (`current_replacement_required` names it). A
    target's notes stay with it: `notes_left` counts them, so fold what still
    holds into `new_content` or add a note.

    Returns `outcome` `replaced`, `retired` or `merged`, `correction_id` (what
    `revert_correction` takes), the `retired` targets and, with a replacement,
    its short `id` and `citations_revision` for update_citations. `referrers`
    shows up to five current citations or mentions of retired targets, with a
    paging route. An identical retry within an hour replays the committed
    result (`retry.replayed`); errors and refusals say whether to retry or
    what to fix.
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
    """Undo a mistaken supersede or merge, restoring what it retired.

    Use for an accidental correction. A genuine later policy change, including
    returning to old wording, needs a new correction. Undo restores every target
    of a merge. A created replacement is removed; a reopened older replacement
    returns to its prior retirement; a reused current replacement stays current.
    Only the selected correction's citations, provenance and attention effects
    are undone. Independent later work and actual delivery history are preserved.

    Later corrections, authored edits, citations or written references that rely
    on a replacement being removed or made noncurrent block undo.
    Read or delivery alone does not. A complete check covers retained memory,
    note history and indexed sources; incomplete or busy evidence refuses with
    `correction_isolation_unavailable` and a repair or retry action. There is no
    expiry time. It cannot undo erasure, remove a note, or undo another undo.

    Returns `outcome` `reverted`, the `restored` targets, `removed_count`, any
    retained replacement returned to its prior retirement, and `citations_removed`.
    Removed instances cannot be inspected or revived by an old backup or transfer.
    Reverting an already reverted correction is refused, except that an identical retry
    within an hour replays the committed result (`retry.replayed`); errors
    and refusals say whether to retry or what to fix.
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


@mcp_tool_guard('annotate_memory')
def annotate_memory(
    id: Annotated[str, Field(description=(
        'The owned `mem_` or imported `imp_` memory the note belongs to; the short form shown or a unique '
        'prefix of at least 8 characters works.'
    ))],
    model: Model,
    memory_revision: MemoryRevision,
    content: Annotated[str | None, Field(description=(
        'The note, at most 512 characters, for add and edit; omit it when withdrawing.'
    ))] = None,
    operation: Annotated[AnnotationOperation, Field(description='`add` (default), `edit` or `withdraw`.')] = 'add',
    annotation_event_id: Annotated[str | None, Field(description=(
        "For edit and withdraw: the note's `annotation_event_id`, as inspect's `notes` or its last result "
        "shows it."
    ))] = None,
    annotation_revision: Annotated[str | None, Field(description=(
        "For edit and withdraw: the note's full `annotation_revision`, as inspect's `notes` or its last "
        "result shows it."
    ))] = None,
    citations: Citations = None,
    ctx: Context | None = None,
) -> AnnotationPacket:
    """Add, edit or withdraw a note on a memory whose core claim still holds.

    Use when future readers need context the memory does not state, such as
    a scope, an exception or a later confirmation, without changing its
    text. A note is its own attributed statement with its own citations. A
    recall or inspection alone does not justify one, and a note that repeats
    the record adds nothing. Correct a wrong or stale owned claim with
    `correct_memory`, or imported text at its source; a note must never
    keep a wrong claim alive.
    Owned `mem_` and imported `imp_` memory take notes; a note on `imp_` is
    local context and never rewrites its source-owned text. `corp_` passages
    take none; change their source.

    Notes leave the memory's body, lifecycle, tier, classification and ranking
    unchanged. Recall shows a bounded preview and inspect every note.
    Additions require fewer than four active notes. At capacity the refusal
    lists them in `notes`, each with its `annotation_event_id` and
    `annotation_revision`: edit one to refine it, or withdraw one before
    adding. Editing uses the same slot; withdrawal frees it.
    Withdrawing removes the note and its citations from the active view;
    every version stays retained in history.

    An edit replaces the note text. Omitted `citations` keeps the
    existing citations only if every `source_quote` still occurs once in the
    edited note; `[]` clears its citations but keeps the note, and a list
    replaces its citation set.

    Returns `outcome` `annotated`, `edited`, `withdrawn` or `unchanged` (an
    identical active note, or no change), the memory's short `id`, the
    note's `annotation_event_id`, unless withdrawn its new
    `annotation_revision`, and `active_notes`, how many notes the memory
    now holds. An identical retry within an hour replays the
    committed result (`retry.replayed`); errors and refusals say whether to
    retry or what to fix.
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
    from daecore.memory.records.citations import CitationError

    packet = annotation_packet
    if not id or not isinstance(id, str):
        return _failed(packet, 'invalid_request', "id must be a non-empty string.")
    if operation not in get_args(AnnotationOperation):
        return _failed(packet, 'invalid_request', "operation must be 'add', 'edit', or 'withdraw'.")
    if operation != 'withdraw' and (not content or not isinstance(content, str)):
        return _failed(packet, 'invalid_request', "content must be a non-empty annotation.")
    if operation == 'withdraw' and (content is not None or citations is not None):
        return _failed(packet, 'invalid_request', "withdraw takes no content or citations.")
    if operation == 'add' and (annotation_event_id is not None or annotation_revision is not None):
        return _failed(packet, 'invalid_request',
                       "add takes no annotation_event_id or annotation_revision; use edit or withdraw.")
    if operation != 'add' and not (
        isinstance(annotation_event_id, str) and annotation_event_id.strip()
        and isinstance(annotation_revision, str) and annotation_revision.strip()
    ):
        return _failed(packet, 'invalid_request',
                       f"{operation} needs the note's annotation_event_id and current annotation_revision.")

    model, refusal = _admit_model(packet, model)
    if refusal is not None:
        return refusal
    # An omitted list on edit carries the note's citations forward; an
    # explicit list, even an empty one, replaces them.
    requested_citations = None
    if citations is not None or operation != 'edit':
        requested_citations, refusal = _admit_citations(packet, citations, name='citations')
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

    agent_runtime, agent_session = extract_agent_attribution(ctx)
    client = declared_client(agent_runtime)
    attribution = dict(runtime=client, session=agent_session, model=model,
                       expected_revisions={target_memory_id: memory_revision})

    try:
        if operation == 'add':
            result = annotate_record(
                store, target_memory_id, content=note_content, citations=requested_citations or (),
                corpus_resolver=corpus_citation_resolver(requested_citations or ()), **attribution,
            )
        elif operation == 'edit':
            result = edit_annotation(
                store, target_memory_id, annotation_event_id=annotation_event_id.strip(),
                annotation_revision=annotation_revision.strip(), content=note_content,
                citations=requested_citations, corpus_resolver=corpus_citation_resolver(requested_citations or ()),
                **attribution,
            )
        else:
            result = withdraw_annotation(
                store, target_memory_id, annotation_event_id=annotation_event_id.strip(),
                annotation_revision=annotation_revision.strip(), **attribution,
            )
    except (AnnotationError, CitationError, MemoryWriteTimeError) as exc:
        return _failed_from(packet, exc, notes=getattr(exc, 'notes', ()))
    except MEMORY_STORE_ACQUISITION_ERRORS:
        raise
    except (CorrectionError, MemoryStoreWriteError, OSError) as e:
        return _failed(packet, 'correction_failed', str(e), refused=False)

    return _finish(packet, outcome=result['outcome'],
                   memory_revision=result['memory_revisions'][target_memory_id],
                   annotation_event_id=result['annotation_event_id'],
                   annotation_revision=result['annotation_revision'],
                   active_notes=result['annotation_count'])
