"""Governed memory correction and annotation MCP tools."""
from __future__ import annotations

import functools
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Annotated, get_args

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore.memory.canonical.errors import (
    CancellationRecoveryPending,
    MemoryStoreWriteError,
    MemoryWriteTimeError,
)
from daecore.memory.correction import CorrectionTargetChangedError
from daecore.memory.correction_dependencies import CorrectionIsolationError
from daecore.memory.records.contracts import CORRECTION_REASON_MAX
from daecore.memory.records.revisions import MemoryRevisionError

# mcp is bound before tools is imported
from daecore.server.attribution import (
    InvalidModelDeclaration,
    declared_client,
    declared_model,
    extract_agent_attribution,
    memory_producer_id,
)
from daecore.server.lifecycle import get_context
from daecore.server.mutations import (
    MEMORY_STORE_ACQUISITION_ERRORS,
    mutation_workspace,
    reviewed_targets,
)
from daecore.server.packets import (
    AnnotationPacket,
    CorrectionPacket,
    PendingToolResult,
    annotation_packet,
    correction_packet,
    exception_outcome,
    failure_text,
)
from daecore.server.tool_inventory import KEEP_NULL
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import (
    AnnotationOperation,
    CarriedCitations,
    Citation,
    Citations,
    MemoryRevision,
    Model,
    ReplacementRevision,
)
from daecore.server.tools._evidence import (
    corpus_citation_resolver,
    judge_document_citations,
)
from daecore.time_utils import utc_now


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


def _check_replacement(factory, store, *, citations, source, reason_citations, reason,
                     retired=frozenset()):
    """Check time and requested citations before a replacement is minted.

    The commit resolves them again under its lock; this cheap pass keeps an
    unusable citation from minting a hidden winner first. ``source`` is the
    prospective body when there is one, and ``retired`` names the records
    this correction is about to retire: they still read current here, so the
    commit's rule is applied to them now rather than after the mint.
    """
    from daecore.memory.citation_resolution import (
        resolve_citation_entries,
        resolve_reason_citation_entries,
    )
    from daecore.memory.records.citations import CitationError, refuse_retired_targets
    try:
        with store._locked():
            now = utc_now()
            store.backend.require_write_time((*retired, source.id), now)
        resolver = corpus_citation_resolver((*citations, *reason_citations))
        if citations:
            refuse_retired_targets(resolve_citation_entries(
                citations, source_record=source, store=store,
                corpus_resolver=resolver, now=now,
            ), frozenset(retired))
        if reason_citations:
            resolve_reason_citation_entries(
                reason_citations, correction_id='0' * 32, reason=reason, store=store,
                corpus_resolver=resolver, now=now,
            )
    except (CitationError, MemoryWriteTimeError) as exc:
        return _failed_from(factory, exc)
    return None


def _prepare_replacement(store, content, prospective_winner, targets, *, runtime, client, model, session,
                         workspace_id, now):
    """Retain an existing winner's preimage; stage only a genuinely new body.

    The correction writer owns every change to a retained winner. Calling ordinary
    remember first would change its provenance and lifecycle before the snapshot.
    The invocation's absence precondition still refuses a concurrent exact insert.
    """
    from daecore.memory.correction import build_author_entry
    from daecore.memory.records.authorship import AUTHORS_CAP, AUTHORS_KEY, author_chain
    from daecore.memory.records.remember import RememberDisposition

    if prospective_winner is not None:
        return prospective_winner, False
    remembered = store.remember(
        content, producer_id=memory_producer_id(runtime), client=client, model=model, session=session,
        linked_memory_ids=[target.id for target in targets],
        metadata={AUTHORS_KEY: [*author_chain(targets[0]), build_author_entry(
            runtime=client, session=session, model=model, action='authored', now=now,
        )][-AUTHORS_CAP:]},
        _pending_winner_for=targets[0].id, workspace_id=workspace_id,
    )
    return remembered.record, remembered.disposition is RememberDisposition.CREATED


@mcp_tool_guard('supersede_memory')
def supersede_memory(
    id: Annotated[str, Field(description=(
        'The current owned `mem_` memory to correct; the short form shown or a unique prefix of at least 8 '
        'characters works.'
    ))],
    correction_reason: Annotated[str, Field(description=(
        f'Why, in at most {CORRECTION_REASON_MAX} characters after trimming outer whitespace: '
        'what is wrong and, ideally, what is true. Longer reasons are refused, never shortened.'
    ))],
    model: Model,
    memory_revision: MemoryRevision,
    replacement_revision: ReplacementRevision = None,
    new_content: Annotated[str | None, Field(description=(
        'The corrected body. Give it to replace the memory; leave it null to retire a claim that is simply '
        'wrong.'
    ), json_schema_extra=KEEP_NULL)] = None,
    citations: CarriedCitations = None,
    reason_citations: Annotated[Sequence[Citation], Field(description=(
        'Evidence for the correction reason itself, in the same shape as `citations`; a `source_quote` must '
        'occur once in the reason. Kept on the correction, never on the new body.'
    ))] = (),
    ctx: Context | None = None,
) -> CorrectionPacket:
    """Correct an owned memory whose core claim is wrong or stale, by retiring or replacing it.

    Use when checked evidence shows a stored claim is wrong, not because of
    its age, low use or a hint alone, and not to revise a draft still being
    discussed. For a claim that is still right but needs context use
    `annotate_memory`; for several owned memories stating one fact use
    `merge_memories`. Only owned `mem_` memory: imported `imp_` memory and
    `corp_` passages change at their source.

    Leave `new_content` null to retire the memory from recall; give it to author a
    corrected record that replaces the target and carries on its authorship.
    Null `citations` carry the target's citations that still resolve, as they
    were made, so one whose source has changed still reads `modified`; a
    source quote the new text does not hold exactly once is let go. The reply lists
    `citations_carried`, and in `citations_dropped` the stale ones, any citing the
    replacement and any past its room. `[]`
    carries none; an existing memory reused as the replacement keeps its own.
    Nothing is erased: the target stays retained for inspection
    and history. Every correction is audited with a correction id.
    Returning to exactly an older memory's wording reuses its ID and dated
    context, recording a new decision. If it has a current replacement, target
    that replacement; `current_replacement_required` identifies it otherwise.
    The target's notes stay with it and never move to a replacement:
    `notes_left` counts them, so fold what still holds into
    `new_content` or add it as a note.

    Returns `outcome` `retired` or `replaced`, `correction_id` (the id
    `revert_correction` needs to undo it), `retired` (the target) and, when
    replaced, the new memory's short `id` and its `citations_revision` for
    update_citations. `referrers` shows up to five current citations or mentions
    of retired targets, with a paging route; a mention alone flags no support.
    An identical retry within an hour
    replays the committed result (`retry.replayed`); errors and refusals say
    whether to retry or what to fix.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.correction import (
        CorrectionError,
        is_source_anchored,
        supersede_record,
    )
    from daecore.memory.records.citations import CitationError

    packet = functools.partial(correction_packet, 'supersede_memory')
    if not id or not isinstance(id, str):
        return _failed(packet, 'invalid_request', "id must be a non-empty string.")
    if not correction_reason or not isinstance(correction_reason, str):
        return _failed(packet, 'invalid_request',
                       "correction_reason must be a non-empty string explaining the correction.")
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
    if citations and not (isinstance(new_content, str) and new_content.strip()):
        return _failed(packet, 'invalid_request',
                       'citations need new_content; a retire has no replacement body to cite from.')

    store = get_context().memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.SUPERSEDE,
        store=store,
        target_memory_ids=[id],
        content=new_content,
        correction_reason=correction_reason,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return _preflight_refusal(packet, prepared)
    target_memory_id = prepared.target_memory_ids[0]
    new_content = prepared.content
    assert prepared.correction_reason is not None
    correction_reason = prepared.correction_reason
    target = store.get(target_memory_id)
    if target is None:
        return _failed(packet, 'not_found', f"memory record {target_memory_id!r} not found.")
    if is_source_anchored(target):
        # Surface the redirect cleanly here too (the core also refuses) so the
        # agent gets the actionable "edit the source" guidance, not a raw error.
        return _failed(packet, 'source_anchored', (
            f"`{target_memory_id}` is source-anchored "
            f"({target.origin.value}). Its content re-syncs from the source "
            "document, so a supersede would be undone by the next reindex — edit "
            "the source document instead."
        ), refused=True)
    if not target.is_current:
        # Already retired — refuse BEFORE minting any replacement. Otherwise
        # `remember(new_content)` persists an active replacement that the failing
        # supersede never retires the target for, leaving both recallable. The core
        # re-checks under the commit lock; this is the cheap pre-mint guard for the
        # deterministic case.
        return _failed(packet, 'already_retired',
                       f"`{target_memory_id}` is already retired; nothing to supersede.")

    agent_runtime, agent_session = extract_agent_attribution(ctx)
    client = declared_client(agent_runtime)
    now = utc_now()

    winner = None
    winner_created = False
    expected = None
    if new_content is not None and new_content.strip():
        # Mirror remember's content-addressed id to detect (a) new_content identical
        # to the target and (b) fresh mint vs collapse onto an existing record.
        # winner_created binds ownership, so it must be true ONLY for a
        # genuinely new record — never a collapse, or revert would remove a bystander.
        # Mirror remember's exact-content validation and identity before minting
        # the pending winner. Both paths share one global safety ceiling.
        from daecore.memory.records.contracts import memory_id
        from daecore.memory.records.schema import validate_memory_content

        try:
            accepted_content = validate_memory_content(new_content)
        except ValueError as exc:
            return _failed(packet, 'invalid_content', str(exc))
        prospective_id = memory_id(accepted_content)
        if prospective_id == target.id:
            return _failed(packet, 'identical_content', (
                "new_content is identical to the target memory. Change it, "
                "or leave new_content null to retire the memory instead."
            ))
        source = SimpleNamespace(id=prospective_id, content=accepted_content, incarnation_id='0' * 64)
        refusal = _check_replacement(
            packet, store, citations=citations, source=source,
            reason_citations=reason_citations, reason=correction_reason,
            retired=frozenset({target.id}),
        )
        if refusal is not None:
            return refusal
        prospective_winner = store.get(prospective_id)
        expected = reviewed_targets(store, [target.id], {target.id: memory_revision},
                                    replacement_id=prospective_id, replacement_revision=replacement_revision)
        try:
            winner, winner_created = _prepare_replacement(
                store, accepted_content, prospective_winner, [target], runtime=agent_runtime,
                client=client, model=model, session=agent_session, workspace_id=mutation_workspace(ctx), now=now,
            )
        except (MemoryWriteTimeError, CorrectionTargetChangedError) as exc:
            return _failed_from(packet, exc)
        except (MemoryRevisionError, *MEMORY_STORE_ACQUISITION_ERRORS):
            raise
        except (MemoryStoreWriteError, OSError, ValueError) as exc:
            return _failed(packet, 'correction_failed', str(exc), refused=False)

    if expected is None:
        expected = reviewed_targets(store, [target.id], {target.id: memory_revision},
                                    replacement_revision=replacement_revision)
    try:
        result = supersede_record(
            store,
            target_memory_id,
            expected_revisions=expected,
            reason=correction_reason,
            winner=winner,
            winner_created=winner_created,
            activate_winner=winner is not None,
            runtime=client,
            session=agent_session,
            model=model,
            producer_id=memory_producer_id(agent_runtime),
            workspace_id=mutation_workspace(ctx),
            citations=citations,
            reason_citations=reason_citations,
            corpus_resolver=corpus_citation_resolver((*citations, *reason_citations)),
            carry_citations=carry,
            judge_documents=judge_document_citations,
        )
    except (CitationError, MemoryWriteTimeError, CorrectionTargetChangedError, CorrectionIsolationError) as exc:
        return _failed_from(packet, exc)
    except MEMORY_STORE_ACQUISITION_ERRORS:
        raise
    except (CorrectionError, MemoryStoreWriteError, OSError) as e:
        # The invocation transaction rolls the minted replacement back with the rest, so a
        # failed supersession leaves nothing behind. The pre-mint guard above already
        # rejects the common already-retired-target case before any mint happens.
        return _failed(packet, 'correction_failed', str(e), refused=False)

    return _finish(packet,
                   outcome='replaced' if result['mode'] == 'replace' else 'retired',
                   correction_id=result['correction_id'], target_ids=[result['target_id']],
                   memory_id=result.get('winner_id'), notes_left=result['notes_left'],
                   memory_revisions=result['memory_revisions'],
                   citations_revision=_citations_revision(store, result.get('winner_id')), carried=_carried(result))


@mcp_tool_guard('merge_memories')
def merge_memories(
    ids: Annotated[list[str], Field(description=(
        'Two or more distinct current owned `mem_` memories (short forms or unique prefixes of at least 8 '
        'characters). Workspace origins remain attribution and may differ.'
    ))],
    new_content: Annotated[str, Field(description=(
        'The one consolidated body that replaces them all; exact retained wording reuses that memory.'
    ))],
    correction_reason: Annotated[str, Field(description=(
        f'Why, in at most {CORRECTION_REASON_MAX} characters after trimming outer whitespace: '
        'what is being consolidated, into what. Longer reasons are refused, never shortened.'
    ))],
    model: Model,
    memory_revisions: Annotated[dict[str, str], Field(description=(
        'Exactly one reviewed memory_revision for each target, keyed by its memory id. '
        'Full ids and unambiguous short forms work; missing or additional targets refuse the change.'
    ))],
    replacement_revision: ReplacementRevision = None,
    citations: CarriedCitations = None,
    reason_citations: Annotated[list[Citation] | None, Field(description=(
        'Evidence for the correction reason itself, in the same shape as `citations`; kept on the correction, '
        'never on the new body.'
    ))] = None,
    ctx: Context | None = None,
) -> CorrectionPacket:
    """Consolidate owned memories that state one fact into a single corrected record.

    Use when two or more owned memories are duplicates or fragments of the
    same durable fact, after checking that they really say the same thing:
    similar headings or neighboring passages do not make duplicates. Keep
    independent decisions separate so each stays correctable on its own. Use
    this rather than several `supersede_memory` calls: a merge is one
    correction with one id, so one `revert_correction` undoes it whole and no
    half-merged state can remain. Only owned `mem_` memory.
    Targets may have different workspace origins; those remain attribution.
    Exact older wording reopens the retained memory with its original context.
    Its effective current replacement must be included among the targets.

    Every target is retired from recall, retained on disk and linked to the
    replacement. Null `citations` carry the union of the targets' citations
    that still resolve, as they were made, while the replacement has room (32
    per memory), as `citations_carried`; `citations_dropped` names the stale
    ones, those citing a target and any past that room. `[]` carries none,
    and a memory reused as the replacement keeps its own. Nothing
    is erased, and each target's retirement is audited under the shared
    correction id. Each target keeps its notes, which never move to the
    replacement: `notes_left` counts them per target, so fold what still
    holds into `new_content` or add it as a note.

    Returns `outcome` `merged`, `correction_id` (what `revert_correction`
    needs), the replacement's short `id` and `citations_revision`, and the
    `retired` targets. `referrers` shows up to five current citations or mentions
    of those targets, with a paging route. An
    identical retry within an hour replays the committed result
    (`retry.replayed`); errors and refusals say whether to retry or what to
    fix.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.correction import (
        CorrectionError,
        is_source_anchored,
        merge_records,
    )
    from daecore.memory.records.citations import CitationError

    packet = functools.partial(correction_packet, 'merge_memories')
    if not isinstance(ids, list) or not all(isinstance(t, str) and t for t in ids):
        return _failed(packet, 'invalid_request', "ids must be a non-empty list of memory id strings.")
    # Dedup but preserve the user's intent; merge requires ≥2 DISTINCT targets.
    distinct = sorted(dict.fromkeys(ids))
    if len(distinct) < 2:
        return _failed(packet, 'invalid_request',
                       "merge requires at least 2 distinct ids (use supersede_memory for one).")
    if not new_content or not isinstance(new_content, str) or not new_content.strip():
        return _failed(packet, 'invalid_request', (
            "new_content is required for a merge — a merge always authors a "
            "single consolidated memory."
        ))
    if not correction_reason or not isinstance(correction_reason, str):
        return _failed(packet, 'invalid_request',
                       "correction_reason must be a non-empty string explaining the merge.")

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

    store = get_context().memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.MERGE,
        store=store,
        target_memory_ids=distinct,
        content=new_content,
        correction_reason=correction_reason,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return _preflight_refusal(packet, prepared)
    distinct = list(prepared.target_memory_ids)
    assert prepared.content is not None
    new_content = prepared.content
    assert prepared.correction_reason is not None
    correction_reason = prepared.correction_reason

    # Pre-mint validation of EVERY target (cheap deterministic guards before any
    # mint): exists, owned, and not already retired. The core
    # re-checks under the commit lock; this rejects the common refusals before a
    # replacement is minted, so a refused merge never leaves an orphan replacement.
    targets = []
    for tid in distinct:
        t = store.get(tid)
        if t is None:
            return _failed(packet, 'not_found', f"memory record {tid!r} not found.")
        if is_source_anchored(t):
            return _failed(packet, 'source_anchored', (
                f"`{tid}` is source-anchored ({t.origin.value}). Its "
                "content re-syncs from the source document, so a merge would be undone "
                "by the next reindex — edit the source document instead."
            ), refused=True)
        if not t.is_current:
            return _failed(packet, 'already_retired', (
                f"`{tid}` is already retired; "
                "cannot merge a retired memory."
            ))
        targets.append(t)

    agent_runtime, agent_session = extract_agent_attribution(ctx)
    client = declared_client(agent_runtime)
    now = utc_now()

    # Mirror supersede_memory's content-addressed id derivation to detect (a)
    # new_content collapsing onto one of the targets and (b) fresh mint vs collapse
    # onto a pre-existing record. winner_created binds replacement ownership,
    # so it must be true ONLY for a genuinely new record — never a collapse, or a
    # revert would remove a bystander. Both paths share the exact-content
    # validation and identity contract.
    from daecore.memory.records.contracts import memory_id
    from daecore.memory.records.schema import validate_memory_content

    try:
        accepted_content = validate_memory_content(new_content)
    except ValueError as exc:
        return _failed(packet, 'invalid_content', str(exc))
    prospective_id = memory_id(accepted_content)
    if prospective_id in set(distinct):
        return _failed(packet, 'identical_content', (
            "new_content is identical to one of the merge targets. Change it "
            "so the consolidated memory is distinct from every target."
        ))
    source = SimpleNamespace(id=prospective_id, content=accepted_content, incarnation_id='0' * 64)
    refusal = _check_replacement(
        packet, store, citations=citations, source=source,
        reason_citations=reason_citations, reason=correction_reason,
        retired=frozenset(distinct),
    )
    if refusal is not None:
        return refusal
    prospective_winner = store.get(prospective_id)
    expected = reviewed_targets(store, distinct, memory_revisions,
                                replacement_id=prospective_id, replacement_revision=replacement_revision)
    try:
        winner, winner_created = _prepare_replacement(
            store, accepted_content, prospective_winner, targets, runtime=agent_runtime,
            client=client, model=model, session=agent_session, workspace_id=mutation_workspace(ctx), now=now,
        )
    except (MemoryWriteTimeError, CorrectionTargetChangedError) as exc:
        return _failed_from(packet, exc)
    except (MemoryRevisionError, *MEMORY_STORE_ACQUISITION_ERRORS):
        raise
    except (MemoryStoreWriteError, OSError, ValueError) as exc:
        return _failed(packet, 'correction_failed', str(exc), refused=False)

    try:
        result = merge_records(
            store,
            distinct,
            expected_revisions=expected,
            reason=correction_reason,
            winner=winner,
            winner_created=winner_created,
            activate_winner=True,
            runtime=client,
            session=agent_session,
            model=model,
            producer_id=memory_producer_id(agent_runtime),
            workspace_id=mutation_workspace(ctx),
            citations=citations,
            reason_citations=reason_citations,
            corpus_resolver=corpus_citation_resolver((*citations, *reason_citations)),
            carry_citations=carry,
            judge_documents=judge_document_citations,
        )
    except (CitationError, MemoryWriteTimeError, CorrectionTargetChangedError, CorrectionIsolationError) as exc:
        return _failed_from(packet, exc)
    except MEMORY_STORE_ACQUISITION_ERRORS:
        raise
    except (CorrectionError, MemoryStoreWriteError, OSError) as e:
        # The invocation transaction rolls the minted winner back with the rest, so a
        # failed merge leaves nothing behind. The pre-mint guards above already reject
        # the common refusals.
        return _failed(packet, 'correction_failed', str(e), refused=False)

    return _finish(packet, outcome='merged', correction_id=result['correction_id'],
                   target_ids=list(result['target_ids']), memory_id=result['winner_id'],
                   notes_left=result['notes_left'],
                   memory_revisions=result['memory_revisions'],
                   citations_revision=_citations_revision(store, result['winner_id']), carried=_carried(result))


@mcp_tool_guard('revert_correction')
def revert_correction(
    correction_id: Annotated[str, Field(description=(
        'The `corr_` id supersede_memory or merge_memories returned (short form or unique prefix of at least 8 '
        "characters), not a memory id; a memory id is refused with the correction that last changed it. If the "
        "result was lost, inspect a target's retained history for it."
    ))],
    model: Model,
    ctx: Context | None = None,
) -> CorrectionPacket:
    """Undo a mistaken supersede or merge, restoring what it retired.

    Use for an accidental correction. A genuine later policy change, including
    returning to old wording, needs a new supersede. Undo restores every target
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
    `supersede_memory`, or imported text at its source; a note must never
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
