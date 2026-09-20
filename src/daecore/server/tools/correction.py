"""MCP tools for correction, consolidation, additive notes, and reversal.

Supersession-as-Correction (SAC) — the agent-facing, per-record hard-correction
surface. Correction and the user's terminal `daecore forget` command are the
only two ways a memory leaves recall; only the latter erases content, and it
is permanent, delayed, and never exposed as an MCP tool. These tools replace
the soft confidence-nudge of `resolve_conflict`: instead of leaving a wrong
record live with lowered confidence, the agent retires or replaces it outright
(losslessly, reversibly).

Writes commit synchronously through `MemoryStore`. The tool decorators register
these handlers on the MCP instance created in daecore.server.__init__.
"""
from __future__ import annotations

import functools
from types import SimpleNamespace

from mcp.server.mcpserver import Context

from daecore.memory.access_lock import StoreAccessBusyError
from daecore.memory.backend_errors import MemoryStoreWriteError, MemoryWriteTimeError
from daecore.server.application import mcp

# mcp is bound before tools is imported
from daecore.server.attribution import (
    InvalidModelDeclaration,
    declared_client,
    declared_model,
    extract_agent_attribution,
    memory_producer_id,
)
from daecore.server.lifecycle import get_context
from daecore.server.packets import (
    AnnotationPacket,
    CorrectionPacket,
    PendingToolResult,
    annotation_packet,
    correction_packet,
)
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._evidence import (
    corpus_citation_resolver,
)
from daecore.time_utils import utc_now


def _finish(factory, *, outcome: str, code: str | None = None,
            error: str | None = None, retryable: bool = False, **fields):
    """One correction package; ``isError`` when ``code`` is set."""
    return PendingToolResult(factory(outcome=outcome, ok=code is None, code=code, error=error, retryable=retryable,
                                     duration_ms=0, **fields))


def _failed(factory, code: str, message: str, *, refused: bool = False, **fields):
    """A validation error or an authority refusal, with its text unchanged."""
    return _finish(factory,
                   outcome='refused' if refused else 'error', code=code, error=message, **fields)


def _preflight_refusal(factory, refusal, **fields):
    return _finish(factory, outcome='refused', code=refusal.code,
                   error=refusal.message, **fields)


def _admit_model(factory, model):
    """Admit the declared model before any side effect; a bad value refuses."""
    try:
        return declared_model(model), None
    except InvalidModelDeclaration as exc:
        return None, _failed(factory, 'invalid_model', str(exc), refused=True)


def _admit_citations(factory, raw, *, name: str):
    """Normalize one citation list before any side effect; a bad value refuses."""
    from daecore.memory.citations import CitationError, normalize_citation_inputs

    try:
        return normalize_citation_inputs(raw), None
    except CitationError as exc:
        return None, _failed(factory, exc.code, f'{name}: {exc}', refused=True)


def _check_replacement(factory, store, *, citations, source, reason_citations, reason,
                     retired=frozenset()):
    """Check time and requested citations before a replacement is minted.

    The commit resolves them again under its lock; this cheap pass keeps an
    unusable citation from minting a hidden winner first. ``source`` is the
    prospective body when there is one, and ``retired`` names the records
    this correction is about to retire: they still read current here, so the
    commit's rule is applied to them now rather than after the mint.
    """
    from daecore.memory.citations import (
        CitationError,
        refuse_retired_targets,
        resolve_citation_entries,
        resolve_reason_citation_entries,
    )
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
        return _failed(factory, exc.code, str(exc), refused=not exc.retryable, retryable=exc.retryable)
    return None


@mcp.tool(structured_output=False)
@mcp_tool_guard('supersede_memory')
def supersede_memory(
    target_memory_id: str,
    correction_reason: str,
    model: str | None,
    new_content: str | None = None,
    citations: list[dict] | None = None,
    reason_citations: list[dict] | None = None,
    ctx: Context | None = None,
) -> CorrectionPacket:
    """Correct a wrong, stale, or refuted memory by retiring or replacing it.

    **Intent it answers:** "a recalled memory was checked against current
    reality, and it is wrong — fix it." Use verified evidence, not age, lack of
    usage, or a hint alone. For a still-correct claim needing added context use
    `annotate_memory`; for several duplicate owned memories use `merge_memories`.
    The target is retired from default recall and retained for inspection and
    correction history. `revert_correction` can undo a mistaken correction.

    **Two shapes:**
      - **retire** — omit `new_content`: the memory is simply wrong and should
        stop surfacing.
      - **replace** — pass `new_content`: a corrected record is authored
        (inheriting the target's authorship lineage) and the target is
        superseded in its favour.

    **Owned-memory only.** The target must be a current ``mem_`` reference.
    Imported ``imp_`` memory and corpus ``corp_`` evidence remain source-owned;
    change their source instead of superseding them here.

    **Trust model — supersede, don't delete.** The target's validity interval
    closes (hiding it from default recall) but it is never erased; only the
    user's terminal `daecore forget` command removes content, permanently and
    after a fixed delay. Every correction is audited (authorship chain + a
    `superseded` event carrying the correction id). Correction does not erase
    content; terminal erasure is a separate user-directed action.

    Args:
        target_memory_id: id of the memory to correct (e.g. `mem_abc123…`),
            as returned by `recall`.
        correction_reason: short (≤256 char) human-readable why — what is wrong
            and, ideally, what the truth is. Required.
        new_content: optional corrected memory body. Present → replace; absent →
            pure retire.
        citations: optional evidence the corrected body rests on, in the
            same shape as `remember`; requires `new_content`. The replacement
            starts with exactly these citations, inheriting none.
        reason_citations: optional evidence for the correction reason itself,
            same shape; a `source_quote` must occur once in the reason. They
            are recorded on the correction event, never on the new body.
            Cite only evidence a read tool returned; do not invent ids.
        model: the exact name of the model making this change, as the caller
            knows it, or null when unknown. Required; omission is an error.
            Declared provenance only, never verified or guessed.

    Returns: a confirmation with the correction id (needed to revert), the
    mode (retire/replace), and the replacement id when one was authored.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.citations import CitationError
    from daecore.memory.correction import (
        AUTHORS_KEY,
        CorrectionError,
        author_chain,
        build_author_entry,
        is_source_anchored,
        supersede_record,
    )

    packet = functools.partial(correction_packet, 'supersede_memory')
    if not target_memory_id or not isinstance(target_memory_id, str):
        return _failed(packet, 'invalid_request', "target_memory_id must be a non-empty string.")
    if not correction_reason or not isinstance(correction_reason, str):
        return _failed(packet, 'invalid_request',
                       "correction_reason must be a non-empty string explaining the correction.")
    packet = functools.partial(packet, target_ids=[target_memory_id])
    model, refusal = _admit_model(packet, model)
    if refusal is not None:
        return refusal
    citations, refusal = _admit_citations(packet, citations, name='citations')
    if refusal is not None:
        return refusal
    reason_citations, refusal = _admit_citations(packet, reason_citations, name='reason_citations')
    if refusal is not None:
        return refusal
    if citations and not (isinstance(new_content, str) and new_content.strip()):
        return _failed(packet, 'invalid_request',
                       'citations need new_content; a retire has no replacement body to cite from.')

    store = get_context().memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.SUPERSEDE,
        store=store,
        target_memory_ids=[target_memory_id],
        content=new_content,
        correction_reason=correction_reason,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return _preflight_refusal(packet, prepared)
    target_memory_id = prepared.target_memory_ids[0]
    new_content = prepared.content
    assert prepared.correction_reason is not None
    correction_reason = prepared.correction_reason
    packet = functools.partial(packet, target_ids=[target_memory_id])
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
    if new_content is not None and new_content.strip():
        # Mirror remember's content-addressed id to detect (a) new_content identical
        # to the target and (b) fresh mint vs collapse onto an existing record.
        # winner_created drives the cycle-back marker, so it must be true ONLY for a
        # genuinely new record — never a collapse, or revert would retire a bystander.
        # Mirror remember's exact-content validation and identity before minting
        # the pending winner. Both paths share one global safety ceiling.
        from daecore.memory.schema import memory_id, validate_memory_content

        try:
            accepted_content = validate_memory_content(new_content)
        except ValueError as exc:
            return _failed(packet, 'invalid_content', str(exc))
        prospective_id = memory_id(accepted_content)
        if prospective_id == target.id:
            return _failed(packet, 'identical_content', (
                "new_content is identical to the target memory. Change it, "
                "or omit new_content to retire the memory instead."
            ))
        refusal = _check_replacement(
            packet, store, citations=citations,
            source=SimpleNamespace(id=prospective_id, content=accepted_content, incarnation_id='0' * 64),
            reason_citations=reason_citations, reason=correction_reason,
            retired=frozenset({target.id}),
        )
        if refusal is not None:
            return refusal
        prospective_winner = store.get(prospective_id)
        if (
            prospective_winner is not None
            and not prospective_winner.is_current
            # ...unless it is THIS correction's own hidden pending winner from an
            # interrupted attempt (fence == target): that record is meant to be
            # re-found and activated by the retry, not refused.
            and prospective_winner.pending_winner_for != target_memory_id
        ):
            # new_content content-addresses onto an already-retired record. remember
            # would reinforce-and-return it WITHOUT activating it (activate() blocks
            # terminal states) and WITHOUT the pending marker (reinforce ignores it),
            # so the supersede would point the target at a hidden winner — both vanish
            # from recall. Refuse rather than silently hide the corrected content.
            if prospective_winner.pending_winner_for is not None:
                return _failed(packet, 'pending_correction_collision', (
                    f"new_content matches unfinished replacement `{prospective_id}` for another correction; "
                    "finish that correction or use different content."
                ))
            return _failed(packet, 'retired_collision', (
                f"new_content matches an existing retired memory `{prospective_id}`; "
                f"superseding `{target_memory_id}` "
                "onto a retired record would hide both. Revert that record's correction "
                "first, or use different content."
            ))
        replacement_meta = {
            AUTHORS_KEY: [
                *author_chain(target),
                build_author_entry(
                    runtime=client, session=agent_session, model=model,
                    action='authored', now=now,
                ),
            ],
        }
        # Mint the replacement fenced by `pending_winner_for` so a
        # crash between this commit and the supersession below leaves it OUT of
        # recall — the original stays the only visible record (the benign
        # pre-correction state), never both. The fence names the target, so an
        # uncommitted mint is never mistaken for a deliberate retire. The
        # supersession commit (activate_winner) clears it in the SAME write that hides the
        # target, so recall never sees the pair. A content-addressed retry re-finds
        # this hidden record (exact-dup) and completes; because no replacement can
        # ever surface before the target is hidden, the failure path below needs no
        # orphan compensation.
        from daecore.memory.remember import RememberDisposition

        try:
            remembered = store.remember(
                new_content,
                producer_id=memory_producer_id(agent_runtime),
                client=client,
                model=model,
                session=agent_session,
                linked_memory_ids=[target.id],
                metadata=replacement_meta,
                _pending_winner_for=target_memory_id,
                workspace_id=target.workspace_id,
            )
        except MemoryWriteTimeError as exc:
            return _failed(packet, exc.code, str(exc), refused=True)
        except (MemoryStoreWriteError, StoreAccessBusyError, OSError, ValueError) as exc:
            return _failed(packet, 'correction_failed', str(exc),
                           retryable=isinstance(exc, StoreAccessBusyError))
        winner = remembered.record
        # The canonical writer decides creation under its lock. A pre-lock get
        # cannot distinguish a fresh mint from a concurrent exact insert.
        winner_created = (
            remembered.disposition is RememberDisposition.CREATED
            and winner.id == prospective_id
        )

    try:
        result = supersede_record(
            store,
            target_memory_id,
            reason=correction_reason,
            winner=winner,
            winner_created=winner_created,
            activate_winner=winner is not None,
            runtime=client,
            session=agent_session,
            model=model,
            citations=citations,
            reason_citations=reason_citations,
            corpus_resolver=corpus_citation_resolver((*citations, *reason_citations)),
        )
    except (CitationError, MemoryWriteTimeError) as exc:
        return _failed(packet, exc.code, str(exc), refused=not exc.retryable, retryable=exc.retryable)
    except (CorrectionError, MemoryStoreWriteError, StoreAccessBusyError, OSError) as e:
        # The replacement was minted behind a pending-winner fence, so a refused or
        # failed supersession leaves it out of recall — benign, never "both
        # visible". A content-addressed retry re-finds it (exact-dup), and the
        # supersession commit activates it; nothing surfaces both records, so there
        # is no orphan to compensate. The pre-mint guard above already rejects the
        # common already-retired-target case before any mint happens.
        return _failed(packet, 'correction_failed', str(e),
                       retryable=isinstance(e, StoreAccessBusyError))

    # SQLCipher commits the canonical correction and its reference-only
    # projection obligations atomically. Projection is derived and retryable.
    wakeup_deferred = (get_context().notify_projection() is False)

    from daecore.server.notices import tool_notices

    return _finish(packet,
                   outcome='replaced' if result['mode'] == 'replace' else 'retired',
                   correction_id=result['correction_id'], target_ids=[result['target_id']],
                   memory_id=result.get('winner_id'),
                   notices=tool_notices(['projection_wakeup_deferred'] if wakeup_deferred else []))


@mcp.tool(structured_output=False)
@mcp_tool_guard('merge_memories')
def merge_memories(
    target_memory_ids: list[str],
    new_content: str,
    correction_reason: str,
    model: str | None,
    citations: list[dict] | None = None,
    reason_citations: list[dict] | None = None,
    ctx: Context | None = None,
) -> CorrectionPacket:
    """Consolidate several memories into one — supersede ≥2 memories in favour of a
    single corrected record, as one atomic, reversible correction.

    **Intent it answers:** "these N memories are duplicates / fragments of one fact
    — collapse them into a single consolidated memory." The N→1 sibling of
    `supersede_memory`. Every target is retired from recall (lossless, preserved on
    disk) and replaced by one new `new_content` record that records all of them as
    merged.

    **Use this instead of calling `supersede_memory` N times.** A merge is ONE
    correction with ONE id, so a single `revert_correction` undoes the whole
    consolidation and brings every merged memory back. N separate supersedes would
    need N separate reverts and could leave a torn half-merged state.

    Merge only after checking that the targets describe the same durable fact.
    Similar headings or adjacent chunks alone do not establish duplicates.
    Keep independent decisions separate so they remain independently correctable.

    **Owned-memory only.** Every target must be a current ``mem_`` reference.
    Imported ``imp_`` memory and corpus ``corp_`` evidence remain source-owned;
    change their source instead of merging them here.

    **Trust model — supersede, don't delete.** Each target's validity interval
    closes but its row is never erased; the merge
    is audited (one `superseded` event per target, all sharing the correction id)
    and can be undone through `revert_correction` while retained.

    Args:
        target_memory_ids: ≥2 distinct memory ids to consolidate (e.g.
            `[mem_abc…, mem_def…]`), as returned by the read tools. Attributed
            targets must share one workspace; unattributed targets may join that group.
        new_content: the consolidated memory body. Required — a merge always
            authors a replacement (there is no retire-only merge).
        correction_reason: short (≤256 char) why — what is being consolidated and
            into what. Required.
        citations: optional evidence the consolidated body rests on, in the
            same shape as `remember`. The winner starts with exactly these
            citations, inheriting none from the merged memories.
        reason_citations: optional evidence for the correction reason itself,
            same shape; recorded on the correction events, never on the body.
            Omit when no such evidence was returned by a read tool.
        model: the exact name of the model making this change, as the caller
            knows it, or null when unknown. Required; omission is an error.
            Declared provenance only, never verified or guessed.

    Returns: a confirmation with the correction id (needed to revert), the new
    consolidated memory id, and the merged target ids.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.citations import CitationError
    from daecore.memory.correction import (
        AUTHORS_KEY,
        CorrectionError,
        author_chain,
        build_author_entry,
        is_source_anchored,
        merge_records,
    )

    packet = functools.partial(correction_packet, 'merge_memories')
    if not isinstance(target_memory_ids, list) or not all(
        isinstance(t, str) and t for t in target_memory_ids
    ):
        return _failed(packet, 'invalid_request',
                       "target_memory_ids must be a non-empty list of memory id strings.")
    # Dedup but preserve the user's intent; merge requires ≥2 DISTINCT targets.
    distinct = sorted(dict.fromkeys(target_memory_ids))
    packet = functools.partial(packet, target_ids=distinct)
    if len(distinct) < 2:
        return _failed(packet, 'invalid_request',
                       "merge requires at least 2 distinct target_memory_ids (use supersede_memory for one).")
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
    citations, refusal = _admit_citations(packet, citations, name='citations')
    if refusal is not None:
        return refusal
    reason_citations, refusal = _admit_citations(packet, reason_citations, name='reason_citations')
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
    packet = functools.partial(packet, target_ids=distinct)

    # Pre-mint validation of EVERY target (cheap deterministic guards before any
    # mint): exists, generated, not already retired, one shared workspace
    # attribution. The core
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

    # A merge folds cross-record provenance into ONE winner; targets attributed
    # to DIFFERENT workspaces would fold one workspace's provenance under
    # another's attribution — incoherent. Refuse. Unattributed targets merge
    # with anything (no identity to contradict).
    attributed = {t.workspace_id for t in targets if t.workspace_id is not None}
    if len(attributed) > 1:
        return _failed(packet, 'workspace_mismatch', (
            "merge targets are attributed to different workspaces; "
            "cannot merge across workspace attributions."
        ))
    winner_workspace_id = next(iter(attributed), None)

    agent_runtime, agent_session = extract_agent_attribution(ctx)
    client = declared_client(agent_runtime)
    now = utc_now()

    # Mirror supersede_memory's content-addressed id derivation to detect (a)
    # new_content collapsing onto one of the targets and (b) fresh mint vs collapse
    # onto a pre-existing record. winner_created drives the cycle-back/merge marker,
    # so it must be true ONLY for a genuinely new record — never a collapse, or a
    # revert would retire a bystander. Both paths share the exact-content
    # validation and identity contract.
    from daecore.memory.schema import memory_id, validate_memory_content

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
    refusal = _check_replacement(
        packet, store, citations=citations,
        source=SimpleNamespace(id=prospective_id, content=accepted_content, incarnation_id='0' * 64),
        reason_citations=reason_citations, reason=correction_reason,
        retired=frozenset(distinct),
    )
    if refusal is not None:
        return refusal
    prospective_winner = store.get(prospective_id)
    if (
        prospective_winner is not None
        and not prospective_winner.is_current
        # ...unless it is THIS merge's own hidden pending winner from an interrupted
        # attempt (its fence names one of these targets): the retry re-finds + activates it.
        and prospective_winner.pending_winner_for not in distinct
    ):
        # new_content content-addresses onto an already-retired record; remember would
        # reinforce-and-return it still terminal + marker-less, so the merge would
        # consolidate into a hidden winner — the consolidated content would never
        # surface. Refuse (same hazard as the supersede replace path).
        if prospective_winner.pending_winner_for is not None:
            return _failed(packet, 'pending_correction_collision', (
                f"new_content matches unfinished replacement `{prospective_id}` for another correction; "
                "finish that correction or use different content."
            ))
        return _failed(packet, 'retired_collision', (
            f"new_content matches an existing retired memory `{prospective_id}`; "
            "merging onto a retired record "
            "would hide it. Revert that record's correction first, or use different content."
        ))
    replacement_meta = {
        AUTHORS_KEY: [
            # Inherit the primary (first sorted) target's lineage + a fresh authored
            # entry, mirroring supersede. The full union would be unbounded; the
            # merged target ids are recorded on the winner's provenance + events.
            *author_chain(targets[0]),
            build_author_entry(
                runtime=client, session=agent_session, model=model,
                action='authored', now=now,
            ),
        ],
    }
    # Fence the consolidated record so a crash between this mint and
    # the merge commit leaves it OUT of recall — the targets stay the only visible
    # records (benign pre-correction state), never both. The merge commit
    # (activate_winner) flips it ACTIVE in the SAME write that hides the targets.
    from daecore.memory.remember import RememberDisposition

    try:
        remembered = store.remember(
            new_content,
            producer_id=memory_producer_id(agent_runtime),
            client=client,
            model=model,
            session=agent_session,
            linked_memory_ids=list(distinct),
            metadata=replacement_meta,
            _pending_winner_for=distinct[0],
            workspace_id=winner_workspace_id,
        )
    except MemoryWriteTimeError as exc:
        return _failed(packet, exc.code, str(exc), refused=True)
    except (MemoryStoreWriteError, StoreAccessBusyError, OSError, ValueError) as exc:
        return _failed(packet, 'correction_failed', str(exc),
                       retryable=isinstance(exc, StoreAccessBusyError))
    winner = remembered.record
    winner_created = (
        remembered.disposition is RememberDisposition.CREATED
        and winner.id == prospective_id
    )

    try:
        result = merge_records(
            store,
            distinct,
            reason=correction_reason,
            winner=winner,
            winner_created=winner_created,
            activate_winner=True,
            runtime=client,
            session=agent_session,
            model=model,
            citations=citations,
            reason_citations=reason_citations,
            corpus_resolver=corpus_citation_resolver((*citations, *reason_citations)),
        )
    except (CitationError, MemoryWriteTimeError) as exc:
        return _failed(packet, exc.code, str(exc), refused=not exc.retryable, retryable=exc.retryable)
    except (CorrectionError, MemoryStoreWriteError, StoreAccessBusyError, OSError) as e:
        # The winner was minted HIDDEN, so a refused/failed merge leaves it out of
        # recall — benign, never "all visible". A content-addressed retry re-finds it
        # and the merge commit activates it; nothing surfaces both, so no orphan to
        # compensate. The pre-mint guards above already reject the common refusals.
        return _failed(packet, 'correction_failed', str(e),
                       retryable=isinstance(e, StoreAccessBusyError))

    wakeup_deferred = (get_context().notify_projection() is False)

    from daecore.server.notices import tool_notices

    return _finish(packet, outcome='merged', correction_id=result['correction_id'],
                   target_ids=list(result['target_ids']), memory_id=result['winner_id'],
                   notices=tool_notices(['projection_wakeup_deferred'] if wakeup_deferred else []))


@mcp.tool(structured_output=False)
@mcp_tool_guard('revert_correction')
def revert_correction(
    correction_id: str,
    model: str | None,
    reason: str | None = None,
    ctx: Context | None = None,
) -> CorrectionPacket:
    """Undo a mistaken supersede or merge using its correction id.

    **Intent it answers:** "that correction was a mistake — put the original
    memory back." Restores the target from the pre-supersession snapshot taken
    at correction time; if the correction authored a replacement, that
    replacement is retired from recall. A merge revert restores all its targets.
    Use the original correction id rather than writing the old content again.
    A second revert of the same correction is refused. This cannot undo erasure
    or remove an additive annotation. A replacement that collapsed onto an
    existing memory survives the revert; only the citations that correction
    alone introduced are removed, and a citation history that no longer
    replays refuses the revert rather than guessing.

    Args:
        correction_id: the correction id returned by `supersede_memory` or
            `merge_memories`, not a memory id. Inspect retained correction
            history if the original result is no longer available.
        reason: optional note on why the correction is being undone.
        model: the exact name of the model making this change, as the caller
            knows it, or null when unknown. Required; omission is an error.
            Declared provenance only, never verified or guessed.

    Returns: a confirmation with the restored target ids and whether a
    replacement was retired.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )

    # Aliased: this MCP tool is itself named `revert_correction`, so import the
    # core under a private name to keep the call unambiguous (not self-recursive).
    from daecore.memory.citations import CitationError
    from daecore.memory.correction import CorrectionError
    from daecore.memory.correction import revert_correction as _revert_correction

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
            reason=reason,
        )
    except (CitationError, MemoryWriteTimeError) as exc:
        return _failed(packet, exc.code, str(exc), refused=not exc.retryable, retryable=exc.retryable)
    except (CorrectionError, MemoryStoreWriteError, StoreAccessBusyError, OSError) as e:
        return _failed(packet, 'correction_failed', str(e),
                       retryable=isinstance(e, StoreAccessBusyError))

    restored_ids = result.get('target_ids') or [result['target_id']]
    wakeup_deferred = (get_context().notify_projection() is False)

    from daecore.server.notices import tool_notices

    return _finish(packet, outcome='reverted', restored=list(restored_ids),
                   retired=[result['winner_id']] if result.get('replacement_retired') else [],
                   citations_removed=list(result.get('citations_removed') or []),
                   notices=tool_notices(['projection_wakeup_deferred'] if wakeup_deferred else []))


@mcp.tool(structured_output=False)
@mcp_tool_guard('annotate_memory')
def annotate_memory(
    target_memory_id: str,
    content: str | None,
    model: str | None,
    operation: str = 'add',
    annotation_event_id: str | None = None,
    annotation_revision: str | None = None,
    citations: list[dict] | None = None,
    ctx: Context | None = None,
) -> AnnotationPacket:
    """Add, edit, or withdraw a note on a coherent memory without rewriting it.

    **Intent it answers:** "the core claim is still coherent, but future users
    need this additional context without changing the original text." A note
    is its own attributable statement with its own citations. Add only new
    reusable context; a recall or inspection alone does not justify a note.
    Skip when the existing record already says it.

    **Additive only.** Content, lifecycle, tier, facet confidence, and ranking
    are untouched. Active notes surface on future recalls (a bounded preview;
    inspect shows every note). If the core durable claim itself is
    wrong or stale, use ``supersede_memory`` instead.

    **Operations:** ``add`` (default) needs `content`; an identical active
    note is reported `unchanged`. A memory holds at most 16 active notes and
    the seventeenth is refused rather than evicting one: edit or withdraw
    first. ``edit`` needs the note's `annotation_event_id` and current
    `annotation_revision` (from inspect or the note's last result) plus the
    replacement `content`; omitted `citations` keep the note's citations only
    if their quoted words still occur once in the new text, `[]` clears them,
    a list replaces them. ``withdraw`` needs the pointer and revision only and
    removes the note from the active view; every version stays retained.

    **Typed target boundary.** Owned ``mem_`` and imported ``imp_`` memory may
    receive a note. A note on ``imp_`` is local context and never rewrites its
    source-owned content. Corpus ``corp_`` evidence is not annotatable; update
    its source instead. A note may cite memory or corpus evidence.

    Args:
        target_memory_id: exact retained owned or imported memory id returned
            by the read tools (e.g. `mem_abc123…` or `imp_abc123…`).
        content: ≤512-character note text; required for add and edit, null
            for withdraw.
        model: the exact name of the model making this change, as the caller
            knows it, or null when unknown. Required; omission is an error.
            Declared provenance only, never verified or guessed.
        operation: `add`, `edit`, or `withdraw`.
        annotation_event_id: the note's exact `evt_` pointer (edit/withdraw).
        annotation_revision: the note's current revision token (edit/withdraw).
        citations: optional evidence the note rests on, in the same shape as
            `remember`; a `source_quote` must occur once in the note text.

    Returns: a confirmation with the annotated id, the note's pointer, and
    its new revision; a withdrawal returns no revision, because the note has
    no current version left to name.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.annotations import AnnotationError
    from daecore.memory.citations import CitationError
    from daecore.memory.correction import (
        CorrectionError,
        annotate_record,
        edit_annotation,
        is_annotate_denied,
        withdraw_annotation,
    )

    packet = annotation_packet
    if not target_memory_id or not isinstance(target_memory_id, str):
        return _failed(packet, 'invalid_request', "target_memory_id must be a non-empty string.")
    packet = functools.partial(packet, memory_id=target_memory_id)
    if operation not in {'add', 'edit', 'withdraw'}:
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
        target_memory_ids=[target_memory_id],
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
    attribution = dict(runtime=client, session=agent_session, model=model)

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
        retryable = bool(getattr(exc, 'retryable', False))
        return _failed(packet, exc.code, str(exc), refused=not retryable, retryable=retryable)
    except (CorrectionError, MemoryStoreWriteError, StoreAccessBusyError, OSError) as e:
        return _failed(packet, 'correction_failed', str(e),
                       retryable=isinstance(e, StoreAccessBusyError))

    return _finish(packet, outcome=result['outcome'],
                   annotation_event_id=result['annotation_event_id'],
                   annotation_revision=result['annotation_revision'])
