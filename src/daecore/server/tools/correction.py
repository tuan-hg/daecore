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

from mcp.server.mcpserver import Context

from daecore.evidence_identity import EvidenceIdentityError
from daecore.memory.access_lock import StoreAccessBusyError
from daecore.memory.backend_errors import MemoryStoreWriteError, MemoryWriteTimeError
from daecore.memory.reference import resolve_evidence_reference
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


def _resolve_corpus_evidence_ref(ref: str) -> str | None:
    """Validate a current corpus reference without constructing an index."""
    from daecore.retrieval.searcher import RetrievalStateChanged

    for _attempt in range(2):
        try:
            searcher = get_context().searcher(allow_build=False)
            if searcher is None:
                return None
            with searcher.read_snapshot(include_memory=False, include_vectors=False):
                canonical = resolve_evidence_reference(ref, index_conn=searcher.conn)
                row = searcher.conn.execute(
                    'SELECT 1 FROM chunks WHERE id = ? AND memory_id IS NULL '
                    'AND invalid_at IS NULL AND served_to IS NULL LIMIT 1',
                    (canonical,),
                ).fetchone()
                return canonical if row is not None else None
        except RetrievalStateChanged:
            continue
        except EvidenceIdentityError:
            return None
        except Exception:  # noqa: BLE001 - unavailable generation fails closed
            return None
    return None


@mcp.tool(structured_output=False)
@mcp_tool_guard('supersede_memory')
def supersede_memory(
    target_memory_id: str,
    correction_reason: str,
    model: str | None,
    new_content: str | None = None,
    evidence_refs: list[str] | None = None,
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
        model: the exact name of the model making this change, or null
            when unknown. Required; omission is an error.
        evidence_refs: optional exact memory or corpus evidence ids supporting
            the correction, recorded on its event. Cite only evidence actually
            available; do not invent ids or add a search just to fill this field.

    Returns: a confirmation with the correction id (needed to revert), the
    mode (retire/replace), and the replacement id when one was authored.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.correction import (
        AUTHORS_KEY,
        CorrectionError,
        author_chain,
        build_author_entry,
        is_source_anchored,
        supersede_record,
    )
    from daecore.time_utils import utc_now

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

    store = get_context().memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.SUPERSEDE,
        store=store,
        target_memory_ids=[target_memory_id],
        content=new_content,
        correction_reason=correction_reason,
        evidence_refs=evidence_refs,
        evidence_ref_resolver=_resolve_corpus_evidence_ref,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return _preflight_refusal(packet, prepared)
    target_memory_id = prepared.target_memory_ids[0]
    new_content = prepared.content
    assert prepared.correction_reason is not None
    correction_reason = prepared.correction_reason
    evidence_refs = list(prepared.evidence_refs)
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
        prospective_winner = store.get(prospective_id)
        if (
            prospective_winner is not None
            and not prospective_winner.is_current
            # ...unless it is THIS correction's own hidden pending winner from an
            # interrupted attempt (pending_winner_for == target): that record is meant to be
            # re-found and activated by the retry, not refused.
            and prospective_winner.pending_winner_for != target_memory_id
        ):
            # new_content content-addresses onto an already-retired record. remember
            # would reinforce-and-return it WITHOUT activating it (activate() blocks
            # terminal states) and WITHOUT ownership of this correction,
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
        # Mint the replacement with a pending-winner owner so a
        # crash between this commit and the supersession below leaves it OUT of
        # recall — the original stays the only visible record (the benign
        # pre-correction state), never both. The supersession commit
        # (activate_winner) flips it to ACTIVE in the SAME write that hides the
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
            evidence_refs=evidence_refs,
            evidence_ref_resolver=_resolve_corpus_evidence_ref,
        )
    except MemoryWriteTimeError as exc:
        return _failed(packet, exc.code, str(exc), refused=True)
    except (CorrectionError, MemoryStoreWriteError, StoreAccessBusyError, OSError) as e:
        # The replacement was minted with a pending-winner owner, so a refused or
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
    evidence_refs: list[str] | None = None,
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
        model: the exact name of the model making this change, or null
            when unknown. Required; omission is an error.
        evidence_refs: optional exact supporting memory or corpus evidence ids,
            recorded on the events. Omit when no such references are available.

    Returns: a confirmation with the correction id (needed to revert), the new
    consolidated memory id, and the merged target ids.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.correction import (
        AUTHORS_KEY,
        CorrectionError,
        author_chain,
        build_author_entry,
        is_source_anchored,
        merge_records,
    )
    from daecore.time_utils import utc_now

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

    store = get_context().memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.MERGE,
        store=store,
        target_memory_ids=distinct,
        content=new_content,
        correction_reason=correction_reason,
        evidence_refs=evidence_refs,
        evidence_ref_resolver=_resolve_corpus_evidence_ref,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return _preflight_refusal(packet, prepared)
    distinct = list(prepared.target_memory_ids)
    assert prepared.content is not None
    new_content = prepared.content
    assert prepared.correction_reason is not None
    correction_reason = prepared.correction_reason
    evidence_refs = list(prepared.evidence_refs)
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
    prospective_winner = store.get(prospective_id)
    if (
        prospective_winner is not None
        and not prospective_winner.is_current
        # ...unless it is THIS merge's own hidden pending winner from an interrupted
        # attempt (its owner is one of these targets): the retry re-finds + activates it.
        and prospective_winner.pending_winner_for not in distinct
    ):
        # new_content content-addresses onto an already-retired record; remember would
        # reinforce-and-return it still terminal without correction ownership, so the merge would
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
    # Mint the consolidated record with a pending-winner owner so a crash between this mint and
    # the merge commit leaves it OUT of recall — the targets stay the only visible
    # records (benign pre-correction state), never both. The merge commit
    # (activate_winner) flips it ACTIVE in the SAME write that hides the targets.
    from daecore.memory.remember import RememberDisposition

    try:
        # Refuse an already time-reversing merge before staging its body.
        # Commit rechecks every participant after any intervening write.
        with store._locked():
            store.backend.require_write_time(distinct, utc_now())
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
            evidence_refs=evidence_refs,
            evidence_ref_resolver=_resolve_corpus_evidence_ref,
        )
    except MemoryWriteTimeError as exc:
        return _failed(packet, exc.code, str(exc), refused=True)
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
    or remove an additive annotation.

    Args:
        correction_id: the correction id returned by `supersede_memory` or
            `merge_memories`, not a memory id. Inspect retained correction
            history if the original result is no longer available.
        model: the exact name of the model making this change, or null
            when unknown. Required; omission is an error.
        reason: optional note on why the correction is being undone.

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
    except MemoryWriteTimeError as exc:
        return _failed(packet, exc.code, str(exc), refused=True)
    except (CorrectionError, MemoryStoreWriteError, StoreAccessBusyError, OSError) as e:
        return _failed(packet, 'correction_failed', str(e),
                       retryable=isinstance(e, StoreAccessBusyError))

    restored_ids = result.get('target_ids') or [result['target_id']]
    wakeup_deferred = (get_context().notify_projection() is False)

    from daecore.server.notices import tool_notices

    return _finish(packet, outcome='reverted', restored=list(restored_ids),
                   retired=[result['winner_id']] if result.get('replacement_retired') else [],
                   notices=tool_notices(['projection_wakeup_deferred'] if wakeup_deferred else []))


@mcp.tool(structured_output=False)
@mcp_tool_guard('annotate_memory')
def annotate_memory(
    target_memory_id: str,
    content: str,
    model: str | None,
    evidence_refs: list[str] | None = None,
    ctx: Context | None = None,
) -> AnnotationPacket:
    """Append context to a coherent memory without rewriting it.

    **Intent it answers:** "the core claim is still coherent, but future users
    need this additional context without changing the original text." The note
    may cite related memory or corpus evidence through ``evidence_refs``.
    Add only new reusable context; a recall or inspection alone does not justify
    a note. Skip when the existing record already says it.

    **Additive only.** Content, lifecycle, tier, facet confidence, and ranking
    are untouched. The attributed note surfaces on future recalls. If the core
    durable claim itself is wrong or stale, use ``supersede_memory`` instead.

    **Typed target boundary.** Owned ``mem_`` and imported ``imp_`` memory may
    receive a note. A note on ``imp_`` is local context and never rewrites its
    source-owned content. Corpus ``corp_`` evidence is not annotatable; update
    its source instead. Related memory or corpus evidence may still be cited
    through ``evidence_refs``.

    Args:
        target_memory_id: exact current owned or imported memory id returned
            by the read tools (e.g. `mem_abc123…` or `imp_abc123…`).
        content: ≤512-character additive note.
        model: the exact name of the model making this change, or null
            when unknown. Required; omission is an error.
        evidence_refs: optional exact related memory or corpus evidence ids.
            Omit when none are available; these references are supporting
            evidence, not additional annotation targets.

    Returns: a confirmation with the exact annotated reference.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.correction import (
        CorrectionError,
        annotate_record,
        is_annotate_denied,
    )

    packet = annotation_packet
    if not target_memory_id or not isinstance(target_memory_id, str):
        return _failed(packet, 'invalid_request', "target_memory_id must be a non-empty string.")
    packet = functools.partial(packet, memory_id=target_memory_id)
    if not content or not isinstance(content, str):
        return _failed(packet, 'invalid_request', "content must be a non-empty annotation.")

    model, refusal = _admit_model(packet, model)
    if refusal is not None:
        return refusal

    store = get_context().memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.ANNOTATE,
        store=store,
        target_memory_ids=[target_memory_id],
        content=content,
        evidence_refs=evidence_refs,
        evidence_ref_resolver=_resolve_corpus_evidence_ref,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return _preflight_refusal(packet, prepared)
    target_memory_id = prepared.target_memory_ids[0]
    assert prepared.content is not None
    content = prepared.content
    evidence_refs = list(prepared.evidence_refs)
    packet = functools.partial(packet, memory_id=target_memory_id)
    target = store.get(target_memory_id)
    if target is None:
        return _failed(packet, 'not_found', f"memory record {target_memory_id!r} not found.")
    if is_annotate_denied(target):
        return _failed(packet, 'source_anchored', (
            f"`{target_memory_id}` is corpus-anchored "
            f"({target.origin.value}) — its content re-syncs from a source "
            "document, so an annotation would be lost on reindex. Reference the "
            "source via evidence_refs instead."
        ), refused=True)

    agent_runtime, agent_session = extract_agent_attribution(ctx)
    client = declared_client(agent_runtime)

    try:
        annotate_record(
            store,
            target_memory_id,
            content=content,
            evidence_refs=evidence_refs,
            runtime=client,
            session=agent_session,
            model=model,
            evidence_ref_resolver=_resolve_corpus_evidence_ref,
        )
    except MemoryWriteTimeError as exc:
        return _failed(packet, exc.code, str(exc), refused=True)
    except (CorrectionError, MemoryStoreWriteError, StoreAccessBusyError, OSError) as e:
        return _failed(packet, 'correction_failed', str(e),
                       retryable=isinstance(e, StoreAccessBusyError))

    return _finish(packet, outcome='annotated')
