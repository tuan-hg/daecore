"""Correction MCP tools: supersede_memory, revert_correction.

Supersession-as-Correction (SAC) — the agent-facing, per-record hard-correction
surface that pairs with `forget` as the only two ways a memory leaves recall.
These tools replace the soft confidence-nudge of `resolve_conflict`: instead of
leaving a wrong record live with lowered confidence, the agent retires or
replaces it outright (losslessly, reversibly).

Writes are synchronous against `MemoryStore` — the same pattern as the admin
conflict tools and the content migration, not the WAL path `remember` uses
(SAC mutates an existing record / mints a single replacement; it is low-volume
relative to free-form remember). The @mcp.tool() decorators fire at import time
against the `mcp` instance created in daecore.server.__init__.
"""
from __future__ import annotations

from mcp.server.fastmcp import Context

from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.tool_runtime import mcp_tool_guard


def _scan_new_content(content: str) -> tuple[bool, bool]:
    """Membrane on agent-supplied replacement content. Fail-open (flag, never
    block), mirroring `remember`: returns (flagged, unavailable)."""
    try:
        from daecore.security.scanner import scan_content
        return bool(scan_content(content).flagged), False
    except ImportError:
        return False, True
    except Exception:  # noqa: BLE001 — unexpected scan failure; flag and continue
        return True, False


def _canonical_evidence_ref_exists(ref: str) -> bool:
    """Resolve a corpus evidence id against the currently served generation."""
    try:
        import daecore.server as _s

        chunk_id = ref[len('corpus:'):] if ref.startswith('corpus:') else ref
        searcher = _s._get_searcher()
        row = searcher.conn.execute(
            "SELECT 1 FROM chunks WHERE id = ? AND memory_class = 'corpus' LIMIT 1",
            (chunk_id,),
        ).fetchone()
        return row is not None
    except Exception:  # noqa: BLE001 - unavailable generation fails closed
        return False


@mcp.tool()
@mcp_tool_guard('supersede_memory')
def supersede_memory(
    target_memory_id: str,
    correction_reason: str,
    new_content: str | None = None,
    evidence_refs: list[str] | None = None,
    ctx: Context | None = None,
) -> str:
    """Correct a wrong, stale, or refuted memory by retiring or replacing it.

    **Intent it answers:** "a recalled memory was checked against current
    reality, and it is wrong — fix it." This is the hard-correction primitive;
    it is the successor to the soft `resolve_conflict` nudge. The target is
    retired from recall and preserved on disk (lossless, reversible at any time
    via `revert_correction`).

    **Two shapes:**
      - **retire** — omit `new_content`: the memory is simply wrong and should
        stop surfacing.
      - **replace** — pass `new_content`: a corrected record is authored
        (inheriting the target's authorship lineage) and the target is
        superseded in its favour.

    **Generated-only.** Source-anchored memory (`canonical` / `imported` /
    `expertise_canonical`) is refused: its content re-syncs from a source
    document, so a supersede would be undone by the next reindex. Edit the
    source document instead — the tool tells you so.

    **Trust model — supersede, don't delete.** The target moves to
    `state=superseded` (hidden from default recall) but is never erased; only
    `forget` removes content. Every correction is audited (authorship chain +
    a `superseded` event carrying the correction id) and reversible at any
    time. A wrong correction is always recoverable.

    Args:
        target_memory_id: id of the memory to correct (e.g. `mem_abc123…`),
            as returned by `recall_memory`.
        correction_reason: short (≤256 char) human-readable why — what is wrong
            and, ideally, what the truth is. Required.
        new_content: optional corrected memory body. Present → replace; absent →
            pure retire.
        evidence_refs: optional memory ids supporting the correction; recorded
            on the correction event.

    Returns: a confirmation with the correction id (needed to revert), the
    mode (retire/replace), and the replacement id when one was authored.
    """
    import daecore.server as _s
    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.coordinates import EpistemicClass
    from daecore.memory.correction import (
        AUTHORS_KEY,
        SAC_PENDING_WINNER_MARKER,
        CorrectionError,
        author_chain,
        build_author_entry,
        is_source_anchored,
        supersede_record,
    )
    from daecore.memory.policy import TERMINAL_STATES
    from daecore.memory.schema import MemoryState
    from daecore.time_utils import utc_now

    _s._check_mcp_rate_limit('supersede_memory', ctx)
    if not target_memory_id or not isinstance(target_memory_id, str):
        return "ERROR: target_memory_id must be a non-empty string."
    if not correction_reason or not isinstance(correction_reason, str):
        return "ERROR: correction_reason must be a non-empty string explaining the correction."

    store = _s._get_memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.SUPERSEDE,
        store=store,
        target_memory_ids=[target_memory_id],
        content=new_content,
        correction_reason=correction_reason,
        evidence_refs=evidence_refs,
        evidence_ref_exists=_canonical_evidence_ref_exists,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return prepared.as_text()
    target_memory_id = prepared.target_memory_ids[0]
    new_content = prepared.content
    assert prepared.correction_reason is not None
    correction_reason = prepared.correction_reason
    evidence_refs = list(prepared.evidence_refs)
    target = store.get(target_memory_id)
    if target is None:
        return f"ERROR: memory record {target_memory_id!r} not found."
    if is_source_anchored(target):
        # Surface the redirect cleanly here too (the core also refuses) so the
        # agent gets the actionable "edit the source" guidance, not a raw error.
        return (
            f"REFUSED: `{target_memory_id}` is source-anchored "
            f"({target.epistemic_class}). Its content re-syncs from the source "
            "document, so a supersede would be undone by the next reindex — edit "
            "the source document instead."
        )
    if target.state in TERMINAL_STATES:
        # Already retired — refuse BEFORE minting any replacement. Otherwise
        # `remember(new_content)` persists an active replacement that the failing
        # supersede never retires the target for, leaving both recallable. The core
        # re-checks under the commit lock; this is the cheap pre-mint guard for the
        # deterministic case.
        return (
            f"ERROR: `{target_memory_id}` is already retired "
            f"(state={target.state.value}); nothing to supersede."
        )

    agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
    now = utc_now()

    winner = None
    winner_created = False
    if new_content is not None and new_content.strip():
        # Mirror remember's content-addressed id to detect (a) new_content identical
        # to the target and (b) fresh mint vs collapse onto an existing record.
        # winner_created drives the cycle-back marker, so it must be true ONLY for a
        # genuinely new record — never a collapse, or revert would retire a bystander.
        # This duplicates remember's id derivation (store._constrain_content + the LONG
        # byte limit); if that logic changes, prospective_id drifts — but drift fails
        # safe (winner.id != prospective_id → winner_created=False, a missed cycle-back,
        # never a retired bystander).
        from daecore.memory.schema import MemoryTier, memory_id
        from daecore.memory.store import TIER_CONTENT_BYTE_LIMITS, _constrain_content
        constrained, _ = _constrain_content(
            new_content, TIER_CONTENT_BYTE_LIMITS[MemoryTier.LONG],
        )
        prospective_id = memory_id(constrained)
        if prospective_id == target.id:
            return (
                "ERROR: new_content is identical to the target memory. Change it, "
                "or omit new_content to retire the memory instead."
            )
        prospective_winner = store.get(prospective_id)
        existed_before = prospective_winner is not None
        if (
            prospective_winner is not None
            and prospective_winner.state in TERMINAL_STATES
            # ...unless it is THIS correction's own hidden pending winner from an
            # interrupted attempt (marker == target): that record is meant to be
            # re-found and activated by the retry, not refused.
            and (prospective_winner.metadata or {}).get(SAC_PENDING_WINNER_MARKER) != target_memory_id
        ):
            # new_content content-addresses onto an already-retired record. remember
            # would reinforce-and-return it WITHOUT activating it (activate() blocks
            # terminal states) and WITHOUT the pending marker (reinforce ignores it),
            # so the supersede would point the target at a hidden winner — both vanish
            # from recall. Refuse rather than silently hide the corrected content.
            return (
                f"ERROR: new_content matches an existing retired memory `{prospective_id}` "
                f"(state={prospective_winner.state.value}); superseding `{target_memory_id}` "
                "onto a retired record would hide both. Revert that record's correction "
                "first, or use different content."
            )
        flagged, unavailable = _scan_new_content(new_content)
        replacement_meta = {
            AUTHORS_KEY: [
                *author_chain(target),
                build_author_entry(
                    runtime=agent_runtime, session=agent_session,
                    action='authored', now=now,
                ),
            ],
            # Pending marker: the core's supersession commit flips this record from
            # hidden to ACTIVE only because the marker matches the target id, so a
            # pre-existing record new_content collapses onto is never resurrected.
            SAC_PENDING_WINNER_MARKER: target_memory_id,
        }
        # Mint the replacement HIDDEN (state=superseded; lifecycle_state stays
        # 'active' so the content migration's superseded sweep ignores it) so a
        # crash between this commit and the supersession below leaves it OUT of
        # recall — the original stays the only visible record (the benign
        # pre-correction state), never both. The supersession commit
        # (activate_winner) flips it to ACTIVE in the SAME write that hides the
        # target, so recall never sees the pair. A content-addressed retry re-finds
        # this hidden record (exact-dup) and completes; because no replacement can
        # ever surface before the target is hidden, the failure path below needs no
        # orphan compensation.
        winner = store.remember(
            new_content,
            confidence=target.confidence,
            source=agent_runtime,
            source_origin='override',
            epistemic_class=EpistemicClass.AGENT_AUTHORED.value,
            linked_memory_ids=[target.id],
            metadata=replacement_meta,
            now=now,
            state=MemoryState.SUPERSEDED,
            lifecycle_state='active',
            scanner_flagged=flagged,
            scanner_unavailable=unavailable,
            workspace_id=target.workspace_id,
        )
        # Honor winner_created only when the minted id matches the pre-checked id;
        # a tier-truncation drift on oversized content falls back to not-created so
        # a collapse can never be cycled back. Core stamps the marker off this.
        winner_created = (not existed_before) and (winner.id == prospective_id)

    try:
        result = supersede_record(
            store,
            target_memory_id,
            reason=correction_reason,
            winner=winner,
            winner_created=winner_created,
            activate_winner=winner is not None,
            runtime=agent_runtime,
            session=agent_session,
            evidence_refs=evidence_refs,
            evidence_ref_exists=_canonical_evidence_ref_exists,
            now=now,
        )
    except (CorrectionError, OSError) as e:
        # The replacement was minted HIDDEN (state=superseded), so a refused or
        # failed supersession leaves it out of recall — benign, never "both
        # visible". A content-addressed retry re-finds it (exact-dup), and the
        # supersession commit activates it; nothing surfaces both records, so there
        # is no orphan to compensate. The pre-mint guard above already rejects the
        # common already-retired-target case before any mint happens.
        return f"ERROR: {e}"

    # SQLCipher commits the canonical correction and its reference-only
    # projection obligations atomically. Projection is derived and retryable.
    _s._notify_projection_drainer()

    if result['mode'] == 'replace':
        body = (
            f"Superseded `{target_memory_id}` → replaced by `{result['winner_id']}`\n"
            f"  correction_id: {result['correction_id']}\n"
            f"  reason: {correction_reason[:120] + ('…' if len(correction_reason) > 120 else '')}\n"
            f"  reverse anytime: revert_correction({result['correction_id']!r})"
        )
    else:
        body = (
            f"Retired `{target_memory_id}` from recall (preserved on disk)\n"
            f"  correction_id: {result['correction_id']}\n"
            f"  reason: {correction_reason[:120] + ('…' if len(correction_reason) > 120 else '')}\n"
            f"  reverse anytime: revert_correction({result['correction_id']!r})"
        )
    return _s._wrap_with_banner(
        'supersede_memory',
        body,
        hits=1,
        ms=None,
        count_label=('correction', 'corrections'),
    )


@mcp.tool()
@mcp_tool_guard('merge_memories')
def merge_memories(
    target_memory_ids: list[str],
    new_content: str,
    correction_reason: str,
    evidence_refs: list[str] | None = None,
    ctx: Context | None = None,
) -> str:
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

    **Generated-only.** Any source-anchored target (`canonical` / `imported` /
    `expertise_canonical`) is refused — its content re-syncs from a source document,
    so the merge would be undone by the next reindex. Edit the source instead.

    **Trust model — supersede, don't delete.** Each target moves to
    `state=superseded` (hidden from default recall) but is never erased; the merge
    is audited (one `superseded` event per target, all sharing the correction id)
    and reversible at any time.

    Args:
        target_memory_ids: ≥2 distinct memory ids to consolidate (e.g.
            `[mem_abc…, mem_def…]`), as returned by `recall_memory`. Must share a
            workspace attribution.
        new_content: the consolidated memory body. Required — a merge always
            authors a replacement (there is no retire-only merge).
        correction_reason: short (≤256 char) why — what is being consolidated and
            into what. Required.
        evidence_refs: optional supporting memory ids, recorded on the events.

    Returns: a confirmation with the correction id (needed to revert), the new
    consolidated memory id, and the merged target ids.
    """
    import daecore.server as _s
    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.coordinates import EpistemicClass
    from daecore.memory.correction import (
        AUTHORS_KEY,
        SAC_PENDING_WINNER_MARKER,
        CorrectionError,
        author_chain,
        build_author_entry,
        is_source_anchored,
        merge_records,
    )
    from daecore.memory.policy import TERMINAL_STATES
    from daecore.memory.schema import MemoryState
    from daecore.time_utils import utc_now

    _s._check_mcp_rate_limit('merge_memories', ctx)
    if not isinstance(target_memory_ids, list) or not all(
        isinstance(t, str) and t for t in target_memory_ids
    ):
        return "ERROR: target_memory_ids must be a non-empty list of memory id strings."
    # Dedup but preserve the user's intent; merge requires ≥2 DISTINCT targets.
    distinct = sorted(dict.fromkeys(target_memory_ids))
    if len(distinct) < 2:
        return "ERROR: merge requires at least 2 distinct target_memory_ids (use supersede_memory for one)."
    if not new_content or not isinstance(new_content, str) or not new_content.strip():
        return (
            "ERROR: new_content is required for a merge — a merge always authors a "
            "single consolidated memory."
        )
    if not correction_reason or not isinstance(correction_reason, str):
        return "ERROR: correction_reason must be a non-empty string explaining the merge."

    store = _s._get_memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.MERGE,
        store=store,
        target_memory_ids=distinct,
        content=new_content,
        correction_reason=correction_reason,
        evidence_refs=evidence_refs,
        evidence_ref_exists=_canonical_evidence_ref_exists,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return prepared.as_text()
    distinct = list(prepared.target_memory_ids)
    assert prepared.content is not None
    new_content = prepared.content
    assert prepared.correction_reason is not None
    correction_reason = prepared.correction_reason
    evidence_refs = list(prepared.evidence_refs)

    # Pre-mint validation of EVERY target (cheap deterministic guards before any
    # mint): exists, generated, not already retired, one shared workspace
    # attribution. The core
    # re-checks under the commit lock; this rejects the common refusals before a
    # replacement is minted, so a refused merge never leaves an orphan replacement.
    targets = []
    for tid in distinct:
        t = store.get(tid)
        if t is None:
            return f"ERROR: memory record {tid!r} not found."
        if is_source_anchored(t):
            return (
                f"REFUSED: `{tid}` is source-anchored ({t.epistemic_class}). Its "
                "content re-syncs from the source document, so a merge would be undone "
                "by the next reindex — edit the source document instead."
            )
        if t.state in TERMINAL_STATES:
            return (
                f"ERROR: `{tid}` is already retired (state={t.state.value}); "
                "cannot merge a retired memory."
            )
        targets.append(t)

    # A merge folds cross-record provenance into ONE winner; targets attributed
    # to DIFFERENT workspaces would fold one workspace's provenance under
    # another's attribution — incoherent. Refuse. Unattributed targets merge
    # with anything (no identity to contradict).
    attributed = {t.workspace_id for t in targets if t.workspace_id is not None}
    if len(attributed) > 1:
        return (
            "ERROR: merge targets are attributed to different workspaces; "
            "cannot merge across workspace attributions."
        )
    winner_workspace_id = next(iter(attributed), None)

    agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
    now = utc_now()

    # Mirror supersede_memory's content-addressed id derivation to detect (a)
    # new_content collapsing onto one of the targets and (b) fresh mint vs collapse
    # onto a pre-existing record. winner_created drives the cycle-back/merge marker,
    # so it must be true ONLY for a genuinely new record — never a collapse, or a
    # revert would retire a bystander. Drift fails safe (id mismatch → not-created).
    from daecore.memory.schema import MemoryTier, memory_id
    from daecore.memory.store import TIER_CONTENT_BYTE_LIMITS, _constrain_content
    constrained, _ = _constrain_content(
        new_content, TIER_CONTENT_BYTE_LIMITS[MemoryTier.LONG],
    )
    prospective_id = memory_id(constrained)
    if prospective_id in set(distinct):
        return (
            "ERROR: new_content is identical to one of the merge targets. Change it "
            "so the consolidated memory is distinct from every target."
        )
    prospective_winner = store.get(prospective_id)
    existed_before = prospective_winner is not None
    if (
        prospective_winner is not None
        and prospective_winner.state in TERMINAL_STATES
        # ...unless it is THIS merge's own hidden pending winner from an interrupted
        # attempt (its marker is one of these targets): the retry re-finds + activates it.
        and (prospective_winner.metadata or {}).get(SAC_PENDING_WINNER_MARKER) not in set(distinct)
    ):
        # new_content content-addresses onto an already-retired record; remember would
        # reinforce-and-return it still terminal + marker-less, so the merge would
        # consolidate into a hidden winner — the consolidated content would never
        # surface. Refuse (same hazard as the supersede replace path).
        return (
            f"ERROR: new_content matches an existing retired memory `{prospective_id}` "
            f"(state={prospective_winner.state.value}); merging onto a retired record "
            "would hide it. Revert that record's correction first, or use different content."
        )
    flagged, unavailable = _scan_new_content(new_content)
    # The consolidated record asserts a single truth at least as strong as its
    # strongest part — take the max confidence across the merged targets.
    confs = [t.confidence for t in targets if t.confidence is not None]
    winner_confidence = max(confs) if confs else 0.70

    replacement_meta = {
        AUTHORS_KEY: [
            # Inherit the primary (first sorted) target's lineage + a fresh authored
            # entry, mirroring supersede. The full union would be unbounded; the
            # merged target ids are recorded on the winner's provenance + events.
            *author_chain(targets[0]),
            build_author_entry(
                runtime=agent_runtime, session=agent_session,
                action='authored', now=now,
            ),
        ],
        # Pending marker: the core's merge commit flips this record hidden→ACTIVE
        # only because the marker is one of the merged targets, so a pre-existing
        # record new_content collapses onto is never resurrected.
        SAC_PENDING_WINNER_MARKER: distinct[0],
    }
    # Mint the consolidated record HIDDEN (state=superseded; lifecycle_state stays
    # 'active' so the superseded sweep ignores it) so a crash between this mint and
    # the merge commit leaves it OUT of recall — the targets stay the only visible
    # records (benign pre-correction state), never both. The merge commit
    # (activate_winner) flips it ACTIVE in the SAME write that hides the targets.
    winner = store.remember(
        new_content,
        confidence=winner_confidence,
        source=agent_runtime,
        source_origin='override',
        epistemic_class=EpistemicClass.AGENT_AUTHORED.value,
        linked_memory_ids=list(distinct),
        metadata=replacement_meta,
        now=now,
        state=MemoryState.SUPERSEDED,
        lifecycle_state='active',
        scanner_flagged=flagged,
        scanner_unavailable=unavailable,
        workspace_id=winner_workspace_id,
    )
    winner_created = (not existed_before) and (winner.id == prospective_id)

    try:
        result = merge_records(
            store,
            distinct,
            reason=correction_reason,
            winner=winner,
            winner_created=winner_created,
            activate_winner=True,
            runtime=agent_runtime,
            session=agent_session,
            evidence_refs=evidence_refs,
            evidence_ref_exists=_canonical_evidence_ref_exists,
            now=now,
        )
    except (CorrectionError, OSError) as e:
        # The winner was minted HIDDEN, so a refused/failed merge leaves it out of
        # recall — benign, never "all visible". A content-addressed retry re-finds it
        # and the merge commit activates it; nothing surfaces both, so no orphan to
        # compensate. The pre-mint guards above already reject the common refusals.
        return f"ERROR: {e}"

    _s._notify_projection_drainer()

    merged = ', '.join(f'`{t}`' for t in result['target_ids'])
    body = (
        f"Merged {len(result['target_ids'])} memories → `{result['winner_id']}`\n"
        f"  merged: {merged}\n"
        f"  correction_id: {result['correction_id']}\n"
        f"  reason: {correction_reason[:120] + ('…' if len(correction_reason) > 120 else '')}\n"
        f"  reverse anytime: revert_correction({result['correction_id']!r})"
    )
    return _s._wrap_with_banner(
        'merge_memories',
        body,
        hits=1,
        ms=None,
        count_label=('merge', 'merges'),
    )


@mcp.tool()
@mcp_tool_guard('revert_correction')
def revert_correction(
    correction_id: str,
    reason: str | None = None,
    ctx: Context | None = None,
) -> str:
    """Undo a supersede at any time, restoring the corrected memory.

    **Intent it answers:** "that correction was a mistake — put the original
    memory back." Restores the target from the pre-supersession snapshot taken
    at correction time; if the correction authored a replacement, that
    replacement is cycled back out of recall. Idempotent: a second revert of the
    same correction is refused.

    Args:
        correction_id: the id returned by `supersede_memory`.
        reason: optional note on why the correction is being undone.

    Returns: a confirmation with the restored target id and whether a
    replacement was retired.
    """
    import daecore.server as _s
    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )

    # Aliased: this MCP tool is itself named `revert_correction`, so import the
    # core under a private name to keep the call unambiguous (not self-recursive).
    from daecore.memory.correction import CorrectionError
    from daecore.memory.correction import revert_correction as _revert_correction

    _s._check_mcp_rate_limit('revert_correction', ctx)
    if not correction_id or not isinstance(correction_id, str):
        return "ERROR: correction_id must be a non-empty string."

    store = _s._get_memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.REVERT,
        store=store,
        correction_id=correction_id,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return prepared.as_text()
    assert prepared.correction_id is not None
    correction_id = prepared.correction_id
    agent_runtime, agent_session = _s._extract_agent_attribution(ctx)

    try:
        result = _revert_correction(
            store,
            correction_id,
            runtime=agent_runtime,
            session=agent_session,
            reason=reason,
        )
    except CorrectionError as e:
        return f"ERROR: {e}"

    restored_ids = result.get('target_ids') or [result['target_id']]
    _s._notify_projection_drainer()

    if result.get('mode') == 'merge':
        body = (
            f"Reverted merge `{correction_id}`\n"
            f"  restored {len(restored_ids)}: {', '.join(f'`{t}`' for t in restored_ids)}\n"
            f"  consolidated record retired: {result['replacement_retired']}"
        )
    else:
        body = (
            f"Reverted correction `{correction_id}`\n"
            f"  restored: `{result['target_id']}` (state={result['restored_state']})\n"
            f"  replacement retired: {result['replacement_retired']}"
        )
    return _s._wrap_with_banner(
        'revert_correction',
        body,
        hits=1,
        ms=None,
        count_label=('revert', 'reverts'),
    )


@mcp.tool()
@mcp_tool_guard('annotate_memory')
def annotate_memory(
    target_memory_id: str,
    annotation_class: str,
    content: str,
    evidence_refs: list[str] | None = None,
    ctx: Context | None = None,
) -> str:
    """Attach a non-mutating signal to a generated memory.

    **Intent it answers:** "a recalled memory needs a signal recorded about
    it WITHOUT changing it" — the core claim remains correct but needs an additive
    qualification, it was confirmed, it conflicts with a canonical chunk, or an
    agent grounded an action on it. This is the successor to ``flag_conflict``: to
    flag a memory↔canonical disagreement, annotate the *memory* with class
    ``conflicts_with`` and reference the canonical chunk in ``evidence_refs``.

    **Non-mutating.** Lifecycle, state, confidence, and ranking are untouched —
    the signal is denormalised onto the record and surfaces on future recalls. If
    the core durable claim itself is actually *wrong or stale*, use
    ``supersede_memory`` (hard correction), not annotate.

    **Refused for corpus-anchored memory.** ``canonical`` and
    ``expertise_canonical`` records are refused — their content re-syncs from a
    source document, so the annotation would be lost on reindex. ``imported``
    records ARE annotatable, though ``supersede_memory`` / ``merge_memories``
    still refuse them. Reference the source via ``evidence_refs`` instead of
    annotating a refused record.

    Args:
        target_memory_id: id of the memory to annotate (e.g. `mem_abc123…`).
        annotation_class: one of stale / confirmed / rejected / corrected /
            grounded / conflicts_with / custom.
        content: ≤512-char justification — what the signal means.
        evidence_refs: optional supporting ids (memory ids, or a canonical chunk
            id for a ``conflicts_with`` annotation).

    Returns: a confirmation with the class and the record's annotation count.
    """
    import daecore.server as _s
    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.correction import (
        ANNOTATION_CLASSES,
        CorrectionError,
        annotate_record,
        is_annotate_denied,
    )

    _s._check_mcp_rate_limit('annotate_memory', ctx)
    if not target_memory_id or not isinstance(target_memory_id, str):
        return "ERROR: target_memory_id must be a non-empty string."
    if not annotation_class or not isinstance(annotation_class, str):
        return "ERROR: annotation_class must be a non-empty string."
    if annotation_class not in ANNOTATION_CLASSES:
        return (
            f"ERROR: annotation_class must be one of {sorted(ANNOTATION_CLASSES)}, "
            f"got {annotation_class!r}."
        )
    if not content or not isinstance(content, str):
        return "ERROR: content must be a non-empty string explaining the signal."

    store = _s._get_memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.ANNOTATE,
        store=store,
        target_memory_ids=[target_memory_id],
        annotation_class=annotation_class,
        content=content,
        evidence_refs=evidence_refs,
        evidence_ref_exists=_canonical_evidence_ref_exists,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return prepared.as_text()
    target_memory_id = prepared.target_memory_ids[0]
    assert prepared.annotation_class is not None
    annotation_class = prepared.annotation_class
    assert prepared.content is not None
    content = prepared.content
    evidence_refs = list(prepared.evidence_refs)
    target = store.get(target_memory_id)
    if target is None:
        return f"ERROR: memory record {target_memory_id!r} not found."
    if is_annotate_denied(target):
        return (
            f"REFUSED: `{target_memory_id}` is corpus-anchored "
            f"({target.epistemic_class}) — its content re-syncs from a source "
            "document, so an annotation would be lost on reindex. Reference the "
            "source via evidence_refs instead."
        )

    agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
    flagged, unavailable = _scan_new_content(content)

    try:
        result = annotate_record(
            store,
            target_memory_id,
            annotation_class=annotation_class,
            content=content,
            evidence_refs=evidence_refs,
            runtime=agent_runtime,
            session=agent_session,
            scanner_flagged=flagged,
            scanner_unavailable=unavailable,
            evidence_ref_exists=_canonical_evidence_ref_exists,
        )
    except CorrectionError as e:
        return f"ERROR: {e}"

    body = (
        f"Annotated `{target_memory_id}` [{annotation_class}]\n"
        f"  {content[:120] + ('…' if len(content) > 120 else '')}\n"
        f"  annotations on record: {result['annotation_count']}"
    )
    return _s._wrap_with_banner(
        'annotate_memory',
        body,
        hits=1,
        ms=None,
        count_label=('annotation', 'annotations'),
    )
