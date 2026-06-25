"""Correction MCP tools: daecore_supersede, daecore_revert_correction.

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


@mcp.tool()
@mcp_tool_guard('daecore_supersede')
def daecore_supersede(
    target_memory_id: str,
    correction_reason: str,
    new_content: str | None = None,
    evidence_refs: list[str] | None = None,
    ctx: Context | None = None,
) -> str:
    """Correct a wrong, stale, or refuted memory by retiring or replacing it.

    **Intent it answers:** "I recalled a memory, checked it against current
    reality, and it is wrong — fix it." This is the hard-correction primitive;
    it is the successor to the soft `resolve_conflict` nudge. The target is
    retired from recall and preserved on disk (lossless, reversible at any time
    via `daecore_revert_correction`).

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
    from daecore.memory import MemoryStore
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
    from daecore.memory.schema import MemoryState, utc_now

    _s._check_mcp_rate_limit('daecore_supersede', ctx)
    if not target_memory_id or not isinstance(target_memory_id, str):
        return "ERROR: target_memory_id must be a non-empty string."
    if not correction_reason or not isinstance(correction_reason, str):
        return "ERROR: correction_reason must be a non-empty string explaining the correction."

    config = _s._get_config()
    store = MemoryStore(config)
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
        prospective_id = memory_id(constrained, target.scope)
        if prospective_id == target.id:
            return (
                "ERROR: new_content is identical to the target memory. Change it, "
                "or omit new_content to retire the memory instead."
            )
        existed_before = store.get(prospective_id) is not None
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
            scope=target.scope,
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

    # Active reaping (fail-soft, outside the store lock): keep the index consistent
    # with the invariant that an embedding exists IFF the record is in a retrieval
    # state. The target is now terminal → reap its embedding; a replace winner is
    # now ACTIVE (minted hidden, so never projected) → project it. Re-load
    # post-commit (O(1) get) so the sync sees authoritative state.
    _s._sync_record_index_safe(store.get(target_memory_id))
    if result.get('winner_id'):
        _s._sync_record_index_safe(store.get(result['winner_id']))

    if result['mode'] == 'replace':
        body = (
            f"Superseded `{target_memory_id}` → replaced by `{result['winner_id']}`\n"
            f"  correction_id: {result['correction_id']}\n"
            f"  reason: {correction_reason[:120] + ('…' if len(correction_reason) > 120 else '')}\n"
            f"  reverse anytime: daecore_revert_correction({result['correction_id']!r})"
        )
    else:
        body = (
            f"Retired `{target_memory_id}` from recall (preserved on disk)\n"
            f"  correction_id: {result['correction_id']}\n"
            f"  reason: {correction_reason[:120] + ('…' if len(correction_reason) > 120 else '')}\n"
            f"  reverse anytime: daecore_revert_correction({result['correction_id']!r})"
        )
    return _s._wrap_with_banner(
        'daecore_supersede',
        body,
        hits=1,
        ms=None,
        count_label=('correction', 'corrections'),
    )


@mcp.tool()
@mcp_tool_guard('daecore_revert_correction')
def daecore_revert_correction(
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
        correction_id: the id returned by `daecore_supersede`.
        reason: optional note on why the correction is being undone.

    Returns: a confirmation with the restored target id and whether a
    replacement was retired.
    """
    import daecore.server as _s
    from daecore.memory import MemoryStore
    from daecore.memory.correction import CorrectionError, revert_correction

    _s._check_mcp_rate_limit('daecore_revert_correction', ctx)
    if not correction_id or not isinstance(correction_id, str):
        return "ERROR: correction_id must be a non-empty string."

    config = _s._get_config()
    store = MemoryStore(config)
    agent_runtime, agent_session = _s._extract_agent_attribution(ctx)

    try:
        result = revert_correction(
            store,
            correction_id,
            runtime=agent_runtime,
            session=agent_session,
            reason=reason,
        )
    except CorrectionError as e:
        return f"ERROR: {e}"

    # Active re-embed (fail-soft): the restored target was reaped at supersede →
    # re-project it (non-terminal now); a cycled-back replacement is now terminal →
    # reap it. The symmetric partner to the supersede reaper — together they keep
    # the embedding ⟺ retrieval-state invariant true incrementally.
    _s._sync_record_index_safe(store.get(result['target_id']))
    if result['replacement_retired'] and result.get('winner_id'):
        _s._sync_record_index_safe(store.get(result['winner_id']))

    body = (
        f"Reverted correction `{correction_id}`\n"
        f"  restored: `{result['target_id']}` (state={result['restored_state']})\n"
        f"  replacement retired: {result['replacement_retired']}"
    )
    return _s._wrap_with_banner(
        'daecore_revert_correction',
        body,
        hits=1,
        ms=None,
        count_label=('revert', 'reverts'),
    )


@mcp.tool()
@mcp_tool_guard('daecore_annotate')
def daecore_annotate(
    target_memory_id: str,
    annotation_class: str,
    content: str,
    evidence_refs: list[str] | None = None,
    ctx: Context | None = None,
) -> str:
    """Attach a non-mutating signal to a generated memory.

    **Intent it answers:** "I recalled a memory and want to record a signal about
    it WITHOUT changing it" — it's stale, I confirmed it, it conflicts with a
    canonical chunk, an agent grounded an action on it, etc. This is the successor
    to ``flag_conflict``: to flag a memory↔canonical disagreement, annotate the
    *memory* with class ``conflicts_with`` and reference the canonical chunk in
    ``evidence_refs``.

    **Non-mutating.** Lifecycle, state, confidence, and ranking are untouched —
    the signal is denormalised onto the record and surfaces on future recalls. If
    a memory is actually *wrong*, use ``daecore_supersede`` (hard correction), not
    annotate.

    **Generated-only.** Source-anchored memory (canonical / imported /
    expertise_canonical) is refused — its content re-syncs from a source document,
    so the annotation would be lost on reindex. Annotate the generated memory and
    reference the source via ``evidence_refs``.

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
    from daecore.memory import MemoryStore
    from daecore.memory.correction import (
        ANNOTATION_CLASSES,
        CorrectionError,
        annotate_record,
        is_source_anchored,
    )

    _s._check_mcp_rate_limit('daecore_annotate', ctx)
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

    config = _s._get_config()
    store = MemoryStore(config)
    target = store.get(target_memory_id)
    if target is None:
        return f"ERROR: memory record {target_memory_id!r} not found."
    if is_source_anchored(target):
        return (
            f"REFUSED: `{target_memory_id}` is source-anchored "
            f"({target.epistemic_class}). Annotate generated memory, not "
            "source-anchored records — reference the source via evidence_refs instead."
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
        )
    except CorrectionError as e:
        return f"ERROR: {e}"

    body = (
        f"Annotated `{target_memory_id}` [{annotation_class}]\n"
        f"  {content[:120] + ('…' if len(content) > 120 else '')}\n"
        f"  annotations on record: {result['annotation_count']}"
    )
    return _s._wrap_with_banner(
        'daecore_annotate',
        body,
        hits=1,
        ms=None,
        count_label=('annotation', 'annotations'),
    )
