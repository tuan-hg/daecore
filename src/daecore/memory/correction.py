"""Supersession-as-Correction (SAC) — the agent/operator-driven, per-record
hard-correction primitive.

SAC is the second (and only other) way a memory leaves recall, paired with
``forget``. Where ``forget`` removes content entirely, SAC is **lossless**: the
target's valid interval is closed and the row remains bi-temporally queryable,
available as a training
hard-negative, and reversible at any time. Equilibrium (a bounded
*recallable* set) without sacrificing the "brain without the forgetting flaw"
differentiator: only ``forget`` evicts content.

Two correction shapes share one mutation definition:

* **retire**            — supersede with no replacement (``superseded_by`` stays None)
* **correct-with-new**  — supersede the target in favour of a freshly authored record

Mirrored origins are refused because their content re-syncs from an external
source. Authored and derived records are owned here and may be corrected.

The field-mutation core (:func:`apply_supersession_fields`) is shared by every
correction shape so there is exactly one definition of "mark this record
superseded". SAC emits ``SUPERSEDED`` with a revert snapshot.
"""
from __future__ import annotations

import hashlib
import secrets
from datetime import datetime
from typing import Any

from daecore.memory.action_preflight import (
    MemoryActionValidationError,
    ensure_evidence_refs_available,
)
from daecore.memory.coordinate_runtime import correction_rights
from daecore.memory.lifecycle import is_qualifying_event, materialize_lifecycle
from daecore.memory.schema import (
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    format_time,
    parse_time,
    utc_now,
)

# Authorship chain lives in metadata (no schema bump): no v1 reader filters on it
# — revert keys off `correction_id`, authority is trivial — so a first-class
# column would be blast-radius with no consumer. Promote to a column if a future
# reader needs to query by author.
AUTHORS_KEY = 'authors'
_AUTHORS_CAP = 32  # bound a long correction lineage so it can't bloat a record

# Marker stamped on a replacement record authored by a correction-with-replacement.
# Revert consults it so it only ever cycles back a replacement THIS correction
# minted — never a pre-existing record that new_content happened to collapse onto.
SAC_REPLACEMENT_MARKER = '_sac_corrects'

# Marker on a replacement minted with a closed validity interval, cleared when
# the paired supersession activates it in the same atomic commit. Its
# presence on a still-hidden record marks an interrupted correction a content-
# addressed retry (or a doctor sweep) can complete — and distinguishes the record
# from a genuinely retired revision.
SAC_PENDING_WINNER_MARKER = '_sac_pending_winner'

# Denormalized correction provenance stamped on the WINNER at supersede time:
# which memory it corrected + why + the correction id. Recall surfaces this O(1)
# ("corrected mem_X: <reason>") without scanning the event log — same rationale as
# the authors/annotations denormalization. The reason otherwise lives only on the
# SUPERSEDED event (keyed by the loser), so a winner→reason join would be O(events).
# A 1→1 correction stamps a scalar ``target_id``; an N→1 merge stamps a
# ``target_ids`` list (see merge_records).
SAC_CORRECTION_PROVENANCE_KEY = '_sac_correction'

# Marker stamped on a winner authored by an N→1 MERGE (the sorted list of merged
# target ids). Revert consults it for two jobs the scalar SAC_REPLACEMENT_MARKER
# can't do: (1) confirm the winner is one THIS merge minted, and (2) select the
# merge revert mode — cycle the winner back as a PURE RETIRE (superseded_by=None),
# because a merged winner has no single predecessor to point at, unlike a 1→1
# replacement which points back at its one restored target.
SAC_MERGE_MARKER = '_sac_merges'

# Annotate — non-mutating signals denormalised onto the record (capped) so recall
# surfaces them O(1) without scanning the event log. The FIFO cap is also the
# structural rate-cap: a record cannot accumulate unbounded annotations.
ANNOTATIONS_KEY = 'annotations'
_ANNOTATIONS_CAP = 16

# Stale-archive sibling of ANNOTATIONS_KEY. An annotation is a judgment about a
# specific body (confirmed/rejected/corrected describe the text it was attached
# to), so when an import re-sync rebuilds a record with NEW content the live
# annotations move here instead of silently re-attaching to text the operator
# never judged. No live reader consults this key — annotations_for /
# annotation_summary read ANNOTATIONS_KEY only — it exists so the operator
# signal stays auditable after a content-changing re-sync. Bounded by the same
# FIFO cap as the live list.
ANNOTATIONS_STALE_KEY = 'annotations_stale'
_ANNOTATION_CONTENT_MAX = 512
ANNOTATION_CLASSES = frozenset({
    'stale', 'confirmed', 'rejected', 'corrected',
    'grounded', 'conflicts_with', 'custom',
})

_REASON_MAX = 256


class CorrectionError(ValueError):
    """A supersede/revert was structurally refused — unknown/already-superseded
    target, source-anchored class, or unknown correction."""


def _recheck_evidence_refs(
    records: dict[str, MemoryRecord],
    evidence_refs: list[str] | None,
    evidence_ref_exists: Any | None,
) -> None:
    try:
        ensure_evidence_refs_available(
            records,
            evidence_refs,
            evidence_ref_exists,
        )
    except MemoryActionValidationError as exc:
        raise CorrectionError(str(exc)) from exc


def is_source_anchored(record: MemoryRecord) -> bool:
    """Return whether external source authority denies supersede/merge."""

    supersede, _merge, _annotate = correction_rights(
        origin=record.origin.value,
        is_corpus=False,
    )
    return not supersede


def is_annotate_denied(record: MemoryRecord) -> bool:
    """Return whether origin authority denies a non-mutating annotation."""

    _supersede, _merge, annotate = correction_rights(
        origin=record.origin.value,
        is_corpus=False,
    )
    return not annotate


def new_correction_id(target_id: str, now: datetime, reason: str) -> str:
    """Unique id for one correction event — a write-once handle, NOT a
    content-addressed id (corrections are never deduped by id, unlike `mem_`).
    A random nonce is mixed in so two corrections of the same target with the
    same reason at the same timestamp cannot collide: without it, a
    supersede→revert→re-supersede with an identical injected ``now`` would reuse
    the id and ``_already_reverted`` would then refuse the second revert."""
    key = f'{target_id}|{format_time(now)}|{reason}|{secrets.token_hex(8)}'
    return 'corr_' + hashlib.sha256(key.encode('utf-8')).hexdigest()[:16]


# --------------------------------------------------------------------------
# Authorship chain (metadata['authors'])
# --------------------------------------------------------------------------

def build_author_entry(
    *,
    runtime: str | None,
    session: str | None,
    action: str,
    now: datetime,
    correction_id: str | None = None,
) -> dict[str, Any]:
    """One authorship-chain entry. `action` is one of authored/superseded/reverted."""
    entry: dict[str, Any] = {
        'runtime': runtime or 'unknown',
        'session': session,
        'action': action,
        'at': format_time(now),
    }
    if correction_id:
        entry['correction_id'] = correction_id
    return entry


def author_chain(record: MemoryRecord) -> list[dict[str, Any]]:
    return list((record.metadata or {}).get(AUTHORS_KEY) or [])


def append_author(record: MemoryRecord, entry: dict[str, Any]) -> None:
    """Append `entry` to the record's authorship chain (FIFO-capped)."""
    chain = author_chain(record)
    chain.append(entry)
    if len(chain) > _AUTHORS_CAP:
        chain = chain[-_AUTHORS_CAP:]
    meta = dict(record.metadata or {})
    meta[AUTHORS_KEY] = chain
    record.metadata = meta


# --------------------------------------------------------------------------
# Revert snapshot — the exact pre-mutation fields revert restores
# --------------------------------------------------------------------------

def capture_snapshot(record: MemoryRecord) -> dict[str, Any]:
    """Snapshot the fields revert must restore, taken BEFORE any mutation.

    Captured up front, never after a partial mutation."""
    return {
        'superseded_by': record.superseded_by,
        'superseded_at': format_time(record.superseded_at) if record.superseded_at else None,
        'invalid_at': format_time(record.invalid_at) if record.invalid_at else None,
    }


def _restore_snapshot(record: MemoryRecord, snapshot: dict[str, Any], *, now: datetime) -> None:
    record.superseded_by = snapshot.get('superseded_by')
    record.superseded_at = (
        parse_time(snapshot['superseded_at']) if snapshot.get('superseded_at') else None
    )
    record.invalid_at = (
        parse_time(snapshot['invalid_at']) if snapshot.get('invalid_at') else None
    )
    record.updated_at = now


def _matches_correction_revision(
    record: MemoryRecord,
    event: MemoryEvent,
    winner_id: str | None,
) -> bool:
    """Return whether ``record`` is still closed by exactly ``event``."""

    return (
        not record.is_current
        and record.invalid_at == event.created_at
        and record.superseded_by == winner_id
    )


# --------------------------------------------------------------------------
# The single "mark this record superseded" definition
# --------------------------------------------------------------------------

def apply_supersession_fields(
    target: MemoryRecord,
    winner: MemoryRecord | None,
    *,
    now: datetime,
) -> None:
    """Close ``target``'s validity interval and link an optional successor.

    Mutates in place; does NOT persist and does NOT emit events — callers own
    persistence and event semantics. The lifecycle fields are deliberately
    untouched: they are derived from the revision's events, and closing a
    validity interval is not one of them.

    ``winner=None`` is a pure retire: the interval closes without claiming a
    successor. A replacement sets both successor fields.
    """
    target.invalid_at = now
    target.superseded_by = winner.id if winner is not None else None
    target.superseded_at = now if winner is not None else None
    target.updated_at = now
    if winner is not None:
        winner.linked_memory_ids = sorted(set(winner.linked_memory_ids).union([target.id]))
        winner.updated_at = now


# --------------------------------------------------------------------------
# Atomic correction commit — record mutation(s) + the correction event in ONE
# store-lock hold. Reversibility is by construction only if the state change and
# the event that carries its revert snapshot are durable together.
# --------------------------------------------------------------------------

def _commit_correction_under_lock(store: Any, mutate) -> Any:
    """Persist a correction's records, events, and projections atomically.

    ``mutate(records)`` receives the record map read fresh INSIDE the lock (never a
    stale pre-lock copy), enforces its preconditions — raising ``CorrectionError``
    to abort with nothing written — mutates the intended records in place, and
    returns ``(events, result, changed)`` where ``changed`` lists exactly the
    records it mutated. Only those rows are written — the closure is the
    authority on what it touched, so the commit never has to diff the whole
    store. The SQLCipher backend commits those rows, their audit events, and
    projection obligations in one ``BEGIN IMMEDIATE`` transaction.
    """
    with store._locked():
        records = store._backend._read_records()
        events, result, changed = mutate(records)
        # Defensive dedup: a closure may report the same record twice (e.g. a
        # target that is also the cycle-back winner in a pathological chain).
        changed = list({id(record): record for record in changed}.values())
        from daecore.memory.validation import validate_record

        for record in changed:
            validate_record(record)
        store._backend.commit_correction(changed, events)
    return result


# --------------------------------------------------------------------------
# Supersede (SAC entry point)
# --------------------------------------------------------------------------

def supersede_record(
    store: Any,
    target_id: str,
    *,
    reason: str,
    winner: MemoryRecord | None = None,
    winner_created: bool = False,
    activate_winner: bool = False,
    runtime: str | None = None,
    session: str | None = None,
    evidence_refs: list[str] | None = None,
    evidence_ref_exists: Any | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Retire ``target_id`` from recall, losslessly and reversibly.

    With ``winner``, record it as the replacement and link the lineage; without,
    a pure retire. ``winner_created`` MUST be True only when ``winner`` is a
    genuinely new record this correction authored (never one ``new_content``
    collapsed onto a pre-existing memory) — it stamps a cycle-back marker so
    revert retires exactly that replacement and never a bystander.

    ``activate_winner`` closes the replace crash-window: the caller mints the
    replacement with a closed interval plus the pending marker so a crash
    before this commit leaves it out of recall, then sets ``activate_winner`` so
    THIS commit flips the pending winner to ACTIVE in the SAME write that hides
    the target — recall never sees both. The flip is gated on the pending marker,
    so it never activates a pre-existing record ``new_content`` collapsed onto.

    Refuses missing/already-superseded targets and source-anchored classes.
    Emits one rich ``SUPERSEDED`` event carrying ``correction_id`` and the revert
    snapshot.

    Returns ``{correction_id, target_id, winner_id, mode}`` where mode is
    ``retire`` or ``replace``.
    """
    now = now or utc_now()
    reason = (reason or '').strip()
    if not reason:
        raise CorrectionError('supersede requires a non-empty correction reason')
    reason = reason[:_REASON_MAX]

    if winner is not None and winner.id == target_id:
        raise CorrectionError('a record cannot supersede itself')

    correction_id = new_correction_id(target_id, now, reason)
    winner_id = winner.id if winner is not None else None

    def _mutate(records):
        _recheck_evidence_refs(records, evidence_refs, evidence_ref_exists)
        # Re-read + validate the target INSIDE the commit lock so the precondition
        # is authoritative against a concurrent supersede/forget, not stale.
        target = records.get(target_id)
        if target is None:
            raise CorrectionError(f'supersede target {target_id!r} not found')
        if not target.is_current:
            raise CorrectionError(
                f'{target_id!r} is already retired; '
                'nothing to supersede'
            )
        if is_source_anchored(target):
            raise CorrectionError(
                f'{target_id!r} is source-anchored ({target.origin.value}); edit the '
                'source document instead — a supersede would be undone by the next reindex'
            )
        snapshot = capture_snapshot(target)  # fresh, BEFORE mutation
        # Mutate the record objects that live in `records` so the write persists
        # them; fall back to the passed winner only for its id if it vanished
        # (concurrent forget) — its back-link simply won't persist, which is fine.
        fresh_winner = records.get(winner_id) if winner_id is not None else None
        winner_for_fields = fresh_winner if fresh_winner is not None else winner
        apply_supersession_fields(target, winner_for_fields, now=now)
        winner_activated = False
        if fresh_winner is not None:
            wmeta = dict(fresh_winner.metadata or {})
            if (
                activate_winner
                and not fresh_winner.is_current
                and wmeta.get(SAC_PENDING_WINNER_MARKER) == target.id
            ):
                # The replacement was minted with a closed interval so a crash
                # before this commit kept it out of recall. Activate it in the SAME
                # write that hides the target — recall never sees both — and drop
                # the pending marker now the correction has completed. Gated on the
                # marker, so a pre-existing record new_content collapsed onto (no
                # marker) is never resurrected here.
                fresh_winner.invalid_at = None
                fresh_winner.superseded_by = None
                fresh_winner.superseded_at = None
                wmeta.pop(SAC_PENDING_WINNER_MARKER, None)
                fresh_winner.updated_at = now
                winner_activated = True
            if winner_created or winner_activated:
                # Cycle-back marker so revert retires exactly this authored
                # replacement, never a pre-existing record new_content collapsed
                # onto. Set on a first-try mint (winner_created) AND on a retry that
                # re-finds the hidden pending winner and activates it
                # (winner_activated) — the retry has winner_created=False because the
                # record already exists, so without this the cycle-back would be lost.
                wmeta[SAC_REPLACEMENT_MARKER] = target.id
                # Denormalized provenance so recall surfaces "corrected mem_X:
                # <reason>" on the winner O(1) (the reason lives only on the
                # SUPERSEDED event otherwise). See SAC_CORRECTION_PROVENANCE_KEY.
                wmeta[SAC_CORRECTION_PROVENANCE_KEY] = {
                    'target_id': target.id,
                    'reason': reason,
                    'correction_id': correction_id,
                    'at': format_time(now),
                }
            fresh_winner.metadata = wmeta
        append_author(target, build_author_entry(
            runtime=runtime, session=session, action='superseded',
            now=now, correction_id=correction_id,
        ))
        event = MemoryEvent(
            record_id=target.id,
            event_type=MemoryEventType.SUPERSEDED,
            created_at=now,
            reason=reason,
            metadata={
                'correction_id': correction_id,
                'target_id': target.id,
                'winner_id': winner_id,
                'replacement_created': bool(winner_id is not None and winner_created),
                'winner_activated': winner_activated,
                'snapshot': snapshot,
                'evidence_refs': list(evidence_refs or []),
                'runtime': runtime,
                'session': session,
            },
        )
        result = {
            'correction_id': correction_id,
            'target_id': target.id,
            'winner_id': winner_id,
            'mode': 'replace' if winner_id is not None else 'retire',
        }
        # fresh_winner (when present) took supersession back-links and possibly
        # the activation flip; a vanished winner mutated only a stale copy.
        changed = [target] if fresh_winner is None else [target, fresh_winner]
        return [event], result, changed

    result = _commit_correction_under_lock(store, _mutate)
    # The near-dup shadow sink must not keep wording the store's governance
    # just corrected. Runs AFTER the commit lock releases (the sink's path
    # lock never nests inside the store's critical section); the correction
    # stands either way, but a failed rewrite leaves a durable obligation
    # the next sweep or correction retries instead of a lost stderr line.
    from daecore.observability import near_dup_shadow
    near_dup_shadow.redact_records_durably([target_id])
    return result


# --------------------------------------------------------------------------
# Merge (N→1 supersede — the multi-target sibling of supersede_record)
# --------------------------------------------------------------------------

def merge_records(
    store: Any,
    target_ids: list[str],
    *,
    reason: str,
    winner: MemoryRecord,
    winner_created: bool = False,
    activate_winner: bool = False,
    runtime: str | None = None,
    session: str | None = None,
    evidence_refs: list[str] | None = None,
    evidence_ref_exists: Any | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Merge ≥2 memories into one winner — supersede every target in favour of a
    single consolidated replacement, atomically, under one correction id.

    The N→1 sibling of :func:`supersede_record`. Each target is hidden from recall
    (lossless, preserved on disk) and back-linked to ``winner``; the winner carries
    multi-valued provenance (every merged target id) plus :data:`SAC_MERGE_MARKER`,
    so a later :func:`revert_correction` restores ALL targets and retires the winner
    as a pure retire. All N interval closures, events, and winner activation land
    in one SQLCipher transaction.

    ``winner`` is required (a merge always replaces); ``winner.id`` must not be a
    target; ≥2 distinct targets are required (one target is a plain supersede, not a
    merge). ``winner_created`` / ``activate_winner`` carry the same crash-window
    semantics as :func:`supersede_record`: the caller mints the winner HIDDEN, and
    this commit flips it ACTIVE in the same write that hides the targets, gated on
    the pending marker so a pre-existing record ``new_content`` collapsed onto is
    never resurrected or marked.

    Refuses missing / already-retired / source-anchored targets. Emits one
    ``SUPERSEDED`` event per target (all sharing ``correction_id`` and carrying
    ``merge=True`` + the full ``merge_targets`` list + that target's revert
    snapshot). Returns ``{correction_id, target_ids, winner_id, mode='merge'}``.
    """
    now = now or utc_now()
    reason = (reason or '').strip()
    if not reason:
        raise CorrectionError('merge requires a non-empty correction reason')
    reason = reason[:_REASON_MAX]
    if winner is None:
        raise CorrectionError('merge requires a winner record')
    targets = sorted(dict.fromkeys(target_ids or []))  # distinct, deterministic order
    if len(targets) < 2:
        raise CorrectionError('merge requires at least 2 distinct target memory ids')
    if winner.id in targets:
        raise CorrectionError('a record cannot be a merge target of itself')

    correction_id = new_correction_id('+'.join(targets), now, reason)
    winner_id = winner.id

    def _mutate(records):
        _recheck_evidence_refs(records, evidence_refs, evidence_ref_exists)
        # Mutate the winner object that lives in `records` so winner-side writes
        # (linked_memory_ids, activation, markers) persist; fall back to the passed
        # winner only if it vanished (concurrent forget) — its back-links then
        # simply won't persist, same benign fallback as supersede.
        fresh_winner = records.get(winner_id)
        winner_for_fields = fresh_winner if fresh_winner is not None else winner

        # Validate EVERY target before mutating ANY — a refusal aborts the whole
        # merge with nothing written (all-or-nothing; a torn merge never persists).
        resolved: list[MemoryRecord] = []
        for tid in targets:
            target = records.get(tid)
            if target is None:
                raise CorrectionError(f'merge target {tid!r} not found')
            if not target.is_current:
                raise CorrectionError(
                    f'{tid!r} is already retired; '
                    'nothing to merge'
                )
            if is_source_anchored(target):
                raise CorrectionError(
                    f'{tid!r} is source-anchored ({target.origin.value}); edit the '
                    'source document instead — a merge would be undone by the next reindex'
                )
            resolved.append(target)

        attributed = {
            target.workspace_id
            for target in resolved
            if target.workspace_id is not None
        }
        if len(attributed) > 1:
            raise CorrectionError(
                "merge targets have different workspace attributions"
            )

        # All validated — hide each target and emit its SUPERSEDED event (carrying
        # its own pre-mutation snapshot, captured BEFORE the field mutation).
        events: list[MemoryEvent] = []
        for target in resolved:
            snapshot = capture_snapshot(target)
            apply_supersession_fields(target, winner_for_fields, now=now)
            append_author(target, build_author_entry(
                runtime=runtime, session=session, action='superseded',
                now=now, correction_id=correction_id,
            ))
            events.append(MemoryEvent(
                record_id=target.id,
                event_type=MemoryEventType.SUPERSEDED,
                created_at=now,
                reason=reason,
                metadata={
                    'correction_id': correction_id,
                    'target_id': target.id,
                    'winner_id': winner_id,
                    'merge': True,
                    'merge_targets': list(targets),
                    'replacement_created': bool(winner_created),
                    'snapshot': snapshot,
                    'evidence_refs': list(evidence_refs or []),
                    'runtime': runtime,
                    'session': session,
                },
            ))

        # Winner side: activate the hidden mint (gated on the pending marker, so a
        # pre-existing record new_content collapsed onto is never resurrected), then
        # stamp the merge marker + multi-valued provenance.
        winner_activated = False
        if fresh_winner is not None:
            wmeta = dict(fresh_winner.metadata or {})
            if (
                activate_winner
                and not fresh_winner.is_current
                and wmeta.get(SAC_PENDING_WINNER_MARKER) in targets
            ):
                fresh_winner.invalid_at = None
                fresh_winner.superseded_by = None
                fresh_winner.superseded_at = None
                wmeta.pop(SAC_PENDING_WINNER_MARKER, None)
                fresh_winner.updated_at = now
                winner_activated = True
            if winner_created or winner_activated:
                # Cycle-back + mode marker for revert, and denormalized provenance so
                # recall surfaces "merged mem_A, mem_B: <reason>" O(1). Gated on
                # created/activated so a collapse onto a pre-existing record (no
                # mint) is never marked — revert then leaves that bystander alone.
                wmeta[SAC_MERGE_MARKER] = list(targets)
                wmeta[SAC_CORRECTION_PROVENANCE_KEY] = {
                    'target_ids': list(targets),
                    'reason': reason,
                    'correction_id': correction_id,
                    'at': format_time(now),
                }
            fresh_winner.metadata = wmeta

        result = {
            'correction_id': correction_id,
            'target_ids': list(targets),
            'winner_id': winner_id,
            'mode': 'merge',
        }
        changed = list(resolved) if fresh_winner is None else [*resolved, fresh_winner]
        return events, result, changed

    result = _commit_correction_under_lock(store, _mutate)
    # Same shadow hygiene as supersede_record: every merged-away target's
    # captured wording is corrected content now. After the lock; a failed
    # rewrite persists as an obligation rather than vanishing with stderr.
    from daecore.observability import near_dup_shadow
    near_dup_shadow.redact_records_durably(list(target_ids))
    return result


# --------------------------------------------------------------------------
# Revert (reversibility primitive)
# --------------------------------------------------------------------------

def _find_supersession_events(store: Any, correction_id: str) -> list[MemoryEvent]:
    """Every SUPERSEDED event bearing this correction_id — exactly one for a 1→1
    supersede, one per merged target for an N→1 merge (all share the id). Correction
    ids are unique and content-migration SUPERSEDED events carry no correction_id,
    so this never collides with a non-SAC supersession."""
    return [
        event for event in store.list_events()
        if event.event_type == MemoryEventType.SUPERSEDED
        and (event.metadata or {}).get('correction_id') == correction_id
    ]


def _already_reverted(store: Any, correction_id: str) -> bool:
    return any(
        event.event_type == MemoryEventType.CORRECTION_REVERTED
        and (event.metadata or {}).get('correction_id') == correction_id
        for event in store.list_events()
    )


def revert_correction(
    store: Any,
    correction_id: str,
    *,
    runtime: str | None = None,
    session: str | None = None,
    reason: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Undo a supersession at any time, restoring the target from its revert
    snapshot. If the correction authored a replacement, the replacement is
    cycled back (itself retired, pointing at the restored original). Idempotent:
    a second revert of the same correction is refused.

    An N→1 merge correction is dispatched to the multi-target path, which restores
    EVERY merged target and retires the consolidated winner as a pure retire (it
    has no single predecessor to point back at).

    Restores the TARGET exactly to its pre-supersession state. It does not unwind
    winner-side write residue (the back-link added to a replacement's
    ``linked_memory_ids``, or reinforcement side effects when ``new_content``
    collapsed onto an existing record) — acceptable because ``linked_memory_ids``
    is not a recall filter and a cycled-back replacement is itself retired."""
    now = now or utc_now()

    events = _find_supersession_events(store, correction_id)
    if not events:
        raise CorrectionError(f'no supersession found for correction {correction_id!r}')
    if _already_reverted(store, correction_id):
        raise CorrectionError(f'correction {correction_id!r} has already been reverted')

    # An N→1 merge wrote one SUPERSEDED event per target (all carrying merge=True);
    # restoring it takes the multi-target path. A 1→1 supersede stays on the single
    # path below, byte-for-byte unchanged.
    if any((e.metadata or {}).get('merge') for e in events):
        return _revert_merge(
            store, correction_id, events,
            runtime=runtime, session=session, reason=reason, now=now,
        )

    event = events[0]
    meta = event.metadata or {}
    target_id = meta['target_id']
    winner_id = meta.get('winner_id')
    # A replacement authored by THIS correction must be cycled back on revert.
    # `replacement_created` is true only on a first-try mint (winner_created); the
    # self-heal RETRY path re-finds the hidden winner (winner_created=False) and
    # ACTIVATES it (winner_activated=True), authoring it just the same. Keying off
    # `replacement_created` alone would skip the cycle-back on that retry path and
    # leave the target restored alongside a still-active replacement (a fork). Both
    # signals are persisted on the SUPERSEDED event; consume both. The inner guard
    # still confirms SAC_REPLACEMENT_MARKER so a bystander new_content collapsed
    # onto is never retired.
    cycle_back_winner = bool(
        (meta.get('replacement_created') or meta.get('winner_activated')) and winner_id
    )

    def _mutate(records):
        target = records.get(target_id)
        if target is None:
            raise CorrectionError(f"correction {correction_id!r} target {target_id!r} not found")
        if not _matches_correction_revision(target, event, winner_id):
            raise CorrectionError(
                f"correction {correction_id!r} no longer owns target "
                f"{target.id!r}; refusing to overwrite its current revision"
            )
        if cycle_back_winner:
            # Fail-closed against forking the chain: if this correction's authored
            # replacement was ITSELF later superseded by a FURTHER correction,
            # restoring the target now would leave it active alongside that live
            # successor. Refuse — revert the newer correction first (LIFO). A winner
            # superseded back onto the same target (a crashed prior revert's cycle-back,
            # superseded_by == target_id) or pure-retired (None) is not a live fork.
            w = records.get(winner_id)
            if (
                w is not None
                and (w.metadata or {}).get(SAC_REPLACEMENT_MARKER) == target_id
                and not w.is_current
                and w.superseded_by not in (None, target_id)
            ):
                raise CorrectionError(
                    f"correction {correction_id!r}: its replacement {winner_id!r} was itself "
                    f"superseded (by {w.superseded_by!r}); revert that newer correction first "
                    'to avoid forking the chain'
                )
        _restore_snapshot(target, meta['snapshot'], now=now)
        append_author(target, build_author_entry(
            runtime=runtime, session=session, action='reverted',
            now=now, correction_id=correction_id,
        ))
        changed = [target]
        if cycle_back_winner:
            winner = records.get(winner_id)
            # Cycle back only a replacement THIS correction authored (marked at
            # supersede time). Guards the rare case where new_content collapsed onto
            # a pre-existing record — that shared record must not be retired here.
            if (
                winner is not None
                and winner.is_current
                and (winner.metadata or {}).get(SAC_REPLACEMENT_MARKER) == target.id
            ):
                # Cycle the authored replacement back out of recall, pointing at the
                # restored original (lossless — the replacement is retired, not deleted).
                apply_supersession_fields(winner, target, now=now)
                append_author(winner, build_author_entry(
                    runtime=runtime, session=session, action='reverted',
                    now=now, correction_id=correction_id,
                ))
                changed.append(winner)
        event_out = MemoryEvent(
            record_id=target.id,
            event_type=MemoryEventType.CORRECTION_REVERTED,
            created_at=now,
            reason=(reason or '').strip()[:_REASON_MAX] or None,
            metadata={
                'correction_id': correction_id,
                'target_id': target.id,
                'winner_id': winner_id,
                'runtime': runtime,
                'session': session,
            },
        )
        result = {
            'correction_id': correction_id,
            'target_id': target.id,
            'restored_attention': (
                attention.value
                if (attention := target.attention_state(now))
                else None
            ),
            'restored_current': target.is_current,
            'replacement_retired': cycle_back_winner,
            'winner_id': winner_id,
        }
        return [event_out], result, changed

    return _commit_correction_under_lock(store, _mutate)


def _revert_merge(
    store: Any,
    correction_id: str,
    events: list[MemoryEvent],
    *,
    runtime: str | None,
    session: str | None,
    reason: str | None,
    now: datetime,
) -> dict[str, Any]:
    """Restore EVERY target of an N→1 merge and retire the consolidated winner.

    Restores all targets and retires the winner in one SQLCipher transaction. The winner
    is a PURE RETIRE (``superseded_by=None``): a merged winner has no single
    predecessor to point at. All-or-nothing: if any target can no longer be cleanly
    restored (forgotten, or already restored), the whole revert refuses with nothing
    written — a partially-reverted merge (winner gone but only some parents back)
    would be incoherent.
    """
    winner_id = (events[0].metadata or {}).get('winner_id')
    # Each merged target restores from ITS OWN event's snapshot (targets were
    # authored at different times / had different facet stamps). Keyed by target id.
    snap_by_target = {
        (e.metadata or {})['target_id']: (e.metadata or {})['snapshot']
        for e in events
    }
    event_by_target = {
        (e.metadata or {})['target_id']: e
        for e in events
    }

    def _mutate(records):
        # Fail-closed against forking the chain: if the consolidated winner was
        # ITSELF later superseded by a further correction, restoring all merged
        # targets now would leave them active alongside that live successor. Refuse
        # — revert the newer correction first. A winner pure-retired with no successor
        # (superseded_by None, e.g. by this revert's own crashed retry) is not a fork.
        _w = records.get(winner_id) if winner_id else None
        if (
            _w is not None
            and (_w.metadata or {}).get(SAC_MERGE_MARKER)
            and not _w.is_current
            and _w.superseded_by is not None
        ):
            raise CorrectionError(
                f"merge {correction_id!r}: the consolidated record {winner_id!r} was itself "
                f"superseded (by {_w.superseded_by!r}); revert that newer correction first "
                'to avoid forking the chain'
            )
        # Validate every target before mutating any (all-or-nothing). A SUPERSEDED
        # record can't be re-superseded, so the only ways out of SUPERSEDED are this
        # revert or a forget — both leave state != SUPERSEDED, which this guard
        # catches (also the idempotency guard: a second revert finds them restored).
        resolved: list[MemoryRecord] = []
        for tid in snap_by_target:
            target = records.get(tid)
            if target is None:
                raise CorrectionError(
                    f"merge {correction_id!r} target {tid!r} not found"
                )
            if not _matches_correction_revision(
                target,
                event_by_target[tid],
                winner_id,
            ):
                raise CorrectionError(
                    f"merge {correction_id!r} no longer owns target {tid!r}; "
                    'refusing to overwrite its current revision'
                )
            resolved.append(target)

        events_out: list[MemoryEvent] = []
        for target in resolved:
            _restore_snapshot(target, snap_by_target[target.id], now=now)
            append_author(target, build_author_entry(
                runtime=runtime, session=session, action='reverted',
                now=now, correction_id=correction_id,
            ))
            events_out.append(MemoryEvent(
                record_id=target.id,
                event_type=MemoryEventType.CORRECTION_REVERTED,
                created_at=now,
                reason=(reason or '').strip()[:_REASON_MAX] or None,
                metadata={
                    'correction_id': correction_id,
                    'target_id': target.id,
                    'winner_id': winner_id,
                    'merge': True,
                    'runtime': runtime,
                    'session': session,
                },
            ))

        # Retire the shared winner ONCE — pure retire (no single predecessor). Gated
        # on SAC_MERGE_MARKER + this correction's id in the winner's provenance, so a
        # bystander new_content collapsed onto (unmarked) is left untouched, exactly
        # as the single path guards its cycle-back with SAC_REPLACEMENT_MARKER.
        winner_retired = False
        if winner_id:
            winner = records.get(winner_id)
            prov = (winner.metadata or {}).get(SAC_CORRECTION_PROVENANCE_KEY) if winner else None
            if (
                winner is not None
                and winner.is_current
                and (winner.metadata or {}).get(SAC_MERGE_MARKER)
                and prov is not None
                and prov.get('correction_id') == correction_id
            ):
                apply_supersession_fields(winner, None, now=now)
                append_author(winner, build_author_entry(
                    runtime=runtime, session=session, action='reverted',
                    now=now, correction_id=correction_id,
                ))
                winner_retired = True

        changed = list(resolved)
        if winner_retired:
            changed.append(winner)
        result = {
            'correction_id': correction_id,
            # `target_id` (scalar) kept for result-shape parity with single revert;
            # `target_ids` is the full restored set.
            'target_id': resolved[0].id,
            'target_ids': [t.id for t in resolved],
            'restored_attention': (
                attention.value
                if (attention := resolved[0].attention_state(now))
                else None
            ),
            'restored_current': resolved[0].is_current,
            'replacement_retired': winner_retired,
            'winner_id': winner_id,
            'mode': 'merge',
        }
        return events_out, result, changed

    return _commit_correction_under_lock(store, _mutate)


# --------------------------------------------------------------------------
# Annotate (non-mutating signal)
# --------------------------------------------------------------------------

def annotations_for(record: MemoryRecord) -> list[dict[str, Any]]:
    return list((record.metadata or {}).get(ANNOTATIONS_KEY) or [])


def _append_annotation(record: MemoryRecord, entry: dict[str, Any]) -> None:
    chain = annotations_for(record)
    chain.append(entry)
    if len(chain) > _ANNOTATIONS_CAP:
        chain = chain[-_ANNOTATIONS_CAP:]
    meta = dict(record.metadata or {})
    meta[ANNOTATIONS_KEY] = chain
    record.metadata = meta


def annotation_summary(record: MemoryRecord) -> list[dict[str, Any]]:
    """Compact per-record annotation signals for recall surfacing — class +
    content (already capped) + when, oldest→newest. Empty list when none.
    """
    return [
        {'class': a.get('class'), 'content': a.get('content'), 'at': a.get('at')}
        for a in annotations_for(record)
    ]


def correction_summary(record: MemoryRecord) -> dict[str, Any] | None:
    """Correction provenance for recall surfacing on a WINNER: which memory/memories
    this record corrected and why. Denormalized at supersede/merge
    (SAC_CORRECTION_PROVENANCE_KEY) so this is an O(1) metadata read — no event-log
    scan. None when the record superseded nothing (the common case).

    A 1→1 correction carries a scalar ``corrected_memory_id``; an N→1 merge carries
    a ``corrected_memory_ids`` list AND a scalar ``corrected_memory_id`` (its first
    entry) so a scalar-only consumer still sees a corrected id."""
    prov = (record.metadata or {}).get(SAC_CORRECTION_PROVENANCE_KEY)
    if not prov:
        return None
    summary = {
        'reason': prov.get('reason'),
        'correction_id': prov.get('correction_id'),
        'at': prov.get('at'),
    }
    merged = prov.get('target_ids')
    if merged is not None:
        summary['corrected_memory_ids'] = list(merged)
        summary['corrected_memory_id'] = merged[0] if merged else None
    else:
        summary['corrected_memory_id'] = prov.get('target_id')
    return summary


def annotate_record(
    store: Any,
    target_id: str,
    *,
    annotation_class: str,
    content: str,
    evidence_refs: list[str] | None = None,
    runtime: str | None = None,
    session: str | None = None,
    evidence_ref_exists: Any | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Record a non-mutating signal against a memory record.

    Denormalises a capped entry onto the record (so recall surfaces it O(1)) and
    appends an ``ANNOTATED`` audit event. Content and facet confidence are
    deliberately untouched — a memory that is *wrong* is fixed with supersede,
    not nudged. A ``grounded``/``confirmed`` annotation is an explicit
    assessment and so resets the dormancy anchor; every other class leaves the
    lifecycle alone. Refused only for the corpus-anchored
    classes (``canonical`` / ``expertise_canonical``): their content re-syncs
    from the source, so the signal would be lost; reference the source via
    ``evidence_refs`` (e.g. a canonical chunk id) instead. ``imported`` records
    ARE annotatable, though ``supersede_record`` / ``merge_records`` still
    refuse them. This is the replacement for ``flag_conflict``'s
    ``conflicts_with`` use.
    """
    now = now or utc_now()
    if annotation_class not in ANNOTATION_CLASSES:
        raise CorrectionError(
            f'unknown annotation_class {annotation_class!r}; '
            f'expected one of {sorted(ANNOTATION_CLASSES)}'
        )
    content = (content or '').strip()
    if not content:
        raise CorrectionError('annotate requires non-empty content')
    content = content[:_ANNOTATION_CONTENT_MAX]

    def _mutate(records):
        _recheck_evidence_refs(records, evidence_refs, evidence_ref_exists)
        # Read + mutate the target under the commit lock so a concurrent supersede
        # (or another annotate) is never clobbered by a stale whole-record write —
        # the same hazard the supersede/revert atomic commit closes.
        target = records.get(target_id)
        if target is None:
            raise CorrectionError(f'annotate target {target_id!r} not found')
        if is_annotate_denied(target):
            raise CorrectionError(
                f'{target_id!r} is source-anchored ({target.origin.value}); its '
                'content re-syncs from a source document, so an annotation would be '
                'lost on reindex — reference the source via evidence_refs instead'
            )
        entry: dict[str, Any] = {
            'class': annotation_class,
            'content': content,
            'evidence_refs': list(evidence_refs or []),
            'runtime': runtime or 'unknown',
            'at': format_time(now),
        }
        _append_annotation(target, entry)
        target.updated_at = now
        event = MemoryEvent(
            record_id=target.id,
            event_type=MemoryEventType.ANNOTATED,
            created_at=now,
            reason=f'{annotation_class}: {content[:120]}',
            metadata={
                'annotation_class': annotation_class,
                'content': content,
                'evidence_refs': list(evidence_refs or []),
                'runtime': runtime,
                'session': session,
            },
        )
        # A grounded/confirmed annotation is an explicit assessment, so it is
        # a qualifying lifecycle event: rematerialize the derived deadlines
        # from this revision's own events plus the pending one. Every other
        # class stays a non-mutating signal that leaves lifecycle untouched.
        if (
            is_qualifying_event(event)
            and target.is_current
            and target.is_owned
        ):
            own_events = [
                past
                for past in store.subject_events_for_record(target.id)
                if past.record_id == target.id
            ]
            materialize_lifecycle(
                target, events=[*own_events, event], now=now,
            )
        result = {
            'target_id': target.id,
            'annotation_class': annotation_class,
            'annotation_count': len(annotations_for(target)),
        }
        return [event], result, [target]

    return _commit_correction_under_lock(store, _mutate)


__all__ = [
    'ANNOTATION_CLASSES',
    'ANNOTATIONS_KEY',
    'AUTHORS_KEY',
    'CorrectionError',
    'SAC_CORRECTION_PROVENANCE_KEY',
    'SAC_MERGE_MARKER',
    'SAC_PENDING_WINNER_MARKER',
    'SAC_REPLACEMENT_MARKER',
    'annotate_record',
    'annotation_summary',
    'annotations_for',
    'append_author',
    'apply_supersession_fields',
    'author_chain',
    'build_author_entry',
    'capture_snapshot',
    'correction_summary',
    'is_annotate_denied',
    'is_source_anchored',
    'merge_records',
    'new_correction_id',
    'revert_correction',
    'supersede_record',
]
