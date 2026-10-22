"""Supersession-as-Correction (SAC) — the agent/operator-driven, per-record
hard-correction primitive.

SAC is the second (and only other) way a memory leaves recall, paired with
``forget``. Where ``forget`` removes content entirely, SAC is **lossless**: the
target's valid interval is closed and the row remains historically queryable,
available as a training
hard-negative, and reversible at any time. Equilibrium (a bounded
*recallable* set) without sacrificing the "brain without the forgetting flaw"
differentiator: only ``forget`` evicts content.

Two correction shapes share one mutation definition:

* **retire**            — supersede with no replacement (``superseded_by`` stays None)
* **correct-with-new**  — supersede the target in favour of a freshly authored record

Mirrored origins are refused because their content re-syncs from an external
source. Authored records are owned here and may be corrected.

The field-mutation core (:func:`apply_supersession_fields`) is shared by every
correction shape so there is exactly one definition of "mark this record
superseded". SAC emits ``SUPERSEDED`` with a revert snapshot.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from functools import cache
from typing import Any

from daecore.evidence_identity import EvidenceKind, mint
from daecore.memory.citation_resolution import (
    resolve_citation_entries,
    resolve_note_citation_entries,
    resolve_reason_citation_entries,
)
from daecore.memory.records.annotations import (
    AnnotationError,
    active_annotations,
    build_note_entry,
    citation_bindings,
    stale_annotations,
)
from daecore.memory.records.authorship import AUTHORS_KEY, author_chain
from daecore.memory.records.citation_changes import apply_citation_delta
from daecore.memory.records.citations import (
    CITATIONS_PER_RECORD_MAX,
    cites_document,
    correction_exclusive_citations,
    rebind_citation_entry,
    rebind_note_citation_entries,
    refuse_retired_targets,
)
from daecore.memory.records.contracts import (
    ANNOTATION_CONTENT_MAX,
    ANNOTATIONS_CAP,
    ANNOTATIONS_KEY,
    CORRECTION_FORGOTTEN_KEY,
    SAC_CORRECTION_PROVENANCE_KEY,
    MemoryEventType,
    forgotten_count,
    memory_event_id,
)
from daecore.memory.records.contracts import annotation_revision as annotation_revision_of
from daecore.memory.records.origin_rights import correction_rights
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
    format_time,
    parse_time,
    utc_now,
)

_AUTHORS_CAP = 32  # bound a long correction lineage so it can't bloat a record

# Marker stamped on a replacement record authored by a correction-with-replacement.
# Revert consults it so it only ever cycles back a replacement THIS correction
# minted — never a pre-existing record that new_content happened to collapse onto.
SAC_REPLACEMENT_MARKER = '_sac_corrects'

# Marker stamped on a winner authored by an N→1 MERGE (the sorted list of merged
# target ids). Revert consults it for two jobs the scalar SAC_REPLACEMENT_MARKER
# can't do: (1) confirm the winner is one THIS merge minted, and (2) select the
# merge revert mode — cycle the winner back as a PURE RETIRE (superseded_by=None),
# because a merged winner has no single predecessor to point at, unlike a 1→1
# replacement which points back at its one restored target.
SAC_MERGE_MARKER = '_sac_merges'

# On every correction winner, minted or pre-existing: correction id -> the
# earliest first-recorded date of the claims that correction replaced. Keyed by
# correction so a revert takes back exactly its own date.
SAC_FIRST_RECORDED_KEY = '_sac_first_recorded'

_REASON_MAX = 256


class CorrectionError(ValueError):
    """A supersede/revert was structurally refused — unknown/already-superseded
    target, source-anchored class, or unknown correction."""


class CorrectionTargetChangedError(CorrectionError):
    """A prepared correction's target or replacement is no longer eligible."""

    code = 'correction_target_changed'


class CorrectionDependencyError(CorrectionError):
    """An undo would invalidate another still-applied correction."""

    code = 'correction_has_dependents'


def current_memory_state(
    backend: Any, record: MemoryRecord, *, include_correction: bool = True, correction: MemoryEvent | None = None,
) -> dict[str, Any]:
    """Body-free current state for a changed retry or an exact retired re-save.

    Attribute a correction only through its event, not a winner's birth marker.
    Walk replacement links to an available current memory; never disclose a held
    or erased successor merely because its identifier remains in an old record.
    """
    from daecore.memory.consent import imported_record_is_eligible

    state: dict[str, Any] = {
        'id': record.id,
        'state': 'current' if record.is_current else 'pending' if record.pending_winner_for else 'retired',
    }
    seen = {record.id}
    successor = record.superseded_by
    while successor and successor not in seen:
        seen.add(successor)
        replacement = backend.get_record(successor)
        if replacement is None or not imported_record_is_eligible(replacement):
            break
        if replacement.is_current:
            state['replaced_by'] = replacement.id
            break
        successor = replacement.superseded_by
    if correction is not None:
        state.update(correction_id=correction.metadata['correction_id'], reason=correction.reason,
                     correction_action='reverted' if correction.event_type == MemoryEventType.CORRECTION_REVERTED else 'applied')
    elif include_correction:
        author = next((entry for entry in reversed(author_chain(record))
                       if entry.get('action') in ('superseded', 'reverted')), None)
        if author and (correction_id := author.get('correction_id')):
            for event in reversed(backend.correction_events(correction_id)):
                meta = event.metadata or {}
                applied = (event.event_type == MemoryEventType.SUPERSEDED and event.record_id == record.id
                           and _matches_correction_revision(record, event, meta.get('winner_id')))
                reverted = (event.event_type == MemoryEventType.CORRECTION_REVERTED
                            and author['action'] == 'reverted'
                            and (event.record_id == record.id or meta.get('winner_id') == record.id))
                if applied or reverted:
                    state.update(correction_id=correction_id, reason=event.reason,
                                 correction_action='reverted' if reverted else 'applied')
                    break
    return state


def _cite_winner(
    winner: MemoryRecord | None,
    citations: tuple[Any, ...],
    *,
    store: Any,
    corpus_resolver: Any | None,
    correction_id: str,
    runtime: str | None,
    session: str | None,
    model: str | None,
    now: datetime,
    retired: frozenset[str] = frozenset(),
) -> list[MemoryEvent]:
    """Attach the body citations the caller names to its winner, in its commit.

    Each resolves against the cited text now. A reused winner receives them
    inside the correction transaction only, so a refused or failed correction
    leaves its existing citations untouched. ``retired`` names the records
    this correction retires: targets resolve against committed rows, which
    still show them current, so they are refused here. A carrying correction
    inherits its targets' citations instead (:func:`_carry_to_winner`).
    """
    if not citations:
        return []
    if winner is None:
        raise CorrectionError('the record to cite from is no longer in the store; refusing the correction')
    entries = resolve_citation_entries(
        citations, source_record=winner, store=store, corpus_resolver=corpus_resolver, now=now,
    )
    refuse_retired_targets(entries, retired)
    return [apply_citation_delta(
        winner, operation='correction', added=entries,
        client=runtime, model=model, session=session, now=now, correction_id=correction_id,
    )]


def _memory_citation_status(entry: dict[str, Any], get_record: Callable[[str], Any]) -> str:
    """A cited owned memory's status for the revision the citation bound."""
    cited = get_record(entry['target_id'])
    binding = entry['target_binding']
    if cited is None or not cited.is_current or str(cited.incarnation_id) != binding['incarnation_id']:
        return 'stale'
    return 'current' if binding['content_revision'] == str(cited.correction_revision_identity) else 'modified'


def _carry_to_winner(
    winner: MemoryRecord,
    targets: list[MemoryRecord],
    *,
    get_record: Callable[[str], Any],
    judge_documents: Callable[[list[dict[str, Any]]], list[str | None]],
    correction_id: str,
    runtime: str | None,
    session: str | None,
    model: str | None,
    now: datetime,
    retired: frozenset[str],
) -> tuple[list[MemoryEvent], list[str], list[str]]:
    """Give the winner its targets' body citations when the agent names none.

    The fresh targets are read under the commit lock, and each citation keeps
    the binding it was made with, so one whose target has changed since still
    reads ``modified``. A stale one, one citing a record this correction
    retires or the winner itself, and any past the winner's remaining room
    are dropped. One that would become an edge the winner already holds, such
    as another occurrence of a section it cites, adds nothing and never
    replaces the winner's own binding. Citations of the same words from two
    targets share one edge, which the first one kept takes: a stale one never
    shuts out a still-current one that follows it.
    ``judge_documents`` judges document citations in batches no larger than
    the room left. A stale one frees its slot for the next batch, so a merge
    whose targets carry many stale document citations can judge each of them
    under the lock, at most 32 per target. A failed judgement refuses the
    whole correction rather than dropping evidence. Returns the citation
    events and the carried and dropped target ids, each once and in the
    targets' order.
    """
    # The edge the winner would hold decides a duplicate, its own edges first;
    # a target's citation takes its edge only once it is kept.
    held = {entry['edge_id'] for entry in winner.citations}
    candidates = [(entry, rebound) for target in targets for entry in target.citations
                  if (rebound := rebind_citation_entry(entry, source_record=winner))['edge_id'] not in held]
    room = CITATIONS_PER_RECORD_MAX - len(winner.citations)
    pending = [index for index, (entry, _rebound) in enumerate(candidates)
               if entry['target_id'] not in retired and entry['target_id'] != winner.id]
    kept: dict[int, dict[str, Any]] = {}
    while pending and len(kept) < room:
        # Judge only what can still fit, one citation per edge; a stale citation frees
        # its slot, and the next citation of the same words, for the next batch.
        batch, edges, deferred = [], set(), []
        for index in pending:
            edge = candidates[index][1]['edge_id']
            if len(batch) < room - len(kept) and edge not in edges:
                batch.append(index)
                edges.add(edge)
            else:
                deferred.append(index)
        pending = deferred
        documents = [candidates[index][0] for index in batch if cites_document(candidates[index][0])]
        statuses = judge_documents(documents) if documents else []
        judged = dict(zip((entry['edge_id'] for entry in documents), statuses, strict=True))
        for index in batch:
            entry, rebound = candidates[index]
            status = judged[entry['edge_id']] if cites_document(entry) else _memory_citation_status(entry, get_record)
            if status != 'stale':
                kept[index] = rebound
                held.add(rebound['edge_id'])
        pending = [index for index in pending if candidates[index][1]['edge_id'] not in held]
    # Candidate order is target order; a citation kept in a later batch keeps its place.
    entries = [kept[index] for index in sorted(kept)]
    # A citation whose edge another target's kept citation took was carried, not dropped.
    dropped = list(dict.fromkeys(entry['target_id'] for index, (entry, rebound) in enumerate(candidates)
                                 if index not in kept and rebound['edge_id'] not in held))
    if not entries:
        return [], [], dropped
    event = apply_citation_delta(
        winner, operation='correction', added=entries,
        client=runtime, model=model, session=session, now=now, correction_id=correction_id,
    )
    return [event], list(dict.fromkeys(entry['target_id'] for entry in entries)), dropped


def _uncite_winner(
    store: Any,
    winner: MemoryRecord,
    *,
    correction_id: str,
    runtime: str | None,
    session: str | None,
    model: str | None,
    now: datetime,
) -> tuple[list[MemoryEvent], list[str]]:
    """Remove from a surviving winner only the citations this correction alone introduced."""
    history = store.subject_events_for_record(winner.id)
    exclusive = correction_exclusive_citations(winner, history, correction_id=correction_id)
    if not exclusive:
        return [], []
    event = apply_citation_delta(
        winner, operation='revert', added=[], removed=exclusive,
        client=runtime, model=model, session=session, now=now, correction_id=correction_id,
    )
    return [event], exclusive


def is_source_anchored(record: MemoryRecord) -> bool:
    """Return whether external source authority denies supersede/merge."""

    supersede, _merge, _annotate = correction_rights(
        origin=record.origin.value,
    )
    return not supersede


def is_annotate_denied(record: MemoryRecord) -> bool:
    """Return whether origin authority denies an additive annotation."""

    _supersede, _merge, annotate = correction_rights(
        origin=record.origin.value,
    )
    return not annotate


def new_correction_id() -> str:
    """Unique id for one correction event — a write-once handle, NOT a
    content-addressed id (corrections are never deduped by id, unlike `mem_`).
    Identity is entropy rather than a digest over the target, timestamp, and
    reason: those three can repeat exactly, and a supersede→revert→re-supersede
    with an identical injected ``now`` would then reuse the id and make the
    second correction appear already reverted."""
    return mint(EvidenceKind.CORRECTION)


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
    model: str | None = None,
) -> dict[str, Any]:
    """One authorship-chain entry. `action` is one of authored/superseded/reverted.

    ``runtime`` is the client the host declared and ``model`` the authoring
    model the caller declared; an unknown value is stored as null.
    """
    entry: dict[str, Any] = {
        'client': runtime or None,
        'model': model,
        'session': session,
        'action': action,
        'at': format_time(now),
    }
    if correction_id:
        entry['correction_id'] = correction_id
    return entry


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
        'invalid_at': format_time(record.invalid_at) if record.invalid_at else None,
    }


def _restore_snapshot(record: MemoryRecord, snapshot: dict[str, Any], *, now: datetime) -> None:
    record.superseded_by = snapshot.get('superseded_by')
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
    targets: list[MemoryRecord],
    winner: MemoryRecord | None,
    *,
    now: datetime,
) -> None:
    """Close the targets' validity intervals and link an optional successor.

    Mutates in place; does NOT persist and does NOT emit events — callers own
    persistence and event semantics. The lifecycle fields are deliberately
    untouched: they are derived from the revision's events, and closing a
    validity interval is not one of them.

    ``winner=None`` is a pure retire: the interval closes without claiming a
    successor. A replacement sets both successor fields.
    """
    for target in targets:
        target.invalid_at = now
        target.superseded_by = winner.id if winner is not None else None
        target.updated_at = now
    if winner is not None:
        winner.linked_memory_ids = sorted(set(winner.linked_memory_ids).union(target.id for target in targets))
        winner.updated_at = now


# --------------------------------------------------------------------------
# Atomic correction commit — record mutation(s) + the correction event in ONE
# store-lock hold. Reversibility is by construction only if the state change and
# the event that carries its revert snapshot are durable together.
# --------------------------------------------------------------------------

def _commit_correction_under_lock(
    store: Any,
    mutate,
    *,
    now: datetime | None = None,
    enqueue_projection: bool = True,
) -> Any:
    """Persist a correction's records and events, plus any needed projection.

    ``mutate(get_record, at)`` reads named records fresh INSIDE the lock (never a
    stale pre-lock copy), enforces its preconditions — raising ``CorrectionError``
    to abort with nothing written — mutates the intended records in place, and
    returns ``(events, result, changed)`` where ``changed`` lists exactly the
    records it mutated. Only those rows are written — the closure is the
    authority on what it touched, so the commit never has to diff the whole
    store. The SQLCipher backend commits those rows and their audit events in
    one ``BEGIN IMMEDIATE`` transaction. Content or retrieval-coordinate
    changes also enqueue projection work; metadata-only annotation explicitly
    does not.
    """
    with store._locked():
        # A write only reads its named participants. Repeated references share
        # one mutable object for this transaction; unrelated bodies stay unread.
        get_record = cache(store._backend.get_record)
        events, result, changed = mutate(get_record, now or utc_now())
        # The no-op decision still needs the fresh, locked read above; it does
        # not need a write transaction once every precondition has passed.
        if not events and not changed:
            return result
        # Defensive dedup: a closure may report the same record twice (e.g. a
        # target that is also the cycle-back winner in a pathological chain).
        changed = list({id(record): record for record in changed}.values())
        if events:
            store._backend.require_write_time((record.id for record in changed), min(event.created_at for event in events))
        from daecore.memory.records.validation import validate_record

        for record in changed:
            validate_record(record)
        store._backend.commit_correction(
            changed,
            events,
            enqueue_projection=enqueue_projection,
        )
    return result


# --------------------------------------------------------------------------
# Supersede (SAC entry point)
# --------------------------------------------------------------------------

def _notes_left(retired: list[MemoryRecord]) -> dict[str, int]:
    """Active notes each retired memory keeps; they describe its wording, so none moves to a replacement."""
    return {record.id: len(notes) for record in retired if (notes := active_annotations(record))}


def _require_correction_winner(
    expected: MemoryRecord,
    fresh: MemoryRecord | None,
    *,
    target_ids: set[str],
    activate: bool,
) -> MemoryRecord:
    """Validate the prepared replacement again before changing any target."""
    if fresh is None or fresh.incarnation_id != expected.incarnation_id:
        raise CorrectionTargetChangedError('replacement memory is unavailable or was recreated; read it again')
    if not fresh.is_owned or (
        not fresh.is_current
        and not (activate and fresh.pending_winner_for in target_ids)
    ):
        raise CorrectionTargetChangedError('replacement memory is neither current nor pending for this correction')
    return fresh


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
    model: str | None = None,
    citations: tuple[Any, ...] = (),
    reason_citations: tuple[Any, ...] = (),
    corpus_resolver: Any | None = None,
    carry_citations: bool = False,
    judge_documents: Callable[[list[dict[str, Any]]], list[str | None]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Retire ``target_id`` from recall, losslessly and reversibly.

    With ``winner``, record it as the replacement and link the lineage; without,
    a pure retire. ``winner_created`` MUST be True only when ``winner`` is a
    genuinely new record this correction authored (never one ``new_content``
    collapsed onto a pre-existing memory) — it stamps a cycle-back marker so
    revert retires exactly that replacement and never a bystander.

    ``activate_winner`` closes the replace crash-window: the caller mints the
    replacement with a pending-winner fence so a crash
    before this commit leaves it out of recall, then sets ``activate_winner`` so
    THIS commit flips the pending winner to ACTIVE in the SAME write that hides
    the target — recall never sees both. The flip is gated on the pending marker,
    so it never activates a pre-existing record ``new_content`` collapsed onto.

    ``citations`` are the winner's body citations, attached in this commit;
    ``reason_citations`` are the evidence for the reason and live on the
    ``SUPERSEDED`` event. Both are :class:`~daecore.memory.records.citations.CitationInput`
    tuples resolved under the commit lock, so an unusable one refuses the
    whole correction with nothing written. With ``carry_citations`` the
    winner inherits the target's citations instead (:func:`_carry_to_winner`),
    with ``judge_documents`` judging its document citations.

    Refuses missing/already-superseded targets and source-anchored classes.
    Emits one rich ``SUPERSEDED`` event carrying ``correction_id`` and the revert
    snapshot.

    Returns ``{correction_id, target_id, winner_id, mode, notes_left}`` where mode is
    ``retire`` or ``replace`` and ``notes_left`` counts the target's active notes;
    a carrying replacement adds ``citations_carried`` and ``citations_dropped``.
    """
    reason = (reason or '').strip()
    if not reason:
        raise CorrectionError('supersede requires a non-empty correction reason')
    reason = reason[:_REASON_MAX]

    if winner is not None and winner.id == target_id:
        raise CorrectionError('a record cannot supersede itself')
    if citations and winner is None:
        raise CorrectionError('a retire has no replacement body to cite from')

    correction_id = new_correction_id()
    winner_id = winner.id if winner is not None else None

    def _mutate(get_record, now):
        reason_entries = resolve_reason_citation_entries(
            reason_citations, correction_id=correction_id, reason=reason,
            store=store, corpus_resolver=corpus_resolver, now=now,
        )
        # Re-read + validate the target INSIDE the commit lock so the precondition
        # is authoritative against a concurrent supersede/forget, not stale.
        target = get_record(target_id)
        if target is None:
            raise CorrectionTargetChangedError(f'supersede target {target_id!r} not found')
        if not target.is_current:
            raise CorrectionTargetChangedError(
                f'{target_id!r} is already retired; '
                'nothing to supersede'
            )
        if is_source_anchored(target):
            raise CorrectionError(
                f'{target_id!r} is source-anchored ({target.origin.value}); edit the '
                'source document instead — a supersede would be undone by the next reindex'
            )
        snapshot = capture_snapshot(target)  # fresh, BEFORE mutation
        fresh_winner = (
            _require_correction_winner(winner, get_record(winner_id),
                                       target_ids={target.id}, activate=activate_winner)
            if winner is not None else None
        )
        apply_supersession_fields([target], fresh_winner, now=now)
        winner_activated = False
        if fresh_winner is not None:
            wmeta = dict(fresh_winner.metadata or {})
            if (
                activate_winner
                and not fresh_winner.is_current
                and fresh_winner.pending_winner_for == target.id
            ):
                # The replacement was minted fenced by `pending_winner_for`, so a
                # crash before this commit left it unreachable AND distinguishable
                # from a deliberate retire. Activate it in the SAME write that
                # hides the target — recall never sees both — and clear the fence
                # now the correction has completed. Gated on the fence naming this
                # target, so a pre-existing record new_content collapsed onto is
                # never resurrected here.
                fresh_winner.invalid_at = None
                fresh_winner.superseded_by = None
                fresh_winner.pending_winner_for = None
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
            wmeta[SAC_FIRST_RECORDED_KEY] = {
                **_first_recorded_dates(wmeta),
                correction_id: format_time(first_recorded_at(target)),
            }
            fresh_winner.metadata = wmeta
        carried = None
        if carry_citations and fresh_winner is not None:
            citation_events, *carried = _carry_to_winner(
                fresh_winner, [target], get_record=get_record, judge_documents=judge_documents,
                correction_id=correction_id, runtime=runtime, session=session, model=model, now=now,
                retired=frozenset({target.id}),
            )
        else:
            citation_events = _cite_winner(
                fresh_winner, citations, store=store, corpus_resolver=corpus_resolver,
                correction_id=correction_id, runtime=runtime, session=session, model=model, now=now,
                retired=frozenset({target.id}),
            )
        append_author(target, build_author_entry(
            runtime=runtime, session=session, model=model, action='superseded',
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
                'reason_citations': reason_entries,
                'client': runtime,
                'model': model,
                'session': session,
            },
        )
        result = {
            'correction_id': correction_id,
            'target_id': target.id,
            'winner_id': winner_id,
            'mode': 'replace' if winner_id is not None else 'retire',
            'notes_left': _notes_left([target]),
        }
        if carried is not None:
            result['citations_carried'], result['citations_dropped'] = carried
        # A replacement carries the back-links and activation change; a pure
        # retirement changes only its target.
        changed = [target] if fresh_winner is None else [target, fresh_winner]
        return [event, *citation_events], result, changed

    result = _commit_correction_under_lock(store, _mutate, now=now)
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
    model: str | None = None,
    citations: tuple[Any, ...] = (),
    reason_citations: tuple[Any, ...] = (),
    corpus_resolver: Any | None = None,
    carry_citations: bool = False,
    judge_documents: Callable[[list[dict[str, Any]]], list[str | None]] | None = None,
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
    ``merge=True`` + the shared correction id + that target's revert
    snapshot). Returns ``{correction_id, target_ids, winner_id, mode='merge', notes_left}``,
    with each target's active-note count in ``notes_left``. ``carry_citations``
    and ``judge_documents`` work as in :func:`supersede_record`, over every target.
    """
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

    correction_id = new_correction_id()
    winner_id = winner.id

    def _mutate(get_record, now):
        reason_entries = resolve_reason_citation_entries(
            reason_citations, correction_id=correction_id, reason=reason,
            store=store, corpus_resolver=corpus_resolver, now=now,
        )
        fresh_winner = _require_correction_winner(
            winner, get_record(winner_id), target_ids=set(targets), activate=activate_winner,
        )

        # Validate EVERY target before mutating ANY — a refusal aborts the whole
        # merge with nothing written (all-or-nothing; a torn merge never persists).
        resolved: list[MemoryRecord] = []
        for tid in targets:
            target = get_record(tid)
            if target is None:
                raise CorrectionTargetChangedError(f'merge target {tid!r} not found')
            if not target.is_current:
                raise CorrectionTargetChangedError(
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

        # Winner side: activate the hidden mint (gated on the pending marker, so a
        # pre-existing record new_content collapsed onto is never resurrected), then
        # stamp the merge marker + multi-valued provenance.
        winner_activated = False
        wmeta = dict(fresh_winner.metadata or {})
        if (
            activate_winner
            and not fresh_winner.is_current
            and fresh_winner.pending_winner_for in targets
        ):
            fresh_winner.invalid_at = None
            fresh_winner.superseded_by = None
            fresh_winner.pending_winner_for = None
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
        wmeta[SAC_FIRST_RECORDED_KEY] = {
            **_first_recorded_dates(wmeta),
            correction_id: format_time(min(first_recorded_at(target) for target in resolved)),
        }
        fresh_winner.metadata = wmeta

        # All validated — hide each target and emit its SUPERSEDED event (carrying
        # its own pre-mutation snapshot, captured BEFORE the field mutation).
        events: list[MemoryEvent] = []
        for target in resolved:
            snapshot = capture_snapshot(target)
            append_author(target, build_author_entry(
                runtime=runtime, session=session, model=model, action='superseded',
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
                    'replacement_created': bool(winner_created),
                    'winner_activated': winner_activated,
                    'snapshot': snapshot,
                    'reason_citations': reason_entries,
                    'client': runtime,
                    'model': model,
                    'session': session,
                },
            ))
        apply_supersession_fields(resolved, fresh_winner, now=now)
        carried = None
        if carry_citations:
            citation_events, *carried = _carry_to_winner(
                fresh_winner, resolved, get_record=get_record, judge_documents=judge_documents,
                correction_id=correction_id, runtime=runtime, session=session, model=model, now=now,
                retired=frozenset(targets),
            )
            events.extend(citation_events)
        else:
            events.extend(_cite_winner(
                fresh_winner, citations, store=store, corpus_resolver=corpus_resolver,
                correction_id=correction_id, runtime=runtime, session=session, model=model, now=now,
                retired=frozenset(targets),
            ))

        result = {
            'correction_id': correction_id,
            'target_ids': list(targets),
            'winner_id': winner_id,
            'mode': 'merge',
            'notes_left': _notes_left(resolved),
        }
        if carried is not None:
            result['citations_carried'], result['citations_dropped'] = carried
        changed = [*resolved, fresh_winner]
        return events, result, changed

    result = _commit_correction_under_lock(store, _mutate, now=now)
    return result


# --------------------------------------------------------------------------
# Revert (reversibility primitive)
# --------------------------------------------------------------------------


def _authored_winner(event: MemoryEvent) -> str | None:
    """The winner this operation's inverse retires, never a reused bystander."""
    meta = event.metadata or {}
    return meta.get('winner_id') if meta.get('replacement_created') or meta.get('winner_activated') else None


def _refuse_undo_dependencies(store: Any, correction_id: str, event: MemoryEvent) -> None:
    """Under the writer lock, require dependents to be undone before their basis.

    A later retirement can restore the winner on undo; reuse can leave another
    target pointing at it. Both depend on an authored winner surviving. A reused
    winner is not retired by this inverse, regardless of its older birth markers.
    """
    ordered: list[str] = []
    visited: set[str] = set()
    pending = [(correction_id, event, False)]
    while pending:
        current_id, current_event, expanded = pending.pop()
        if expanded:
            if current_id != correction_id:
                ordered.append(current_id)
            continue
        if current_id in visited:
            continue
        visited.add(current_id)
        pending.append((current_id, current_event, True))
        if winner_id := _authored_winner(current_event):
            for dependent in store.backend.correction_dependents(current_id, winner_id):
                pending.append((dependent.metadata['correction_id'], dependent, False))
    if ordered:
        raise CorrectionDependencyError(
            'Later corrections depend on this correction. Revert these first, in order: '
            + ', '.join(ordered) + f'; then revert {correction_id}. Nothing was changed.'
        )


def revert_correction(
    store: Any,
    correction_id: str,
    *,
    runtime: str | None = None,
    session: str | None = None,
    model: str | None = None,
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

    Restores the TARGET exactly to its pre-supersession state. A winner that
    survives the revert (``new_content`` collapsed onto an existing record)
    keeps everything except the citations this correction alone introduced; a
    citation history that no longer replays refuses the whole revert. The
    first-recorded date the correction carried leaves its winner in every
    state, since a retired winner returns when its own retirement is reverted,
    and corrections that later replaced the winner carry the changed date on. It
    does not unwind other winner-side residue (the back-link added to a
    replacement's ``linked_memory_ids``, or reinforcement side effects) —
    acceptable because ``linked_memory_ids`` is not a recall filter and a
    cycled-back replacement is itself retired."""

    history = store.backend.correction_events(correction_id)
    events = [event for event in history if event.event_type == MemoryEventType.SUPERSEDED]
    if not events:
        raise CorrectionError(f'no supersession found for correction {correction_id!r}')
    if any(event.event_type == MemoryEventType.CORRECTION_REVERTED for event in history):
        raise CorrectionError(f'correction {correction_id!r} has already been reverted')

    # An N→1 merge wrote one SUPERSEDED event per target (all carrying merge=True);
    # restoring it takes the multi-target path. A 1→1 supersede stays on the single
    # path below, byte-for-byte unchanged.
    if any((e.metadata or {}).get('merge') for e in events):
        return _revert_merge(
            store, correction_id, events,
            runtime=runtime, session=session, model=model, reason=reason, now=now,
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

    def _mutate(get_record, now):
        _refuse_undo_dependencies(store, correction_id, event)
        target = get_record(target_id)
        if target is None:
            raise CorrectionError(f"correction {correction_id!r} target {target_id!r} not found")
        if not _matches_correction_revision(target, event, winner_id):
            raise CorrectionError(
                f"correction {correction_id!r} no longer owns target "
                f"{target.id!r}; refusing to overwrite its current revision"
            )
        _restore_snapshot(target, meta['snapshot'], now=now)
        append_author(target, build_author_entry(
            runtime=runtime, session=session, model=model, action='reverted',
            now=now, correction_id=correction_id,
        ))
        changed = [target]
        citation_events: list[MemoryEvent] = []
        citations_removed: list[str] = []
        winner = get_record(winner_id) if winner_id else None
        # Cycle back only a replacement THIS correction authored (marked at
        # supersede time). Guards the rare case where new_content collapsed onto
        # a pre-existing record — that shared record must not be retired here.
        if (
            cycle_back_winner
            and winner is not None
            and winner.is_current
            and (winner.metadata or {}).get(SAC_REPLACEMENT_MARKER) == target.id
        ):
            # Cycle the authored replacement back out of recall, pointing at the
            # restored original (lossless — the replacement is retired, not deleted).
            apply_supersession_fields([winner], target, now=now)
            append_author(winner, build_author_entry(
                runtime=runtime, session=session, model=model, action='reverted',
                now=now, correction_id=correction_id,
            ))
            changed.append(winner)
        elif winner is not None:
            # The winner outlives the correction; only the citations it alone
            # introduced leave with it.
            citation_events, citations_removed = _uncite_winner(
                store, winner, correction_id=correction_id,
                runtime=runtime, session=session, model=model, now=now,
            )
            if citations_removed:
                changed.append(winner)
        if winner is not None and _take_back_first_recorded(winner, correction_id):
            changed.extend([winner, *_carry_dates_forward(store, get_record, winner)])
        event_out = MemoryEvent(
            record_id=target.id,
            event_type=MemoryEventType.CORRECTION_REVERTED,
            created_at=now,
            reason=(reason or '').strip()[:_REASON_MAX] or None,
            metadata={
                'correction_id': correction_id,
                'target_id': target.id,
                'winner_id': winner_id,
                'client': runtime,
                'model': model,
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
            'citations_removed': citations_removed,
        }
        return [event_out, *citation_events], result, changed

    return _commit_correction_under_lock(store, _mutate, now=now)


def _revert_merge(
    store: Any,
    correction_id: str,
    events: list[MemoryEvent],
    *,
    runtime: str | None,
    session: str | None,
    model: str | None,
    reason: str | None,
    now: datetime | None,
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

    def _mutate(get_record, now):
        _refuse_undo_dependencies(store, correction_id, events[0])
        # Validate every target before mutating any (all-or-nothing). A SUPERSEDED
        # record can't be re-superseded, so the only ways out of SUPERSEDED are this
        # revert or a forget — both leave state != SUPERSEDED, which this guard
        # catches (also the idempotency guard: a second revert finds them restored).
        resolved: list[MemoryRecord] = []
        for tid in snap_by_target:
            target = get_record(tid)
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
                runtime=runtime, session=session, model=model, action='reverted',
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
                    'client': runtime,
                    'model': model,
                    'session': session,
                },
            ))

        # Retire the shared winner ONCE — pure retire (no single predecessor). Gated
        # on SAC_MERGE_MARKER + this correction's id in the winner's provenance, so a
        # bystander new_content collapsed onto (unmarked) is left untouched, exactly
        # as the single path guards its cycle-back with SAC_REPLACEMENT_MARKER.
        winner_retired = dated = False
        citations_removed: list[str] = []
        if winner_id:
            winner = get_record(winner_id)
            prov = (winner.metadata or {}).get(SAC_CORRECTION_PROVENANCE_KEY) if winner else None
            if (
                winner is not None
                and winner.is_current
                and (winner.metadata or {}).get(SAC_MERGE_MARKER)
                and prov is not None
                and prov.get('correction_id') == correction_id
            ):
                apply_supersession_fields([winner], None, now=now)
                append_author(winner, build_author_entry(
                    runtime=runtime, session=session, model=model, action='reverted',
                    now=now, correction_id=correction_id,
                ))
                winner_retired = True
            elif winner is not None:
                # A bystander the consolidated body collapsed onto survives; only
                # the citations this merge alone introduced leave with it.
                citation_events, citations_removed = _uncite_winner(
                    store, winner, correction_id=correction_id,
                    runtime=runtime, session=session, model=model, now=now,
                )
                events_out.extend(citation_events)
            dated = winner is not None and _take_back_first_recorded(winner, correction_id)

        changed = list(resolved)
        if winner_retired or citations_removed or dated:
            changed.append(winner)
        if dated:
            changed.extend(_carry_dates_forward(store, get_record, winner))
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
            'citations_removed': citations_removed,
        }
        return events_out, result, changed

    return _commit_correction_under_lock(store, _mutate, now=now)


# --------------------------------------------------------------------------
# Annotate (additive context)
# --------------------------------------------------------------------------

def _set_active_annotations(record: MemoryRecord, entries: list[dict[str, Any]]) -> None:
    meta = dict(record.metadata or {})
    if entries:
        meta[ANNOTATIONS_KEY] = entries
    else:
        meta.pop(ANNOTATIONS_KEY, None)
    record.metadata = meta


def _first_recorded_dates(metadata) -> dict[str, Any]:
    """The first-recorded dates corrections carried onto a winner, by correction id."""
    dates = (metadata or {}).get(SAC_FIRST_RECORDED_KEY)
    return dict(dates) if isinstance(dates, dict) else {}


def _take_back_first_recorded(winner: MemoryRecord, correction_id: str) -> bool:
    """Remove the date a reverted correction carried onto ``winner``; True when one was there."""
    dates = _first_recorded_dates(winner.metadata)
    if dates.pop(correction_id, None) is None:
        return False
    meta = dict(winner.metadata or {})
    if dates:
        meta[SAC_FIRST_RECORDED_KEY] = dates
    else:
        meta.pop(SAC_FIRST_RECORDED_KEY, None)
    winner.metadata = meta
    return True


def _carry_dates_forward(store: Any, get_record, record: MemoryRecord) -> list[MemoryRecord]:
    """After ``record``'s first-recorded date changed, recompute the date each
    later correction that replaced it carried on, along its successors. A
    correction that cannot account for every memory it replaced keeps its date."""
    changed: list[MemoryRecord] = []
    seen = {record.id}
    while record.superseded_by and record.superseded_by not in seen:
        successor = get_record(record.superseded_by)
        retirements = [event for event in store.subject_events_for_record(record.id)
                       if event.event_type == MemoryEventType.SUPERSEDED
                       and (event.metadata or {}).get('winner_id') == record.superseded_by]
        if successor is None or not retirements:
            break
        retirement = retirements[-1].metadata
        correction_id = retirement.get('correction_id')
        dates = _first_recorded_dates(successor.metadata)
        targets = [get_record(event.metadata.get('target_id'))
                   for event in store.backend.correction_events(correction_id)
                   if event.event_type == MemoryEventType.SUPERSEDED]
        if correction_id not in dates or not targets or any(target is None for target in targets):
            break
        if retirement.get('merge') and not _names_every_target(successor, correction_id, targets):
            break
        carried = format_time(min(first_recorded_at(target) for target in targets))
        if dates[correction_id] == carried:
            break
        successor.metadata = {**(successor.metadata or {}), SAC_FIRST_RECORDED_KEY: {**dates, correction_id: carried}}
        changed.append(successor)
        seen.add(successor.id)
        record = successor
    return changed


def _names_every_target(winner: MemoryRecord, correction_id: str, targets: list[MemoryRecord]) -> bool:
    """Whether ``targets`` are every memory a merge replaced. Erasure deletes a
    forgotten target's events; only the winner a merge minted names its targets,
    and erasure turns a forgotten one there into a count."""
    provenance = (winner.metadata or {}).get(SAC_CORRECTION_PROVENANCE_KEY)
    return (isinstance(provenance, dict) and provenance.get('correction_id') == correction_id
            and CORRECTION_FORGOTTEN_KEY not in provenance
            and sorted(provenance.get('target_ids') or ()) == sorted(target.id for target in targets))


def first_recorded_at(record: MemoryRecord) -> datetime:
    """When ``record``'s claim was first recorded: the earliest creation among the
    memories corrections replaced with it, else its own. The date outlives those
    memories being forgotten, and a revert takes back what its correction carried."""
    earliest = record.created_at
    for carried in _first_recorded_dates(record.metadata).values():
        try:
            earliest = min(earliest, parse_time(carried))
        except (TypeError, ValueError):
            continue
    return earliest


def correction_summary(record: MemoryRecord) -> dict[str, Any] | None:
    """Correction provenance for recall surfacing on a WINNER: which memory/memories
    this record corrected and why. Denormalized at supersede/merge
    (SAC_CORRECTION_PROVENANCE_KEY) so this is an O(1) metadata read — no event-log
    scan. None when the record superseded nothing (the common case).

    A 1→1 correction carries a scalar ``corrected_memory_id``; an N→1 merge carries
    a ``corrected_memory_ids`` list AND a scalar ``corrected_memory_id`` (its first
    entry) so a scalar-only consumer still sees a corrected id. ``forgotten`` counts
    corrected memories since forgotten, whose ids erasure removed."""
    prov = (record.metadata or {}).get(SAC_CORRECTION_PROVENANCE_KEY)
    if not prov:
        return None
    summary = {
        'reason': prov.get('reason'),
        'correction_id': prov.get('correction_id'),
        'at': prov.get('at'),
    }
    forgotten = forgotten_count(prov)
    if forgotten:
        summary['forgotten'] = forgotten
    merged = prov.get('target_ids')
    if merged is not None:
        summary['corrected_memory_ids'] = list(merged)
        summary['corrected_memory_id'] = merged[0] if merged else None
    else:
        summary['corrected_memory_id'] = prov.get('target_id')
    return summary


def _note_content(content: str | None) -> str:
    content = (content or '').strip()
    if not content:
        raise CorrectionError('annotate requires non-empty content')
    if len(content) > ANNOTATION_CONTENT_MAX:
        raise CorrectionError(
            f'annotation content exceeds {ANNOTATION_CONTENT_MAX} characters'
        )
    return content


def _annotation_target(get_record: Callable[[str], MemoryRecord | None], target_id: str) -> MemoryRecord:
    """The note's parent, read under the commit lock and checked for eligibility."""
    target = get_record(target_id)
    if target is None:
        raise CorrectionError(f'annotate target {target_id!r} not found')
    from daecore.memory.consent import imported_record_is_eligible

    if not imported_record_is_eligible(target):
        raise CorrectionError(
            f'{target_id!r} belongs to a disconnected native source'
        )
    if is_annotate_denied(target):
        raise CorrectionError(
            f'{target_id!r} is source-anchored ({target.origin.value}); its '
            'content re-syncs from a source document, so an annotation would be '
            'lost on reindex — cite the source from a note on owned memory instead'
        )
    return target


def _note_pointer(target: MemoryRecord, annotation_event_id: str) -> str:
    """The canonical pointer of the note a possibly shortened id names on ``target``.

    A shortened pointer resolves only among this record's own notes, active or
    archived; anything it cannot name stays as given and is refused as unknown.
    """
    from daecore.evidence_identity import (
        AmbiguousEvidenceReference,
        EvidenceIdentityError,
        EvidenceKind,
        require_kind,
        resolve,
    )

    try:
        parsed = require_kind(annotation_event_id, EvidenceKind.EVENT, operation='annotation change')
        if parsed.is_canonical:
            return parsed.text
        pointers = {str(entry['event_id']) for entry in (*active_annotations(target), *stale_annotations(target))}
        return resolve(parsed.text, sorted(pointers), operation='annotation change')
    except AmbiguousEvidenceReference as exc:
        raise AnnotationError('annotation_ambiguous', str(exc)) from exc
    except EvidenceIdentityError:
        return annotation_event_id


def _active_note(
    target: MemoryRecord, annotation_event_id: str, *, revision: str,
) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    """Locate one active note by its creation pointer and check its revision."""
    annotation_event_id = _note_pointer(target, annotation_event_id)
    active = active_annotations(target)
    for index, entry in enumerate(active):
        if entry['event_id'] == annotation_event_id:
            if entry['revision'] != revision:
                raise AnnotationError(
                    'annotation_revision_stale',
                    f'note {annotation_event_id} on {target.id} has moved on; inspect the '
                    "memory for the note's current text and revision, then decide again",
                )
            return active, index, entry
    if any(entry['event_id'] == annotation_event_id for entry in stale_annotations(target)):
        raise AnnotationError(
            'annotation_stale',
            f'note {annotation_event_id} describes an earlier body of {target.id} and is '
            'retained history, not editable; add a new note for the current body',
        )
    raise AnnotationError(
        'annotation_unknown', f'{annotation_event_id} is not an active note of {target.id}',
    )


def _note_result(target: MemoryRecord, outcome: str, entry: dict[str, Any] | None, active_count: int) -> dict[str, Any]:
    return {
        'target_id': target.id,
        'outcome': outcome,
        'annotation_event_id': entry['event_id'] if entry else None,
        'annotation_revision': entry['revision'] if entry else None,
        'annotation_count': active_count,
    }


def _require_annotation_room(target: MemoryRecord, active: list[dict[str, Any]]) -> None:
    if len(active) >= ANNOTATIONS_CAP:
        raise AnnotationError(
            'annotation_capacity',
            f'{target.id} carries {len(active)} active notes, the most a memory holds; '
            'edit or withdraw one of the notes listed before adding another',
            notes=[{'annotation_event_id': entry['event_id'], 'annotation_revision': entry['revision']}
                   for entry in active],
        )


def annotate_record(
    store: Any,
    target_id: str,
    *,
    content: str,
    citations: tuple[Any, ...] = (),
    corpus_resolver: Any | None = None,
    runtime: str | None = None,
    session: str | None = None,
    model: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Add one note to a coherent memory without rewriting its content.

    The note is a bounded projection on the record (so recall surfaces it
    O(1)) of one ``ANNOTATED`` event that owns it; the event's identity is
    the note's pointer for later edits and its revision is derived from that
    event. ``citations`` belong to the note only and are resolved under the
    commit lock with the note text as their source. A note identical in text
    and citation bindings to an active one is reported ``unchanged`` with no
    new event; a distinct addition at four or more active notes is refused,
    never evicting an existing note.
    Content, lifecycle, facet confidence, and ranking are untouched.
    """
    content = _note_content(content)

    def _mutate(get_record, now):
        target = _annotation_target(get_record, target_id)
        active = active_annotations(target)
        # Distinct text cannot be an unchanged note. Refuse a full set before
        # reading its citation targets; equal text still needs fresh bindings
        # to establish whether the request is genuinely unchanged.
        if not any(entry['content'] == content for entry in active):
            _require_annotation_room(target, active)
        agent_client = (runtime or '').strip() or None
        agent_session = (session or '').strip() or None
        event_id = memory_event_id()
        revision = annotation_revision_of(event_id)
        entries = resolve_note_citation_entries(
            citations, annotation_event_id=event_id, revision=revision, content=content,
            store=store, corpus_resolver=corpus_resolver, now=now,
        )
        requested = citation_bindings(entries)
        for entry in active:
            if entry['content'] == content and citation_bindings(entry['citations']) == requested:
                return [], _note_result(target, 'unchanged', entry, len(active)), []
        _require_annotation_room(target, active)
        event = MemoryEvent(
            record_id=target.id,
            event_type=MemoryEventType.ANNOTATED,
            created_at=now,
            # Event reasons are system-authored summaries. The caller's exact
            # note stays in typed metadata and cannot masquerade as one.
            reason='annotation added',
            event_id=event_id,
            metadata={
                'content': content,
                'citations': entries,
                'revision': revision,
                'client': agent_client,
                'model': model,
                'session': agent_session,
            },
        )
        entry = build_note_entry(
            event_id=event_id, revision=revision, content=content, citations=entries,
            at=now, client=agent_client, model=model,
        )
        active.append(entry)
        _set_active_annotations(target, active)
        # ``updated_at`` identifies a content revision, not every metadata
        # write. The note has its own timestamp; leaving the revision time
        # unchanged also prevents annotation from reordering retrieval history.
        return [event], _note_result(target, 'annotated', entry, len(active)), [target]

    return _commit_correction_under_lock(
        store,
        _mutate,
        now=now,
        enqueue_projection=False,
    )


def edit_annotation(
    store: Any,
    target_id: str,
    *,
    annotation_event_id: str,
    annotation_revision: str,
    content: str,
    citations: tuple[Any, ...] | None = None,
    corpus_resolver: Any | None = None,
    runtime: str | None = None,
    session: str | None = None,
    model: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Author a new version of one active note.

    The note keeps its pointer; the version chains to ``annotation_revision``
    and a stale token refuses without partial change. ``citations`` of
    ``None`` carries the current citations onto the new text only when every
    cited quote still occurs exactly once in it; an empty tuple clears them;
    a tuple replaces the whole set atomically. The original creator stays on
    the creation event; the editor is attributed on this version.
    """
    content = _note_content(content)

    def _mutate(get_record, now):
        target = _annotation_target(get_record, target_id)
        active, index, current = _active_note(target, annotation_event_id, revision=annotation_revision)
        pointer = current['event_id']
        agent_client = (runtime or '').strip() or None
        agent_session = (session or '').strip() or None
        event_id = memory_event_id()
        revision = annotation_revision_of(event_id)
        if citations is None:
            entries = rebind_note_citation_entries(
                current['citations'], annotation_event_id=pointer,
                revision=revision, content=content,
            )
        else:
            entries = resolve_note_citation_entries(
                citations, annotation_event_id=pointer, revision=revision,
                content=content, store=store, corpus_resolver=corpus_resolver, now=now,
            )
        if current['content'] == content and citation_bindings(entries) == citation_bindings(current['citations']):
            return [], _note_result(target, 'unchanged', current, len(active)), []
        event = MemoryEvent(
            record_id=target.id,
            event_type=MemoryEventType.ANNOTATION_EDITED,
            created_at=now,
            reason='annotation edited',
            event_id=event_id,
            metadata={
                'annotation_event_id': pointer,
                'revision': revision,
                'previous_revision': current['revision'],
                'content': content,
                'citations': entries,
                'client': agent_client,
                'model': model,
                'session': agent_session,
            },
        )
        entry = build_note_entry(
            event_id=pointer, revision=revision, content=content, citations=entries,
            at=now, client=agent_client, model=model,
        )
        active[index] = entry
        _set_active_annotations(target, active)
        return [event], _note_result(target, 'edited', entry, len(active)), [target]

    return _commit_correction_under_lock(store, _mutate, now=now, enqueue_projection=False)


def withdraw_annotation(
    store: Any,
    target_id: str,
    *,
    annotation_event_id: str,
    annotation_revision: str,
    runtime: str | None = None,
    session: str | None = None,
    model: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Remove one active note from the current view; its versions stay retained."""

    def _mutate(get_record, now):
        target = _annotation_target(get_record, target_id)
        active, index, current = _active_note(target, annotation_event_id, revision=annotation_revision)
        pointer = current['event_id']
        event_id = memory_event_id()
        event = MemoryEvent(
            record_id=target.id,
            event_type=MemoryEventType.ANNOTATION_WITHDRAWN,
            created_at=now,
            reason='annotation withdrawn',
            event_id=event_id,
            metadata={
                'annotation_event_id': pointer,
                'revision': annotation_revision_of(event_id),
                'previous_revision': current['revision'],
                'client': (runtime or '').strip() or None,
                'model': model,
                'session': (session or '').strip() or None,
            },
        )
        del active[index]
        _set_active_annotations(target, active)
        # A withdrawn note has no current version, so there is no revision to
        # hand back: edit and withdraw both need an active one.
        withdrawn = {'event_id': pointer, 'revision': None}
        return [event], _note_result(target, 'withdrawn', withdrawn, len(active)), [target]

    return _commit_correction_under_lock(store, _mutate, now=now, enqueue_projection=False)


__all__ = [
    'AUTHORS_KEY',
    'CorrectionDependencyError',
    'CorrectionError',
    'CorrectionTargetChangedError',
    'SAC_MERGE_MARKER',
    'SAC_REPLACEMENT_MARKER',
    'annotate_record',
    'edit_annotation',
    'append_author',
    'apply_supersession_fields',
    'author_chain',
    'build_author_entry',
    'capture_snapshot',
    'correction_summary',
    'current_memory_state',
    'is_annotate_denied',
    'is_source_anchored',
    'merge_records',
    'new_correction_id',
    'revert_correction',
    'supersede_record',
    'withdraw_annotation',
]
