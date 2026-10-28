"""Atomic correction, merge and selective accident undo for owned memories.

A correction retains its retired targets and records one decision occurrence.
The replacement can be new, already current, or deliberately reopened from a
prior retired period. Effective retirement ownership stays separate from that
history, so returning to the same content ID does not create a pointer cycle.

Undo restores only the selected operation's effects, with complete dependency
proof before removing a newly created replacement or restoring an older one's
prior superseded state. Source-owned records
must instead be repaired at their source. Annotation is additive context.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from typing import Any

from daecore.evidence_identity import EvidenceKind, mint
from daecore.memory.citation_resolution import (
    resolve_citation_entries,
    resolve_note_citation_entries,
    resolve_reason_citation_entries,
)
from daecore.memory.correction_dates import _first_recorded_dates, first_recorded_at
from daecore.memory.correction_dependencies import (
    canonical_dependencies,
    dependency_scope,
    encode_dependencies,
    require_proof_budget,
)
from daecore.memory.correction_errors import (
    CorrectionDependencyError,
    CorrectionError,
    CorrectionTargetChangedError,
    CurrentReplacementRequiredError,
    PendingCorrectionCollisionError,
)
from daecore.memory.correction_state import (
    resolve_successor,
    review_retirement,
)
from daecore.memory.correction_undo import (
    prepare_cancellation_inverse as prepare_cancellation_inverse,
)
from daecore.memory.correction_undo import (
    revert_correction as revert_correction,
)
from daecore.memory.records.annotations import (
    AnnotationError,
    active_annotations,
    build_note_entry,
    citation_bindings,
    stale_annotations,
)
from daecore.memory.records.authorship import (
    AUTHORS_KEY,
    append_author,
    assertion_provenance,
    author_chain,
    build_author_entry,
    reaffirm_provenance,
)
from daecore.memory.records.citation_changes import apply_citation_delta
from daecore.memory.records.citations import (
    CITATIONS_PER_RECORD_MAX,
    cites_document,
    rebind_citation_entry,
    rebind_note_citation_entries,
    refuse_held_retired_targets,
    refuse_retired_targets,
)
from daecore.memory.records.contracts import (
    ANNOTATION_CONTENT_MAX,
    ANNOTATIONS_CAP,
    ANNOTATIONS_KEY,
    SAC_CORRECTION_PROVENANCE_KEY,
    SAC_FIRST_RECORDED_KEY,
    MemoryEventType,
    forgotten_count,
    memory_event_id,
    normalize_correction_reason,
)
from daecore.memory.records.contracts import annotation_revision as annotation_revision_of
from daecore.memory.records.correction_occurrences import (
    CORRECTION_OCCURRENCE_SCHEMA_VERSION,
    REOPENED_INCARNATION_KEY,
    CorrectionHistoryError,
    WinnerDisposition,
    retirement_snapshot,
    retirement_state,
    winner_snapshot,
)
from daecore.memory.records.lifecycle import materialize_lifecycle
from daecore.memory.records.origin_rights import authored_origin, correction_rights
from daecore.memory.records.remember import (
    ReadoptionIntent,
    RememberDisposition,
    RememberWriteResult,
)
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
    format_time,
    utc_now,
)

# Birth provenance retained for exact inspection. Effective correction ownership
# belongs to the occurrence descriptor, never to these presentation markers.
SAC_REPLACEMENT_MARKER = '_sac_corrects'

# The corresponding birth provenance for a consolidated memory.
SAC_MERGE_MARKER = '_sac_merges'


def _required_reason(reason: str) -> str:
    try:
        return normalize_correction_reason(reason)
    except ValueError as exc:
        raise CorrectionError(str(exc)) from exc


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
# The single "mark this record superseded" definition
# --------------------------------------------------------------------------

def apply_supersession_fields(
    targets: list[MemoryRecord],
    winner: MemoryRecord | None,
    *,
    now: datetime,
    closed_by: str | None,
) -> None:
    """Close the targets' validity intervals and link an optional successor.

    Mutates in place; does NOT persist and does NOT emit events — callers own
    persistence and event semantics. The lifecycle fields are deliberately
    untouched: they are derived from the revision's events, and closing a
    validity interval is not one of them.

    ``winner=None`` is a pure retire: the interval closes without claiming a
    successor. A replacement sets both successor fields.
    """
    from daecore.memory.records.succession import TERMINAL_SUCCESSION, SuccessionEndpoint

    endpoint = (SuccessionEndpoint('successor', winner.id, winner.incarnation_id)
                if winner is not None else TERMINAL_SUCCESSION)
    for target in targets:
        target.invalid_at = now
        target.closed_by = closed_by
        target.superseded_by = winner.id if winner is not None else None
        target.succession = endpoint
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
    reviewed_ids: tuple[str, ...] | None = None,
    expected_revisions: dict[str, str] | None = None,
    proof_deadline: float | None = None,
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
        try:
            events, result, changed = mutate(get_record, now or utc_now())
        except CorrectionHistoryError as exc:
            raise CorrectionDependencyError(str(exc)) from exc
        from daecore.memory.records.revisions import require_exact_revisions

        expected = (require_exact_revisions(reviewed_ids, expected_revisions)
                    if reviewed_ids is not None else None)
        # A no-op still checks the reviewed preimage in the mutation transaction.
        if not events and not changed and expected is None:
            return result
        # Date propagation can report an already changed participant again.
        changed = list({id(record): record for record in changed}.values())
        if events:
            store._backend.require_write_time((record.id for record in changed), min(event.created_at for event in events))
        from daecore.memory.records.validation import validate_record

        for record in changed:
            validate_record(record)
        participants = set(result.get('target_ids', ()))
        participants.update(result[key] for key in ('target_id', 'winner_id') if result.get(key))
        if proof_deadline is not None:
            require_proof_budget(proof_deadline)
        revisions = store._backend.commit_correction(
            changed,
            events,
            enqueue_projection=enqueue_projection,
            expected_revisions=expected,
            revision_ids=tuple(sorted(participants)),
        )
        result['memory_revisions'] = revisions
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
    get_record: Callable[[str], MemoryRecord | None],
) -> MemoryRecord:
    """Validate the prepared replacement again before changing any target."""
    if fresh is None or fresh.incarnation_id != expected.incarnation_id:
        raise CorrectionTargetChangedError('replacement memory is unavailable or was recreated; read it again')
    if not fresh.is_owned:
        raise CorrectionTargetChangedError('replacement memory must be owned')
    if fresh.pending_winner_for is not None:
        if not activate or fresh.pending_winner_for not in target_ids:
            raise PendingCorrectionCollisionError(
                f'replacement memory {fresh.id} is pending for another correction; '
                'finish that correction or choose different content'
            )
    elif not fresh.is_current:
        resolution = resolve_successor(fresh, get_record)
        if resolution.state not in {'current', 'retired'}:
            raise CorrectionTargetChangedError(
                f'{fresh.id} cannot be reopened because its replacement path is {resolution.state}; inspect its history'
            )
        if resolution.state == 'current' and resolution.last_available.id not in target_ids:
            raise CurrentReplacementRequiredError(
                f'Reopening {fresh.id} requires correcting its current replacement '
                f'{resolution.last_available.id}; make that memory a target of this correction.'
            )
    return fresh


@dataclass
class _CorrectionParticipants:
    targets: list[MemoryRecord]
    winner: MemoryRecord | None
    snapshots: dict
    disposition: WinnerDisposition
    before: dict | None
    incoming_before: Any


@dataclass
class _CorrectionWrite:
    """One correction intent, applied to fresh participants under the writer lock."""

    store: Any
    targets: list[str]
    merge: bool
    reason: str
    winner: MemoryRecord | None
    winner_created: bool
    winner_id: str | None
    activate_winner: bool
    runtime: str | None
    session: str | None
    model: str | None
    producer_id: str
    workspace_id: str | None
    citations: tuple[Any, ...]
    reason_citations: tuple[Any, ...]
    corpus_resolver: Any | None
    carry_citations: bool
    judge_documents: Callable | None
    correction_id: str
    source_references: Any
    proof_deadline: float | None

    @property
    def verb(self):
        return 'merge' if self.merge else 'supersede'

    def _participants(self, get_record):
        def read_winner():
            return (_require_correction_winner(
                self.winner, get_record(self.winner_id), target_ids=set(self.targets), activate=self.activate_winner,
                get_record=get_record,
            ) if self.winner is not None else None)

        fresh_winner = read_winner() if self.merge else None
        resolved: list[MemoryRecord] = []
        for tid in self.targets:
            target = get_record(tid)
            if target is None:
                raise CorrectionTargetChangedError(f'{self.verb} target {tid!r} not found')
            if not target.is_current:
                raise CorrectionTargetChangedError(f'{tid!r} is already retired; nothing to {self.verb}')
            if is_source_anchored(target):
                raise CorrectionError(
                    f'{tid!r} is source-anchored ({target.origin.value}); edit the '
                    f'source document instead — a {self.verb} would be undone by the next reindex'
                )
            resolved.append(target)
        if not self.merge:
            fresh_winner = read_winner()

        return resolved, fresh_winner

    def _capture(self, resolved, fresh_winner):
        # Every participant is read under the writer lock. Refuse before changing
        # any of them, then capture each target's preimage before field changes.
        if fresh_winner is not None:
            refuse_held_retired_targets(fresh_winner, frozenset(self.targets))
        snapshots = {target.id: retirement_snapshot(target) for target in resolved}
        disposition = WinnerDisposition.NONE
        before = None
        if fresh_winner is not None:
            if self.winner_created or fresh_winner.pending_winner_for in self.targets:
                disposition = WinnerDisposition.CREATED
            else:
                disposition = (WinnerDisposition.REUSED_CURRENT if fresh_winner.is_current
                               else WinnerDisposition.REOPENED_RETIRED)
                before = winner_snapshot(fresh_winner)
        incoming_before = None
        if disposition is WinnerDisposition.REOPENED_RETIRED:
            if self.proof_deadline is None:
                raise CorrectionTargetChangedError('replacement changed after preparation; read it again')
            incoming_before = encode_dependencies(self.source_references(fresh_winner.id) | canonical_dependencies(
                self.store, fresh_winner.id, deadline=self.proof_deadline,
            ))
        return _CorrectionParticipants(resolved, fresh_winner, snapshots, disposition, before, incoming_before)

    def _prepare_winner(self, change, now):
        # Clear a reopened ancestor's old effective edge in the same write that
        # closes the explicit targets. Historical occurrences retain that edge.
        if change.disposition is WinnerDisposition.REOPENED_RETIRED:
            change.winner.invalid_at = change.winner.superseded_by = change.winner.closed_by = None
            change.winner.succession = None
        apply_supersession_fields(change.targets, change.winner, now=now, closed_by=self.correction_id)
        assertion_events: list[MemoryEvent] = []
        if change.winner is not None:
            wmeta = dict(change.winner.metadata or {})
            if self.activate_winner and not change.winner.is_current and change.winner.pending_winner_for in self.targets:
                # A pending winner opens only in the same commit that closes all
                # targets. An already-current reused winner is never birth-marked.
                change.winner.invalid_at = None
                change.winner.superseded_by = None
                change.winner.succession = None
                change.winner.closed_by = None
                change.winner.pending_winner_for = None
                change.winner.updated_at = now
            if change.disposition is WinnerDisposition.CREATED:
                # A retry can activate its earlier pending mint without creating
                # a row. It still owns that winner, so its inverse must retire it.
                if self.merge:
                    wmeta[SAC_MERGE_MARKER] = list(self.targets)
                    ancestry = {'target_ids': list(self.targets)}
                else:
                    wmeta[SAC_REPLACEMENT_MARKER] = self.targets[0]
                    ancestry = {'target_id': self.targets[0]}
                wmeta[SAC_CORRECTION_PROVENANCE_KEY] = {
                    **ancestry, 'reason': self.reason, 'correction_id': self.correction_id, 'at': format_time(now),
                }
            wmeta[SAC_FIRST_RECORDED_KEY] = {
                **_first_recorded_dates(wmeta),
                self.correction_id: format_time(min(first_recorded_at(target) for target in change.targets)),
            }
            change.winner.metadata = wmeta

            if change.disposition in {WinnerDisposition.REUSED_CURRENT, WinnerDisposition.REOPENED_RETIRED}:
                origin, subtype = authored_origin(self.producer_id)
                reaffirm_provenance(
                    change.winner, evidence=None, origin=origin, origin_subtype=subtype,
                    created_at=now, workspace_id=self.workspace_id,
                )
                assertion = MemoryEvent(
                    record_id=change.winner.id, event_type=MemoryEventType.REAFFIRMED, created_at=now,
                    reason='correction deliberately adopted retained memory',
                    metadata={
                        'correction_id': self.correction_id, 'client': self.runtime, 'model': self.model, 'session': self.session,
                        'assertion': assertion_provenance(origin=origin, origin_subtype=subtype, workspace_id=self.workspace_id),
                    },
                )
                assertion_events.append(assertion)
                materialize_lifecycle(change.winner, events=[*self.store.subject_events_for_record(change.winner.id), assertion],
                                      now=now)

        return assertion_events

    def _events(self, change, assertion_events, citation_events, reason_entries, now):
        target_event_ids = {target.id: memory_event_id() for target in change.targets}
        head_id = target_event_ids[self.targets[0]]
        operation = {
            'schema_version': CORRECTION_OCCURRENCE_SCHEMA_VERSION,
            'target_ids': list(self.targets), 'winner_disposition': change.disposition.value,
            'winner_incarnation_id': change.winner.incarnation_id if change.winner is not None else None,
            'winner_before': change.before,
            'incoming_before': change.incoming_before,
            'owned_event_ids': [event.event_id for event in (*assertion_events, *citation_events)],
        }
        for assertion in assertion_events:
            assertion.metadata['operation_head'] = head_id
            assertion.metadata['operation_head_target'] = self.targets[0]
            if change.disposition is WinnerDisposition.REOPENED_RETIRED:
                assertion.metadata[REOPENED_INCARNATION_KEY] = change.winner.incarnation_id
        events: list[MemoryEvent] = []
        for target in change.targets:
            append_author(target, build_author_entry(
                runtime=self.runtime, session=self.session, model=self.model, action='superseded',
                now=now, correction_id=self.correction_id,
            ))
            events.append(MemoryEvent(
                event_id=target_event_ids[target.id],
                record_id=target.id,
                event_type=MemoryEventType.SUPERSEDED,
                created_at=now,
                reason=self.reason,
                metadata={
                    'correction_id': self.correction_id,
                    'mode': 'merge' if self.merge else 'replace' if self.winner_id is not None else 'retire',
                    'target_id': target.id,
                    'winner_id': self.winner_id,
                    'winner_incarnation_id': change.winner.incarnation_id if change.winner is not None else None,
                    'winner_disposition': change.disposition.value,
                    'operation_head': head_id,
                    'operation_head_target': self.targets[0],
                    **({'operation': operation} if target.id == self.targets[0] else {}),
                    'snapshot': change.snapshots[target.id],
                    'reason_citations': reason_entries,
                    'client': self.runtime,
                    'model': self.model,
                    'session': self.session,
                },
            ))
        return [*events, *assertion_events, *citation_events]

    def mutate(self, get_record, now):
        reason_entries = resolve_reason_citation_entries(
            self.reason_citations, correction_id=self.correction_id, reason=self.reason,
            store=self.store, corpus_resolver=self.corpus_resolver, now=now,
        )

        resolved, fresh_winner = self._participants(get_record)
        change = self._capture(resolved, fresh_winner)
        assertion_events = self._prepare_winner(change, now)
        carried = None
        if self.carry_citations and change.winner is not None:
            citation_events, *carried = _carry_to_winner(
                change.winner, change.targets, get_record=get_record, judge_documents=self.judge_documents,
                correction_id=self.correction_id, runtime=self.runtime, session=self.session, model=self.model, now=now,
                retired=frozenset(self.targets),
            )
        else:
            citation_events = _cite_winner(
                change.winner, self.citations, store=self.store, corpus_resolver=self.corpus_resolver,
                correction_id=self.correction_id, runtime=self.runtime, session=self.session, model=self.model, now=now,
                retired=frozenset(self.targets),
            )
        events = self._events(change, assertion_events, citation_events, reason_entries, now)
        result = {
            'correction_id': self.correction_id,
            **({'target_ids': list(self.targets)} if self.merge else {'target_id': self.targets[0]}),
            'winner_id': self.winner_id,
            'mode': 'merge' if self.merge else 'replace' if self.winner_id is not None else 'retire',
            'notes_left': _notes_left(change.targets),
        }
        if carried is not None:
            result['citations_carried'], result['citations_dropped'] = carried
        changed = [*change.targets, change.winner] if change.winner is not None else change.targets
        return events, result, changed



def _apply_correction(
    store: Any,
    targets: list[str],
    *,
    merge: bool,
    reason: str,
    winner: MemoryRecord | None,
    winner_created: bool,
    activate_winner: bool,
    expected_revisions: dict[str, str],
    runtime: str | None,
    session: str | None,
    model: str | None,
    producer_id: str,
    workspace_id: str | None,
    citations: tuple[Any, ...],
    reason_citations: tuple[Any, ...],
    corpus_resolver: Any | None,
    carry_citations: bool,
    judge_documents: Callable[[list[dict[str, Any]]], list[str | None]] | None,
    now: datetime | None,
) -> dict[str, Any]:
    """Apply one validated correction shape through the same atomic writer.

    Targets arrive in their public operation's order. The merge's winner-first
    eligibility check and single correction's target-first check preserve which
    refusal a caller receives when more than one participant has changed.
    """
    correction_id = new_correction_id()
    winner_id = winner.id if winner is not None else None

    reviewed = (*targets, *((winner.id,) if winner is not None and not winner_created else ()))
    scope = (dependency_scope(store)
             if winner is not None and winner.invalid_at is not None and winner.pending_winner_for is None
             else nullcontext((None, None)))
    with scope as (source_references, proof_deadline):
        mutation = _CorrectionWrite(
            store=store,
            targets=targets,
            merge=merge,
            reason=reason,
            winner=winner,
            winner_created=winner_created,
            winner_id=winner_id,
            activate_winner=activate_winner,
            runtime=runtime,
            session=session,
            model=model,
            producer_id=producer_id,
            workspace_id=workspace_id,
            citations=citations,
            reason_citations=reason_citations,
            corpus_resolver=corpus_resolver,
            carry_citations=carry_citations,
            judge_documents=judge_documents,
            correction_id=correction_id,
            source_references=source_references,
            proof_deadline=proof_deadline,
        )
        return _commit_correction_under_lock(
            store, mutation.mutate, now=now, reviewed_ids=reviewed, expected_revisions=expected_revisions,
            proof_deadline=proof_deadline,
        )


def readopt_record(
    store: Any,
    content: str,
    intent: ReadoptionIntent,
    *,
    producer_id: str = 'agent',
    evidence: dict[str, Any] | None = None,
    content_byte_limit: int | None = None,
    workspace_id: str | None = None,
    client: str | None = None,
    model: str | None = None,
    session: str | None = None,
    citations: tuple[Any, ...] = (),
    corpus_resolver: Any | None = None,
    now: datetime | None = None,
) -> RememberWriteResult:
    """Adopt reviewed retained wording after its whole replacement path retired."""
    from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES, memory_id
    from daecore.memory.records.revisions import MemoryRevisionError
    from daecore.memory.records.schema import validate_memory_content
    from daecore.memory.records.succession import SuccessionEndpoint

    if not isinstance(intent, ReadoptionIntent):
        raise TypeError('readopt must be a ReadoptionIntent containing the reviewed token and a new reason')
    content = validate_memory_content(content, MAX_MEMORY_CONTENT_BYTES if content_byte_limit is None
                                      else min(MAX_MEMORY_CONTENT_BYTES, content_byte_limit))
    identity = memory_id(content)
    origin, origin_subtype = authored_origin(producer_id)
    review = review_retirement(store.backend, identity)
    if review.token is None:
        if review.resolution.state == 'current' and review.resolution.last_available.id != identity:
            raise CurrentReplacementRequiredError(
                f'This memory has current replacement {review.resolution.last_available.id}; '
                'correct that memory with correct_memory instead of readopting through remember.'
            )
        raise MemoryRevisionError('readoption_ineligible',
                                  'Readoption requires a retained retired memory and a complete path with no current replacement.')
    if intent.retirement_revision != review.token:
        raise MemoryRevisionError('retirement_changed', 'The reviewed retirement changed; inspect it before deciding again.')
    expected = {item.record.id: item.memory_revision for item in review.path}
    def _mutate(get_record, at):
        participants = [get_record(item.record.id) for item in review.path]
        if any(record is None or record.is_current or record.pending_winner_for or record.invalid_at is None
               for record in participants) or participants[-1].superseded_by is not None:
            raise MemoryRevisionError('retirement_changed', 'The reviewed retirement changed; inspect it before deciding again.')
        if any(is_source_anchored(record) for record in participants):
            raise CorrectionError('source-owned memory cannot be readopted; repair its source')
        target = participants[0]
        terminal = participants[-1] if len(participants) > 1 else None
        def snapshot(record):
            return {'id': record.id, 'incarnation_id': record.incarnation_id, **retirement_state(record)}
        event = MemoryEvent(
            record_id=identity, event_type=MemoryEventType.READOPTED, created_at=at,
            reason=intent.correction_reason,
            metadata={'path': [snapshot(record) for record in participants],
                      'client': client, 'model': model, 'session': session,
                      'assertion': assertion_provenance(origin=origin, origin_subtype=origin_subtype,
                                                       workspace_id=workspace_id)},
        )
        # The terminal never becomes current. Clear the adopted ancestor's old
        # edge first, then connect the still-retired terminal to that ancestor.
        target.invalid_at = target.superseded_by = target.closed_by = None
        target.succession = None
        target.updated_at = at
        changed = [target]
        if terminal is not None:
            terminal.superseded_by = identity
            terminal.succession = SuccessionEndpoint('successor', identity, target.incarnation_id)
            terminal.updated_at = at
            changed.append(terminal)
        reaffirm_provenance(target, evidence=evidence, origin=origin, origin_subtype=origin_subtype,
                           created_at=at, workspace_id=workspace_id)
        author = build_author_entry(runtime=client, session=session, model=model, action='readopted', now=at)
        append_author(target, {**author, 'adoption_event_id': event.event_id})
        events = [event]
        if citations:
            entries = resolve_citation_entries(citations, source_record=target, store=store,
                                               corpus_resolver=corpus_resolver, now=at)
            events.append(apply_citation_delta(target, operation='readopt', added=entries,
                                               client=client, model=model, session=session, now=at))
        materialize_lifecycle(target, events=[*store.backend.subject_events_for_record(identity), *events], now=at)
        return events, {'target_id': identity, 'record': target, 'adoption_event_id': event.event_id}, changed

    result = _commit_correction_under_lock(store, _mutate, now=now, reviewed_ids=tuple(expected),
                                           expected_revisions=expected)
    return RememberWriteResult(
        record=result['record'], disposition=RememberDisposition.READOPTED,
        memory_revision=result['memory_revisions'][identity], adoption_event_id=result['adoption_event_id'],
    )


def supersede_record(
    store: Any,
    target_id: str,
    *,
    reason: str,
    expected_revisions: dict[str, str],
    winner: MemoryRecord | None = None,
    winner_created: bool = False,
    activate_winner: bool = False,
    runtime: str | None = None,
    session: str | None = None,
    model: str | None = None,
    producer_id: str = 'agent',
    workspace_id: str | None = None,
    citations: tuple[Any, ...] = (),
    reason_citations: tuple[Any, ...] = (),
    corpus_resolver: Any | None = None,
    carry_citations: bool = False,
    judge_documents: Callable[[list[dict[str, Any]]], list[str | None]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Retire ``target_id`` from ordinary recall while retaining its history.

    With ``winner``, record it as the replacement and link the lineage; without,
    a pure retire. ``winner_created`` MUST be True only when ``winner`` is a
    genuinely new record this correction authored (never one ``new_content``
    collapsed onto a pre-existing memory). The occurrence records the exact
    winner instance and whether it was created, reused current or reopened.

    ``activate_winner`` closes the replace crash-window: the caller mints the
    replacement with a pending-winner fence so a crash
    before this commit leaves it out of recall, then sets ``activate_winner`` so
    this commit activates it in the same write that hides the target. A retained
    retired winner instead reopens from its captured preimage, and any effective
    current successor must be explicitly targeted by this correction.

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
    reason = _required_reason(reason)

    if winner is not None and winner.id == target_id:
        raise CorrectionError('a record cannot supersede itself')
    if citations and winner is None:
        raise CorrectionError('a retire has no replacement body to cite from')

    return _apply_correction(
        store, [target_id], merge=False, reason=reason, winner=winner,
        winner_created=winner_created, activate_winner=activate_winner, expected_revisions=expected_revisions,
        runtime=runtime, session=session, model=model, citations=citations, reason_citations=reason_citations,
        producer_id=producer_id, workspace_id=workspace_id,
        corpus_resolver=corpus_resolver, carry_citations=carry_citations, judge_documents=judge_documents, now=now,
    )


# --------------------------------------------------------------------------
# Merge (N→1 supersede — the multi-target sibling of supersede_record)
# --------------------------------------------------------------------------

def merge_records(
    store: Any,
    target_ids: list[str],
    *,
    reason: str,
    winner: MemoryRecord,
    expected_revisions: dict[str, str],
    winner_created: bool = False,
    activate_winner: bool = False,
    runtime: str | None = None,
    session: str | None = None,
    model: str | None = None,
    producer_id: str = 'agent',
    workspace_id: str | None = None,
    citations: tuple[Any, ...] = (),
    reason_citations: tuple[Any, ...] = (),
    corpus_resolver: Any | None = None,
    carry_citations: bool = False,
    judge_documents: Callable[[list[dict[str, Any]]], list[str | None]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Merge ≥2 memories into one winner — supersede every target in favour of a
    single consolidated replacement, atomically, under one correction id.

    The N→1 sibling of :func:`supersede_record`. Targets may come from different
    workspaces: their original attribution and dated context remain retained.
    All target retirements and the winner's adoption commit together. A safe
    inverse restores every target and respects the winner's prior disposition.

    ``winner`` is required (a merge always replaces); ``winner.id`` must not be a
    target; ≥2 distinct targets are required (one target is a plain supersede, not a
    merge). ``winner_created`` / ``activate_winner`` carry the same crash-window
    semantics as :func:`supersede_record`: the caller mints the winner HIDDEN, and
    this commit opens it in the same write that hides the targets. An existing
    current or retired winner follows the retained-winner rules above.

    Refuses missing / already-retired / source-anchored targets. Emits one
    ``SUPERSEDED`` event per target (all sharing ``correction_id`` and carrying
    ``mode='merge'`` and that target's prior state). One group header keeps the
    winner's prior state and effect identities. Returns
    ``{correction_id, target_ids, winner_id, mode='merge', notes_left}``,
    with each target's active-note count in ``notes_left``. ``carry_citations``
    and ``judge_documents`` work as in :func:`supersede_record`, over every target.
    """
    reason = _required_reason(reason)
    if winner is None:
        raise CorrectionError('merge requires a winner record')
    targets = sorted(dict.fromkeys(target_ids or []))  # distinct, deterministic order
    if len(targets) < 2:
        raise CorrectionError('merge requires at least 2 distinct target memory ids')
    if winner.id in targets:
        raise CorrectionError('a record cannot be a merge target of itself')

    return _apply_correction(
        store, targets, merge=True, reason=reason, winner=winner,
        winner_created=winner_created, activate_winner=activate_winner, expected_revisions=expected_revisions,
        runtime=runtime, session=session, model=model, citations=citations, reason_citations=reason_citations,
        producer_id=producer_id, workspace_id=workspace_id,
        corpus_resolver=corpus_resolver, carry_citations=carry_citations, judge_documents=judge_documents, now=now,
    )


# --------------------------------------------------------------------------
# Revert (reversibility primitive)
# --------------------------------------------------------------------------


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
    expected_revisions: dict[str, str],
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
        # A note keeps its own timestamp, so annotating leaves ``updated_at``
        # unchanged; that also keeps annotation from reordering retrieval history.
        return [event], _note_result(target, 'annotated', entry, len(active)), [target]

    return _commit_correction_under_lock(
        store,
        _mutate,
        now=now,
        enqueue_projection=False,
        reviewed_ids=(target_id,),
        expected_revisions=expected_revisions,
    )


def edit_annotation(
    store: Any,
    target_id: str,
    *,
    annotation_event_id: str,
    annotation_revision: str,
    content: str,
    expected_revisions: dict[str, str],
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

    return _commit_correction_under_lock(
        store, _mutate, now=now, enqueue_projection=False,
        reviewed_ids=(target_id,), expected_revisions=expected_revisions,
    )


def withdraw_annotation(
    store: Any,
    target_id: str,
    *,
    annotation_event_id: str,
    annotation_revision: str,
    expected_revisions: dict[str, str],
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

    return _commit_correction_under_lock(
        store, _mutate, now=now, enqueue_projection=False,
        reviewed_ids=(target_id,), expected_revisions=expected_revisions,
    )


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
    'correction_summary',
    'is_annotate_denied',
    'is_source_anchored',
    'merge_records',
    'new_correction_id',
    'readopt_record',
    'revert_correction',
    'supersede_record',
    'withdraw_annotation',
]
