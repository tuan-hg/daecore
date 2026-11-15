"""Atomic correction, merge and readoption of owned memories.

A correction retains its retired targets and records one decision occurrence.
The replacement can be new, already current, or deliberately reopened from a
prior retired period. Effective retirement ownership stays separate from that
history, so returning to the same content ID does not create a pointer cycle.
Readoption makes retained retired wording current again as a new decision,
once its whole replacement path has retired.

This module is the correction subsystem's public face: other packages also
import undo, the correction errors and the first-recorded dates a correction
carries from here, while their owners stay private to the memory package.
Which citations a replacement carries over is decided in
:mod:`daecore.memory.correction_citations`. Source-owned records must instead
be repaired at their source.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from functools import cache
from typing import TYPE_CHECKING, Any

from daecore.evidence_identity import EvidenceKind, mint
from daecore.memory.citation_resolution import cite_record
from daecore.memory.correction_citations import CarriedCitations, carried_citations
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
from daecore.memory.correction_state import resolve_successor, review_retirement
from daecore.memory.correction_undo import revert_correction
from daecore.memory.records.annotations import active_annotations
from daecore.memory.records.authorship import (
    UNATTRIBUTED,
    MemoryAuthor,
    append_author,
    build_author_entry,
    reaffirm_provenance,
)
from daecore.memory.records.citation_changes import apply_citation_delta
from daecore.memory.records.citations import refuse_held_retired_targets
from daecore.memory.records.contracts import (
    SAC_CORRECTION_PROVENANCE_KEY,
    SAC_FIRST_RECORDED_KEY,
    MemoryEventType,
    forgotten_count,
    memory_event_id,
    normalize_correction_reason,
)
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
from daecore.memory.records.origin_rights import is_source_anchored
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

if TYPE_CHECKING:
    from daecore.memory.correction_request import CorrectionRequest, Replacement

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

def commit_under_lock(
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
    store. The SQLCipher database commits those rows and their audit events in
    one ``BEGIN IMMEDIATE`` transaction. Content or retrieval-coordinate
    changes also enqueue projection work; metadata-only annotation explicitly
    does not.
    """
    with store._locked():
        # A write only reads its named participants. Repeated references share
        # one mutable object for this transaction; unrelated bodies stay unread.
        get_record = cache(store._database.get_record)
        at = now or utc_now()
        try:
            events, result, changed = mutate(get_record, at)
        except CorrectionHistoryError as exc:
            raise CorrectionDependencyError(str(exc)) from exc
        expected = _reviewed_revisions(reviewed_ids, expected_revisions)
        # A no-op still checks the reviewed preimage in the mutation transaction.
        if not events and not changed and expected is None:
            return result
        changed = _checked_changes(store, events, changed, at)
        if proof_deadline is not None:
            require_proof_budget(proof_deadline)
        result['memory_revisions'] = store._database.commit_correction(
            changed,
            events,
            enqueue_projection=enqueue_projection,
            expected_revisions=expected,
            revision_ids=_participant_ids(result),
        )
    return result


def _reviewed_revisions(reviewed_ids: tuple[str, ...] | None,
                        expected_revisions: dict[str, str] | None) -> dict[str, str] | None:
    """The reviewed revisions the commit must still find, or None when the write reviewed nothing."""
    from daecore.memory.records.revisions import require_exact_revisions

    return require_exact_revisions(reviewed_ids, expected_revisions) if reviewed_ids is not None else None


def _checked_changes(store: Any, events: list[MemoryEvent], changed: list[MemoryRecord],
                     at: datetime) -> list[MemoryRecord]:
    """The changed records, each once, after the write-time and record checks."""
    from daecore.memory.records.validation import validate_record

    # Date propagation can report an already changed participant again.
    changed = list({id(record): record for record in changed}.values())
    if events or changed:
        # A note change records no event; it happens at the write's own time.
        written = min(event.created_at for event in events) if events else at
        store._database.require_write_time((record.id for record in changed), written)
    for record in changed:
        validate_record(record)
    return changed


def _participant_ids(result: dict[str, Any]) -> tuple[str, ...]:
    """The records a write's result names, whose revisions the commit returns."""
    participants = set(result.get('target_ids', ()))
    participants.update(result[key] for key in ('target_id', 'winner_id') if result.get(key))
    return tuple(sorted(participants))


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
        raise CorrectionTargetChangedError('replacement memory is unavailable or was recreated; read it again',
                                           code='memory_changed')
    require_reusable_winner(fresh, target_ids=target_ids, activate=activate, get_record=get_record)
    return fresh


def require_reusable_winner(record: MemoryRecord, *, target_ids: set[str], activate: bool,
                            get_record: Callable[[str], MemoryRecord | None]) -> None:
    """Refuse a retained memory with the replacement's wording that this correction cannot take over:
    one not owned, one held for another correction, or a retired one whose replacement path does not end
    in a target. A correction applies this when it reads the wording, and again under the commit lock."""
    if not record.is_owned:
        raise CorrectionTargetChangedError('replacement memory must be owned', code='authority_denied')
    if record.pending_winner_for is not None:
        _require_pending_for_this_correction(record, target_ids=target_ids, activate=activate)
    elif not record.is_current:
        _require_reopenable(record, target_ids=target_ids, get_record=get_record)


def _require_pending_for_this_correction(fresh: MemoryRecord, *, target_ids: set[str], activate: bool) -> None:
    """A hidden replacement may open only for the correction that minted it."""
    if not activate or fresh.pending_winner_for not in target_ids:
        raise PendingCorrectionCollisionError(
            f'replacement memory {fresh.id} is pending for another correction; '
            'finish that correction or choose different content'
        )


def _require_reopenable(fresh: MemoryRecord, *, target_ids: set[str],
                        get_record: Callable[[str], MemoryRecord | None]) -> None:
    """A retired replacement reopens only along a readable path whose current end this correction retires."""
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
    request: CorrectionRequest
    replacement: Replacement | None
    corpus_resolver: Any | None
    correction_id: str
    source_references: Any
    proof_deadline: float | None

    @property
    def verb(self):
        return 'merge' if self.merge else 'supersede'

    @property
    def mode(self) -> str:
        return 'merge' if self.merge else 'replace' if self.winner_id is not None else 'retire'

    @property
    def winner_id(self) -> str | None:
        return self.replacement.record.id if self.replacement is not None else None

    def _participants(self, get_record):
        def read_winner():
            return (_require_correction_winner(
                self.replacement.record, get_record(self.winner_id), target_ids=set(self.targets),
                activate=self.replacement.activate, get_record=get_record,
            ) if self.replacement is not None else None)

        fresh_winner = read_winner() if self.merge else None
        resolved: list[MemoryRecord] = []
        for tid in self.targets:
            target = get_record(tid)
            if target is None:
                raise CorrectionTargetChangedError(f'{self.verb} target {tid!r} not found', code='not_found')
            if not target.is_current:
                raise CorrectionTargetChangedError(f'{tid!r} is already retired; nothing to {self.verb}',
                                                   code='target_retired', memory_id=tid)
            if is_source_anchored(target):
                raise CorrectionTargetChangedError(
                    f'{tid!r} is read from its source document ({target.origin.value}); edit it there, '
                    f'since a {self.verb} would be undone by the next reindex', code='authority_denied',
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
            if self.replacement.created or fresh_winner.pending_winner_for in self.targets:
                disposition = WinnerDisposition.CREATED
            else:
                disposition = (WinnerDisposition.REUSED_CURRENT if fresh_winner.is_current
                               else WinnerDisposition.REOPENED_RETIRED)
                before = winner_snapshot(fresh_winner)
        incoming_before = None
        if disposition is WinnerDisposition.REOPENED_RETIRED:
            if self.proof_deadline is None:
                raise CorrectionTargetChangedError('replacement changed after preparation; read it again',
                                                   code='memory_changed')
            incoming_before = encode_dependencies(self.source_references(fresh_winner.id) | canonical_dependencies(
                self.store, fresh_winner.id, deadline=self.proof_deadline,
            ))
        return _CorrectionParticipants(resolved, fresh_winner, snapshots, disposition, before, incoming_before)

    def _prepare_winner(self, change, now) -> list[MemoryEvent]:
        """Close the targets and ready the winner to take over; returns the winner's reaffirmation events."""
        # Clear a reopened ancestor's old effective edge in the same write that
        # closes the explicit targets. Historical occurrences retain that edge.
        if change.disposition is WinnerDisposition.REOPENED_RETIRED:
            change.winner.invalid_at = change.winner.superseded_by = change.winner.closed_by = None
            change.winner.succession = None
        apply_supersession_fields(change.targets, change.winner, now=now, closed_by=self.correction_id)
        if change.winner is None:
            return []
        self._open_pending_winner(change.winner, now)
        self._mark_winner(change, now)
        return self._reaffirmed(change, now)

    def _open_pending_winner(self, winner: MemoryRecord, now) -> None:
        # A pending winner opens only in the same commit that closes all
        # targets. An already-current reused winner is never birth-marked.
        if self.replacement.activate and not winner.is_current and winner.pending_winner_for in self.targets:
            winner.invalid_at = None
            winner.superseded_by = None
            winner.succession = None
            winner.closed_by = None
            winner.pending_winner_for = None
            winner.updated_at = now

    def _mark_winner(self, change, now) -> None:
        """Record on the winner the correction that created it, and when its targets were first recorded."""
        wmeta = dict(change.winner.metadata or {})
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
                **ancestry, 'reason': self.request.reason, 'correction_id': self.correction_id, 'at': format_time(now),
            }
        wmeta[SAC_FIRST_RECORDED_KEY] = {
            **_first_recorded_dates(wmeta),
            self.correction_id: format_time(min(first_recorded_at(target) for target in change.targets)),
        }
        change.winner.metadata = wmeta

    def _reaffirmed(self, change, now) -> list[MemoryEvent]:
        """An existing winner the correction adopts is asserted again, as a new decision."""
        if change.disposition not in {WinnerDisposition.REUSED_CURRENT, WinnerDisposition.REOPENED_RETIRED}:
            return []
        provenance = self.request.author.assertion
        reaffirm_provenance(change.winner, evidence=None, created_at=now, **provenance)
        assertion = MemoryEvent(
            record_id=change.winner.id, event_type=MemoryEventType.REAFFIRMED, created_at=now,
            reason='correction deliberately adopted retained memory',
            metadata={'correction_id': self.correction_id, **self.request.author.attribution, 'assertion': provenance},
        )
        materialize_lifecycle(change.winner, events=[*self.store.subject_events_for_record(change.winner.id), assertion],
                              now=now)
        return [assertion]

    def _cited(self, winner: MemoryRecord | None, now) -> list[MemoryEvent]:
        """Attach the body citations the request names to its winner, in this commit.

        Each resolves against the cited text now. A reused winner receives them
        inside the correction transaction only, so a refused or failed correction
        leaves its existing citations untouched. The records this correction
        retires resolve against committed rows, which still show them current,
        so they are refused here.
        """
        if self.request.citations and winner is None:
            raise CorrectionError('the record to cite from is no longer in the store; refusing the correction')
        return cite_record(
            winner, self.request.citations, operation='correction', author=self.request.author, store=self.store,
            corpus_resolver=self.corpus_resolver, now=now, correction_id=self.correction_id,
            retired=frozenset(self.targets),
        )

    def _carried(self, change, get_record, now) -> tuple[list[MemoryEvent], CarriedCitations]:
        """Give the winner its targets' citations that still hold, when the request names none."""
        carried = carried_citations(change.winner, change.targets, retired=frozenset(self.targets),
                                    get_record=get_record, judge_documents=self.request.judge_documents)
        if not carried.entries:
            return [], carried
        return [apply_citation_delta(
            change.winner, operation='correction', added=carried.entries, author=self.request.author, now=now,
            correction_id=self.correction_id,
        )], carried

    def _events(self, change, assertion_events, citation_events, now):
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
                self.request.author, action='superseded', now=now, correction_id=self.correction_id,
            ))
            events.append(MemoryEvent(
                event_id=target_event_ids[target.id],
                record_id=target.id,
                event_type=MemoryEventType.SUPERSEDED,
                created_at=now,
                reason=self.request.reason,
                metadata={
                    'correction_id': self.correction_id,
                    'mode': self.mode,
                    'target_id': target.id,
                    'winner_id': self.winner_id,
                    'winner_incarnation_id': change.winner.incarnation_id if change.winner is not None else None,
                    'winner_disposition': change.disposition.value,
                    'operation_head': head_id,
                    'operation_head_target': self.targets[0],
                    **({'operation': operation} if target.id == self.targets[0] else {}),
                    'snapshot': change.snapshots[target.id],
                    **self.request.author.attribution,
                },
            ))
        return [*events, *assertion_events, *citation_events]

    def mutate(self, get_record, now):
        resolved, fresh_winner = self._participants(get_record)
        change = self._capture(resolved, fresh_winner)
        assertion_events = self._prepare_winner(change, now)
        carried = None
        if self.request.carry_citations and change.winner is not None:
            citation_events, carried = self._carried(change, get_record, now)
        else:
            citation_events = self._cited(change.winner, now)
        events = self._events(change, assertion_events, citation_events, now)
        result = {
            'correction_id': self.correction_id,
            **({'target_ids': list(self.targets)} if self.merge else {'target_id': self.targets[0]}),
            'winner_id': self.winner_id,
            'mode': self.mode,
            'notes_left': _notes_left(change.targets),
        }
        if carried is not None:
            result['citations_carried'], result['citations_dropped'] = carried.carried, carried.dropped
        changed = [*change.targets, change.winner] if change.winner is not None else change.targets
        return events, result, changed


def _apply_correction(
    store: Any, targets: list[str], request: CorrectionRequest, *, merge: bool, replacement: Replacement | None,
) -> dict[str, Any]:
    """Apply one validated correction shape through the same atomic writer.

    Targets arrive in their public operation's order. The merge's winner-first
    eligibility check and single correction's target-first check preserve which
    refusal a caller receives when more than one participant has changed.
    """
    correction_id = new_correction_id()
    winner = replacement.record if replacement is not None else None
    reviewed = (*targets, *((winner.id,) if winner is not None and not replacement.created else ()))
    scope = (dependency_scope(store)
             if winner is not None and winner.invalid_at is not None and winner.pending_winner_for is None
             else nullcontext((None, None)))
    with scope as (source_references, proof_deadline):
        mutation = _CorrectionWrite(
            store=store, targets=targets, merge=merge, request=request, replacement=replacement,
            corpus_resolver=request.corpus_resolver(), correction_id=correction_id,
            source_references=source_references, proof_deadline=proof_deadline,
        )
        return commit_under_lock(
            store, mutation.mutate, now=request.now, reviewed_ids=reviewed,
            expected_revisions=request.expected_revisions, proof_deadline=proof_deadline,
        )


def _reviewed_retirement(store: Any, identity: str, intent: ReadoptionIntent) -> Any:
    """The retirement this readoption reviewed, refused unless it still stands."""
    from daecore.memory.records.revisions import MemoryRevisionError

    review = review_retirement(store.database, identity)
    if review.token is None:
        if review.resolution.state == 'current' and review.resolution.last_available.id != identity:
            raise CurrentReplacementRequiredError(
                f'This memory has current replacement {review.resolution.last_available.id}; '
                'correct that memory with correct_memory instead of readopting through remember.'
            )
        raise MemoryRevisionError('readoption_ineligible',
                                  'Readoption requires a retained retired memory and a complete path with no current replacement.')
    if intent.retirement_revision != review.token:
        raise MemoryRevisionError('memory_changed', 'The reviewed retirement changed; inspect it before deciding again.')
    return review


def _retired_path(get_record: Callable[[str], Any], review: Any) -> list[MemoryRecord]:
    """The reviewed path read under the lock, refused if any of it moved."""
    from daecore.memory.records.revisions import MemoryRevisionError

    participants = [get_record(item.record.id) for item in review.path]
    if any(record is None or record.is_current or record.pending_winner_for or record.invalid_at is None
           for record in participants) or participants[-1].superseded_by is not None:
        raise MemoryRevisionError('memory_changed', 'The reviewed retirement changed; inspect it before deciding again.')
    if any(is_source_anchored(record) for record in participants):
        raise CorrectionTargetChangedError('memory read from a source document cannot be readopted; change its source',
                                           code='authority_denied')
    return participants


def _reopen_path(participants: list[MemoryRecord], identity: str, at: datetime) -> list[MemoryRecord]:
    """Make the adopted ancestor current; returns the records changed, ancestor first."""
    from daecore.memory.records.succession import SuccessionEndpoint

    target = participants[0]
    terminal = participants[-1] if len(participants) > 1 else None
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
    return changed


def readopt_record(
    store: Any,
    content: str,
    intent: ReadoptionIntent,
    *,
    author: MemoryAuthor = UNATTRIBUTED,
    evidence: dict[str, Any] | None = None,
    content_byte_limit: int | None = None,
    citations: tuple[Any, ...] = (),
    corpus_resolver: Any | None = None,
    now: datetime | None = None,
) -> RememberWriteResult:
    """Adopt reviewed retained wording after its whole replacement path retired."""
    from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES, memory_id
    from daecore.memory.records.schema import validate_memory_content

    if not isinstance(intent, ReadoptionIntent):
        raise TypeError('readopt must be a ReadoptionIntent containing the reviewed token and a new reason')
    content = validate_memory_content(content, MAX_MEMORY_CONTENT_BYTES if content_byte_limit is None
                                      else min(MAX_MEMORY_CONTENT_BYTES, content_byte_limit))
    identity = memory_id(content)
    provenance = author.assertion
    review = _reviewed_retirement(store, identity, intent)
    expected = {item.record.id: item.memory_revision for item in review.path}

    def _mutate(get_record, at):
        participants = _retired_path(get_record, review)
        path = [{'id': record.id, 'incarnation_id': record.incarnation_id, **retirement_state(record)}
                for record in participants]
        event = MemoryEvent(
            record_id=identity, event_type=MemoryEventType.READOPTED, created_at=at,
            reason=intent.correction_reason,
            metadata={'path': path, **author.attribution, 'assertion': provenance},
        )
        changed = _reopen_path(participants, identity, at)
        target = changed[0]
        reaffirm_provenance(target, evidence=evidence, created_at=at, **provenance)
        append_author(target, {**build_author_entry(author, action='readopted', now=at),
                               'adoption_event_id': event.event_id})
        events = [event, *cite_record(target, citations, operation='readopt', author=author, store=store,
                                      corpus_resolver=corpus_resolver, now=at)]
        materialize_lifecycle(target, events=[*store.database.subject_events_for_record(identity), *events], now=at)
        return events, {'target_id': identity, 'record': target, 'adoption_event_id': event.event_id}, changed

    result = commit_under_lock(store, _mutate, now=now, reviewed_ids=tuple(expected),
                                           expected_revisions=expected)
    return RememberWriteResult(
        record=result['record'], disposition=RememberDisposition.READOPTED,
        memory_revision=result['memory_revisions'][identity], adoption_event_id=result['adoption_event_id'],
    )


def supersede_record(
    store: Any, target_id: str, request: CorrectionRequest, *, replacement: Replacement | None = None,
) -> dict[str, Any]:
    """Retire ``target_id`` from ordinary recall while retaining its history.

    With a ``replacement``, record it and link the lineage; without, a pure
    retire. The occurrence records the exact winner instance and whether it was
    created, reused current or reopened. A retained retired winner reopens from
    its captured preimage, and any effective current successor must be
    explicitly targeted by this correction.

    The request's citations are :class:`~daecore.memory.records.citations.CitationInput`
    tuples resolved under the commit lock, so an unusable one refuses the whole
    correction with nothing written. With ``carry_citations`` the winner
    inherits the target's citations
    (:func:`~daecore.memory.correction_citations.carried_citations`).

    Refuses missing/already-superseded targets and source-anchored classes.
    Emits one rich ``SUPERSEDED`` event carrying ``correction_id`` and the revert
    snapshot.

    Returns ``{correction_id, target_id, winner_id, mode, notes_left}`` where mode is
    ``retire`` or ``replace`` and ``notes_left`` counts the target's active notes;
    a carrying replacement adds ``citations_carried`` and ``citations_dropped``.
    """
    reason = _required_reason(request.reason)

    winner = replacement.record if replacement is not None else None
    if winner is not None and winner.id == target_id:
        raise CorrectionError('a memory cannot replace itself')
    if request.citations and winner is None:
        raise CorrectionError('a retire has no replacement body to cite from')

    return _apply_correction(store, [target_id], replace(request, reason=reason), merge=False, replacement=replacement)


# --------------------------------------------------------------------------
# Merge (N→1 supersede — the multi-target sibling of supersede_record)
# --------------------------------------------------------------------------

def merge_records(
    store: Any, target_ids: list[str], request: CorrectionRequest, *, replacement: Replacement | None = None,
) -> dict[str, Any]:
    """Merge ≥2 memories into one winner — supersede every target in favour of a
    single consolidated replacement, atomically, under one correction id.

    The N→1 sibling of :func:`supersede_record`. Targets may come from different
    workspaces: their original attribution and dated context remain retained.
    All target retirements and the winner's adoption commit together. A safe
    inverse restores every target and respects the winner's prior disposition.

    ``replacement`` is required (a merge always replaces) and must not be a
    target; ≥2 distinct targets are required (one target is a plain supersede, not a
    merge). An existing current or retired winner follows the retained-winner rules
    above.

    Refuses missing / already-retired / source-anchored targets. Emits one
    ``SUPERSEDED`` event per target (all sharing ``correction_id`` and carrying
    ``mode='merge'`` and that target's prior state). One group header keeps the
    winner's prior state and effect identities. Returns
    ``{correction_id, target_ids, winner_id, mode='merge', notes_left}``,
    with each target's active-note count in ``notes_left``. ``carry_citations``
    works as in :func:`supersede_record`, over every target.
    """
    reason = _required_reason(request.reason)
    if replacement is None:
        raise CorrectionError('merge requires a winner record')
    targets = sorted(dict.fromkeys(target_ids or []))  # distinct, deterministic order
    if len(targets) < 2:
        raise CorrectionError('merge requires at least 2 distinct target memory ids')
    if replacement.record.id in targets:
        raise CorrectionError('a record cannot be a merge target of itself')

    return _apply_correction(store, targets, replace(request, reason=reason), merge=True, replacement=replacement)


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


__all__ = [
    'CorrectionDependencyError',
    'CorrectionError',
    'CorrectionTargetChangedError',
    'CurrentReplacementRequiredError',
    'require_reusable_winner',
    'SAC_MERGE_MARKER',
    'SAC_REPLACEMENT_MARKER',
    'apply_supersession_fields',
    'commit_under_lock',
    'correction_summary',
    'first_recorded_at',
    'merge_records',
    'new_correction_id',
    'readopt_record',
    'revert_correction',
    'supersede_record',
]
