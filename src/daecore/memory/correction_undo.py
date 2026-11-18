"""Prove and apply the exact inverse of one retained correction."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from daecore.memory.correction_blockers import (
    HISTORY_INCOMPLETE,
    HISTORY_UNREADABLE,
    OWNERSHIP_LOST,
    REPLACEMENT_UNAVAILABLE,
    dependent_corrections,
    retired_by,
    retirement_route,
)
from daecore.memory.correction_dates import _refresh_carried_dates, _take_back_first_recorded
from daecore.memory.correction_dependencies import (
    CorrectionIsolationError,
    dependency_scope,
    require_proof_budget,
)
from daecore.memory.correction_errors import (
    CorrectionDependencyError,
    CorrectionError,
    SealedUndoConflict,
)
from daecore.memory.records import retirement
from daecore.memory.records.authorship import (
    AUTHORS_KEY,
    UNATTRIBUTED,
    MemoryAuthor,
    append_author,
    assertion_provenance,
    build_author_entry,
    reaffirm_provenance,
)
from daecore.memory.records.citation_changes import apply_citation_delta
from daecore.memory.records.citations import (
    correction_citation_inverse,
)
from daecore.memory.records.contracts import (
    ASSERTION_EVENT_TYPES,
    MemoryEventType,
)
from daecore.memory.records.correction_history.occurrences import WinnerDisposition
from daecore.memory.records.correction_history.recording import (
    UndoBinding,
    record_inverse_effects,
    replacement_undo_entry,
    target_undo_entry,
)
from daecore.memory.records.correction_history.undone_effects import UndoneCorrection
from daecore.memory.records.lifecycle import materialize_lifecycle
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
    parse_time,
    utc_now,
)


def _uncite_winner(
    winner: MemoryRecord,
    *,
    correction_id: str,
    effect_ids: frozenset[str],
    history,
    undone,
    author: MemoryAuthor,
    now: datetime,
) -> tuple[list[MemoryEvent], list[str]]:
    """Remove from a surviving winner only the citations this correction alone introduced."""
    restored, exclusive = correction_citation_inverse(winner, history, effect_ids=effect_ids, undone=undone)
    if not restored and not exclusive:
        return [], []
    event = apply_citation_delta(
        winner, operation='revert', added=restored, removed=exclusive,
        author=author, now=now, correction_id=correction_id,
    )
    # The event's own list, which a recovered undo's receipt reads back.
    return [event], list(event.metadata['removed'])



def _refuse_undo_dependencies(store: Any, correction_id: str) -> None:
    """Under the writer lock, require dependents to be undone before their basis."""
    ordered = dependent_corrections(store.database, correction_id)
    if ordered:
        raise CorrectionDependencyError(
            'Later corrections depend on this correction. Revert these first, in order: '
            + ', '.join(ordered) + f'; then revert {correction_id}. Nothing was changed.'
        )



def _read_correction(store, correction_id):
    try:
        assessment = store.database.correction_history(correction_id).assessment()
    except (ValueError, TypeError, KeyError) as exc:
        raise CorrectionDependencyError(HISTORY_UNREADABLE) from exc
    if assessment.canceled:
        raise CorrectionError(f'correction {correction_id!r} has already been reverted')
    if not assessment.complete:
        raise CorrectionDependencyError(HISTORY_INCOMPLETE)
    return assessment



def _canceled_provenance_basis(store, winner, before, history, assertions, first, exclusions, undone):
    from daecore.memory.records.exclusion_identity import instance_commitment

    if first.event_id not in {event.event_id for event in assertions}:
        identity = undone.owner(first.event_id)
        earlier_history = store.database.correction_history(identity)
        decision = exclusions.cancellations.get(identity)
        if decision is not None:
            part = decision.winner
            if part is None or part.commitment != instance_commitment(winner.id, winner.incarnation_id):
                raise CorrectionDependencyError('An earlier cancellation belongs to another winner instance.')
            before = decision.snapshot(part, exclusions=exclusions)
            effects = decision.winner_effects(earlier_history, history, winner=winner)
        else:
            # Undos completed before durable cancellation retain their original
            # description as the only supported restoration basis.
            earlier = earlier_history.operation()
            before = earlier.winner.preimage if earlier.winner is not None else None
            effects = (earlier_history.owned_effects(history)
                       if earlier.ownership is not None and earlier.winner_incarnation == winner.incarnation_id else [])
        if before is None or first.event_id not in {effect.event_id for effect in effects}:
            raise CorrectionDependencyError('An earlier canceled assertion lacks its retained provenance basis.')
    return before


def _reapply_assertion(winner, event) -> None:
    """Assert one surviving later event again; one that cannot be rebuilt refuses."""
    from daecore.memory.records.continuity_provenance import is_native_absorption

    if is_native_absorption(event):
        return
    fields = event.metadata.get('assertion')
    if not isinstance(fields, dict) or set(fields) != {'origin', 'origin_subtype', 'workspace_id'}:
        raise CorrectionDependencyError('Later assertion provenance cannot be reconstructed safely.')
    fields = assertion_provenance(**fields)
    reaffirm_provenance(winner, evidence=None, created_at=event.created_at, **fields)


def _restore_winner_provenance(store, winner, before, history, assertions, *, exclusions, undone):
    """Recompute from before the earliest canceled assertion, in append order.

    Restoring a later snapshot verbatim could reintroduce an earlier cancellation.
    A retained earlier descriptor supplies that base; missing evidence refuses.
    """
    if not assertions:
        return
    canceled = undone.assertions(history) | {event.event_id for event in assertions}
    positions = {event.event_id: index for index, event in enumerate(history)}
    boundary = min(positions[identity] for identity in canceled)
    first = history[boundary]
    before = _canceled_provenance_basis(store, winner, before, history, assertions, first, exclusions, undone)
    for key in ('producer_history', 'corroboration_origins'):
        if key in before['provenance']:
            winner.metadata[key] = deepcopy(before['provenance'][key])
        else:
            winner.metadata.pop(key, None)
    for event in history[boundary + 1:]:
        if event.event_id not in canceled and event.event_type in ASSERTION_EVENT_TYPES:
            _reapply_assertion(winner, event)


def _retirement_still_owned(record, decision, exclusions, *, recovery) -> bool:
    """Whether this correction still owns a target's retirement and the route it left.

    In recovery the route may also read unavailable, because its winner was excluded.
    """
    if not retired_by(record, decision.correction_id, decision.original_at):
        return False
    route = record.succession
    expected = decision.winner.commitment if decision.winner is not None else None
    actual = retirement_route(record)
    if actual == expected:
        return True
    return bool(recovery and expected is not None and expected in exclusions.instances
                and route is not None and route.state == 'unavailable' and actual is None)


def _cancellation_targets(history, decision, participants, exclusions, *, recovery):
    """Select only the saved instances and retirement edges this inverse still owns."""
    from daecore.memory.records.exclusion_identity import instance_commitment

    targets = []
    missing_target = False
    for part in decision.targets:
        record = participants.get(part.commitment)
        if record is None:
            if part.commitment in exclusions.instances:
                continue
            if recovery:
                missing_target = True
                continue
            raise CorrectionDependencyError('This correction no longer owns every target; a target is unavailable without an exclusion proof.')
        if instance_commitment(record.id, record.incarnation_id) != part.commitment:
            raise CorrectionDependencyError('A cancellation target belongs to another saved instance.')
        if _retirement_still_owned(record, decision, exclusions, recovery=recovery):
            targets.append((part, record))
        elif recovery and history and not history.undone:
            raise SealedUndoConflict(decision.correction_id)
        elif not recovery:
            raise CorrectionDependencyError(OWNERSHIP_LOST)

    return targets, missing_target


@dataclass(frozen=True)
class InverseEvidence:
    """What a cancellation's proof reads: the exclusions in force and what depends on the winner.

    ``applied_cancellations`` and ``removing_instances`` are the cancellations
    a recovery has already applied and the instances they remove.
    """

    exclusions: Any
    source_references: Any
    proof_deadline: float | None
    applied_cancellations: tuple = ()
    removing_instances: frozenset = frozenset()


@dataclass(frozen=True)
class _InverseWinner:
    """The correction's winner as this cancellation finds it, which may be not at all."""

    part: Any
    record: Any
    reference: Any
    history: list
    applied: set
    removal: bool

    @property
    def removable(self) -> bool:
        """Whether a replacement this correction created is still here to remove."""
        return self.removal and self.record is not None


def _inverse_winner(store, decision, participants) -> _InverseWinner:
    part = decision.winner
    record = participants.get(part.commitment) if part is not None else None
    reference = decision.reference_map[part.commitment] if part is not None else None
    history = store.subject_events_for_record(record.id) if record is not None else []
    return _InverseWinner(part, record, reference, history, {event.event_id for event in history} & set(decision.owned_event_ids),
                          decision.winner_disposition is WinnerDisposition.CREATED)


def _recovery_is_settled(winner: _InverseWinner, targets, *, already_canceled: bool) -> bool:
    """Whether recovery owes this cancellation nothing; a finished one must not still hold its removed instance."""
    if already_canceled:
        if winner.removable:
            raise CorrectionDependencyError('A completed cancellation still retains its removed instance.')
        return True
    return not targets and not winner.applied and not winner.removable


def _prove_winner_isolated(store, decision, winner: _InverseWinner, targets, evidence: InverseEvidence) -> set:
    """What the winner still depends on, or the refusal when other work relies on it."""
    from daecore.memory.correction_dependencies import prove_winner_isolation

    try:
        return prove_winner_isolation(
            store, winner.record, correction_id=decision.correction_id,
            owned_events={part.event_id for part in decision.targets} | set(decision.owned_event_ids),
            restored_targets={record.id for _part, record in targets}, incoming_before=decision.incoming_before,
            source_references=evidence.source_references, deadline=evidence.proof_deadline,
            exclusions=evidence.exclusions, applied_cancellations=evidence.applied_cancellations,
            removing_instances=evidence.removing_instances,
        )
    except CorrectionIsolationError as exc:
        if exc.code == 'correction_isolation_unavailable':
            raise
        raise CorrectionDependencyError(str(exc), dependents=exc.dependents, replacement=winner.record.id) from exc


def _record_reader(store, participants):
    """Read records through the cancellation's own copies, so a change to one is seen by every later read."""
    cache = {record.id: record for record in participants.values() if record is not None}

    def get_record(identity):
        if identity not in cache:
            cache[identity] = store.database.get_record(identity)
        return cache[identity]

    return get_record


@dataclass
class _InverseRestoration:
    """Restore selected records and their audit events after dependency proof succeeds."""

    store: Any
    decision: Any
    exclusions: Any
    now: datetime
    author: MemoryAuthor
    refs: dict

    def binding(self):
        return UndoBinding(
            correction_id=self.decision.correction_id, anchor_event_id=self.decision.header_id,
            recorded_on=self.refs[self.decision.targets[0].commitment].record_id, mode=self.decision.mode,
            commitment=self.decision.commitment, attribution=self.author.attribution, at=self.now,
        )

    def restore_targets(self, targets, winner_ref, removal, binding):
        changed, events_out = [], []
        for part, target in targets:
            if part.before is None:
                continue  # The complete transition removes this explained intermediate.
            before = self.decision.snapshot(part, exclusions=self.exclusions)
            retirement.restore(target, before, now=self.now)
            target.metadata[AUTHORS_KEY] = deepcopy(before['authors'])
            append_author(target, build_author_entry(self.author, action='reverted', now=self.now,
                                                     correction_id=self.decision.correction_id))
            changed.append(target)
            events_out.append(target_undo_entry(
                binding, target, event_id=self.decision.inverse_event_id(part),
                replacement_id=winner_ref.record_id if winner_ref and not removal else None,
            ))
        return changed, events_out

    def restore(self, targets, winner: _InverseWinner, effects, *, get_record, applied_cancellations):
        """Apply the inverse: every record changed, every event it writes and the citations it removed."""
        binding = self.binding()
        changed, events = self.restore_targets(targets, winner.reference, winner.removal, binding)
        citations_removed = []
        if winner.record is not None and not winner.removal:
            winner_events, citations_removed = self.restore_winner(winner.record, winner.history, effects, binding)
            events.extend(winner_events)
            changed.append(winner.record)
        changed.extend(_refresh_carried_dates(
            self.store, get_record, canceled={self.decision.correction_id, *(item.correction_id for item in applied_cancellations)},
        ))
        if winner.removable:
            changed = [record for record in changed if record.id != winner.record.id]
        record_inverse_effects(events)
        return list({record.id: record for record in changed}.values()), events, citations_removed

    def restore_winner(self, winner, history, effects, binding):
        winner_part = self.decision.winner
        events_out = []
        citation_effects = [event for event in effects if event.event_type is MemoryEventType.CITATIONS_CHANGED]
        assertions = [event for event in effects if event.event_type is MemoryEventType.REAFFIRMED]
        undone = self.store.database.undone_effects_for_record(winner.id)
        citation_events, citations_removed = _uncite_winner(
            winner, correction_id=self.decision.correction_id, history=history, undone=undone,
            effect_ids=frozenset(event.event_id for event in citation_effects), author=self.author, now=self.now,
        )
        for event in citation_events:
            event.event_id = self.decision.inverse_event_id(winner_part, effect='citations')
        events_out.extend(citation_events)
        before = self.decision.snapshot(winner_part, exclusions=self.exclusions)
        _restore_winner_provenance(self.store, winner, before, history, assertions, exclusions=self.exclusions, undone=undone)
        added_links = {self.refs[part.commitment].record_id for part in self.decision.targets} - set(before['linked_memory_ids'])
        winner.linked_memory_ids = [identity for identity in winner.linked_memory_ids if identity not in added_links]
        if self.decision.winner_disposition is WinnerDisposition.REOPENED_RETIRED:
            retirement.restore(winner, before, now=self.now)
            winner.metadata[AUTHORS_KEY] = deepcopy(before['authors'])
        canceled = replacement_undo_entry(
            binding, winner, event_id=self.decision.inverse_event_id(winner_part),
            disposition=self.decision.winner_disposition,
            canceled_assertions=[event.event_id for event in assertions],
            canceled_citations=[event.event_id for event in citation_effects],
        )
        events_out.append(canceled)
        # A received cancellation can predate independent later work on a
        # surviving winner. Retain that work's clock and lifecycle credit;
        # the undo audit itself still records its actual original instant.
        horizon = max(self.now, winner.updated_at, *(event.created_at for event in history))
        pending = UndoneCorrection(self.decision.correction_id, canceled.event_id, self.now,
                                   tuple(event.event_id for event in assertions),
                                   tuple(event.event_id for event in citation_effects),
                                   tuple(event.event_id for event in citation_events))
        materialize_lifecycle(winner, events=[*history, canceled], undone=undone.with_undo(pending), now=horizon)
        _take_back_first_recorded(winner, self.decision.correction_id)
        winner.updated_at = max(winner.updated_at, self.now)
        return events_out, citations_removed


def _inverse_result(decision, winner: _InverseWinner, targets, citations_removed, *, now) -> dict:
    """What the cancellation reports: the first target restored and what became of the winner."""
    first = targets[0][1] if targets else None
    attention = first.attention_state(now) if first else None
    result = {'correction_id': decision.correction_id, 'target_id': first.id if first else None,
              'restored_attention': attention.value if attention else None, 'restored_current': bool(first and first.is_current),
              'replacement_retired': decision.winner_disposition is WinnerDisposition.REOPENED_RETIRED,
              'winner_id': winner.record.id if winner.record and not winner.removal else None,
              'citations_removed': citations_removed}
    if decision.mode == 'merge':
        result.update(target_ids=[target.id for _part, target in targets], mode='merge')
    return result


def prepare_cancellation_inverse(
    store, decision, participants, evidence: InverseEvidence, *, author=UNATTRIBUTED, recovery=False,
):
    """Prepare one sealed inverse in the caller's canonical writer snapshot.

    Recovery restores only retirement still owned by this exact occurrence.
    Missing instances require exclusion evidence; independently saved copies
    never stand in for a participant. No body is reconstructed from a snapshot.
    """
    now = parse_time(decision.canceled_at)
    if recovery:
        client, model, session = decision.actor
        author = MemoryAuthor(client=client, model=model, session=session)
    refs = decision.reference_map
    get_record = _record_reader(store, participants)
    history = store.database.correction_history(decision.correction_id)
    targets, missing_target = _cancellation_targets(history, decision, participants, evidence.exclusions, recovery=recovery)
    winner = _inverse_winner(store, decision, participants)
    if missing_target and (history or targets or winner.applied or winner.removable):
        raise CorrectionDependencyError(
            f'A cancellation target is missing from a snapshot that contains correction {decision.correction_id}.')
    closing_winner = winner.removal or decision.winner_disposition is WinnerDisposition.REOPENED_RETIRED
    if recovery and history.undone:
        from daecore.memory.records.correction_history.occurrences import CorrectionHistoryError

        try:
            history.require_sealed_inverse(decision, participants, evidence.exclusions)
        except CorrectionHistoryError as exc:
            raise SealedUndoConflict(decision.correction_id) from exc
        if store.database.retirement_conflicts({record.id for record in participants.values() if record is not None}):
            raise SealedUndoConflict(decision.correction_id)
    if recovery and _recovery_is_settled(winner, targets, already_canceled=history.undone):
        return [], [], {}, set()
    if winner.part is not None and winner.record is None and winner.part.commitment not in evidence.exclusions.instances:
        raise CorrectionDependencyError(REPLACEMENT_UNAVAILABLE)
    effects = decision.winner_effects(history, winner.history, winner=winner.record) if winner.record is not None else []
    dependencies = (_prove_winner_isolated(store, decision, winner, targets, evidence)
                    if closing_winner and winner.record is not None else set())
    records, events, citations_removed = _InverseRestoration(store, decision, evidence.exclusions, now, author, refs).restore(
        targets, winner, effects, get_record=get_record, applied_cancellations=evidence.applied_cancellations,
    )
    return records, events, _inverse_result(decision, winner, targets, citations_removed, now=now), dependencies


def _seal_cancellation(store, correction_id, *, at, author, authority, retry_digest, evidence: InverseEvidence):
    """Decide one cancellation in the writer's snapshot: the sealed decision and everything it writes."""
    from daecore.memory.canonical.erasure_ledger import ErasureTarget
    from daecore.memory.canonical.errors import MemoryWriteTimeError
    from daecore.memory.correction_dependencies import decode_dependencies
    from daecore.memory.records.cancellation import Cancellation
    from daecore.memory.records.validation import validate_record

    assessment = _read_correction(store, correction_id)
    operation = assessment.operation
    if at < operation.at:
        # A clock behind the correction is the operator's to fix, as for any other write.
        raise MemoryWriteTimeError.precedes(operation.recorded_on, at, operation.at)
    _refuse_undo_dependencies(store, correction_id)
    prior = (decode_dependencies(operation.incoming_before)
             if operation.disposition is WinnerDisposition.REOPENED_RETIRED else ())
    decision = Cancellation.capture(
        assessment, canceled_at=at, incoming_before=prior, retry_digest=retry_digest,
        actor=(author.client, author.model, author.session),
    )
    participants = {ref.commitment: store.database.get_record(ref.record_id) for ref in decision.references}
    authority.require_available(ErasureTarget(ref.record_id, ref.incarnation_id) for ref in decision.references)
    records, events, result, dependencies = prepare_cancellation_inverse(store, decision, participants, evidence, author=author)
    # The dependencies change only the decision's audit, never its commitment, which the entries already carry.
    sealed = decision.with_dependencies(dependencies & evidence.exclusions.cancellations.keys())
    store.database.require_write_time((record.id for record in records), at)
    for record in records:
        validate_record(record)
    if evidence.proof_deadline is not None:
        require_proof_budget(evidence.proof_deadline)
    removals = {}
    if decision.winner_disposition is WinnerDisposition.CREATED:
        ref = decision.reference_map[decision.winner.commitment]
        removals[ref.record_id] = ref.incarnation_id
    return sealed, records, events, removals, result


def _prove_before_locking(store, correction_id, *, author, source_references, deadline, holds: bool) -> bool:
    """Run the undo's whole proof with no lock held, so a refusal makes no write wait.

    The writer runs the same proof again under its lock; what changed in between decides there. With
    ``holds``, as the undo itself runs it, a damaged record is held here in its own short write, since the
    writer's run is inside a transaction that cannot open another; without, as a read-only view runs it,
    nothing is written and a damaged record raises ``MemoryStoreIntegrityError``. Returns False, having
    decided nothing, while an earlier cancellation still awaits recovery, which the writer runs first.
    """
    from daecore.memory.canonical._record_reads import reads_without_holds
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority

    with nullcontext() if holds else reads_without_holds(), ErasureAuthority.open(
            store._access_home, key_config=store.authority_config, read_only=True) as authority:
        if authority.pending_cancellations():
            return False
        _seal_cancellation(store, correction_id, at=utc_now(), author=author, authority=authority, retry_digest=None,
                           evidence=InverseEvidence(authority.exclusions(), source_references, deadline))
    return True


def undo_dependents(store, correction_id: str) -> tuple[tuple[str, str], ...]:
    """What relies on the replacement an undo of ``correction_id`` would remove or retire again, as ``(kind, id)``.

    The undo's own proof, with no lock held and nothing written. Evidence it
    cannot read raises ``CorrectionIsolationError``; any other refusal the undo
    would meet is raised as the undo raises it.
    """
    with dependency_scope(store) as (source_references, deadline):
        try:
            if not _prove_before_locking(store, correction_id, author=UNATTRIBUTED, holds=False,
                                         source_references=source_references, deadline=deadline):
                raise CorrectionIsolationError('An earlier undo is still being recovered; check again shortly.',
                                               unavailable=True, retryable=True)
        except CorrectionDependencyError as exc:
            if exc.dependents:
                return exc.dependents
            raise
    return ()


def revert_correction(
    store: Any, correction_id: str, *, author: MemoryAuthor = UNATTRIBUTED, now: datetime | None = None,
) -> dict[str, Any]:
    """Cancel an isolated accidental correction; never author a later policy change.

    A replacement created by this correction is removed. A retained winner
    survives, with only this operation's effects undone. The durable decision
    also governs older backups and explicit device transfers.
    """
    from contextlib import ExitStack

    from daecore.memory.canonical.erasure_ledger import ErasureAuthority
    from daecore.memory.canonical.errors import CancellationRecoveryPending
    from daecore.memory.canonical.retry_outcomes import current_invocation
    from daecore.memory.publication import exclusive_publication

    disposition = _read_correction(store, correction_id).operation.disposition
    closing_winner = disposition in {WinnerDisposition.CREATED, WinnerDisposition.REOPENED_RETIRED}
    invocation = current_invocation(store.database)
    with ExitStack() as resources:
        # Every indexed file is read first, and the source index stays still until the commit. The whole
        # proof then runs with no lock held, so a refusal makes no write wait; under the writer lock it
        # runs again, over only the items that name the replacement.
        proof = dependency_scope(store) if closing_winner else nullcontext((None, None))
        source_references, deadline = resources.enter_context(proof)
        if closing_winner:
            _prove_before_locking(store, correction_id, author=author, holds=True,
                                  source_references=source_references, deadline=deadline)
        publication = exclusive_publication(timeout_seconds=store.lock_wait_seconds())
        try:
            if invocation is None:
                resources.enter_context(publication)
            else:
                invocation.retain_before_write(publication)
        except TimeoutError as exc:
            raise CorrectionIsolationError('Content publication is busy; retry cancellation.',
                                           unavailable=True, retryable=True) from exc
        with store._locked():
            # Taken only now: a write that lands while this waits must precede it.
            at = now or utc_now()
            authority_resource = ErasureAuthority.open(store._access_home, key_config=store.authority_config, create=True)
            authority = (resources.enter_context(authority_resource) if invocation is None
                         else invocation.retain_before_write(authority_resource))
            pending = authority.pending_cancellations()
            if pending:
                raise CancellationRecoveryPending(pending[0], authority.generation())
            if store.database.erasure_generation_floor() < authority.generation():
                raise CorrectionDependencyError('Apply pending exclusion recovery before canceling another correction.')
            before = authority.exclusions()
            sealed = None
            admitted_generation = None

            def prepare():
                nonlocal sealed
                prepared_inverse = _seal_cancellation(
                    store, correction_id, at=at, author=author, authority=authority,
                    retry_digest=invocation.request_digest if invocation else None,
                    evidence=InverseEvidence(before, source_references, deadline),
                )
                sealed = prepared_inverse[0]
                return prepared_inverse

            def admit(decision):
                nonlocal admitted_generation
                admitted_generation = authority.begin_cancellation(decision)
                return admitted_generation

            def complete():
                from daecore.operations.context import current_operation_context

                context = current_operation_context()
                if context is not None:
                    context.note_content_commit(str(store._access_home.resolve()), admitted_generation)
                authority.complete_cancellation(sealed.correction_id, at=at)

            return store.database.commit_cancellation(prepare, admit, complete)
