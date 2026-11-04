"""Prove and apply the exact inverse of one retained correction."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from daecore.memory.correction_dates import _refresh_carried_dates, _take_back_first_recorded
from daecore.memory.correction_dependencies import (
    CorrectionIsolationError,
    dependency_scope,
    require_proof_budget,
)
from daecore.memory.correction_errors import CorrectionDependencyError, CorrectionError
from daecore.memory.records.authorship import (
    AUTHORS_KEY,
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
from daecore.memory.records.correction_effects import canceled_assertion_ids
from daecore.memory.records.correction_occurrences import (
    WinnerDisposition,
    owned_winner_effects,
    read_occurrence,
    retirement_state,
)
from daecore.memory.records.lifecycle import materialize_lifecycle
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
    format_time,
    parse_time,
    utc_now,
)


def _uncite_winner(
    store: Any,
    winner: MemoryRecord,
    *,
    correction_id: str,
    effect_ids: frozenset[str],
    runtime: str | None,
    session: str | None,
    model: str | None,
    now: datetime,
) -> tuple[list[MemoryEvent], list[str]]:
    """Remove from a surviving winner only the citations this correction alone introduced."""
    history = store.subject_events_for_record(winner.id)
    restored, exclusive = correction_citation_inverse(winner, history, effect_ids=effect_ids)
    if not restored and not exclusive:
        return [], []
    event = apply_citation_delta(
        winner, operation='revert', added=restored, removed=exclusive,
        client=runtime, model=model, session=session, now=now, correction_id=correction_id,
    )
    return [event], exclusive



def _restore_snapshot(record: MemoryRecord, snapshot: dict[str, Any], *, now: datetime) -> None:
    from daecore.memory.records.succession import SuccessionEndpoint

    record.superseded_by = snapshot.get('superseded_by')
    record.succession = (SuccessionEndpoint.from_dict(snapshot['succession'])
                         if snapshot['succession'] is not None else None)
    record.invalid_at = (
        parse_time(snapshot['invalid_at']) if snapshot.get('invalid_at') else None
    )
    record.closed_by = snapshot['closed_by']
    record.updated_at = max(record.updated_at, now)



def _inverse_retirement_winner(store, event: MemoryEvent) -> str | None:
    """The exact disposition, including a retained memory deliberately reopened."""
    occurrence = read_occurrence(store.database.correction_events(event.metadata['correction_id']))
    if occurrence.winner_disposition in {WinnerDisposition.CREATED, WinnerDisposition.REOPENED_RETIRED}:
        return occurrence.winner_id
    return None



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
        if winner_id := _inverse_retirement_winner(store, current_event):
            for dependent in store.database.correction_dependents(current_id, winner_id):
                pending.append((dependent.metadata['correction_id'], dependent, False))
    if ordered:
        raise CorrectionDependencyError(
            'Later corrections depend on this correction. Revert these first, in order: '
            + ', '.join(ordered) + f'; then revert {correction_id}. Nothing was changed.'
        )



def _read_correction(store, correction_id):
    try:
        occurrence = read_occurrence(store.database.correction_events(correction_id))
    except (ValueError, TypeError, KeyError) as exc:
        raise CorrectionDependencyError('The retained correction history cannot prove a safe inverse; inspect it.') from exc
    if occurrence.canceled:
        raise CorrectionError(f'correction {correction_id!r} has already been reverted')
    if not occurrence.complete:
        raise CorrectionDependencyError('The correction lacks complete retained inverse evidence; inspect its history.')
    return occurrence



def _canceled_provenance_basis(store, winner, before, history, assertions, first, exclusions):
    from daecore.memory.records.exclusion_identity import instance_commitment

    if first.event_id not in {event.event_id for event in assertions}:
        identity = first.metadata['correction_id']
        decision = exclusions.cancellations.get(identity)
        if decision is not None:
            part = decision.winner
            if part is None or part.commitment != instance_commitment(winner.id, winner.incarnation_id):
                raise CorrectionDependencyError('An earlier cancellation belongs to another winner instance.')
            before = decision.snapshot(part, exclusions=exclusions)
            effects = decision.winner_effects(history, winner=winner)
        else:
            # Undos completed before durable cancellation retain their original
            # header as the only supported restoration basis.
            earlier = read_occurrence(store.database.correction_events(identity))
            before = earlier.winner_before
            effects = (owned_winner_effects(earlier, history)
                       if earlier.header is not None and earlier.winner_incarnation_id == winner.incarnation_id else [])
        if before is None or first.event_id not in {effect.event_id for effect in effects}:
            raise CorrectionDependencyError('An earlier canceled assertion lacks its retained provenance basis.')
    return before


def _restore_winner_provenance(store, winner, before, history, assertions, *, exclusions):
    """Recompute from before the earliest canceled assertion, in append order.

    Restoring a later snapshot verbatim could reintroduce an earlier cancellation.
    A retained earlier descriptor supplies that base; missing evidence refuses.
    """
    from daecore.memory.records.continuity_provenance import is_native_absorption

    if not assertions:
        return
    canceled = canceled_assertion_ids(history) | {event.event_id for event in assertions}
    positions = {event.event_id: index for index, event in enumerate(history)}
    boundary = min(positions[identity] for identity in canceled)
    first = history[boundary]
    before = _canceled_provenance_basis(store, winner, before, history, assertions, first, exclusions)
    for key in ('producer_history', 'corroboration_origins'):
        if key in before['provenance']:
            winner.metadata[key] = deepcopy(before['provenance'][key])
        else:
            winner.metadata.pop(key, None)
    for event in history[boundary + 1:]:
        if event.event_id in canceled or event.event_type not in ASSERTION_EVENT_TYPES:
            continue
        if is_native_absorption(event):
            continue
        fields = event.metadata.get('assertion')
        if not isinstance(fields, dict) or set(fields) != {'origin', 'origin_subtype', 'workspace_id'}:
            raise CorrectionDependencyError('Later assertion provenance cannot be reconstructed safely.')
        fields = assertion_provenance(**fields)
        reaffirm_provenance(winner, evidence=None, created_at=event.created_at, **fields)



def _cancellation_targets(store, decision, participants, exclusions, *, recovery):
    """Select only the saved instances and retirement edges this inverse still owns."""
    from daecore.memory.records.exclusion_identity import instance_commitment

    targets = []
    unexplained = []
    for part in decision.targets:
        record = participants.get(part.commitment)
        if record is None:
            if part.commitment not in exclusions.instances:
                if recovery and not store.database.correction_events(decision.correction_id):
                    unexplained.append(part.commitment)
                    continue
                raise CorrectionDependencyError('This correction no longer owns every target; a target is unavailable without an exclusion proof.')
            continue
        if instance_commitment(record.id, record.incarnation_id) != part.commitment:
            raise CorrectionDependencyError('A cancellation target belongs to another saved instance.')
        owns = record.closed_by == decision.correction_id and format_time(record.invalid_at) == decision.original_at
        if owns:
            route = record.succession
            expected = decision.winner.commitment if decision.winner is not None else None
            actual = (instance_commitment(route.target_id, route.target_incarnation_id)
                      if route is not None and route.target_id is not None else None)
            owned_route = actual == expected
            if recovery and expected is not None and expected in exclusions.instances:
                owned_route = owned_route or route is not None and route.state == 'unavailable' and actual is None
            owns = owned_route
        if not owns:
            if recovery:
                continue  # An already restored or later independently changed state wins.
            raise CorrectionDependencyError('This correction no longer owns every target; inspect their current states.')
        targets.append((part, record))

    return targets, unexplained


@dataclass
class _InverseRestoration:
    """Restore selected records and their audit events after dependency proof succeeds."""

    store: Any
    decision: Any
    exclusions: Any
    now: datetime
    runtime: str | None
    session: str | None
    model: str | None
    refs: dict

    def event_base(self):
        head_target = self.refs[self.decision.targets[0].commitment].record_id
        base = {'correction_id': self.decision.correction_id, 'operation_head': self.decision.header_id,
                'operation_head_target': head_target, 'mode': self.decision.mode,
                'cancellation_commitment': self.decision.commitment,
                'client': self.runtime, 'model': self.model, 'session': self.session}
        if head_target is None:
            base['operation_head_erased'] = True
        return base

    def restore_targets(self, targets, winner_ref, removal, base):
        changed, events_out = [], []
        for part, target in targets:
            if part.before is None:
                continue  # The complete transition removes this explained intermediate.
            before = self.decision.snapshot(part, exclusions=self.exclusions)
            _restore_snapshot(target, before, now=self.now)
            target.metadata[AUTHORS_KEY] = deepcopy(before['authors'])
            append_author(target, build_author_entry(runtime=self.runtime, session=self.session, model=self.model,
                                                    action='reverted', now=self.now, correction_id=self.decision.correction_id))
            changed.append(target)
            events_out.append(MemoryEvent(
                record_id=target.id, event_type=MemoryEventType.CORRECTION_REVERTED, created_at=self.now,
                event_id=self.decision.inverse_event_id(part),
                metadata={**base, 'target_id': target.id, 'winner_id': winner_ref.record_id if winner_ref and not removal else None,
                          'state_after': retirement_state(target)},
            ))
        return changed, events_out

    def restore_winner(self, winner, history, effects, base):
        winner_part = self.decision.winner
        events_out = []
        citation_effects = [event for event in effects if event.event_type is MemoryEventType.CITATIONS_CHANGED]
        assertions = [event for event in effects if event.event_type is MemoryEventType.REAFFIRMED]
        citation_events, citations_removed = _uncite_winner(
            self.store, winner, correction_id=self.decision.correction_id,
            effect_ids=frozenset(event.event_id for event in citation_effects),
            runtime=self.runtime, session=self.session, model=self.model, now=self.now,
        )
        for event in citation_events:
            event.event_id = self.decision.inverse_event_id(winner_part, effect='citations')
        events_out.extend(citation_events)
        before = self.decision.snapshot(winner_part, exclusions=self.exclusions)
        _restore_winner_provenance(self.store, winner, before, history, assertions, exclusions=self.exclusions)
        added_links = {self.refs[part.commitment].record_id for part in self.decision.targets} - set(before['linked_memory_ids'])
        winner.linked_memory_ids = [identity for identity in winner.linked_memory_ids if identity not in added_links]
        if self.decision.winner_disposition is WinnerDisposition.REOPENED_RETIRED:
            _restore_snapshot(winner, before, now=self.now)
            winner.metadata[AUTHORS_KEY] = deepcopy(before['authors'])
        canceled = MemoryEvent(
            record_id=winner.id, event_type=MemoryEventType.CORRECTION_REVERTED, created_at=self.now,
            event_id=self.decision.inverse_event_id(winner_part),
            metadata={**base, 'winner_id': winner.id, 'role': 'winner',
                      'winner_disposition': self.decision.winner_disposition.value, 'state_after': retirement_state(winner),
                      'canceled_assertions': {'operation_head': self.decision.header_id,
                                             'event_ids': [event.event_id for event in assertions]},
                      'canceled_citations': {'operation_head': self.decision.header_id,
                                            'event_ids': [event.event_id for event in citation_effects]}},
        )
        events_out.append(canceled)
        # A received cancellation can predate independent later work on a
        # surviving winner. Retain that work's clock and lifecycle credit;
        # the undo audit itself still records its actual original instant.
        horizon = max(self.now, winner.updated_at, *(event.created_at for event in history))
        materialize_lifecycle(winner, events=[*history, canceled], now=horizon)
        _take_back_first_recorded(winner, self.decision.correction_id)
        winner.updated_at = max(winner.updated_at, self.now)
        return events_out, citations_removed


def prepare_cancellation_inverse(
    store, decision, participants, *, exclusions, source_references, proof_deadline,
    runtime=None, session=None, model=None, recovery=False, applied_cancellations=(), removing_instances=frozenset(),
):
    """Prepare one sealed inverse in the caller's canonical writer snapshot.

    Recovery restores only retirement still owned by this exact occurrence.
    Missing instances require exclusion evidence; independently saved copies
    never stand in for a participant. No body is reconstructed from a snapshot.
    """
    from daecore.memory.correction_dependencies import prove_winner_isolation

    now = parse_time(decision.canceled_at)
    if recovery:
        runtime, model, session = decision.actor
    refs = decision.reference_map
    record_cache = {record.id: record for record in participants.values() if record is not None}

    def get_record(identity):
        if identity not in record_cache:
            record_cache[identity] = store.database.get_record(identity)
        return record_cache[identity]

    targets, unexplained = _cancellation_targets(store, decision, participants, exclusions, recovery=recovery)

    winner_part = decision.winner
    winner = participants.get(winner_part.commitment) if winner_part is not None else None
    winner_ref = refs[winner_part.commitment] if winner_part is not None else None
    history = store.subject_events_for_record(winner.id) if winner is not None else []
    applied = {event.event_id for event in history} & set(decision.owned_event_ids)
    removal = decision.winner_disposition is WinnerDisposition.CREATED
    if unexplained and (targets or applied or removal and winner is not None):
        raise CorrectionDependencyError('A cancellation target is missing from a snapshot that contains its correction.')
    closing_winner = removal or decision.winner_disposition is WinnerDisposition.REOPENED_RETIRED
    operation_history = store.database.correction_events(decision.correction_id)
    inverse_ids = {decision.inverse_event_id(part) for part in decision.participants}
    already_canceled = any(event.event_id in inverse_ids for event in operation_history)
    if recovery and already_canceled:
        if removal and winner is not None:
            raise CorrectionDependencyError('A completed cancellation still retains its removed instance.')
        return [], [], {}, set()
    if recovery and not targets and not applied and not (removal and winner is not None):
        return [], [], {}, set()
    if winner_part is not None and winner is None and winner_part.commitment not in exclusions.instances:
        raise CorrectionDependencyError('The cancellation winner is unavailable without an exclusion proof.')
    effects = decision.winner_effects(history, winner=winner) if winner is not None else []
    dependencies = set()
    if closing_winner and winner is not None:
        try:
            dependencies = prove_winner_isolation(
                store, winner, correction_id=decision.correction_id,
                owned_events={part.event_id for part in decision.targets} | set(decision.owned_event_ids),
                restored_targets={record.id for _part, record in targets}, incoming_before=decision.incoming_before,
                source_references=source_references, deadline=proof_deadline,
                exclusions=exclusions, applied_cancellations=applied_cancellations, removing_instances=removing_instances,
            )
        except CorrectionIsolationError as exc:
            if exc.code == 'correction_isolation_unavailable':
                raise
            raise CorrectionDependencyError(str(exc)) from exc
    restoration = _InverseRestoration(store, decision, exclusions, now, runtime, session, model, refs)
    base = restoration.event_base()
    changed, events_out = restoration.restore_targets(targets, winner_ref, removal, base)
    citations_removed = []
    if winner is not None and not removal:
        winner_events, citations_removed = restoration.restore_winner(winner, history, effects, base)
        events_out.extend(winner_events)
        changed.append(winner)
    changed.extend(_refresh_carried_dates(
        store, get_record, canceled={decision.correction_id, *(item.correction_id for item in applied_cancellations)},
    ))
    if removal and winner is not None:
        changed = [record for record in changed if record.id != winner.id]
    if events_out:
        events_out[0].metadata['inverse_effect_ids'] = [event.event_id for event in events_out
                                                      if event.event_type is not MemoryEventType.CORRECTION_REVERTED]
    first = targets[0][1] if targets else None
    attention = first.attention_state(now) if first else None
    result = {'correction_id': decision.correction_id, 'target_id': first.id if first else None,
              'restored_attention': attention.value if attention else None, 'restored_current': bool(first and first.is_current),
              'replacement_retired': decision.winner_disposition is WinnerDisposition.REOPENED_RETIRED,
              'winner_id': winner.id if winner and not removal else None, 'citations_removed': citations_removed}
    if decision.mode == 'merge':
        result.update(target_ids=[target.id for _part, target in targets], mode='merge')
    return list({record.id: record for record in changed}.values()), events_out, result, dependencies



def revert_correction(
    store: Any, correction_id: str, *, runtime: str | None = None,
    session: str | None = None, model: str | None = None, now: datetime | None = None,
) -> dict[str, Any]:
    """Cancel an isolated accidental correction; never author a later policy change.

    A replacement created by this correction is removed. A retained winner
    survives, with only this operation's effects undone. The durable decision
    also governs older backups and explicit device transfers.
    """
    from contextlib import ExitStack

    from daecore.memory.canonical.erasure_ledger import ErasureAuthority, ErasureTarget
    from daecore.memory.canonical.errors import CancellationRecoveryPending, MemoryWriteTimeError
    from daecore.memory.canonical.retry_outcomes import current_invocation
    from daecore.memory.correction_dependencies import decode_dependencies
    from daecore.memory.publication import exclusive_publication
    from daecore.memory.records.cancellation import Cancellation
    from daecore.memory.records.validation import validate_record

    prepared = _read_correction(store, correction_id)
    closing_winner = prepared.winner_disposition in {WinnerDisposition.CREATED, WinnerDisposition.REOPENED_RETIRED}
    invocation = current_invocation(store.database)
    at = now or utc_now()
    with ExitStack() as resources:
        publication = exclusive_publication(timeout_seconds=store.lock_timeout_seconds)
        try:
            if invocation is None:
                resources.enter_context(publication)
            else:
                invocation.retain_before_write(publication)
        except TimeoutError as exc:
            raise CorrectionIsolationError('Content publication is busy; retry cancellation.',
                                           unavailable=True, retryable=True) from exc
        proof = dependency_scope(store) if closing_winner else nullcontext((None, None))
        source_references, deadline = resources.enter_context(proof)
        with store._locked():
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
                occurrence = _read_correction(store, correction_id)
                header = occurrence.header
                if at < header.created_at:
                    # A clock behind the correction is the operator's to fix, as for any other write.
                    raise MemoryWriteTimeError.precedes(header.record_id, at, header.created_at)
                _refuse_undo_dependencies(store, correction_id, occurrence.targets[0])
                prior = (decode_dependencies(occurrence.header.metadata['operation']['incoming_before'])
                         if occurrence.winner_disposition is WinnerDisposition.REOPENED_RETIRED else ())
                decision = Cancellation.capture(
                    occurrence, canceled_at=at, incoming_before=prior,
                    retry_digest=invocation.request_digest if invocation else None, actor=(runtime, model, session),
                )
                participants = {ref.commitment: store.database.get_record(ref.record_id) for ref in decision.references}
                authority.require_available(ErasureTarget(ref.record_id, ref.incarnation_id)
                                            for ref in decision.references)
                records, events, result, dependencies = prepare_cancellation_inverse(
                    store, decision, participants, exclusions=before,
                    source_references=source_references, proof_deadline=deadline,
                    runtime=runtime, session=session, model=model,
                )
                sealed = decision.with_dependencies(dependencies & before.cancellations.keys())
                for event in events:
                    if 'cancellation_commitment' in event.metadata:
                        event.metadata['cancellation_commitment'] = sealed.commitment
                store.database.require_write_time((record.id for record in records), at)
                for record in records:
                    validate_record(record)
                if deadline is not None:
                    require_proof_budget(deadline)
                removals = {}
                if decision.winner_disposition is WinnerDisposition.CREATED:
                    ref = decision.reference_map[decision.winner.commitment]
                    removals[ref.record_id] = ref.incarnation_id
                return sealed, records, events, removals, result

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
