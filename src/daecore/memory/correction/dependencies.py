"""Complete dependency evidence for a correction's selective inverse.

The canonical reference index finds records, events and correction decisions that may
name a memory. The written-link parser resolves references in bodies, notes and reasons.
The index generation lease pins the retained source snapshot before the memory
writer lock is acquired; unindexed files remain outside this proof.
"""
from __future__ import annotations

import json
import time
from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256

from daecore.documents.spelled_ids import MEMORY_SPELLING, decoded_text, shortest_spelling
from daecore.memory.canonical.reference_cleanup import (
    structural_reference_signatures,
    written_body_parts,
    written_memory_references,
)
from daecore.memory.records.cancellation import dependency_commitments
from daecore.memory.records.contracts import ASSERTION_EVENT_TYPES, MemoryEventType
from daecore.memory.records.correction_history import reference_fields as keys
from daecore.operations.context import current_operation_context
from daecore.request_deadline import wait_allowance
from daecore.time_utils import format_time


class CorrectionIsolationError(ValueError):
    """The complete proof refused, before any correction effects were applied.

    ``dependents`` names what relies on the replacement, as ``(kind, id)`` pairs.
    """

    def __init__(self, message: str, *, unavailable: bool = False, retryable: bool = False,
                 dependents: tuple[tuple[str, str], ...] = ()):
        super().__init__(message)
        self.code = 'correction_isolation_unavailable' if unavailable else 'correction_not_isolated'
        self.retryable = retryable
        self.dependents = dependents


def require_proof_budget(deadline):
    context = current_operation_context()
    if (deadline is not None and time.monotonic() >= deadline) or context is not None and not context.active:
        raise CorrectionIsolationError(
            'Checking what relies on the replacement did not finish before the deadline, so nothing was changed. '
            'Retry once; if it stops again, correct the memory instead.', unavailable=True, retryable=True)


def _proof_deadline():
    """When a proof must stop for its call to answer in time; one run outside a call has no limit."""
    allowance = wait_allowance()
    return None if allowance is None else time.monotonic() + allowance


def _written_signatures(text, target_id, *, markdown=True):
    if shortest_spelling(target_id) not in decoded_text(text):
        return set()
    return {signature for reference, signature in written_memory_references(text, markdown=markdown)
            if target_id.startswith(reference)}


def _entries(kind, identity, subject, signatures):
    return [(kind, identity, subject, signature) for signature in sorted(signatures)]


def encode_dependencies(entries):
    """Body-free reference evidence whose memory identities remain erasable values."""
    return [{'kind': kind, 'identity': identity, 'subject': subject, 'signature': signature}
            for kind, identity, subject, signature in sorted(set(entries))]


def decode_dependencies(entries):
    if not isinstance(entries, list):
        raise CorrectionIsolationError('The retained dependency snapshot is unavailable.', unavailable=True)
    found = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {'kind', 'identity', 'subject', 'signature'}:
            raise CorrectionIsolationError('The retained dependency snapshot is incomplete.', unavailable=True)
        values = tuple(entry[key] for key in ('kind', 'identity', 'subject', 'signature'))
        if any(not isinstance(value, str) for value in values):
            raise CorrectionIsolationError('The retained dependency snapshot is invalid.', unavailable=True)
        found.add(values)
    return found


def source_dependencies(texts, *, deadline):
    """Collect complete parser-unit references from either a retained or staged source view.

    Only units whose decoded text spells a memory ID are kept. Each is parsed the
    first time a target's shortest spelling appears in it, so a check reads every
    unit but parses only those that could name its targets.
    """
    units = []
    for unit, document_id, source_format, digest, content in texts:
        require_proof_budget(deadline)
        decoded = decoded_text(content)
        if MEMORY_SPELLING in decoded:
            units.append((unit, document_id, source_format == 'markdown', digest, content, decoded))
    require_proof_budget(deadline)
    parsed = {}

    def references(target):
        spelling = shortest_spelling(target)
        found = set()
        for index, (unit, document_id, markdown, digest, content, decoded) in enumerate(units):
            if spelling not in decoded:
                continue
            if index not in parsed:
                parsed[index] = written_memory_references(content, markdown=markdown)
            found.update(('document', unit, document_id, sha256((digest + signature).encode()).hexdigest())
                         for reference, signature in parsed[index] if target.startswith(reference))
        return found

    return references


def _indexed_dependencies(connection, *, deadline):
    """``source_dependencies`` over a pinned index, reading for each target only the documents that spell it."""
    from daecore.storage.index.document_reads import document_texts_spelling

    read = {}

    def references(target):
        spelling = shortest_spelling(target)
        if spelling not in read:
            with _whole_snapshot(deadline):
                read[spelling] = source_dependencies(document_texts_spelling(connection, spelling), deadline=deadline)
        return read[spelling](target)

    return references


@contextmanager
def _whole_snapshot(deadline):
    """Refuse the proof when the retained snapshot cannot be read whole."""
    try:
        yield
    except CorrectionIsolationError:
        raise
    except Exception as exc:
        require_proof_budget(deadline)  # A read the deadline stopped is no damaged snapshot.
        # This read boundary cannot establish absence with an unreadable
        # retained snapshot. No mutation has begun, and no text is omitted.
        raise CorrectionIsolationError(
            'The retained source snapshot could not be read completely; repair or rebuild the index first.',
            unavailable=True,
        ) from exc


@contextmanager
def source_view(texts):
    """A dependency proof over ``texts``, a source view's complete units, read once under the current call's
    deadline; the view is closed once read."""
    deadline = _proof_deadline()
    with closing(texts) as units:
        references = source_dependencies(units, deadline=deadline)
    yield references, deadline


SOURCE_LEASE_WAIT_SECONDS = 2.0
"""How long a dependency check waits for the index lease. The search updater holds it for
milliseconds after each save; an index build holds it far longer and still refuses as busy."""


@contextmanager
def _pinned_sources(store, *, wait_for_lease=True):
    """Pin source publication before entering the canonical writer boundary.

    Minimal memory-store configurations use the installation's fixed index
    location too; absence of configuration is never treated as an empty index.
    A broken published pointer or unreadable retained document refuses the proof.
    """
    from daecore.storage.index.connections import open_db_readonly
    from daecore.storage.index.document_reads import require_whole_documents
    from daecore.storage.index.generations.lease import GenerationLeaseHeldError, generation_lease
    from daecore.storage.index.pointer import index_exists

    deadline = _proof_deadline()
    wait = 0.0
    if wait_for_lease:
        wait = SOURCE_LEASE_WAIT_SECONDS if deadline is None else min(SOURCE_LEASE_WAIT_SECONDS,
                                                                      max(0.0, deadline - time.monotonic()))
    try:
        with generation_lease(store.correction_index_path, wait_seconds=wait), ExitStack() as held:
            references = source_dependencies((), deadline=deadline)
            with _whole_snapshot(deadline):
                if index_exists(store.correction_index_path):
                    connection = held.enter_context(closing(open_db_readonly(
                        store.correction_index_path, allow_wal=True, require_current_schema=True, deadline=deadline)))
                    require_whole_documents(connection)
                    references = _indexed_dependencies(connection, deadline=deadline)
            require_proof_budget(deadline)
            yield references, deadline
    except GenerationLeaseHeldError as exc:
        raise CorrectionIsolationError('Source publication is busy; retry the dependency check when it finishes.',
                                       unavailable=True, retryable=True) from exc


@contextmanager
def dependency_scope(store, *, wait_for_lease=True):
    """Pin the source index for a dependency proof; ``wait_for_lease`` outlasts a short index holder."""
    from daecore.memory.canonical.retry_outcomes import current_invocation

    resource = _pinned_sources(store, wait_for_lease=wait_for_lease)
    invocation = current_invocation(store.database)
    if invocation is None:
        with resource as evidence:
            yield evidence
    else:
        yield invocation.retain_before_write(resource)


def canonical_dependencies(store, target_id, *, omitted_events=frozenset(), omitted_records=frozenset(),
                           restored_targets=frozenset(), deadline):
    """Read every retained reference candidate, under the canonical writer lock."""
    from daecore.memory.records.schema import MemoryEvent, MemoryRecord
    from daecore.memory.records.succession import clear_succession_fields
    from daecore.memory.records.validation import validate_record

    if store.database.has_held_records():
        raise CorrectionIsolationError('An unreadable held memory prevents a complete dependency check; repair it first.',
                                       unavailable=True)
    found = set()
    asserted_references = {}
    records, events, decisions = store.database.reference_candidates(target_id)
    for payload, correction_link in records:
        require_proof_budget(deadline)
        try:
            record = MemoryRecord.from_dict(json.loads(payload))
            validate_record(record)
        except (ValueError, TypeError, KeyError) as exc:
            raise CorrectionIsolationError('A retained memory could not be read completely; repair it first.',
                                           unavailable=True) from exc
        if record.id == target_id or (record.id, record.incarnation_id) in omitted_records:
            continue
        payload = record.to_dict()
        if correction_link:
            # Undo recomputes the fingerprint saved at reopening. Keep this derived link at its record path after launch.
            payload['linked_memory_ids'] = [target_id]
        if record.id in restored_targets:
            clear_succession_fields(payload)  # Only the verified operation-owned relationship.
        signatures = structural_reference_signatures(payload, target_id)
        found.update(_entries('record', record.id, record.id, signatures))
        asserted_references[record.id] = set(signatures)
        for kind, identity, content in written_body_parts(payload):
            written = _written_signatures(content, target_id)
            found.update(_entries(kind, identity, record.id, written))
            if kind == 'body':
                asserted_references[record.id].update(written)

    # An assertion can reaffirm its record's links without repeating them. A citation
    # event can do the same by edge ID, so visit those events in append order.
    cited_edges = set()
    for payload in events:
        require_proof_budget(deadline)
        try:
            event = MemoryEvent.from_dict(json.loads(payload))
        except (ValueError, TypeError, KeyError) as exc:
            raise CorrectionIsolationError('Retained memory history could not be read completely; repair it first.',
                                           unavailable=True) from exc
        if (event.is_duplicate_arrival or event.event_id in omitted_events or event.record_id == target_id
                or any(identity == event.record_id for identity, _instance in omitted_records)):
            continue
        payload = event.to_dict()
        signatures = structural_reference_signatures(payload, target_id, event=True)
        if event.event_type is MemoryEventType.CITATIONS_CHANGED:
            cited_edges.update(entry['edge_id'] for entry in event.metadata['added'] if entry['target_id'] == target_id)
            signatures.update('reassert:' + edge for edge in event.metadata['reasserted'] if edge in cited_edges)
        for _kind, _identity, content in written_body_parts(payload, event=True):
            signatures |= _written_signatures(content, target_id)
        if event.event_type in ASSERTION_EVENT_TYPES:
            signatures |= asserted_references.get(event.record_id, set())
        if event.reason:
            signatures |= _written_signatures(event.reason, target_id)
        found.update(_entries('event', event.event_id, event.record_id, signatures))
    omitted_subjects = {identity for identity, _instance in omitted_records}
    for holder, survivor in decisions:
        require_proof_budget(deadline)
        subject = holder.memory_id or survivor
        if (subject is None or subject == target_id or subject in omitted_subjects
                or holder.entry_id is not None and holder.entry_id in omitted_events):
            continue
        signatures = holder.signatures(target_id)
        reason = holder.naming.get(keys.REASON)
        if reason:
            signatures.update(_written_signatures(reason, target_id))
        identity = holder.entry_id or holder.correction_id
        if identity is not None:
            found.update(_entries('event', identity, subject, signatures))
    return found


_AUTOMATIC_EVENTS = frozenset({
    MemoryEventType.ARRIVED, MemoryEventType.HOLD_CREATED, MemoryEventType.HOLD_RELEASED,
    MemoryEventType.HOLD_REVALIDATION_FAILED,
})


def _canceled_bookkeeping(store, later, deadline, exclusions):
    """Prove the closure of canceled descendants instead of exempting them."""
    pending = store.database.corrections_named_by(later)
    pending.extend(store.database.canceled_correction_ids())
    pending.extend(exclusions.cancellations)
    visited, omitted, cancellations = set(), set(), set()
    while pending:
        require_proof_budget(deadline)
        correction_id = pending.pop()
        if correction_id is None or correction_id in visited:
            continue
        visited.add(correction_id)
        history = store.database.correction_history(correction_id)
        if not history:
            continue
        decision = exclusions.cancellations.get(correction_id)
        if decision is not None:
            ref = decision.reference_map[decision.winner.commitment] if decision.winner is not None else None
            winner_history = store.subject_events_for_record(ref.record_id) if ref and ref.record_id else []
            effects = decision.canceled_effects(history, winner_history)
            if effects is None:
                continue
            omitted.update(effects)
            cancellations.add(correction_id)
            if ref and ref.record_id:
                pending.extend(store.database.corrections_named_by(store.database.subject_events_after_correction(
                    ref.record_id, correction_id, applied_only=True,
                )))
            continue
        assessment = history.assessment()
        operation = assessment.operation
        if not assessment.canceled or operation.ownership is None:
            continue
        # An erased target makes the inverse incomplete. A deliberately erased
        # winner does not erase the proven fact that the retained targets returned.
        if operation.forgotten_targets:
            continue
        winner_history = store.subject_events_for_record(operation.winner_id) if operation.winner_id is not None else []
        omitted.update(history.canceled_effects(winner_history))
        cancellations.add(correction_id)
        if operation.winner_id is None:
            continue
        pending.extend(store.database.corrections_named_by(store.database.subject_events_after_correction(
            operation.winner_id, correction_id, applied_only=True,
        )))
    return omitted, cancellations


def _noted_since(store, winner, correction_id, later) -> bool:
    """Whether the winner holds a note that may have been written since the correction was applied.

    A note records no event, so its own write time is its only witness. Once
    the winner has arrived by transfer after the correction, its notes' times
    may come from another machine's clock, so every note counts.
    """
    from daecore.memory.records.annotations import active_annotations
    from daecore.time_utils import parse_time

    notes = active_annotations(winner)
    if not notes:
        return False
    if any(event.event_type is MemoryEventType.ARRIVED for event in later):
        return True
    applied = [step.at for step in store.database.correction_history(correction_id).transitions()
               if step.kind == 'applied']
    return bool(applied) and any(parse_time(note['at']) >= max(applied) for note in notes)


def _later_work(store, winner, correction_id, owned_events) -> tuple[list, bool]:
    """What happened to the winner since the correction, and whether it holds a note from then.

    A copy that never held the correction has no such point in time, so everything counts except
    the winner's creation and what the correction itself did to it.
    """
    from daecore.memory.records.annotations import active_annotations

    if store.database.correction_history(correction_id):
        later = store.database.subject_events_after_correction(winner.id, correction_id)
        return later, _noted_since(store, winner, correction_id, later)
    setup = {MemoryEventType.CREATED, MemoryEventType.CORRECTION_PARTICIPANT}
    later = [event for event in store.subject_events_for_record(winner.id)
             if event.event_type not in setup and event.event_id not in owned_events]
    return later, bool(active_annotations(winner))


def prove_winner_isolation(store, winner, *, correction_id, owned_events, restored_targets,
                          incoming_before, source_references, deadline, exclusions, applied_cancellations=(),
                          removing_instances=frozenset()):
    """One dependency proof for retained correction decisions and authenticated inverses."""
    require_proof_budget(deadline)
    from daecore.memory.records.exclusion_identity import instance_commitment

    winner_instance = instance_commitment(winner.id, winner.incarnation_id)
    canceled_period = any(
        winner.closed_by == item.correction_id and format_time(winner.invalid_at) == item.original_at
        and winner_instance in {target.commitment for target in item.targets}
        for item in applied_cancellations
    )
    if not winner.is_current and not canceled_period:
        raise CorrectionIsolationError('The winner is no longer in the current period this correction created.')
    later, noted = _later_work(store, winner, correction_id, owned_events)
    omitted, cancellations = _canceled_bookkeeping(store, later, deadline, exclusions)
    for item in applied_cancellations:
        omitted.update(target.event_id for target in item.targets)
        omitted.update(item.owned_event_ids)
        omitted.update(item.inverse_event_id(part) for part in item.participants)
        if item.winner is not None:
            omitted.add(item.inverse_event_id(item.winner, effect='citations'))
    if (any(event.event_id not in omitted and event.event_type not in _AUTOMATIC_EVENTS
            and not event.is_duplicate_arrival for event in later)
            or noted):
        raise CorrectionIsolationError(
            'Later authored work on the winner must be preserved; this accident cannot be undone cleanly.',
            dependents=(('replacement', winner.id),))
    omitted.update(owned_events)
    references = source_references(winner.id) | canonical_dependencies(
        store, winner.id, omitted_events=omitted, omitted_records=removing_instances,
        restored_targets=restored_targets, deadline=deadline,
    )
    prior = set(incoming_before)
    relying = named_dependents(entry for entry in references if dependency_commitments([entry])[0] not in prior)
    if relying:
        raise CorrectionIsolationError(
            f'{dependents_sentence(len(relying))} the replacement {winner.id}; undo would invalidate that work.',
            dependents=relying,
        )
    require_proof_budget(deadline)
    return cancellations


# What relies on a replacement, by the kind of saved work an agent can open: the memory whose text,
# citations or links name it, the memory a note on it names it in, the memory whose history names it,
# or the indexed file that names it.
_DEPENDENT_KINDS = {'record': 'memory', 'body': 'memory', 'note': 'note', 'event': 'history', 'document': 'file'}
# Later work on the replacement itself, such as a note, a citation or a reaffirmation, comes first.
DEPENDENT_ORDER = ('replacement', 'memory', 'note', 'history', 'file')


def named_dependents(entries) -> tuple[tuple[str, str], ...]:
    """Each piece of saved work the entries come from, once, as ``(kind, id)``: memories first."""
    order = {kind: position for position, kind in enumerate(DEPENDENT_ORDER)}
    named = {(_DEPENDENT_KINDS[kind], subject) for kind, _identity, subject, _signature in entries}
    # A memory's history that only repeats what the memory itself names, such as the event that added its
    # citation, is the same work: name the memory once.
    named -= {('history', subject) for kind, subject in named if kind == 'memory'}
    return tuple(sorted(named, key=lambda item: (order[item[0]], item[1])))


def dependents_sentence(count: int) -> str:
    return 'One piece of saved work relies on' if count == 1 else f'{count} pieces of saved work rely on'


__all__ = ['CorrectionIsolationError', 'canonical_dependencies', 'decode_dependencies', 'dependency_scope',
           'dependents_sentence', 'encode_dependencies', 'named_dependents', 'prove_winner_isolation',
           'require_proof_budget', 'source_view']
