"""Complete dependency evidence for a correction's selective inverse.

The canonical reference owner supplies structural references. The existing
written-link parser supplies body and note references, including retained versions.
The index generation lease pins the retained source snapshot before the memory
writer lock is acquired; unindexed files remain outside this proof.
"""
from __future__ import annotations

import html
import json
import time
from contextlib import closing, contextmanager
from hashlib import sha256
from urllib.parse import unquote

from daecore.documents.links import written_links
from daecore.documents.text import normalize_document_text
from daecore.evidence_identity import (
    MINIMUM_LOOKUP_LENGTH,
    EvidenceIdentityError,
    EvidenceKind,
    parse_lookup,
)
from daecore.memory.canonical.reference_cleanup import (
    structural_reference_signatures,
    written_body_parts,
)
from daecore.memory.records.cancellation import dependency_commitments
from daecore.memory.records.contracts import ASSERTION_EVENT_TYPES, MemoryEventType
from daecore.memory.records.correction_occurrences import (
    WinnerDisposition,
    canceled_operation_effects,
    read_occurrence,
)
from daecore.memory.records.revisions import semantic_state
from daecore.operations.context import current_operation_context
from daecore.time_utils import format_time


class CorrectionIsolationError(ValueError):
    """The complete proof refused, before any correction effects were applied."""

    def __init__(self, message: str, *, unavailable: bool = False, retryable: bool = False):
        super().__init__(message)
        self.code = 'correction_isolation_unavailable' if unavailable else 'correction_not_isolated'
        self.retryable = retryable


def require_proof_budget(deadline):
    context = current_operation_context()
    if (deadline is not None and time.monotonic() >= deadline) or context is not None and not context.active:
        raise CorrectionIsolationError('The dependency check did not complete before its deadline; retry it.',
                                       unavailable=True, retryable=True)


def _proof_deadline(store, context):
    if context is not None and context.deadline_monotonic is not None:
        return context.deadline_monotonic
    return time.monotonic() + store.lock_timeout_seconds


def _decoded(text):
    """Text with every decoding the link parser can apply to a written ID.

    Link destinations resolve HTML entities and backslash escapes, then percent
    escapes; mentions match the text as written. Any memory ID the parser reads
    therefore appears in this view, so text whose view lacks an ID's shortest
    spelling cannot name that ID and needs no parse.
    """
    if '&' in text:
        text = html.unescape(text)
    if '%' in text:
        text = unquote(text)
    return text.replace('\\', '')


def _shortest_spelling(target_id):
    prefix, _, body = target_id.partition('_')
    return f'{prefix}_{body[:MINIMUM_LOOKUP_LENGTH]}'


_MEMORY_SPELLING = f'{EvidenceKind.MEMORY.value}_'


def _written_memory_references(text, *, markdown=True):
    found = []
    for link in written_links(normalize_document_text(text), markdown_text=markdown, id_mentions=True):
        if link.target_kind not in {'id', 'path', 'name'}:
            continue
        try:
            parsed = parse_lookup(link.target)
        except EvidenceIdentityError:
            continue
        if parsed.kind is EvidenceKind.MEMORY:
            # An explicit link whose whole decoded destination is a memory ID
            # must also prevent deletion, even where general document navigation
            # currently treats that spelling as a relative path or wiki name.
            # An ambiguous prefix that includes this target is a dependency too;
            # ambiguity never supplies proof that no saved work refers to it.
            signature = sha256(json.dumps([link.target, link.fragment, link.section],
                                          ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
            found.append((parsed.text, signature))
    return found


def _written_signatures(text, target_id, *, markdown=True):
    if _shortest_spelling(target_id) not in _decoded(text):
        return set()
    return {signature for reference, signature in _written_memory_references(text, markdown=markdown)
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
        decoded = _decoded(content)
        if _MEMORY_SPELLING in decoded:
            units.append((unit, document_id, source_format == 'markdown', digest, content, decoded))
    require_proof_budget(deadline)
    parsed = {}

    def references(target):
        spelling = _shortest_spelling(target)
        found = set()
        for index, (unit, document_id, markdown, digest, content, decoded) in enumerate(units):
            if spelling not in decoded:
                continue
            if index not in parsed:
                parsed[index] = _written_memory_references(content, markdown=markdown)
            found.update(('document', unit, document_id, sha256((digest + signature).encode()).hexdigest())
                         for reference, signature in parsed[index] if target.startswith(reference))
        return found

    return references


@contextmanager
def _pinned_sources(store):
    """Pin source publication before entering the canonical writer boundary.

    Minimal memory-store configurations use the installation's fixed index
    location too; absence of configuration is never treated as an empty index.
    A broken published pointer or unreadable retained document refuses the proof.
    """
    from daecore.storage.index.connections import open_db_readonly
    from daecore.storage.index.document_reads import retained_document_texts
    from daecore.storage.index.generations import (
        GenerationLeaseHeldError,
        generation_lease,
        index_exists,
    )

    context = current_operation_context()
    deadline = _proof_deadline(store, context)
    try:
        with generation_lease(store.correction_index_path):
            references = source_dependencies((), deadline=deadline)
            try:
                if index_exists(store.correction_index_path):
                    with closing(open_db_readonly(store.correction_index_path, allow_wal=True, require_current_schema=True, deadline=deadline)) as connection:
                        references = source_dependencies(retained_document_texts(connection), deadline=deadline)
            except CorrectionIsolationError:
                raise
            except Exception as exc:
                # This read boundary cannot establish absence with an unreadable
                # retained snapshot. No mutation has begun, and no text is omitted.
                raise CorrectionIsolationError(
                    'The retained source snapshot could not be read completely; repair or rebuild the index first.',
                    unavailable=True,
                ) from exc
            require_proof_budget(deadline)
            # Reading every retained source can use most of its budget; the
            # proof that follows under the writer lock gets a budget of its own.
            yield references, _proof_deadline(store, context)
    except GenerationLeaseHeldError as exc:
        raise CorrectionIsolationError('Source publication is busy; retry the dependency check when it finishes.',
                                       unavailable=True, retryable=True) from exc


@contextmanager
def dependency_scope(store):
    from daecore.memory.canonical.retry_outcomes import current_invocation

    resource = _pinned_sources(store)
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
    for payload in store.database.correction_reference_records():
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

    # Reasserted citations, assertion chains and reasons are held by events and
    # survive retirement; notes were read with their records above.
    cited_edges = set()
    for payload in store.database.correction_reference_events(target_id):
        require_proof_budget(deadline)
        try:
            event = MemoryEvent.from_dict(json.loads(payload))
        except (ValueError, TypeError, KeyError) as exc:
            raise CorrectionIsolationError('Retained memory history could not be read completely; repair it first.',
                                           unavailable=True) from exc
        if (event.event_id in omitted_events or event.record_id == target_id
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
    return found


_AUTOMATIC_EVENTS = frozenset({
    MemoryEventType.RETURNED, MemoryEventType.CLASSIFIED, MemoryEventType.RESTAMPED,
    MemoryEventType.ARRIVED, MemoryEventType.HOLD_CREATED, MemoryEventType.HOLD_RELEASED,
    MemoryEventType.HOLD_REVALIDATION_FAILED,
})


def _canceled_bookkeeping(store, target_id, later, source_references, deadline, exclusions):
    """Prove the closure of canceled descendants instead of exempting labels."""
    pending = [event.metadata.get('correction_id') for event in later]
    from daecore.memory.records.schema import MemoryEvent

    for payload in store.database.correction_reference_events(target_id):
        require_proof_budget(deadline)
        pending.append(MemoryEvent.from_dict(json.loads(payload)).metadata.get('correction_id'))
    visited, omitted, detours, cancellations = set(), set(), set(), set()
    while pending:
        require_proof_budget(deadline)
        correction_id = pending.pop()
        if correction_id is None or correction_id in visited:
            continue
        visited.add(correction_id)
        history = store.database.correction_events(correction_id)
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
                pending.extend(event.metadata.get('correction_id') for event in store.database.subject_events_after_correction(
                    ref.record_id, correction_id, applied_only=True,
                ))
            continue
        occurrence = read_occurrence(history)
        if not occurrence.canceled or occurrence.legacy or occurrence.header is None:
            continue
        # An erased target makes the inverse incomplete. A deliberately erased
        # winner does not erase the proven fact that the retained targets returned.
        if occurrence.header.metadata['operation'].get('forgotten_targets'):
            continue
        inverse = [event for event in history if event.event_type is MemoryEventType.CORRECTION_REVERTED]
        winner_history = store.subject_events_for_record(occurrence.winner_id) if occurrence.winner_id is not None else []
        omitted.update(canceled_operation_effects(occurrence, history, winner_history))
        cancellations.add(correction_id)
        if occurrence.winner_id is None:
            continue
        winner = store.get(occurrence.winner_id)
        subsequent = store.database.subject_events_after_correction(occurrence.winner_id, correction_id)
        pending.extend(event.metadata.get('correction_id') for event in store.database.subject_events_after_correction(
            occurrence.winner_id, correction_id, applied_only=True,
        ))
        if occurrence.winner_disposition is not WinnerDisposition.CREATED or winner is None or winner.is_current:
            continue
        head = next(event for event in inverse if event.record_id == occurrence.header.record_id)
        after = head.metadata.get('winner_after', {})
        if (winner.incarnation_id == occurrence.winner_incarnation_id == after.get('incarnation_id')
                and sha256(semantic_state(winner.to_dict()).encode('utf-8')).hexdigest() == after.get('semantic_digest')
                and all(event.event_type in _AUTOMATIC_EVENTS for event in subsequent)):
            detours.add((winner.id, winner.incarnation_id))
    # An unchanged canceled record is still retained until physical cancellation.
    # It is bookkeeping only if no independent work now relies on it. Remove an
    # exemption and propagate that dependency through the remaining detours.
    while detours:
        blocked = set()
        for identity, instance in detours:
            if source_references(identity) or canonical_dependencies(
                store, identity, omitted_events=omitted, omitted_records=detours, deadline=deadline,
            ):
                blocked.add((identity, instance))
        if not blocked:
            break
        detours -= blocked
    return omitted, detours, cancellations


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
    applied = [event.created_at for event in store.database.correction_events(correction_id)
               if event.event_type is MemoryEventType.SUPERSEDED]
    return bool(applied) and any(parse_time(note['at']) >= max(applied) for note in notes)


def prove_winner_isolation(store, winner, *, correction_id, owned_events, restored_targets,
                          incoming_before, source_references, deadline, exclusions, applied_cancellations=(),
                          removing_instances=frozenset()):
    """One dependency proof for retained occurrences and authenticated inverses."""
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
    later = store.database.subject_events_after_correction(winner.id, correction_id)
    omitted, detours, cancellations = _canceled_bookkeeping(store, winner.id, later, source_references, deadline, exclusions)
    for item in applied_cancellations:
        omitted.update(target.event_id for target in item.targets)
        omitted.update(item.owned_event_ids)
        omitted.update(item.inverse_event_id(part) for part in item.participants)
        if item.winner is not None:
            omitted.add(item.inverse_event_id(item.winner, effect='citations'))
    detours.update(removing_instances)
    if (any(event.event_id not in omitted and event.event_type not in _AUTOMATIC_EVENTS for event in later)
            or _noted_since(store, winner, correction_id, later)):
        raise CorrectionIsolationError('Later authored work on the winner must be preserved; this accident cannot be undone cleanly.')
    omitted.update(owned_events)
    references = source_references(winner.id) | canonical_dependencies(
        store, winner.id, omitted_events=omitted, omitted_records=detours,
        restored_targets=restored_targets, deadline=deadline,
    )
    if set(dependency_commitments(references)) - set(incoming_before):
        raise CorrectionIsolationError('Other retained work depends on the winner; undo would invalidate that work.')
    require_proof_budget(deadline)
    return cancellations


__all__ = ['CorrectionIsolationError', 'canonical_dependencies', 'decode_dependencies',
           'dependency_scope', 'encode_dependencies', 'prove_winner_isolation', 'require_proof_budget']
