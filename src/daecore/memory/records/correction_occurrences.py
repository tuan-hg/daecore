"""One correction occurrence, its participants and the state its inverse owns.

Memory identity can recur in several decisions. This reader groups events by
operation identity and keeps effective retirement separate from retained history.
"""
from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any

from daecore.evidence_identity import EvidenceKind, require_canonical_kind
from daecore.memory.records.authorship import author_chain
from daecore.memory.records.contracts import (
    SAC_FIRST_RECORDED_KEY,
    MemoryEventType,
)
from daecore.memory.records.correction_effects import CorrectionHistoryError
from daecore.memory.records.succession import (
    ERASURE_SUCCESSION_KEY,
    SUCCESSION_KEY,
    scrub_historical_succession,
)
from daecore.time_utils import format_time

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryEvent, MemoryRecord

from ._correction_contracts import (
    _PROVENANCE_FIELDS,
    CORRECTION_HISTORY_TYPES,
    CORRECTION_OCCURRENCE_SCHEMA_VERSION,
    REOPENED_INCARNATION_KEY,
    CorrectionOccurrence,
    WinnerDisposition,
    correction_mode,
)
from ._correction_validation import (
    _references,
    reopening_instance,
    validate_adoption_event,
    validate_canceled_correction,
    validate_occurrence_event,
    validate_snapshot,
)


def erased_adoption_metadata(original: dict, scrubbed: dict, erased: set[str], *, excluded_instances=()) -> dict:
    """Retain an adoption fact after erasure without restoring any removed id."""
    result = deepcopy(scrubbed)
    # The closed path shape contains only identity and retirement fields. Keep
    # erased positions, not their identities, so adjacent survivors never become
    # an invented direct edge when an intermediate adoption is also erased.
    result['path'] = []
    for prior in original['path']:
        if prior.get('id') in erased or (prior.get('id'), prior.get('incarnation_id')) in excluded_instances:
            result['path'].append({'erased': True})
        else:
            kept = deepcopy(prior)
            lost = scrub_historical_succession(prior, kept, erased, field=SUCCESSION_KEY,
                                               excluded_instances=excluded_instances)
            if lost or kept.get('superseded_by') in erased:
                kept['superseded_by'] = None
            result['path'].append(kept)
    return result



def retirement_state(record: MemoryRecord) -> dict[str, Any]:
    """The effective validity fields, separate from a retained history occurrence."""
    return {'superseded_by': record.superseded_by,
            'invalid_at': format_time(record.invalid_at) if record.invalid_at else None,
            'closed_by': record.closed_by,
            SUCCESSION_KEY: record.succession.to_dict() if record.succession is not None else None}



def retirement_snapshot(record: MemoryRecord) -> dict[str, Any]:
    """Capture validity ownership and the bounded authorship it can displace.

    Notes, citations, body text and delivery bookkeeping are not overwritten
    when a target is restored, so they do not belong in this snapshot.
    """
    return {
        'incarnation_id': record.incarnation_id,
        **retirement_state(record),
        'authors': deepcopy(author_chain(record)),
        'first_recorded': {'created_at': format_time(record.created_at),
                           'carried': deepcopy(record.metadata.get(SAC_FIRST_RECORDED_KEY, {}))},
    }



def winner_snapshot(record: MemoryRecord) -> dict[str, Any]:
    """The retained state a correction can affect, without copying its body."""
    return {
        **retirement_snapshot(record),
        'linked_memory_ids': list(record.linked_memory_ids),
        'provenance': {key: deepcopy(record.metadata[key]) for key in _PROVENANCE_FIELDS if key in record.metadata},
    }



def read_occurrence(events: list[MemoryEvent]) -> CorrectionOccurrence:
    """Read one operation's event group; missing inverse facts never become defaults."""
    targets = tuple(event for event in events if event.event_type in CORRECTION_HISTORY_TYPES)
    if not targets:
        return _read_erased_inverse(events)
    return _OccurrenceReader(events, targets).read()


def _read_erased_inverse(events) -> CorrectionOccurrence:
    if events and all(event.event_type is MemoryEventType.CORRECTION_REVERTED
                      and event.metadata.get('operation_head_erased') is True
                      and event.metadata.get('role') == 'winner' for event in events):
        identities = {event.metadata.get('correction_id') for event in events}
        if len(identities) != 1 or len(events) != 1:
            raise CorrectionHistoryError('the retained inverse has conflicting erased operation identities')
        event = events[0]
        identity = next(iter(identities))
        require_canonical_kind(identity, EvidenceKind.CORRECTION, operation='erased correction history')
        require_canonical_kind(event.metadata['operation_head'], EvidenceKind.EVENT, operation='erased correction header')
        if event.metadata.get('winner_id') != event.record_id:
            raise CorrectionHistoryError('the retained inverse names another winner')
        return CorrectionOccurrence(identity, correction_mode(event.metadata), (), event.record_id, None,
                                    WinnerDisposition(event.metadata['winner_disposition']), None, (), None,
                                    legacy=False, complete=False, canceled=True)
    raise CorrectionHistoryError('the correction has no retained target events')


class _OccurrenceReader:
    """Reconstruct one group in the order its retained authority can be proved."""

    def __init__(self, events, targets):
        self.events = events
        self.targets = targets

    def read(self):
        self._bind_participants()
        self._validate_cancellation()
        current = [event for event in self.targets if 'operation_head' in event.metadata]
        if not current:
            return self._read_legacy()
        self.header = self._resolve_header(current)
        if self.header is None:
            return self._read_erased_header()
        self._validate_header()
        self._read_preimage()
        self._read_inventory()
        self.complete = self._is_complete()
        if self.canceled:
            self._validate_inverse()
        return CorrectionOccurrence(self.correction_id, self.mode, self.targets, self.winner_id, self.operation['winner_incarnation_id'],
                                    self.disposition, deepcopy(self.before),
                                    tuple(self.owned), self.header, legacy=False, complete=self.complete, canceled=self.canceled)

    def _bind_participants(self):
        self.correction_id = self.targets[0].metadata.get('correction_id')
        require_canonical_kind(self.correction_id, EvidenceKind.CORRECTION, operation='correction occurrence')
        if any(event.metadata.get('correction_id') != self.correction_id for event in self.events):
            raise CorrectionHistoryError('the correction history mixes operation identities')
        if len({event.record_id for event in self.targets}) != len(self.targets):
            raise CorrectionHistoryError('a correction repeats one target')
        if any(event.metadata.get('target_id') != event.record_id for event in self.targets):
            raise CorrectionHistoryError('a correction target does not match its event subject')
        self.mode = correction_mode(self.targets[0].metadata)
        self.winner_id = self.targets[0].metadata.get('winner_id')
        if any(correction_mode(event.metadata) != self.mode or event.metadata.get('winner_id') != self.winner_id for event in self.targets):
            raise CorrectionHistoryError('the correction participants disagree about their operation')
        self.canceled = any(event.event_type is MemoryEventType.CORRECTION_REVERTED for event in self.events)

    def _validate_cancellation(self):
        minimized = [event for event in self.targets if event.event_type is MemoryEventType.CANCELED_CORRECTION]
        if minimized:
            commitments = {event.metadata['cancellation_commitment'] for event in minimized}
            inverses = [event for event in self.events if event.event_type is MemoryEventType.CORRECTION_REVERTED]
            if (len(minimized) != len(self.targets) or len(commitments) != 1 or not self.canceled
                    or any(event.metadata.get('cancellation_commitment') not in commitments for event in inverses)):
                raise CorrectionHistoryError('a canceled correction requires its matching complete undo audit')

    def _read_legacy(self):
        # These flags were emitted by the earlier producer. They establish a
        # disposition, never a missing winner snapshot or an invented reopening.
        created = any(event.metadata.get('replacement_created') or event.metadata.get('winner_activated')
                      for event in self.targets)
        self.disposition = (WinnerDisposition.CREATED if created else WinnerDisposition.NONE if self.mode == 'retire'
                       else WinnerDisposition.REUSED_CURRENT
                       if all('replacement_created' in event.metadata and 'winner_activated' in event.metadata
                              for event in self.targets) else None)
        return CorrectionOccurrence(self.correction_id, self.mode, self.targets, self.winner_id, None, self.disposition, None, (), None,
                                    legacy=True, complete=False, canceled=self.canceled)

    def _resolve_header(self, current):
        if len(current) != len(self.targets):
            raise CorrectionHistoryError('the correction mixes current and legacy participant formats')
        for event in self.targets:
            validate_occurrence_event(event.metadata, subject=event.record_id, event_id=event.event_id)
        self.winner_instances = {event.metadata['winner_incarnation_id'] for event in self.targets}
        if len(self.winner_instances) != 1:
            raise CorrectionHistoryError('the correction participants name different winner instances')
        head_ids = {event.metadata['operation_head'] for event in self.targets}
        if len(head_ids) != 1:
            raise CorrectionHistoryError('the correction participants name different headers')
        self.head_id = next(iter(head_ids))
        require_canonical_kind(self.head_id, EvidenceKind.EVENT, operation='correction header')
        headers = [event for event in self.targets if event.event_id == self.head_id]
        if not headers:
            if not all(event.metadata.get('operation_head_erased') is True for event in self.targets):
                raise CorrectionHistoryError('the correction header is unavailable without an erasure fact')
            return None
        return headers[0]

    def _read_erased_header(self):
        return CorrectionOccurrence(self.correction_id, self.mode, self.targets, self.winner_id, next(iter(self.winner_instances)),
                                    WinnerDisposition(self.targets[0].metadata['winner_disposition']),
                                    None, (), None, legacy=False, complete=False, canceled=self.canceled)

    def _validate_header(self):
        self.operation = self.header.metadata.get('operation')
        if not isinstance(self.operation, dict) or self.operation.get('schema_version') != CORRECTION_OCCURRENCE_SCHEMA_VERSION:
            raise CorrectionHistoryError('the correction header has an unsupported format')
        if any('operation' in event.metadata for event in self.targets if event is not self.header):
            raise CorrectionHistoryError('a correction repeats its winner snapshot')
        self.disposition = WinnerDisposition(self.operation['winner_disposition'])
        if any(event.metadata['winner_disposition'] != self.disposition.value
               or event.metadata['operation_head_target'] != self.header.record_id for event in self.targets):
            raise CorrectionHistoryError('the correction participants disagree about their header or winner disposition')

    def _read_preimage(self):
        self.before = self.operation['winner_before']
        if (self.disposition in {WinnerDisposition.REUSED_CURRENT, WinnerDisposition.REOPENED_RETIRED}
                and not self.header.metadata.get('winner_erased') and not isinstance(self.before, dict)):
            raise CorrectionHistoryError('the retained winner has no prior-state snapshot')
        if self.disposition in {WinnerDisposition.NONE, WinnerDisposition.CREATED} and self.before is not None:
            raise CorrectionHistoryError('an absent or newly created winner cannot have retained prior state')

    def _read_inventory(self):
        target_ids = self.operation['target_ids']
        if not isinstance(target_ids, list) or len(set(target_ids)) != len(target_ids):
            raise CorrectionHistoryError('the correction header repeats or omits target identities')
        for identity in target_ids:
            require_canonical_kind(identity, EvidenceKind.MEMORY, operation='correction participant')
        if set(target_ids) != {event.record_id for event in self.targets}:
            raise CorrectionHistoryError('the correction header names target events that are not retained')
        self.owned = self.operation['owned_event_ids']
        if not isinstance(self.owned, list) or len(set(self.owned)) != len(self.owned):
            raise CorrectionHistoryError('the correction header repeats an owned effect')
        for identity in self.owned:
            require_canonical_kind(identity, EvidenceKind.EVENT, operation='correction-owned effect')

    def _is_complete(self):
        prior_states = [event.metadata['snapshot'] for event in self.targets]
        if self.before is not None:
            prior_states.append(self.before)
        return (not self.operation.get('forgotten_targets') and not self.header.metadata.get('winner_erased')
                    and all(ERASURE_SUCCESSION_KEY not in event.metadata for event in self.targets)
                    and all(not value.get('erased_references') and value.get(SUCCESSION_KEY) != {'state': 'unavailable'}
                            for value in prior_states))

    def _validate_inverse(self):
        inverse = [event for event in self.events if event.event_type is MemoryEventType.CORRECTION_REVERTED]
        restorations = [event for event in inverse if event.metadata.get('role') != 'winner']
        if any(event.metadata.get('operation_head') != self.head_id for event in inverse):
            raise CorrectionHistoryError('the inverse names a different correction occurrence')
        if (len({event.record_id for event in restorations}) != len(restorations)
                or any(event.metadata.get('target_id') != event.record_id for event in restorations)
                or {event.record_id for event in restorations} != {event.record_id for event in self.targets}):
            raise CorrectionHistoryError('the inverse does not restore the retained target group exactly once')
        winner_inverses = [event for event in inverse if event.metadata.get('role') == 'winner']
        if len(winner_inverses) > 1 or any(event.record_id != self.winner_id for event in winner_inverses):
            raise CorrectionHistoryError('the inverse names an unrelated winner')
        if self.complete and len(winner_inverses) != int(self.winner_id is not None):
            raise CorrectionHistoryError('the inverse does not account for its retained winner')
        inverse_head = next(event for event in restorations if event.record_id == self.header.record_id)
        _references(inverse_head.metadata.get('inverse_effect_ids'), EvidenceKind.EVENT, 'inverse effects')


def erased_occurrence_metadata(
    original: dict, rewritten: dict, erased: set[str], *, kind='superseded', excluded_instances=(),
) -> dict:
    """Keep typed absence facts after the shared reference scrubber removes IDs."""
    result = deepcopy(rewritten)
    if (original.get('winner_id') in erased
            or (original.get('winner_id'), original.get('winner_incarnation_id')) in excluded_instances):
        result.update(winner_id=None, winner_erased=True)
        if 'winner_incarnation_id' in original:
            result['winner_incarnation_id'] = None
    if original.get('operation_head_target') in erased:
        result.update(operation_head_target=None, operation_head_erased=True)
    if kind == 'reaffirmed':
        return result
    if kind == 'correction_reverted':
        if isinstance(original.get('state_after'), dict):
            lost = scrub_historical_succession(original['state_after'], result['state_after'], erased,
                                               field=SUCCESSION_KEY, excluded_instances=excluded_instances)
            if lost or original['state_after'].get('superseded_by') in erased:
                result['state_after']['superseded_by'] = None
        if result.get('winner_erased'):
            result.pop('winner_after', None)
            if 'inverse_effect_ids' in result:
                result['inverse_effect_ids'] = []
        return result

    def snapshot(before, after):
        if not isinstance(before, dict) or not isinstance(after, dict):
            return after
        lost = scrub_historical_succession(before, after, erased, field=SUCCESSION_KEY,
                                           excluded_instances=excluded_instances)
        if lost or before.get('superseded_by') in erased:
            after['superseded_by'] = None
            after['erased_references'] = sorted(set(after.get('erased_references', [])) | {'superseded_by'})
        return after

    if not isinstance(original.get('snapshot'), dict):
        return result
    result['snapshot'] = snapshot(original['snapshot'], result['snapshot'])
    if 'operation' in result:
        operation, prior = result['operation'], original['operation']
        missing = len(set(prior['target_ids']) & erased)
        if missing:
            operation['forgotten_targets'] = prior.get('forgotten_targets', 0) + missing
        operation['winner_before'] = snapshot(prior['winner_before'], operation['winner_before'])
        if isinstance(prior['incoming_before'], list):
            operation['incoming_before'] = [entry for entry in operation['incoming_before']
                                            if set(entry) == {'kind', 'identity', 'subject', 'signature'}]
        if result.get('winner_erased'):
            operation.update(winner_incarnation_id=None, winner_before=None, owned_event_ids=[])
            if operation['incoming_before'] is not None:
                operation['incoming_before'] = []
    return result



def owned_winner_effects(occurrence: CorrectionOccurrence, history: list[MemoryEvent]) -> list[MemoryEvent]:
    """Require exact effect identity, subject, operation and producer semantics."""
    return verify_winner_effects(
        history, correction_id=occurrence.correction_id, winner_id=occurrence.winner_id,
        winner_incarnation_id=occurrence.winner_incarnation_id, disposition=occurrence.winner_disposition,
        header_id=occurrence.header.event_id, owned_event_ids=occurrence.owned_event_ids,
    )



def verify_winner_effects(history, *, correction_id, winner_id, winner_incarnation_id,
                         disposition, header_id, owned_event_ids):
    """Verify the same owned effects from retained history or sealed inverse evidence."""
    by_id = {event.event_id: event for event in history}
    effects = []
    for identity in owned_event_ids:
        event = by_id.get(identity)
        if (event is None or event.record_id != winner_id
                or event.metadata.get('correction_id') != correction_id
                or event.event_type not in {MemoryEventType.REAFFIRMED, MemoryEventType.CITATIONS_CHANGED}):
            raise CorrectionHistoryError('the correction cannot account for all of its winner effects')
        if (event.event_type is MemoryEventType.REAFFIRMED
                and event.metadata.get('operation_head') != header_id):
            raise CorrectionHistoryError('the correction does not own this retained assertion')
        if event.event_type is MemoryEventType.REAFFIRMED:
            expected = winner_incarnation_id if disposition is WinnerDisposition.REOPENED_RETIRED else None
            if reopening_instance(event) != expected:
                raise CorrectionHistoryError('the assertion disagrees with the winner opening')
        if event.event_type is MemoryEventType.CITATIONS_CHANGED and event.metadata.get('operation') != 'correction':
            raise CorrectionHistoryError('the correction does not own this independent citation edit')
        effects.append(event)
    return effects



def canceled_operation_effects(occurrence: CorrectionOccurrence, operation_events, winner_history) -> set[str]:
    """The exact effects and compensating deltas of a fully canceled operation."""
    if not occurrence.canceled or occurrence.header is None:
        raise CorrectionHistoryError('the canceled operation has no retained ownership descriptor')
    effects = owned_winner_effects(occurrence, winner_history)
    inverse = [event for event in operation_events if event.event_type is MemoryEventType.CORRECTION_REVERTED]
    omitted = {event.event_id for event in (*operation_events, *effects)}
    return omitted | verify_canceled_effects(
        effects, inverse, winner_history, correction_id=occurrence.correction_id,
        winner_id=occurrence.winner_id, header_id=occurrence.header.event_id,
    )



def verify_canceled_effects(effects, inverse, winner_history, *, correction_id, winner_id, header_id,
                            compensating_ids=()):
    """Verify compensating events against already proven operation-owned effects."""
    omitted = set()
    compensating = set(compensating_ids)
    by_id = {event.event_id: event for event in winner_history}
    for event in inverse:
        compensating.update(event.metadata.get('inverse_effect_ids', ()))
        if event.metadata.get('role') == 'winner':
            for key, kind in (('canceled_assertions', MemoryEventType.REAFFIRMED),
                              ('canceled_citations', MemoryEventType.CITATIONS_CHANGED)):
                bound = event.metadata.get(key)
                if (not isinstance(bound, dict) or bound.get('operation_head') != header_id
                        or set(bound.get('event_ids', ())) != {effect.event_id for effect in effects if effect.event_type is kind}):
                    raise CorrectionHistoryError('a cancellation does not account for its exact owned effects')
    for identity in compensating:
        effect = by_id.get(identity)
        if (effect is None or effect.record_id != winner_id
                or effect.event_type is not MemoryEventType.CITATIONS_CHANGED
                or effect.metadata.get('correction_id') != correction_id
                or effect.metadata.get('operation') != 'revert'):
            raise CorrectionHistoryError('a cancellation names an unrelated inverse effect')
        omitted.add(identity)
    return omitted



__all__ = ['CORRECTION_OCCURRENCE_SCHEMA_VERSION', 'CORRECTION_HISTORY_TYPES', 'CorrectionHistoryError', 'CorrectionOccurrence',
           'REOPENED_INCARNATION_KEY', 'reopening_instance',
           'WinnerDisposition', 'correction_mode', 'read_occurrence', 'retirement_state', 'retirement_snapshot', 'winner_snapshot',
           'validate_occurrence_event', 'validate_snapshot', 'validate_adoption_event', 'erased_adoption_metadata',
           'erased_occurrence_metadata', 'owned_winner_effects', 'canceled_operation_effects',
           'verify_winner_effects', 'verify_canceled_effects', 'validate_canceled_correction']
