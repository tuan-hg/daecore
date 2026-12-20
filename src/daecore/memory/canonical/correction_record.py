"""Answer timeline and sealed undo questions from one correction's retained rows."""
from __future__ import annotations

import json
from typing import Any

from daecore.memory.canonical.correction_row_data import OperationRows
from daecore.memory.canonical.correction_rows import (
    prove,
    prove_timeline,
    stored_time,
)
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
from daecore.memory.records.correction_history.operations import (
    STEP_KINDS,
    AppliedEntry,
    CorrectionAssessment,
    Operation,
    Transition,
)
from daecore.memory.records.schema import MemoryEvent

_EFFECT_KINDS = (MemoryEventType.REAFFIRMED, MemoryEventType.CITATIONS_CHANGED)
_MISMATCH = 'the retained undo disagrees with its sealed restoration'


def _require_header(operation, rows, decision):
    from daecore.time_utils import format_time

    if not _matches_commitment(rows, decision.commitment):
        raise CorrectionHistoryError(_MISMATCH)
    if operation.at is None:
        raise CorrectionHistoryError(_MISMATCH)
    if (operation.kind, format_time(operation.at)) != (decision.mode, decision.original_at):
        raise CorrectionHistoryError(_MISMATCH)
    if rows.operation['anchor_event_id'] not in (None, decision.header_id):
        raise CorrectionHistoryError(_MISMATCH)


def _require_snapshot(captured, expected, target_ids):
    if captured is not None and 'linked_memory_ids' in captured:
        if expected is None or 'linked_memory_ids' not in expected:
            raise CorrectionHistoryError(_MISMATCH)
        captured = {**captured, 'linked_memory_ids': sorted(set(captured['linked_memory_ids']) & target_ids)}
        expected = {**expected, 'linked_memory_ids': sorted(expected['linked_memory_ids'])}
    if captured != expected:
        raise CorrectionHistoryError(_MISMATCH)


def _require_participant(slot, part):
    if part is None or part.role != slot.role:
        raise CorrectionHistoryError(_MISMATCH)
    if slot.role == 'target' and part.event_id != slot.event_id:
        raise CorrectionHistoryError(_MISMATCH)


def _empty_erased_winner(rows, decision, winner_history):
    if any((winner_history, decision.owned_event_ids, rows.effects)):
        return False
    return any(slot['role'] == 'winner' and slot['identity_state'] == 'erased' for slot in rows.slots)


def _holds_inverse(rows, inverse):
    if not inverse <= {slot['undo_entry_id'] for slot in rows.slots}:
        return False
    return all(rows.entries[key]['event_type'] == MemoryEventType.CORRECTION_REVERTED.value for key in inverse)


def _matches_commitment(rows, commitment):
    return rows.cancellation is not None and rows.cancellation['commitment'] == commitment


def _matches_decision(rows, correction_id, anchor_event_id):
    return (correction_id == rows.operation['public_id']
            and rows.operation['anchor_event_id'] in (None, anchor_event_id))


def _require_effects(rows, effects, held):
    winner = next((slot for slot in rows.slots if slot['role'] == 'winner'), None)
    if winner is None or winner['undo_entry_id'] not in held:
        return
    if {event.event_id for event in effects} != set(rows.effects):
        raise CorrectionHistoryError('a cancellation does not account for its exact owned effects')


def _winner_effect(event, winner_id, kinds):
    if event is None or event.record_id != winner_id:
        return False
    return event.event_type in kinds


class CorrectionRecord:
    """Timeline questions tolerate partial history. Ownership and undo require proof from the same rows."""

    def __init__(self, correction_id: str, rows: OperationRows | None) -> None:
        self.correction_id = correction_id
        self._rows = rows
        self._assessment: CorrectionAssessment | None = None

    def _kept(self) -> list[tuple[int, Any, str, Any]]:
        """Each entry retiring a target or undoing the correction that the timeline keeps, in append order, with
        its slot and which of the two it is."""
        rows = self._rows
        if rows is None:
            return []
        kept = [(entry['rowid'], slot, column, entry) for slot in rows.slots for column in ('entry_id', 'undo_entry_id')
                if (column == 'undo_entry_id' or slot['role'] == 'target')
                and slot[column] is not None and (entry := rows.entries.get(slot[column])) is not None]
        return sorted(kept, key=lambda item: item[0])

    def __bool__(self) -> bool:
        return self._rows is not None

    @property
    def participants(self):
        return () if self._rows is None else tuple((s['memory_id'], s['incarnation_id']) for s in self._rows.slots
                                                   if s['memory_id'] is not None)

    @property
    def undone_at(self):
        return (stored_time(self._rows.cancellation['decided_at'], required=True)
                if self._rows is not None and self._rows.cancellation is not None else None)

    @property
    def event_ids(self) -> frozenset[str]:
        return frozenset(entry['event_id'] for _rowid, _slot, _column, entry in self._kept())

    @property
    def undone(self) -> bool:
        return self._rows is not None and self._rows.cancellation is not None

    def transitions(self) -> tuple[Transition, ...]:
        """Every kept step, in append order, at its decision's time and with the replacement its rows name."""
        rows = self._rows
        if rows is None:
            return ()
        operation = rows.operation
        winner = next((slot['memory_id'] for slot in rows.slots if slot['role'] == 'winner'), None)
        undo = rows.cancellation
        steps = []
        for _rowid, _slot, column, entry in self._kept():
            kind = STEP_KINDS[MemoryEventType(entry['event_type'])]
            decided = operation['decision_at']
            reason = operation['reason'] if kind == 'applied' else None
            if column == 'undo_entry_id' and undo is not None:
                decided = undo['decided_at']
            at = stored_time(decided) if decided is not None else stored_time(entry['created_at'], required=True)
            steps.append(Transition(kind, entry['record_id'], entry['event_id'], at,
                                    reason, self.correction_id, winner))
        return tuple(steps)

    def applied(self) -> tuple[AppliedEntry, ...]:
        """Each retired target's entry, including one an undo since rewrote, in append order."""
        applied = []
        for _rowid, slot, column, entry in self._kept():
            if column == 'entry_id':
                try:
                    captured = json.loads(slot['preimage']) if slot['preimage'] is not None else None
                except ValueError:
                    captured = None
                target = slot['memory_id']
                applied.append(AppliedEntry(entry['record_id'], target,
                                            isinstance(target, str) and isinstance(captured, dict)))
        return tuple(applied)

    def assessment(self) -> CorrectionAssessment:
        """A retained participant can prove a decision after the original entry is gone."""
        if self._assessment is None:
            if not self:
                raise CorrectionHistoryError('the correction has no retained target events')
            stored = prove(self._rows)
            prove_timeline(stored, self._rows.timeline())
            self._assessment = stored.assessment
        return self._assessment

    def operation(self) -> Operation:
        return self.assessment().operation

    def require_sealed_inverse(self, decision, participants, exclusions) -> None:
        """Match a completed canonical undo to the receiver's sealed restoration, including every kept slot."""
        operation = self.operation()
        rows = self._rows
        _require_header(operation, rows, decision)
        sealed = {part.commitment: part for part in decision.participants}
        kept = self._check_slots(operation, sealed, decision, exclusions)
        if kept != {key for key in sealed if participants.get(key) is not None}:
            raise CorrectionHistoryError(_MISMATCH)
        if operation.winner_id is None:
            return
        if (set(rows.effects), operation.disposition) != (set(decision.owned_event_ids), decision.winner_disposition):
            raise CorrectionHistoryError(_MISMATCH)

    def _check_slots(self, operation, sealed, decision, exclusions):
        from daecore.memory.records.exclusion_identity import instance_commitment

        rows = self._rows
        kept = set()
        target_ids = {part.known_id for part in operation.targets}
        undo_entries = {slot['ordinal']: slot['undo_entry_id'] for slot in rows.slots}
        for place, slot in enumerate(operation.participants):
            if slot.known_id is None:
                continue
            key = instance_commitment(slot.known_id, slot.known_incarnation)
            part = sealed.get(key)
            _require_participant(slot, part)
            expected = decision.snapshot(part, exclusions=exclusions)
            _require_snapshot(slot.preimage, expected, target_ids)
            if undo_entries[place] != decision.inverse_event_id(part):
                raise CorrectionHistoryError(_MISMATCH)
            kept.add(key)
        return kept

    def owned_effects(self, winner_history: list[MemoryEvent]) -> list[MemoryEvent]:
        """The replacement's entries this correction's description lists as its own, each found on the
        replacement; a correction whose description is not kept lists none."""
        operation = self.operation()
        owned = operation.ownership.owned_event_ids if operation.ownership is not None else ()
        return self._effects_on(owned, winner_history, operation.winner_id)

    def sealed_winner_effects(self, decision, winner_history, winner_id, incarnation):
        """Recover ownership after a lost header only from the receiver's matching sealed undo."""
        operation = self.operation()
        bound = _matches_commitment(self._rows, decision.commitment)
        if bound and operation.winner_id is None:
            if _empty_erased_winner(self._rows, decision, winner_history):
                return []
        # An exact commitment may stand in for an erased instance.
        actual = operation.winner_incarnation
        if bound and actual is None:
            actual = incarnation
        retained = (operation.public_id, operation.winner_id, actual, set(self._rows.effects))
        if retained != (decision.correction_id, winner_id, incarnation, set(decision.owned_event_ids)):
            raise CorrectionHistoryError('the retained replacement effects disagree with the sealed undo')
        return self._effects_on(decision.owned_event_ids, winner_history, winner_id)

    @staticmethod
    def _effects_on(owned, winner_history, winner_id):
        by_id = {event.event_id: event for event in winner_history}
        if any(not _winner_effect(by_id.get(identity), winner_id, _EFFECT_KINDS) for identity in owned):
            raise CorrectionHistoryError('the correction cannot account for all of its winner effects')
        return [by_id[identity] for identity in owned]

    def canceled_effects(self, winner_history: list[MemoryEvent]) -> set[str]:
        """Every entry a fully undone correction and its undo wrote, so later proofs can pass over them."""
        assessment = self.assessment()
        if not assessment.canceled or assessment.description != 'kept':
            raise CorrectionHistoryError('the canceled operation has no retained ownership descriptor')
        effects = self.owned_effects(winner_history)
        compensating = self._compensating(winner_history, assessment.operation.winner_id, ())
        return set(self.event_ids) | {event.event_id for event in effects} | compensating

    def inverse_applied(self, inverse_ids: set[str], *, correction_id: str, anchor_event_id: str,
                        commitment: str) -> bool:
        """After a lost header the stored commitment still binds the correction and anchor."""
        inverse = self.event_ids & set(inverse_ids)
        rows = self._rows
        if not inverse:
            return False
        bound = _matches_decision(rows, correction_id, anchor_event_id) and _matches_commitment(rows, commitment)
        if not bound or not _holds_inverse(rows, inverse):
            raise CorrectionHistoryError('the cancellation lacks its bound canonical inverse')
        return True

    def compensating_effects(self, inverse_ids: set[str], effects: list[MemoryEvent], winner_history: list[MemoryEvent],
                             *, correction_id: str, winner_id: str | None, anchor_event_id: str,
                             compensating_ids: set[str]) -> set[str]:
        """Compensating entries named by the seal survive the loss of the undo entry listing them."""
        held = self.event_ids & set(inverse_ids)
        rows = self._rows
        if held:
            if not _matches_decision(rows, correction_id, anchor_event_id):
                raise CorrectionHistoryError('a cancellation names an unrelated inverse effect')
            _require_effects(rows, effects, held)
        return self._compensating(winner_history, winner_id, compensating_ids, held=bool(held))

    def _compensating(self, winner_history, winner_id, extra, *, held: bool = True) -> set[str]:
        found = (set(self._rows.compensating) if held and self._rows is not None else set()) | set(extra)
        by_id = {event.event_id: event for event in winner_history}
        for identity in found:
            effect = by_id.get(identity)
            if not _winner_effect(effect, winner_id, (MemoryEventType.CITATIONS_CHANGED,)):
                raise CorrectionHistoryError('a cancellation names an unrelated inverse effect')
        return found
