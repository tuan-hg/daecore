"""Read the physical rows of a correction without requiring its history to be valid."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from daecore.memory.correction_dates import DateHistory, date_evaluator
from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
from daecore.memory.records.correction_history.operations import DateBasis
from daecore.memory.records.succession import SUCCESSION_KEY, SuccessionEndpoint


@dataclass(frozen=True, slots=True)
class RouteEvidence:
    """The route retained for a target's closed period. A retirement notice needs this evidence to establish a closing.

    ``forgotten``: forgetting recorded it when the replacement was erased or rerouted, so an undo could no longer
    restore everything. ``recorded``: the target's stored route named the replacement's instance, which the
    operation itself never recorded.
    """

    basis: Literal['forgotten', 'recorded']
    route: SuccessionEndpoint

    def to_dict(self) -> dict:
        return {'basis': self.basis, 'route': self.route.to_dict()}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, value: str) -> RouteEvidence:
        document = json.loads(value)
        if set(document) != {'basis', 'route'} or document['basis'] not in ('forgotten', 'recorded'):
            raise ValueError('route evidence has an unknown shape')
        return cls(document['basis'], SuccessionEndpoint.from_dict(document['route']))


@dataclass(frozen=True, slots=True)
class OperationRows:
    """Everything the rows hold about one operation, as one read saw it.

    Its row, its slots in slot order, its undo, and the effect entries the operation and its undo own, in owned
    order. When asked for, ``entries`` gives each entry it holds that is on the timeline, by id: its place
    (``rowid``), kind (``event_type``), memory (``record_id``) and recorded time (``created_at``).
    """

    operation: Mapping[str, Any]
    slots: tuple[Mapping[str, Any], ...]
    cancellation: Mapping[str, Any] | None
    effects: tuple[str, ...]
    compensating: tuple[str, ...]
    entries: Mapping[str, Mapping[str, Any]]

    def timeline(self) -> dict[str, tuple[int, str, str, str]]:
        return {identity: (entry['rowid'], entry['event_type'], entry['created_at'], entry['record_id'])
                for identity, entry in self.entries.items()}

    def retains_all_evidence(self) -> bool:
        """Whether the description and every participant's evidence survived erasure. Shape is proved separately."""
        if self.operation['description'] != 'kept':
            return False
        for slot in self.slots:
            if slot['identity_state'] == 'erased':
                return False
            if slot['route_evidence'] and json.loads(slot['route_evidence']).get('basis') == 'forgotten':
                return False
            captured = json.loads(slot['preimage']) if slot['preimage'] is not None else None
            if slot['role'] in ('target', 'winner') and isinstance(captured, dict) and (
                    captured.get('erased_references') or captured.get(SUCCESSION_KEY) == {'state': 'unavailable'}):
                return False
        return True

    def date_bases(self) -> tuple[DateBasis, ...]:
        """A named replacement and its complete target inventory can prove a contribution.

        The evaluator reads first-recorded captures from those targets. A redacted route or prior
        state of the replacement can prevent undo without removing any of those inputs.
        """
        targets = [slot for slot in self.slots if slot['role'] == 'target']
        if (self.operation['inventory'] != 'known' or any(slot['memory_id'] is None for slot in targets)
                or not any(slot['role'] == 'winner' and slot['memory_id'] is not None for slot in self.slots)):
            return ()
        try:
            return tuple(DateBasis.from_capture(json.loads(slot['preimage'])) for slot in targets)
        except (KeyError, TypeError, ValueError) as exc:
            raise CorrectionHistoryError(
                f"Correction {self.operation['public_id']} has unreadable first-recorded date evidence.") from exc


def _object(alias: str, *columns: str) -> str:
    return 'json_object(' + ','.join(f"'{column}',{alias}.{column}" for column in columns) + ')'


_ROWS_SQL = f"""WITH op AS (SELECT * FROM correction_operations WHERE {{where}})
SELECT 'operation', {_object('op', 'operation_key', 'public_id', 'kind', 'description', 'inventory', 'decision_at',
                             'reason', 'attribution', 'disposition', 'anchor_event_id', 'incoming_before', 'assertion',
                             'carried_date', 'anchor_rowid', 'anchor_step')} FROM op
UNION ALL SELECT 'slot', {_object('slot', 'slot_key', 'role', 'ordinal', 'identity_state', 'memory_id',
                                  'instance_state', 'incarnation_id', 'preimage', 'entry_id', 'undo_entry_id',
                                  'route_evidence')}
    FROM op JOIN correction_participants slot ON slot.operation_key=op.operation_key
UNION ALL SELECT 'cancellation', {_object('undone', 'cancellation_key', 'commitment', 'decided_at', 'attribution',
                                          'anchor_rowid', 'anchor_step')}
    FROM op JOIN correction_cancellations undone ON undone.operation_key=op.operation_key
UNION ALL SELECT 'effect', {_object('effect', 'effect_id', 'ordinal')}
    FROM op JOIN correction_effects effect ON effect.operation_key=op.operation_key
UNION ALL SELECT 'compensation', {_object('effect', 'effect_id', 'ordinal')}
    FROM op JOIN correction_cancellations undone ON undone.operation_key=op.operation_key
    JOIN correction_effects effect ON effect.cancellation_key=undone.cancellation_key"""
_ENTRIES_SQL = f"""
UNION ALL SELECT 'entry', {_object('entry', 'event_id', 'rowid', 'event_type', 'record_id', 'created_at')}
    FROM events entry WHERE entry.event_id IN (
        SELECT slot.entry_id FROM op JOIN correction_participants slot ON slot.operation_key=op.operation_key
        UNION SELECT slot.undo_entry_id FROM op JOIN correction_participants slot ON slot.operation_key=op.operation_key
        UNION SELECT effect.effect_id FROM op JOIN correction_effects effect ON effect.operation_key=op.operation_key
        UNION SELECT effect.effect_id FROM op JOIN correction_cancellations undone
            ON undone.operation_key=op.operation_key JOIN correction_effects effect
            ON effect.cancellation_key=undone.cancellation_key
        UNION SELECT op.public_id FROM op WHERE op.kind='readopt'
        UNION SELECT op.anchor_event_id FROM op WHERE op.anchor_event_id IS NOT NULL)"""


def read_rows(conn, public_id: str, *, entries: bool = False) -> OperationRows | None:
    """Everything the rows hold about the operation with this public id, read in one statement; None when no row
    holds it. With ``entries``, the same statement also reads where the timeline holds each of its entries."""
    return _rows(conn, 'public_id = ?', public_id, entries=entries)


def read_rows_by_key(conn, operation_key: int, *, entries: bool = False) -> OperationRows | None:
    """Everything the rows hold about the operation with this internal key, which every operation has, as
    ``read_rows`` gives it; None when no row holds it."""
    return _rows(conn, 'operation_key = ?', operation_key, entries=entries)


def _rows(conn, where: str, value: Any, *, entries: bool = False) -> OperationRows | None:
    found = {'operation': [], 'slot': [], 'cancellation': [], 'effect': [], 'compensation': [], 'entry': []}
    for part, document in conn.execute(_ROWS_SQL.format(where=where) + (_ENTRIES_SQL if entries else ''), (value,)):
        found[part].append(json.loads(document))
    if not found['operation']:
        return None

    def owned(part: str) -> tuple[str, ...]:
        return tuple(item['effect_id'] for item in sorted(found[part], key=lambda item: item['ordinal']))

    return OperationRows(found['operation'][0], tuple(sorted(found['slot'], key=lambda slot: slot['slot_key'])),
                         found['cancellation'][0] if found['cancellation'] else None, owned('effect'),
                         owned('compensation'), {item['event_id']: item for item in found['entry']})


def carried_dates(conn, *, canceled=(), recompute=frozenset()):
    """An evaluator of the dates corrections carry onto their replacements, in this snapshot.

    Every correction stores the date it carries. One named in ``recompute`` is worked out again from the dates
    its targets captured, while it still holds that evidence; any other answers with its stored date, so the work
    never follows a history further than the corrections being recomputed.
    """
    return date_evaluator(lambda identity: _date_history(conn, identity, recompute), canceled=canceled)


def _date_history(conn, identity: str, recompute) -> DateHistory | None:
    """The date a correction has evidence for, independently of unrelated fields in its captured states."""
    rows = read_rows(conn, identity)
    if rows is None:
        return None
    if rows.cancellation is not None:
        return DateHistory(canceled=True)
    if identity in recompute and (bases := rows.date_bases()):
        return DateHistory(bases)
    instant = rows.operation['carried_date']
    return DateHistory(frozen_date=instant) if instant is not None else None


__all__ = ['OperationRows', 'RouteEvidence', 'carried_dates', 'read_rows', 'read_rows_by_key']
