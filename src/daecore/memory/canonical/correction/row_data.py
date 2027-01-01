"""Read the physical rows of a correction without requiring its history to be valid."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
from daecore.memory.records.correction_history.dates import DateHistory, date_evaluator
from daecore.memory.records.correction_history.operations import DateBasis
from daecore.memory.records.succession import SUCCESSION_KEY, SuccessionEndpoint


@dataclass(frozen=True, slots=True)
class RouteEvidence:
    """Recorded routes retain the replacement instance. Forgotten routes survive erasure or rerouting."""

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
    """An operation, its ordered slots and effects, its undo and any requested timeline entries."""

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
        """First-recorded dates survive partial erasure if the replacement and all targets are named."""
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
SELECT op.operation_key, 'operation', {_object('op', 'operation_key', 'public_id', 'kind', 'description', 'inventory', 'decision_at',
                             'reason', 'attribution', 'disposition', 'anchor_event_id', 'incoming_before', 'assertion',
                             'carried_date', 'anchor_rowid', 'anchor_step')} FROM op
UNION ALL SELECT op.operation_key, 'slot', {_object('slot', 'slot_key', 'role', 'ordinal', 'identity_state', 'memory_id',
                                  'instance_state', 'incarnation_id', 'preimage', 'entry_id', 'undo_entry_id',
                                  'route_evidence')}
    FROM op JOIN correction_participants slot ON slot.operation_key=op.operation_key
UNION ALL SELECT op.operation_key, 'cancellation', {_object('undone', 'cancellation_key', 'commitment', 'decided_at', 'attribution',
                                          'anchor_rowid', 'anchor_step')}
    FROM op JOIN correction_cancellations undone ON undone.operation_key=op.operation_key
UNION ALL SELECT op.operation_key, 'effect', {_object('effect', 'effect_id', 'ordinal')}
    FROM op JOIN correction_effects effect ON effect.operation_key=op.operation_key
UNION ALL SELECT op.operation_key, 'compensation', {_object('effect', 'effect_id', 'ordinal')}
    FROM op JOIN correction_cancellations undone ON undone.operation_key=op.operation_key
    JOIN correction_effects effect ON effect.cancellation_key=undone.cancellation_key"""
_ENTRIES_SQL = f"""
UNION ALL SELECT links.operation_key, 'entry', {_object('entry', 'event_id', 'rowid', 'event_type', 'record_id', 'created_at')}
    FROM (
        SELECT op.operation_key, slot.entry_id AS event_id FROM op JOIN correction_participants slot ON slot.operation_key=op.operation_key
        UNION SELECT op.operation_key, slot.undo_entry_id FROM op JOIN correction_participants slot ON slot.operation_key=op.operation_key
        UNION SELECT op.operation_key, effect.effect_id FROM op JOIN correction_effects effect ON effect.operation_key=op.operation_key
        UNION SELECT op.operation_key, effect.effect_id FROM op JOIN correction_cancellations undone
            ON undone.operation_key=op.operation_key JOIN correction_effects effect
            ON effect.cancellation_key=undone.cancellation_key
        UNION SELECT op.operation_key, op.public_id FROM op WHERE op.kind='readopt'
        UNION SELECT op.operation_key, op.anchor_event_id FROM op WHERE op.anchor_event_id IS NOT NULL) AS links
    JOIN events entry ON entry.event_id=links.event_id"""


def read_rows(conn, public_id: str, *, entries: bool = False) -> OperationRows | None:
    """Read an operation and optionally its timeline in one statement."""
    return next(_operations(conn, 'public_id = ?', public_id, entries), None)


def read_rows_by_key(conn, operation_key: int, *, entries: bool = False) -> OperationRows | None:
    """Read by internal key, including operations that have lost their public id."""
    return next(_operations(conn, 'operation_key = ?', operation_key, entries), None)


def all_operations(conn, *, entries: bool):
    """Read in key order without retaining a whole store of captures and timeline entries."""
    keys = conn.execute('SELECT operation_key FROM correction_operations ORDER BY operation_key')
    while batch := keys.fetchmany(64):
        selection = json.dumps([key for (key,) in batch])
        yield from _operations(conn, 'operation_key IN (SELECT value FROM json_each(?))', selection, entries)


def _operations(conn, where, value, entries):
    sql = _ROWS_SQL.format(where=where) + (_ENTRIES_SQL if entries else '')
    groups = {}
    for key, part, document in conn.execute(sql, (value,)):
        if key not in groups:
            groups[key] = {kind: [] for kind in ('operation', 'slot', 'cancellation', 'effect', 'compensation', 'entry')}
        groups[key][part].append(json.loads(document))
    for key in sorted(groups):
        yield _assemble(groups.pop(key))


def _assemble(found) -> OperationRows:
    def owned(part: str) -> tuple[str, ...]:
        return tuple(item['effect_id'] for item in sorted(found[part], key=lambda item: item['ordinal']))

    return OperationRows(found['operation'][0], tuple(sorted(found['slot'], key=lambda slot: slot['slot_key'])),
                         found['cancellation'][0] if found['cancellation'] else None, owned('effect'),
                         owned('compensation'), {item['event_id']: item for item in found['entry']})


def carried_dates(conn, *, canceled=(), recompute=frozenset()):
    """Recompute selected corrections and use stored dates for earlier dependencies."""
    return date_evaluator(lambda identity: _date_history(conn, identity, recompute), canceled=canceled)


def _date_history(conn, identity: str, recompute) -> DateHistory | None:
    """The date a correction has evidence for, independently of unrelated fields in its captured states."""
    rows = read_rows(conn, identity)
    if rows is None:
        return None
    return date_history(rows, recompute=identity in recompute)


def date_history(rows: OperationRows, *, recompute: bool) -> DateHistory | None:
    if rows.cancellation is not None:
        return DateHistory(canceled=True)
    if recompute and (bases := rows.date_bases()):
        return DateHistory(bases)
    instant = rows.operation['carried_date']
    return DateHistory(frozen_date=instant) if instant is not None else None


__all__ = ['OperationRows', 'RouteEvidence', 'all_operations', 'carried_dates', 'date_history', 'read_rows', 'read_rows_by_key']
