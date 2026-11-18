"""Index memory references held in correction, undo and readoption rows.

Forgetting uses the reverse index to find every decision that names a memory, even when its timeline entry
is gone. Undo also needs to know which entry earlier work depended on. Reconstruct that entry's reference
fields from the decision rows so its dependency fingerprint still matches a previously sealed undo.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from daecore.memory.canonical.reference_cleanup import (
    indexed_reference_rows,
    structural_reference_signatures,
)
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import WinnerDisposition
from daecore.memory.records.correction_history.naming import (
    adoption_names,
    assertion_names,
    description_names,
    participant_names,
    retirement_names,
    route_names,
    undescribed_names,
    undo_names,
    unexplained_names,
)

from ._rows import replace_reference_index
from .correction_row_data import OperationRows, read_rows_by_key


@dataclass(frozen=True)
class Holder:
    """A decision's references attributed to one timeline entry, or to the decision alone.

    When an entry survives, its ID and memory ID identify it. The naming map uses the field paths that
    dependency fingerprints recognize. References without a surviving entry have neither ID.
    """

    operation_key: int
    correction_id: str | None
    entry_id: str | None
    memory_id: str | None
    naming: Mapping[str, Any]

    def reference_rows(self) -> set[tuple[str, str, str]]:
        """Each memory these names give, as ``(owner, memory id, exact instance or '')``."""
        return indexed_reference_rows(dict(self.naming), event=True)

    def signatures(self, memory_id: str) -> set[str]:
        """The fingerprints of this entry's fields that name ``memory_id``; names only the rows hold give none,
        since no entry carries them for other work to have relied on."""
        if self.entry_id is None:
            return set()
        return structural_reference_signatures(dict(self.naming), memory_id, event=True)


def _state(slot) -> Any:
    return json.loads(slot['preimage']) if slot['preimage'] is not None else None


def _recorded_route(slot) -> tuple[Any, str | None]:
    """The route stored for a target as it is stored, and where it came from. Finding what a decision
    names must not depend on the route reading as one; proving the decision does that."""
    stored = json.loads(slot['route_evidence']) if slot['route_evidence'] is not None else None
    if not isinstance(stored, dict):
        return None, None
    return stored.get('route'), stored.get('basis')


def named_by(rows: OperationRows) -> tuple[Holder, ...]:
    """Reconstruct the reference fields attributed to each surviving entry.

    A retirement entry identifies the target and replacement. The description and the replacement's
    assertion can also name participants. Undo entries identify the restored state and readoption
    entries identify the reviewed path. When an entry is gone, its remaining references
    belong to the decision alone. Erasure indexes the underlying facts directly in reference_rows().
    """
    row, slots, kept = rows.operation, rows.slots, rows.entries
    holders = []

    def held(entry_id, memory_id, naming) -> None:
        holders.append(Holder(row['operation_key'], row['public_id'], entry_id, memory_id, naming))

    if row['kind'] == 'readopt':
        path = [None if slot['memory_id'] is None else (slot['memory_id'], slot['incarnation_id'], _state(slot))
                for slot in sorted(slots, key=lambda slot: (slot['ordinal'] is None, slot['ordinal'] or 0))]
        on_timeline = row['public_id'] in kept
        first = path[0][0] if path and path[0] is not None else None
        held(row['public_id'] if on_timeline else None, first if on_timeline else None,
             adoption_names(row['reason'], path))
        return tuple(holders)
    anchor = row['anchor_event_id']
    winner = next((slot for slot in slots if slot['role'] == 'winner'), None)
    targets = sorted((slot for slot in slots if slot['role'] == 'target' and slot['ordinal'] is not None),
                     key=lambda slot: slot['ordinal'])
    described_on = next((slot['memory_id'] for slot in targets if anchor is not None and slot['entry_id'] == anchor),
                        None)
    replacement = ((winner['memory_id'], winner['incarnation_id'])
                   if winner is not None and winner['memory_id'] is not None else None)
    description = description_names(
        target_ids=[slot['memory_id'] for slot in targets if slot['memory_id'] is not None],
        replacement_before=_state(winner) if winner is not None else None,
        incoming=json.loads(row['incoming_before']) if row['incoming_before'] is not None else None)
    undo_reason = rows.cancellation['reason'] if rows.cancellation is not None else None
    described = False
    for slot in targets:
        route, basis = _recorded_route(slot)
        entry = kept.get(slot['entry_id']) if slot['entry_id'] is not None else None
        entry_basis = 'historical' if row['kind'] == 'unknown' else 'forgotten'
        carried = entry is not None and route is not None and basis == entry_basis
        if entry is not None and row['kind'] == 'unknown':
            held(slot['entry_id'], slot['memory_id'], unexplained_names(
                entry['event_type'], row['reason'], route if carried else None))
        elif entry is not None:
            describes = slot['entry_id'] == anchor
            described = described or describes
            held(slot['entry_id'], slot['memory_id'], retirement_names(
                entry['event_type'], row['reason'], target_id=slot['memory_id'], replacement=replacement,
                described_on=described_on, captured=_state(slot),
                recorded_route=route if carried else None, description=description if describes else None))
        elif slot['memory_id'] is not None:
            # A target the rows keep whose entry the timeline does not: its names are the rows' own.
            held(None, None, retirement_names(
                MemoryEventType.SUPERSEDED.value, None, target_id=slot['memory_id'], replacement=replacement,
                described_on=described_on, captured=_state(slot)))
        if route is not None and not carried:
            held(None, None, route_names(route))
        undo = kept.get(slot['undo_entry_id']) if slot['undo_entry_id'] is not None else None
        if undo is not None:
            held(slot['undo_entry_id'], slot['memory_id'], undo_names(
                undo['event_type'], undo_reason, target_id=slot['memory_id'],
                replacement_id=replacement[0] if replacement is not None else None, described_on=described_on,
                restored=_state(slot)))
    if replacement is not None:
        undo = kept.get(winner['undo_entry_id']) if winner['undo_entry_id'] is not None else None
        if undo is not None:
            # A reopened replacement went back to its captured state. One the correction reused kept whatever it had
            # since become, which its own record and any later decision name.
            reopened = row['disposition'] == WinnerDisposition.REOPENED_RETIRED.value
            held(winner['undo_entry_id'], replacement[0], undo_names(
                undo['event_type'], undo_reason, target_id=None, replacement_id=replacement[0], described_on=described_on,
                restored=_state(winner) if reopened else None))
        for effect in rows.effects:
            entry = kept.get(effect)
            if entry is not None and entry['event_type'] == MemoryEventType.REAFFIRMED.value:
                held(effect, replacement[0], assertion_names(described_on=described_on))
    if undo_reason and not any(slot['undo_entry_id'] in kept for slot in slots):
        held(None, None, {'reason': undo_reason})
    if not described:
        held(None, None, undescribed_names(row['reason'], replacement=replacement, description=description))
    return tuple(holders)


def reference_rows(rows: OperationRows) -> set[tuple[str, str, str]]:
    """Every memory the decision names, as ``(owner, memory id, exact instance or '')``: what an index of its
    names holds, so that forgetting a memory finds the decision."""
    # A dependency needs to know which entry names a memory. Erasure needs the stored facts themselves,
    # including captures that no entry can interpret. Neither a timeline lookup nor a valid decision is needed.
    op = rows.operation
    incoming = op.get('incoming_before')
    description = description_names(target_ids=(), replacement_before=None,
                                    incoming=json.loads(incoming) if incoming is not None else None)
    named = indexed_reference_rows(undescribed_names(op['reason'], replacement=None, description=description),
                                   event=True)
    if rows.cancellation is not None:
        named.update(indexed_reference_rows({'reason': rows.cancellation['reason']}, event=True))
    for slot in rows.slots:
        route = slot['route_evidence']
        instance = slot['incarnation_id'] if slot['role'] in ('winner', 'path') else None
        payload = participant_names(slot['memory_id'], instance, _state(slot),
                                    json.loads(route) if route is not None else None)
        named.update(indexed_reference_rows(payload, event=True))
    return named


def index_names(conn, operation_key: int) -> None:
    """Make the index hold, for the decision with this key, exactly the memories its rows name now; a decision
    the rows no longer hold keeps none.

    This is part of the write that changed the decision's rows: it runs on that write's connection, inside its
    transaction, once for every decision the write touched, so the rows and their index are saved together or
    not at all. The names are read before anything is removed.
    """
    rows = read_rows_by_key(conn, operation_key)
    replace_reference_index(conn, owner_kind='operation', owner_id=str(operation_key),
                            references=reference_rows(rows) if rows is not None else set())


__all__ = ['Holder', 'index_names', 'named_by', 'reference_rows']
