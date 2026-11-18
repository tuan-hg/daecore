"""That every entry a decision holds names, by its decision's rows, exactly what its stored payload names."""
from __future__ import annotations

from collections import Counter

from daecore.memory.canonical import correction_table_reads
from daecore.memory.canonical.correction_references import named_by, reference_rows
from daecore.memory.canonical.correction_row_data import read_rows
from daecore.memory.canonical.reference_cleanup import (
    indexed_reference_rows,
    structural_reference_signatures,
)
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.occurrences import WinnerDisposition


def names_agree(conn, events) -> Counter:
    """Assert it for every entry of a correction, undo or readoption and every owned assertion among ``events``:
    the same index rows and, for every memory, the same dependency fingerprints. Returns how many entries of each
    kind were compared.

    One difference is declared: an undo's entry on a replacement its correction reused also records what that
    replacement had since become, which the correction's rows do not hold. That state is left out of its payload
    before comparing, and counted.
    """
    held = correction_table_reads.held_entries(conn, [event.event_id for event in events])
    memories = {event.record_id for event in events}
    compared, decisions, named = Counter(), {}, {}
    for event in events:
        entry = held.get(event.event_id)
        if event.event_type is MemoryEventType.READOPTED:
            decision = event.event_id
        elif entry is not None and entry.correction_id is not None and (
                entry.role in ('retirement', 'undo')
                or entry.role == 'effect' and event.event_type is MemoryEventType.REAFFIRMED):
            decision = entry.correction_id
        else:
            continue
        if decision not in decisions:
            rows = read_rows(conn, decision, entries=True)
            decisions[decision] = (rows, {holder.entry_id: holder for holder in named_by(rows)})
        rows, holders = decisions[decision]
        payload = event.to_dict()
        if rows.operation['disposition'] == WinnerDisposition.REUSED_CURRENT.value and any(
                slot['role'] == 'winner' and slot['undo_entry_id'] == event.event_id for slot in rows.slots):
            payload['metadata'] = {key: value for key, value in payload['metadata'].items() if key != 'state_after'}
            compared['undo entries on a reused replacement, without the state they record'] += 1
        holder = holders[event.event_id]
        expected = indexed_reference_rows(payload, event=True)
        assert holder.reference_rows() == expected, (event.event_id, event.event_type.value)
        for memory in memories | {target for _owner, target, _instance in expected}:
            assert holder.signatures(memory) == structural_reference_signatures(payload, memory, event=True), (
                event.event_id, event.event_type.value, memory)
        named.setdefault(decision, set()).update(expected)
        compared[event.event_type.value] += 1
    # A decision's whole set of names holds every name its entries give; its rows alone may hold more.
    for decision, expected in named.items():
        assert expected <= reference_rows(decisions[decision][0]), decision
    return compared
