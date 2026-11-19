"""Event history shared by export and import.

An export includes events that describe the memory. Events that describe work
performed on a particular device stay there. File validation uses the same rule.
"""
from __future__ import annotations

from typing import Any

from daecore.transfer.contracts import TransferRefusal


def _native_local_event_types() -> frozenset[str]:
    """Legitimate source custody and classification events that stay local."""
    from daecore.memory.records.contracts import MemoryEventType

    return frozenset({
        MemoryEventType.HOLD_CREATED.value,
        MemoryEventType.HOLD_RELEASED.value,
        MemoryEventType.HOLD_REVALIDATION_FAILED.value,
        MemoryEventType.RESTAMPED.value,
        MemoryEventType.CLASSIFIED.value,
    })


def _owned_state_event_types() -> frozenset[str]:
    """Event types an owned record carries in an export file.

    Creation, correction, citation and deliberate assertions establish
    authored state. The importing device needs their history to preserve provenance
    and know what an undo may change. Carried assertions grant no local
    credit. Deliveries and classifier stamps stay local, as do custody holds;
    a held row refuses the whole read anyway.
    """
    from daecore.memory.records.contracts import ASSERTION_EVENT_TYPES, MemoryEventType

    return frozenset(event.value for event in ASSERTION_EVENT_TYPES) | frozenset({
        MemoryEventType.CREATED.value,
        MemoryEventType.SUPERSEDED.value,
        MemoryEventType.CANCELED_CORRECTION.value,
        MemoryEventType.CORRECTION_PARTICIPANT.value,
        MemoryEventType.CORRECTION_REVERTED.value,
        MemoryEventType.CITATIONS_CHANGED.value,
        MemoryEventType.ARRIVED.value,
    })


def owned_event_transfers(event: Any) -> bool:
    """Carry authored state; refuse an event with no explicit export policy."""
    from daecore.memory.records.contracts import MemoryEventType

    if event.event_type.value in _owned_state_event_types():
        return True
    if event.event_type.value in _native_local_event_types() | {
        MemoryEventType.RETURNED.value, MemoryEventType.TIER_MODE_CHANGED.value,
    }:
        return False
    raise TransferRefusal(
        'source_state_inconsistent',
        f'owned record {event.record_id} carries an event with no export policy ({event.event_type.value})',
        repair='daecore doctor -v',
    )


def require_local_native_event(event_type: str, record_id: str) -> None:
    """Refuse an event mirrored memory cannot earn; every event it does carry stays behind.

    A mirror earns no lifecycle credit, so a native record holding a delivery,
    reaffirmation, tier change, supersession, or correction event is a source
    the destination cannot interpret honestly. Those refuse rather than being
    silently reinterpreted as owned lifecycle history.
    """
    from daecore.memory.records.contracts import MemoryEventType

    if event_type in _native_local_event_types():
        return
    if event_type == MemoryEventType.CREATED.value:
        # Import and refresh both write CREATED. Under owned ownership each one
        # would be a qualifying anchor, so a record that merely re-synced often
        # would look freshly used. They are condensed into first/last seen
        # provenance and replaced by exactly one owned creation event.
        return
    raise TransferRefusal(
        'source_state_inconsistent',
        f'native record {record_id} carries an owned lifecycle event '
        f'({event_type}) that mirrored memory cannot earn',
        repair='daecore doctor -v',
    )


__all__ = ['owned_event_transfers', 'require_local_native_event']
