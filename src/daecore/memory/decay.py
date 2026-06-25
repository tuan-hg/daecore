"""Adaptive memory decay and forgetting."""
from __future__ import annotations

from datetime import datetime

from daecore.memory.policy import TERMINAL_STATES
from daecore.memory.schema import MemoryEventType, MemoryRecord, MemoryState, MemoryTier, utc_now

# Strength floor at which a record demotes to DECAYED (dormant but still
# retrievable + reactivatable). Decay never deletes — only `forget` does.
DEMOTE_THRESHOLDS = {
    MemoryTier.WORKING: 0.15,
    MemoryTier.SHORT: 0.18,
    MemoryTier.LONG: 0.05,
}


def current_strength(record: MemoryRecord, *, now: datetime | None = None) -> float:
    if record.state in TERMINAL_STATES:
        return 0.0
    now = now or utc_now()
    anchor = record.last_activated_at or record.created_at
    elapsed_hours = max(0.0, (now - anchor).total_seconds() / 3600.0)
    decay = 0.5 ** (elapsed_hours / max(1.0, record.base_half_life_hours))
    return max(0.0, min(1.0, record.strength * decay))


def apply_decay(store, *, now: datetime | None = None, apply: bool = False) -> dict:
    now = now or utc_now()
    if not apply:
        # Dry-run: advisory counts off a lockless snapshot — the in-memory
        # strength recompute is never persisted, so taking the write lock to
        # report would only serialise readers against writers for nothing.
        records = store.list_records(include_inactive=True)
        decayed = sum(
            1 for record in records
            if record.state not in TERMINAL_STATES
            and current_strength(record, now=now) < record.strength
        )
        return {'checked': len(records), 'decayed': decayed, 'expired': 0, 'applied': False}
    # Apply: hold the store lock across read → mutate → write so a concurrent
    # activation/reinforcement landing between the read and the write is not
    # clobbered. `update_many` re-reads under its own (reentrant) lock and
    # substitutes whole caller records; without a continuous hold it would
    # overwrite a record another writer just updated with this pass's stale,
    # decay-only copy. current_strength is cheap (no I/O), so the extended hold
    # on this periodic pass is bounded.
    with store._locked():
        records = store.list_records(include_inactive=True)
        changed: list[MemoryRecord] = []
        decayed = 0
        for record in records:
            if record.state in TERMINAL_STATES:
                continue
            previous_state = record.state
            strength = current_strength(record, now=now)
            if strength < record.strength:
                record.strength = strength
                record.updated_at = now
                decayed += 1
            # Indefinite retention: every tier demotes to DECAYED (still
            # retrievable + reactivatable) once strength falls below its floor.
            # Decay never moves a record to a terminal/deleted state — only the
            # `forget` command removes records. Raw native-import mirrors keep a
            # separate privacy TTL (native-sync hard-prune), not this path.
            if strength < DEMOTE_THRESHOLDS[record.tier]:
                record.state = MemoryState.DECAYED
            if record.state != previous_state:
                record.metadata['last_decay_transition'] = {
                    'from': previous_state.value,
                    'to': record.state.value,
                }
            changed.append(record)
        if changed:
            store.update_many(changed)
            for record in changed:
                transition = record.metadata.get('last_decay_transition') or {}
                store.append_event_type(
                    record.id,
                    MemoryEventType.DECAYED,
                    created_at=record.updated_at,
                    reason='adaptive decay applied',
                    metadata={'transition': transition} if transition else {},
                )
    return {
        'checked': len(records),
        'decayed': decayed,
        'expired': 0,  # decay no longer expires; retained for return-shape compat
        'applied': True,
    }
