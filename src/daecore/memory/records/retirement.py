"""The one writer of a memory's retirement state.

A memory's retirement state is four fields: when it stopped being current
(``invalid_at``), the correction that closed it (``closed_by``), the memory that
replaced it (``superseded_by``) and where its surviving route leads
(``succession``). Corrections, undo, readoption, erasure and repair change them only
through the transitions here, so each rule has one home.

Stored preimages inside correction history are that history's own evidence and
are not live state; they keep their owners.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from daecore.memory.records.schema import parse_time
from daecore.memory.records.succession import (
    SUCCESSION_KEY,
    TERMINAL_SUCCESSION,
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
    succession_instances,
)

RETIREMENT_FIELDS = ('invalid_at', 'closed_by', 'superseded_by', 'succession')


def close(record: Any, *, at: datetime, correction_id: str | None, winner: Any | None) -> None:
    """Retire ``record`` by a correction: replaced by the exact ``winner`` instance, or retired outright."""
    record.invalid_at = at
    record.closed_by = correction_id
    record.superseded_by = winner.id if winner is not None else None
    record.succession = (SuccessionEndpoint('successor', winner.id, winner.incarnation_id)
                         if winner is not None else TERMINAL_SUCCESSION)
    record.updated_at = at


def reopen(record: Any) -> None:
    """Make ``record`` current again: no end, closing correction, replacement or route."""
    record.invalid_at = None
    record.closed_by = None
    record.superseded_by = None
    record.succession = None


def activate(record: Any, *, at: datetime) -> None:
    """Publish a staged replacement in the commit that retires its targets."""
    reopen(record)
    record.pending_winner_for = None
    record.updated_at = at


def route_to(record: Any, successor: Any) -> None:
    """Point a still-retired ``record`` at the exact ``successor`` instance that now stands in for it."""
    set_surviving_route(record, SuccessionEndpoint('successor', successor.id, successor.incarnation_id))


def set_surviving_route(record: Any, route: SuccessionEndpoint) -> None:
    """Change where a retired memory leads while preserving what closed its validity period."""
    record.superseded_by = route.target_id
    record.succession = route


def restore(record: Any, snapshot: Mapping[str, Any], *, now: datetime) -> None:
    """Restore the retirement state established by a correction or its history for ``record``."""
    record.superseded_by = snapshot.get('superseded_by')
    record.succession = (SuccessionEndpoint.from_dict(snapshot[SUCCESSION_KEY])
                         if snapshot[SUCCESSION_KEY] is not None else None)
    record.invalid_at = parse_time(snapshot['invalid_at']) if snapshot.get('invalid_at') else None
    record.closed_by = snapshot['closed_by']
    record.updated_at = max(record.updated_at, now)


@dataclass(frozen=True, slots=True)
class ErasureChange:
    """What forgetting other memories changes in one memory's retirement state.

    ``unpublished`` closes a staged replacement whose target was erased as a
    zero-length revision that never becomes current. ``route`` is the new
    surviving route when the memory's replacement was erased.
    """

    unpublished: bool
    route: SuccessionEndpoint | None


def erasure_change(
    *, owner_id: Any, superseded_by: Any, succession: SuccessionEndpoint | None, pending_winner_for: Any,
    erased: Collection[str], successions: Mapping[tuple[str, str], SuccessionEndpoint] | None,
    excluded_instances: Collection[tuple[str, str]],
) -> ErasureChange | None:
    """The change erasing ``erased`` makes to one memory, or None when it makes none.

    The interval a correction closed stays closed: ``invalid_at`` records when
    this revision stopped being current, which remains true whether or not the
    memory that replaced it still exists. A proved surviving route replaces an
    erased replacement; without one, the route becomes unavailable.
    """
    unpublished = isinstance(pending_winner_for, str) and pending_winner_for in erased
    route = None
    instance = (succession.target_id, succession.target_incarnation_id) if succession is not None else None
    if instance in excluded_instances or isinstance(superseded_by, str) and superseded_by in erased:
        route = (successions or {}).get(instance, UNAVAILABLE_SUCCESSION)
        if route.target_id == owner_id or route.target_id in erased:
            route = UNAVAILABLE_SUCCESSION
    if not unpublished and route is None:
        return None
    return ErasureChange(unpublished, route)


def apply_erasure_change(record: Any, change: ErasureChange) -> None:
    """Apply ``change`` to a decoded record."""
    if change.route is not None:
        set_surviving_route(record, change.route)
    if change.unpublished:
        # An unpublished replacement never becomes current, whatever else it claims.
        record.pending_winner_for = None
        record.invalid_at = record.created_at
        record.succession = UNAVAILABLE_SUCCESSION


def apply_erasure_change_to_payload(payload: dict[str, Any], change: ErasureChange, *, created_at: Any) -> None:
    """Apply ``change`` to a stored payload that does not decode as a record."""
    if change.route is not None:
        payload['superseded_by'] = change.route.target_id
        payload[SUCCESSION_KEY] = change.route.to_dict()
    if change.unpublished:
        payload['pending_winner_for'] = None
        payload['invalid_at'] = created_at
        payload[SUCCESSION_KEY] = UNAVAILABLE_SUCCESSION.to_dict()


HELD_COLUMNS = ('superseded_by', 'pending_winner_for', 'invalid_at', 'route_state', 'route_incarnation_id')


def held_staging_target(payload: Mapping[str, Any], column: Any, erased: Collection[str]) -> str | None:
    """The erased memory a held record was staged to replace, named by its payload or its stored column."""
    target = payload.get('pending_winner_for')
    if isinstance(target, str) and target in erased:
        return target
    return column if column in erased else None


def held_erasure_columns(
    payload: Mapping[str, Any], rewritten: dict[str, Any], *, columns: Mapping[str, Any], created_at: Any,
    erased: Collection[str], excluded_instances: Collection[tuple[str, str]], staging_erased: bool,
) -> tuple:
    """The retirement columns a held record keeps after erasure, in ``HELD_COLUMNS`` order.

    Start from the stored columns because the held document can contain unrelated
    malformed fields. If the route names an erased memory or an excluded instance,
    mark it unavailable in the columns and in the document used to index references.
    If the staging target was erased, close the unpublished record at its creation.
    """
    state = [columns[key] for key in HELD_COLUMNS]
    if columns['superseded_by'] in erased or any(
            instance in excluded_instances for instance in succession_instances(payload)):
        state[0] = None
        state[3:] = ['unavailable', None]
        rewritten['superseded_by'] = None
        rewritten[SUCCESSION_KEY] = UNAVAILABLE_SUCCESSION.to_dict()
    if staging_erased:
        state[:] = [None, None, created_at, 'unavailable', None]
    return tuple(state)


__all__ = [
    'HELD_COLUMNS',
    'RETIREMENT_FIELDS',
    'ErasureChange',
    'activate',
    'apply_erasure_change',
    'apply_erasure_change_to_payload',
    'close',
    'erasure_change',
    'held_erasure_columns',
    'held_staging_target',
    'reopen',
    'restore',
    'route_to',
    'set_surviving_route',
]
