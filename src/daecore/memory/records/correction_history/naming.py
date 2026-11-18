"""The fields under which the entries of a correction, undo or readoption name memories.

Each function gives, for one entry, only its naming fields, under the field names its stored entry carries them
in, as a mapping shaped like the entry: its kind, its reason and those fields. A decision's stored facts are passed
in; nothing here reads an entry. The mappings exist to be handed to the owner of reference rules, so the memories
a decision names are found, and fingerprinted, exactly as its entries' names always were.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..contracts import MemoryEventType
from ..retirement import RETIREMENT_FIELDS
from .erasure import ERASURE_SUCCESSION_KEY

_RETIRED = MemoryEventType.SUPERSEDED.value


def _named(kind: str, reason: str | None, fields: Mapping[str, Any]) -> dict[str, Any]:
    return {'event_type': kind, 'reason': reason, 'metadata': dict(fields)}


def _replacement(replacement: tuple[str, str | None] | None) -> dict[str, Any]:
    if replacement is None:
        return {}
    return {'winner_id': replacement[0], 'winner_incarnation_id': replacement[1]}


def description_names(*, target_ids: Sequence[str], replacement_before: Any, incoming: Any) -> dict[str, Any]:
    """What a correction's description names: every target, and whatever the replacement's captured state and the
    incoming evidence name."""
    return {'target_ids': list(target_ids), 'winner_before': replacement_before, 'incoming_before': incoming}


def retirement_names(kind: str, reason: str | None, *, target_id: str, replacement: tuple[str, str | None] | None,
                     described_on: str | None, captured: Any, recorded_route: Any = None,
                     description: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """A retired target's entry: the target, the replacement (with its instance when known), the memory holding
    the description, the target's captured state, the route forgetting recorded for it, and, on the describing
    entry, the description. A route is passed as stored, whether or not it reads as a route."""
    fields = {'target_id': target_id, **_replacement(replacement), 'operation_head_target': described_on,
              'snapshot': captured}
    if recorded_route is not None:
        fields[ERASURE_SUCCESSION_KEY] = recorded_route
    if description is not None:
        fields['operation'] = dict(description)
    return _named(kind, reason, fields)


def unexplained_names(kind: str, reason: str | None, recorded_route: Any = None) -> dict[str, Any]:
    """An old retirement notice names memories through its reason and any route the notice carried."""
    fields = {ERASURE_SUCCESSION_KEY: recorded_route} if recorded_route is not None else {}
    return _named(kind, reason, fields)


def route_names(route: Any) -> dict[str, Any]:
    """A route recorded for a retired memory that no entry carries, as stored."""
    return _named(_RETIRED, None, {ERASURE_SUCCESSION_KEY: route})


def participant_names(memory_id: str | None, incarnation_id: str | None, captured: Any,
                      route_evidence: Any) -> dict[str, Any]:
    """Structural names from one stored slot, even when the slot cannot be interpreted as a participant."""
    named = _replacement((memory_id, incarnation_id)) if memory_id is not None else {}
    fields = {**named, 'snapshot': captured}
    if isinstance(route_evidence, dict):
        fields[ERASURE_SUCCESSION_KEY] = route_evidence.get('route')
    payload = _named(_RETIRED, None, fields)
    if route_evidence is not None:
        # Unrecognized fields can still name a memory even if the route itself cannot be read.
        payload['route_evidence'] = route_evidence
    return payload


def undescribed_names(reason: str | None, *, replacement: tuple[str, str | None] | None,
                      description: Mapping[str, Any]) -> dict[str, Any]:
    """What a decision names when no kept entry describes it: its replacement and its description."""
    return _named(_RETIRED, reason, {**_replacement(replacement), 'operation': dict(description)})


def undo_names(kind: str, reason: str | None, *, target_id: str | None, replacement_id: str | None, described_on: str | None,
               restored: Any) -> dict[str, Any]:
    """An undo's entry: the restored target (None on the replacement's own entry), the replacement, the memory
    holding the description, and the retirement state the undo restored, taken from a captured state."""
    state = {key: restored.get(key) for key in RETIREMENT_FIELDS} if isinstance(restored, dict) else None
    fields = {'winner_id': replacement_id, 'operation_head_target': described_on, 'state_after': state}
    if target_id is not None:
        fields['target_id'] = target_id
    return _named(kind, reason, fields)


def assertion_names(*, described_on: str | None) -> dict[str, Any]:
    """An assertion a correction owns on its replacement names the memory holding the description."""
    return _named(MemoryEventType.REAFFIRMED.value, None, {'operation_head_target': described_on})


def adoption_names(reason: str | None, path: Sequence[tuple[str, str | None, Any] | None]) -> dict[str, Any]:
    """A readoption's entry: each memory on its reviewed path with its instance and captured state; None for a
    place whose memory was forgotten."""
    return _named(MemoryEventType.READOPTED.value, reason, {'path': [
        {'erased': True} if member is None
        else {'id': member[0], 'incarnation_id': member[1], **(member[2] if isinstance(member[2], dict) else {})}
        for member in path]})


__all__ = ['adoption_names', 'assertion_names', 'description_names', 'participant_names', 'retirement_names',
           'route_names',
           'undescribed_names', 'undo_names', 'unexplained_names']
