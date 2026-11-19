"""The fields through which a stored correction, undo or readoption names memories.

A reopening saves dependency evidence that hashes structural references with their field paths. Undo
computes those hashes again. Once launched, these paths must stay stable across writes and devices.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..contracts import MemoryEventType
from ..retirement import RETIREMENT_FIELDS
from . import reference_fields as keys

_RETIRED = MemoryEventType.SUPERSEDED.value


def _named(kind: str, reason: str | None, fields: Mapping[str, Any]) -> dict[str, Any]:
    return {keys.EVENT_TYPE: kind, keys.REASON: reason, keys.METADATA: dict(fields)}


def _replacement(replacement: tuple[str, str | None] | None) -> dict[str, Any]:
    if replacement is None:
        return {}
    return {keys.WINNER_ID: replacement[0], keys.WINNER_INCARNATION_ID: replacement[1]}


def description_names(*, target_ids: Sequence[str], replacement_before: Any, incoming: Any) -> dict[str, Any]:
    """What a correction's description names: every target, and whatever the replacement's captured state and the
    incoming evidence name."""
    return {keys.TARGET_IDS: list(target_ids), keys.WINNER_BEFORE: replacement_before, keys.INCOMING_BEFORE: incoming}


def retirement_names(kind: str, reason: str | None, *, target_id: str, replacement: tuple[str, str | None] | None,
                     described_on: str | None, captured: Any, recorded_route: Any = None,
                     description: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """A retired target's entry: the target, the replacement (with its instance when known), the memory holding
    the description, the target's captured state, the route forgetting recorded for it, and, on the describing
    entry, the description. A route is passed as stored, whether or not it reads as a route."""
    fields = {keys.TARGET_ID: target_id, **_replacement(replacement), keys.RECORDED_ON: described_on,
              keys.CAPTURED_STATE: captured}
    if recorded_route is not None:
        fields[keys.ERASURE_SUCCESSION_KEY] = recorded_route
    if description is not None:
        fields[keys.DESCRIPTION] = dict(description)
    return _named(kind, reason, fields)


def unexplained_names(kind: str, reason: str | None) -> dict[str, Any]:
    """A retirement notice with no described operation names memories through its reason."""
    return _named(kind, reason, {})


def route_names(route: Any) -> dict[str, Any]:
    """A route recorded for a retired memory that no entry carries, as stored."""
    return _named(_RETIRED, None, {keys.ERASURE_SUCCESSION_KEY: route})


def participant_names(memory_id: str | None, incarnation_id: str | None, captured: Any,
                      route_evidence: Any) -> dict[str, Any]:
    """Structural names from one stored slot, even when the slot cannot be interpreted as a participant."""
    named = _replacement((memory_id, incarnation_id)) if memory_id is not None else {}
    fields = {**named, keys.CAPTURED_STATE: captured}
    if isinstance(route_evidence, dict):
        fields[keys.ERASURE_SUCCESSION_KEY] = route_evidence.get('route')
    payload = _named(_RETIRED, None, fields)
    if route_evidence is not None:
        # Unrecognized fields can still name a memory even if the route itself cannot be read.
        payload[keys.ROUTE_EVIDENCE] = route_evidence
    return payload


def undescribed_names(reason: str | None, *, replacement: tuple[str, str | None] | None,
                      description: Mapping[str, Any]) -> dict[str, Any]:
    """What a decision names when no kept entry describes it: its replacement and its description."""
    return _named(_RETIRED, reason, {**_replacement(replacement), keys.DESCRIPTION: dict(description)})


def undo_names(kind: str, *, target_id: str | None, replacement_id: str | None, described_on: str | None,
               restored: Any) -> dict[str, Any]:
    """An undo's entry: the restored target (None on the replacement's own entry), the replacement, the memory
    holding the description, and the retirement state the undo restored, taken from a captured state."""
    state = {key: restored.get(key) for key in RETIREMENT_FIELDS} if isinstance(restored, dict) else None
    fields = {keys.WINNER_ID: replacement_id, keys.RECORDED_ON: described_on, keys.RESTORED_STATE: state}
    if target_id is not None:
        fields[keys.TARGET_ID] = target_id
    return _named(kind, None, fields)


def assertion_names(*, described_on: str | None) -> dict[str, Any]:
    """An assertion a correction owns on its replacement names the memory holding the description."""
    return _named(MemoryEventType.REAFFIRMED.value, None, {keys.RECORDED_ON: described_on})


def adoption_names(reason: str | None, path: Sequence[tuple[str, str | None, Any] | None]) -> dict[str, Any]:
    """A readoption's entry: each memory on its reviewed path with its instance and captured state; None for a
    place whose memory was forgotten."""
    return _named(MemoryEventType.READOPTED.value, reason, {keys.PATH: [
        {keys.ERASED: True} if member is None
        else {keys.ID: member[0], keys.INCARNATION_ID: member[1], **(member[2] if isinstance(member[2], dict) else {})}
        for member in path]})


__all__ = ['adoption_names', 'assertion_names', 'description_names', 'participant_names', 'retirement_names',
           'route_names',
           'undescribed_names', 'undo_names', 'unexplained_names']
