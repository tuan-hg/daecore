"""Retained routes and exact-instance references in a correction's stored evidence.

Erasure rewrites a decision's captured states and routes. The reference index also reads the same evidence as
participant and effect fields, preserving the identities and reference signatures that older undo decisions sealed.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ..succession import (
    SUCCESSION_KEY,
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
    succession_instances,
)

ERASURE_SUCCESSION_KEY = 'erasure_succession'
# Both kinds use a retirement's field paths when identifying the replacement instance.
_CAPTURING_KINDS = frozenset({'superseded', 'canceled_correction'})


def entry_succession_instances(payload: Mapping[str, Any]) -> set[tuple[str, str]]:
    """Read exact instances from structured fields, including a decision mapped to its sealed reference paths."""
    metadata = payload.get('metadata') or {}
    if not isinstance(metadata, dict):
        return set()
    operation = metadata.get('operation') or {}
    fields = [(metadata, ERASURE_SUCCESSION_KEY), (metadata.get('snapshot'), SUCCESSION_KEY),
              (metadata.get('state_after'), SUCCESSION_KEY),
              (operation.get('winner_before') if isinstance(operation, dict) else None, SUCCESSION_KEY)]
    found = set()
    if payload.get('event_type') == 'readopted':
        for prior in metadata.get('path', ()):
            if not isinstance(prior, Mapping) or prior.get('erased') is True:
                continue
            fields.append((prior, SUCCESSION_KEY))
            try:
                member = SuccessionEndpoint('successor', prior.get('id'), prior.get('incarnation_id'))
            except (TypeError, ValueError):
                continue
            found.add((member.target_id, member.target_incarnation_id))
    for parent, field in fields:
        found |= succession_instances(parent, field=field)
    if payload.get('event_type') in _CAPTURING_KINDS and metadata.get('winner_id') is not None:
        try:
            endpoint = SuccessionEndpoint('successor', metadata['winner_id'], metadata.get('winner_incarnation_id'))
        except (TypeError, ValueError):
            pass
        else:
            found.add((endpoint.target_id, endpoint.target_incarnation_id))
    return found


def map_captured_states(kind: str, metadata: Any, transform: Callable[[Any], Any]) -> Any:
    """``metadata`` with ``transform`` applied to each participant state the entry captured, as a copy.

    A retired target's entry captures the target's state, and the one describing the correction also the
    replacement's; any other entry is returned as it is.
    """
    if kind not in _CAPTURING_KINDS:
        return metadata
    mapped = dict(metadata)
    if 'snapshot' in mapped:
        mapped['snapshot'] = transform(mapped['snapshot'])
    if isinstance(mapped.get('operation'), dict):
        operation = dict(mapped['operation'])
        operation['winner_before'] = transform(operation.get('winner_before'))
        mapped['operation'] = operation
    return mapped


def _clear_successor(after, lost) -> bool:
    if lost:
        after['superseded_by'] = None
        return True
    return False


def _mark_lost_successor(after):
    after['erased_references'] = sorted(set(after.get('erased_references', [])) | {'superseded_by'})


def redact_stored_route(before: Any, after: Any, erased, excluded_instances):
    """Redact a route from raw storage without requiring the entire saved route to be valid."""
    if not isinstance(before, dict):
        return after, False
    identity = before.get('target_id')
    removed = isinstance(identity, str) and (
        identity in erased or not succession_instances({SUCCESSION_KEY: before}).isdisjoint(excluded_instances))
    return (UNAVAILABLE_SUCCESSION.to_dict(), True) if removed else (after, False)


def redact_stored_state(before: Any, after: Any, erased, excluded_instances, *, captured: bool) -> Any:
    """Keep typed absence on the scrubbed state, including when other fields are damaged."""
    if not isinstance(before, dict) or not isinstance(after, dict):
        return after
    previous = before.get(SUCCESSION_KEY)
    route, lost = redact_stored_route(previous, after.get(SUCCESSION_KEY), erased, excluded_instances)
    if lost:
        after[SUCCESSION_KEY] = route
    successor = before.get('superseded_by')
    if _clear_successor(after, lost or (isinstance(successor, str) and successor in erased)) and captured:
        missing = after.get('erased_references', [])
        if isinstance(missing, list) and all(isinstance(name, str) for name in missing):
            _mark_lost_successor(after)
    return after
