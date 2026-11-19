"""Retained routes and exact-instance references in a correction's stored evidence.

Erasure rewrites the stored captures and routes. Its index and the dependency proof read those fields
through the same paths. A reopening saves fingerprints of the paths for comparison at undo.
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
from . import reference_fields as keys

# Both kinds use a retirement's field paths when identifying the replacement instance.
_CAPTURING_KINDS = frozenset({'superseded', 'canceled_correction'})


def entry_succession_instances(payload: Mapping[str, Any]) -> set[tuple[str, str]]:
    """Read exact instances from structured fields, including routes in captured and restored states."""
    metadata = payload.get(keys.METADATA) or {}
    if not isinstance(metadata, dict):
        return set()
    description = metadata.get(keys.DESCRIPTION) or {}
    fields = [(metadata, keys.ERASURE_SUCCESSION_KEY), (metadata.get(keys.CAPTURED_STATE), SUCCESSION_KEY),
              (metadata.get(keys.RESTORED_STATE), SUCCESSION_KEY),
              (description.get(keys.WINNER_BEFORE) if isinstance(description, dict) else None, SUCCESSION_KEY)]
    found = set()
    if payload.get(keys.EVENT_TYPE) == 'readopted':
        for prior in metadata.get(keys.PATH, ()):
            if not isinstance(prior, Mapping) or prior.get(keys.ERASED) is True:
                continue
            fields.append((prior, SUCCESSION_KEY))
            try:
                member = SuccessionEndpoint('successor', prior.get(keys.ID), prior.get(keys.INCARNATION_ID))
            except (TypeError, ValueError):
                continue
            found.add((member.target_id, member.target_incarnation_id))
    for parent, field in fields:
        found |= succession_instances(parent, field=field)
    if payload.get(keys.EVENT_TYPE) in _CAPTURING_KINDS and metadata.get(keys.WINNER_ID) is not None:
        try:
            endpoint = SuccessionEndpoint('successor', metadata[keys.WINNER_ID], metadata.get(keys.WINNER_INCARNATION_ID))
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
    if keys.CAPTURED_STATE in mapped:
        mapped[keys.CAPTURED_STATE] = transform(mapped[keys.CAPTURED_STATE])
    if isinstance(mapped.get(keys.DESCRIPTION), dict):
        description = dict(mapped[keys.DESCRIPTION])
        description[keys.WINNER_BEFORE] = transform(description.get(keys.WINNER_BEFORE))
        mapped[keys.DESCRIPTION] = description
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
