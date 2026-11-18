"""What correction history keeps when forgetting removes a memory, and the routes it records.

History entries outlive the memories they name. When a memory leaves, its identity is scrubbed from every entry
that names it, and this module replaces it with a typed fact: an erased replacement, a forgotten target, a route
that can no longer be followed. When a memory a retirement led to leaves while the retired one survives, the entry
that still closes the survivor records where its route now leads. Erasure, reference indexing and transfer
validation ask this module for these facts instead of naming the fields that hold them.
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from copy import deepcopy
from typing import Any

from ..succession import (
    SUCCESSION_KEY,
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
    succession_instances,
)

ERASURE_SUCCESSION_KEY = 'erasure_succession'
# The entries that capture a participant's state: a retired target's, and the replacement's in the description.
_CAPTURING_KINDS = frozenset({'superseded', 'canceled_correction'})
# The entries that name a correction's replacement or its description, and so keep typed facts once either leaves.
_OCCURRENCE_KINDS = frozenset({'superseded', 'canceled_correction', 'correction_reverted', 'reaffirmed'})


def annotate_erasure_succession(event, record) -> bool:
    """Record a surviving retired memory's route on the entry that still closes it; False when it closes no longer."""
    if (getattr(event.event_type, 'value', event.event_type) != 'superseded'
            or record.closed_by is None or record.succession is None
            or event.record_id != record.id or event.created_at != record.invalid_at
            or event.metadata.get('correction_id') != record.closed_by):
        return False
    event.metadata[ERASURE_SUCCESSION_KEY] = record.succession.to_dict()
    return True


def erasure_succession(metadata: Mapping[str, Any]) -> SuccessionEndpoint | None:
    """The route an entry records for its retired memory after erasure, when it records one."""
    value = metadata.get(ERASURE_SUCCESSION_KEY)
    return SuccessionEndpoint.from_dict(value) if value is not None else None


def entry_succession_instances(payload: Mapping[str, Any]) -> set[tuple[str, str]]:
    """Every exact memory instance a stored entry's routes and captured states name; written text is never parsed."""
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


def without_unavailable_route(payload: dict[str, Any]) -> dict[str, Any]:
    """An entry without a route that leads to no available memory, whose target therefore need not be present."""
    metadata = payload.get('metadata') or {}
    route = metadata.get(ERASURE_SUCCESSION_KEY)
    if isinstance(route, dict) and route.get('state') == 'unavailable':
        return {**payload, 'metadata': {key: value for key, value in metadata.items() if key != ERASURE_SUCCESSION_KEY}}
    return payload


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


def redact_erased_entry(kind: str, original: Any, rewritten: Any, erased: set[str], *,
                        excluded_instances: Collection[tuple[str, str]] = ()) -> Any:
    """What an entry keeps once ``erased`` memories leave, from the copy the shared scrub already rewrote.

    Each removed identity becomes a typed fact, and a route that led to a removed memory or instance becomes
    unavailable, so the entry never points at another memory instead.
    """
    if kind in _OCCURRENCE_KINDS:
        rewritten = _erased_occurrence_metadata(original, rewritten, erased, kind=kind,
                                                excluded_instances=excluded_instances)
    elif kind == 'readopted':
        rewritten = _erased_adoption_metadata(original, rewritten, erased, excluded_instances=excluded_instances)
    if isinstance(rewritten, dict):
        _redact_route(original, rewritten, erased, excluded_instances=excluded_instances)
    return rewritten


def _redact_route(
    original: Mapping[str, Any], rewritten: dict[str, Any], erased: set[str],
    *, field: str = ERASURE_SUCCESSION_KEY,
    excluded_instances: Collection[tuple[str, str]] = (),
) -> bool:
    """Redact an old route without rewriting that period to a later decision."""
    value = original.get(field)
    endpoint = SuccessionEndpoint.from_dict(value) if value is not None else None
    if endpoint is not None:
        rewritten[field], lost = redact_stored_route(value, endpoint.to_dict(), erased, excluded_instances)
        return lost
    return False


def _erased_adoption_metadata(original: dict, scrubbed: dict, erased: set[str], *, excluded_instances=()) -> dict:
    """Retain an adoption fact after erasure without restoring any removed id."""
    result = deepcopy(scrubbed)
    # The closed path shape contains only identity and retirement fields. Keep
    # erased positions, not their identities, so adjacent survivors never become
    # an invented direct edge when an intermediate adoption is also erased.
    result['path'] = []
    for prior in original['path']:
        if prior.get('id') in erased or (prior.get('id'), prior.get('incarnation_id')) in excluded_instances:
            result['path'].append({'erased': True})
        else:
            kept = deepcopy(prior)
            _redact_state_route(prior, kept, erased, excluded_instances=excluded_instances)
            result['path'].append(kept)
    return result


def _redact_state_route(before: dict, after: dict, erased: set[str], *, excluded_instances) -> bool:
    lost = _redact_route(before, after, erased, field=SUCCESSION_KEY, excluded_instances=excluded_instances)
    return _clear_successor(after, lost or before.get('superseded_by') in erased)


def _clear_successor(after, lost) -> bool:
    if lost:
        after['superseded_by'] = None
        return True
    return False


def redact_captured_state(before: Any, after: Any, erased: set[str], *, excluded_instances=()) -> Any:
    """Mark a captured state whose original successor was lost, after scrubbing its references."""
    if isinstance(before, dict) and isinstance(after, dict) and _redact_state_route(
            before, after, erased, excluded_instances=excluded_instances):
        _mark_lost_successor(after)
    return after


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


def _erased_occurrence_metadata(
    original: dict, rewritten: dict, erased: set[str], *, kind='superseded', excluded_instances=(),
) -> dict:
    """Keep typed absence facts after the shared reference scrubber removes IDs."""
    result = deepcopy(rewritten)
    if (original.get('winner_id') in erased
            or (original.get('winner_id'), original.get('winner_incarnation_id')) in excluded_instances):
        result.update(winner_id=None, winner_erased=True)
        if 'winner_incarnation_id' in original:
            result['winner_incarnation_id'] = None
    if original.get('operation_head_target') in erased:
        result.update(operation_head_target=None, operation_head_erased=True)
    if kind == 'reaffirmed':
        return result
    if kind == 'correction_reverted':
        if isinstance(original.get('state_after'), dict):
            _redact_state_route(original['state_after'], result['state_after'], erased,
                                excluded_instances=excluded_instances)
        if result.get('winner_erased'):
            result.pop('winner_after', None)
            if 'inverse_effect_ids' in result:
                result['inverse_effect_ids'] = []
        return result

    if not isinstance(original.get('snapshot'), dict):
        return result
    result['snapshot'] = redact_captured_state(original['snapshot'], result['snapshot'], erased,
                                              excluded_instances=excluded_instances)
    if 'operation' in result:
        operation, prior = result['operation'], original['operation']
        missing = len(set(prior['target_ids']) & erased)
        if missing:
            operation['forgotten_targets'] = prior.get('forgotten_targets', 0) + missing
        operation['winner_before'] = redact_captured_state(prior['winner_before'], operation['winner_before'],
                                                         erased, excluded_instances=excluded_instances)
        if isinstance(prior['incoming_before'], list):
            operation['incoming_before'] = [entry for entry in operation['incoming_before']
                                            if set(entry) == {'kind', 'identity', 'subject', 'signature'}]
        if result.get('winner_erased'):
            operation.update(winner_incarnation_id=None, winner_before=None, owned_event_ids=[])
            if operation['incoming_before'] is not None:
                operation['incoming_before'] = []
    return result


__all__ = ['ERASURE_SUCCESSION_KEY', 'annotate_erasure_succession', 'entry_succession_instances', 'erasure_succession',
           'map_captured_states', 'redact_captured_state', 'redact_erased_entry', 'redact_stored_route',
           'redact_stored_state', 'without_unavailable_route']
