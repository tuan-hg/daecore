"""Recover the earlier writer's retained event fields for comparison with converted decisions."""
from collections.abc import Collection, Mapping
from copy import deepcopy
from typing import Any

from daecore.memory.records.correction_history.erasure import (
    ERASURE_SUCCESSION_KEY,
    redact_stored_route,
)
from daecore.memory.records.succession import SUCCESSION_KEY, SuccessionEndpoint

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


def redact_erased_entry(kind: str, original: Any, rewritten: Any, erased: set[str], *,
                        excluded_instances: Collection[tuple[str, str]] = ()) -> Any:
    """What an entry keeps once ``erased`` memories leave, from the copy the shared scrub already rewrote.

    Each removed identity becomes a typed fact, and a route that led to a removed memory or instance becomes
    unavailable, so the entry never points at another memory instead.
    """
    if kind in _OCCURRENCE_KINDS:
        rewritten = _erased_occurrence_metadata(original, rewritten, erased, kind=kind,
                                                excluded_instances=excluded_instances)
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


def _redact_state_route(before: dict, after: dict, erased: set[str], *, excluded_instances) -> bool:
    lost = _redact_route(before, after, erased, field=SUCCESSION_KEY, excluded_instances=excluded_instances)
    return _clear_successor(after, lost or before.get('superseded_by') in erased)


def redact_captured_state(before: Any, after: Any, erased: set[str], *, excluded_instances=()) -> Any:
    """Mark a captured state whose original successor was lost, after scrubbing its references."""
    if isinstance(before, dict) and isinstance(after, dict) and _redact_state_route(
            before, after, erased, excluded_instances=excluded_instances):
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


def _clear_successor(after, lost) -> bool:
    if lost:
        after['superseded_by'] = None
        return True
    return False


def _mark_lost_successor(after):
    after['erased_references'] = sorted(set(after.get('erased_references', [])) | {'superseded_by'})
