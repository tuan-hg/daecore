"""Surviving replacement routes, distinct from the correction that closed a memory.

Erasure may remove an intermediate record without reopening its predecessors.
An endpoint either identifies one exact surviving instance, proves a terminal
end, or explicitly says that the route cannot be established.
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from daecore.digests import is_sha256
from daecore.evidence_identity import EvidenceKind, require_canonical_kind

SUCCESSION_KEY = 'succession'


@dataclass(frozen=True, slots=True)
class SuccessionEndpoint:
    state: str
    target_id: str | None = None
    target_incarnation_id: str | None = None

    def __post_init__(self) -> None:
        if self.state not in {'successor', 'terminal', 'unavailable'}:
            raise ValueError('unknown surviving succession state')
        if self.state == 'successor' or self.state == 'unavailable' and self.target_id is not None:
            require_canonical_kind(self.target_id, EvidenceKind.MEMORY, operation='surviving successor')
            if not is_sha256(self.target_incarnation_id):
                raise ValueError('a surviving successor needs its exact saved instance')
        elif self.target_id is not None or self.target_incarnation_id is not None:
            raise ValueError('a non-successor endpoint cannot retain a target')

    def to_dict(self) -> dict[str, str]:
        if self.target_id is not None:
            return {'state': self.state, 'target_id': self.target_id,
                    'target_incarnation_id': self.target_incarnation_id}
        return {'state': self.state}

    def as_proof(self) -> SuccessionEndpoint:
        """Keep a known saved-instance relation separately from body availability."""
        return (SuccessionEndpoint('successor', self.target_id, self.target_incarnation_id)
                if self.state == 'unavailable' and self.target_id is not None else self)

    @classmethod
    def from_dict(cls, value: object) -> SuccessionEndpoint:
        if not isinstance(value, dict):
            raise ValueError('surviving succession must be an object')
        required = ({'state', 'target_id', 'target_incarnation_id'}
                    if value.get('state') == 'successor' or value.get('target_id') is not None else {'state'})
        if set(value) != required:
            raise ValueError('surviving succession has incomplete or unknown fields')
        return cls(value['state'], value.get('target_id'), value.get('target_incarnation_id'))


TERMINAL_SUCCESSION = SuccessionEndpoint('terminal')
UNAVAILABLE_SUCCESSION = SuccessionEndpoint('unavailable')


def successor_matches(record, candidate) -> bool:
    """A content ID alone cannot identify the saved instance a route follows."""
    route = record.succession
    return bool(route is not None and route.target_id is not None and candidate is not None
                and candidate.is_owned
                and candidate.id == route.target_id and candidate.incarnation_id == route.target_incarnation_id)


@dataclass(frozen=True, slots=True)
class SuccessionNode:
    """Body-free graph state retained during erasure and transfer preparation."""

    id: str
    incarnation_id: str
    is_owned: bool
    pending_winner_for: str | None
    superseded_by: str | None
    succession: SuccessionEndpoint | None
    closed_by: str | None
    invalid_at: datetime | None

    @classmethod
    def from_record(cls, record) -> SuccessionNode:
        return cls(record.id, record.incarnation_id, record.is_owned, record.pending_winner_for,
                   record.superseded_by, record.succession, record.closed_by, record.invalid_at)


def succession_instances(payload: Any, *, field: str = SUCCESSION_KEY) -> set[tuple[str, str]]:
    """The exact saved instance the route in ``payload[field]`` names, if it names one; bodies are never parsed."""
    if not isinstance(payload, Mapping) or payload.get(field) is None:
        return set()
    try:
        endpoint = SuccessionEndpoint.from_dict(payload[field])
    except (TypeError, ValueError):
        # Malformed held payloads still contribute their ordinary ID refs.
        return set()
    return {(endpoint.target_id, endpoint.target_incarnation_id)} if endpoint.target_id is not None else set()


def clear_succession_fields(payload: dict[str, Any]) -> None:
    """Remove one effective relationship and its binding from a copied proof view."""
    payload['superseded_by'] = None
    payload[SUCCESSION_KEY] = None


def prepare_surviving_successors(
    targets: Mapping[str, str],
    read_record: Callable[[str], Any | None],
    *,
    retained: Mapping[str, SuccessionEndpoint] | None = None,
) -> dict[str, SuccessionEndpoint]:
    """Resolve erased runs against one pre-deletion view in linear work.

    Only matching target instances are traversed. A retained proof can identify
    an unavailable survivor after recovery; an absent record alone cannot prove
    a terminal end. Each erased record is resolved once, including merge paths.
    The caller supplies validated records and preserves the view while applying.
    """
    known = retained or {}
    result: dict[str, SuccessionEndpoint] = {}
    records: dict[str, SuccessionNode | None] = {}

    def read(identity):
        if identity not in records:
            record = read_record(identity)
            records[identity] = SuccessionNode.from_record(record) if record is not None else None
        return records[identity]

    for start in targets:
        if start in result:
            continue
        path: list[str] = []
        seen: set[str] = set()
        current = start
        while True:
            if current in result:
                endpoint = result[current]
                break
            if current in seen:
                endpoint = UNAVAILABLE_SUCCESSION
                break
            seen.add(current)
            path.append(current)
            record = read(current)
            if record is None:
                endpoint = known.get(current, UNAVAILABLE_SUCCESSION).as_proof()
                if (endpoint.state == 'successor'
                        and targets.get(endpoint.target_id) == endpoint.target_incarnation_id):
                    current = endpoint.target_id
                    continue
                break
            if record.incarnation_id != targets[current] or not record.is_owned or record.pending_winner_for:
                endpoint = UNAVAILABLE_SUCCESSION
                break
            prior = record.succession
            if prior == UNAVAILABLE_SUCCESSION:
                endpoint = UNAVAILABLE_SUCCESSION
                break
            successor = record.superseded_by
            if successor is None:
                endpoint = TERMINAL_SUCCESSION
                break
            following = read(successor)
            if following is None:
                endpoint = (SuccessionEndpoint('successor', prior.target_id, prior.target_incarnation_id)
                            if prior is not None and prior.target_id == successor
                            else UNAVAILABLE_SUCCESSION)
                if (endpoint.state == 'successor'
                        and targets.get(endpoint.target_id) == endpoint.target_incarnation_id):
                    current = endpoint.target_id
                    continue
                break
            if prior is not None and not successor_matches(record, following):
                endpoint = SuccessionEndpoint('successor', prior.target_id, prior.target_incarnation_id)
                break
            if not following.is_owned or following.pending_winner_for:
                endpoint = UNAVAILABLE_SUCCESSION
                break
            if targets.get(successor) == following.incarnation_id:
                current = successor
                continue
            endpoint = SuccessionEndpoint('successor', following.id, following.incarnation_id)
            break
        for identity in path:
            result[identity] = endpoint
    return result


def merge_succession_proofs(routes: Collection[SuccessionEndpoint]) -> SuccessionEndpoint:
    """Reconcile independent proofs without using a device clock as authority."""
    choices = {route.as_proof() for route in routes}
    if not choices or UNAVAILABLE_SUCCESSION in choices:
        return UNAVAILABLE_SUCCESSION
    successors = {route for route in choices if route.state == 'successor'}
    if len(successors) > 1:
        return UNAVAILABLE_SUCCESSION
    return next(iter(successors or choices))


def compose_successions(
    routes: Mapping[str, SuccessionEndpoint | tuple[SuccessionEndpoint | str, ...]],
    key_for: Callable[[str, str], str | tuple[str, ...]],
) -> dict[str, SuccessionEndpoint]:
    """Resolve exclusions together before minimizing routes or choosing agreement.

    A transfer may carry several proofs for the same saved instance. Resolve
    every alternative through the combined graph first: an old A->B and a
    newer A->C agree when B is excluded with successor C. If B's own route is
    conflicting or cyclic, uncertainty also reaches A.
    """
    dependencies = {}
    for identity, alternatives in routes.items():
        choices = (alternatives,) if isinstance(alternatives, SuccessionEndpoint) else alternatives
        edges = []
        for endpoint in choices:
            if isinstance(endpoint, str):
                edges.append((UNAVAILABLE_SUCCESSION, (endpoint,) if endpoint in routes else ()))
                continue
            endpoint = endpoint.as_proof()
            children = ()
            if endpoint.state == 'successor':
                keys = key_for(endpoint.target_id, endpoint.target_incarnation_id)
                keys = (keys,) if isinstance(keys, str) else keys
                children = tuple(key for key in keys if key in routes)
            edges.append((endpoint, children))
        dependencies[identity] = edges
    resolved: dict[str, SuccessionEndpoint] = {}
    active = set()
    for start in routes:
        pending = [(start, False)]
        while pending:
            identity, expanded = pending.pop()
            if expanded:
                active.discard(identity)
                if identity not in resolved:
                    resolved[identity] = merge_succession_proofs([
                        merge_succession_proofs([resolved[child] for child in children]) if children else endpoint
                        for endpoint, children in dependencies[identity]
                    ])
            elif identity not in resolved:
                if identity in active:
                    resolved[identity] = UNAVAILABLE_SUCCESSION
                    continue
                active.add(identity)
                pending.append((identity, True))
                pending.extend((child, False) for _endpoint, children in dependencies[identity] for child in children)
    return resolved


def reconcile_successions(
    observed: Mapping[str, SuccessionEndpoint], retained: Mapping[str, SuccessionEndpoint],
) -> dict[str, SuccessionEndpoint]:
    """Keep later known routing across older backups; conflicting routes stay unknown."""
    result = {identity: endpoint.as_proof() for identity, endpoint in observed.items()}
    for identity, prior in retained.items():
        prior = prior.as_proof()
        current = result.get(identity, UNAVAILABLE_SUCCESSION)
        if prior.state == 'unavailable':
            # An older copy cannot prove the state that was lost at erasure.
            result[identity] = UNAVAILABLE_SUCCESSION
            continue
        if current.state == 'unavailable' or current.state == 'terminal' and prior.state == 'successor':
            result[identity] = prior
        elif current.state == prior.state == 'successor' and current != prior:
            result[identity] = UNAVAILABLE_SUCCESSION
    return result


def publishable_successions[RouteKey](
    routes: Mapping[RouteKey, SuccessionEndpoint], read_record: Callable[[str], Any | None],
) -> dict[RouteKey, SuccessionEndpoint]:
    """Retain an exact hint when its body cannot be followed in this snapshot."""
    result = {}
    targets = {}
    for identity, endpoint in routes.items():
        endpoint = endpoint.as_proof()
        if endpoint.state == 'successor':
            if endpoint.target_id not in targets:
                record = read_record(endpoint.target_id)
                targets[endpoint.target_id] = SuccessionNode.from_record(record) if record is not None else None
            target = targets[endpoint.target_id]
            if (target is None or not target.is_owned or target.pending_winner_for
                    or target.incarnation_id != endpoint.target_incarnation_id):
                endpoint = SuccessionEndpoint('unavailable', endpoint.target_id, endpoint.target_incarnation_id)
        result[identity] = endpoint
    return result
