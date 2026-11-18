"""Portable exclusion proofs, retaining dependencies without erased raw identities."""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from types import MappingProxyType

from daecore.digests import is_sha256
from daecore.evidence_identity import EvidenceKind, require_canonical_kind
from daecore.memory.records.cancellation import Cancellation, ordered_cancellations
from daecore.memory.records.exclusion_identity import (
    comparison_family_id,
    instance_commitment,
    legacy_identity_fingerprint,
    legacy_instance_fingerprint,
)
from daecore.memory.records.succession import (
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
    compose_successions,
    merge_succession_proofs,
    reconcile_successions,
)
from daecore.time_utils import format_time, parse_time

_REQUEST = re.compile(r'fg_[0-9a-f]{32}')


def _hex(value: object) -> str:
    if not is_sha256(value):
        raise ValueError('exclusion identity must be 64 lowercase hex characters')
    return value


@dataclass(frozen=True, slots=True)
class ExclusionBinding:
    """Verified equality evidence for an erased intermediate, without its raw pair."""

    commitment: str
    comparisons: tuple[tuple[str, str], ...]

    def __post_init__(self):
        _hex(self.commitment)
        if not isinstance(self.comparisons, tuple):
            raise ValueError('exclusion comparison evidence must be a tuple')
        if any(not isinstance(pair, tuple) or len(pair) != 2 for pair in self.comparisons):
            raise ValueError('invalid exclusion comparison evidence')
        for family, fingerprint in self.comparisons:
            _hex(family)
            _hex(fingerprint)
        if self.comparisons != tuple(sorted(dict(self.comparisons).items())):
            raise ValueError('exclusion comparisons must have unique ordered families')

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != {'commitment', 'comparisons'}:
            raise ValueError('invalid exclusion dependency fields')
        pairs = value['comparisons']
        if not isinstance(pairs, list) or any(not isinstance(pair, list) for pair in pairs):
            raise ValueError('invalid exclusion comparisons')
        return cls(value['commitment'], tuple(tuple(pair) for pair in pairs))

    def to_dict(self):
        return {'commitment': self.commitment, 'comparisons': [list(pair) for pair in self.comparisons]}

    def union(self, other):
        if self.commitment != other.commitment:
            raise ValueError('different exclusion dependencies cannot merge')
        pairs = dict(self.comparisons)
        for family, fingerprint in other.comparisons:
            if family in pairs and pairs[family] != fingerprint:
                raise ValueError('conflicting exclusion equality evidence')
            pairs[family] = fingerprint
        return ExclusionBinding(self.commitment, tuple(sorted(pairs.items())))


@dataclass(frozen=True, slots=True)
class ExclusionProof:
    fingerprint: str
    family_id: str | None
    kind: str
    request_id: str
    committed_at: str | None
    succession: SuccessionEndpoint | None
    instance: str | None = None
    dependencies: tuple[ExclusionBinding, ...] = ()
    origin: str = 'forget'

    def __post_init__(self):
        _hex(self.fingerprint)
        if self.origin == 'forget':
            _hex(self.family_id)
            if not isinstance(self.request_id, str) or _REQUEST.fullmatch(self.request_id) is None:
                raise ValueError('a forget exclusion must identify its decision')
        elif self.origin == 'correction_cancel':
            require_canonical_kind(self.request_id, EvidenceKind.CORRECTION, operation='cancellation exclusion')
            if self.family_id is not None or self.kind != 'incarnation' or self.fingerprint != self.instance:
                raise ValueError('cancellation excludes only its portable exact-instance commitment')
            if self.committed_at is not None:
                raise ValueError('cancellation times belong to the retained undo audit facts')
        else:
            raise ValueError('unknown exclusion origin')
        if self.kind not in {'incarnation', 'identity'}:
            raise ValueError('unknown exclusion marker kind')
        if self.origin == 'forget' and not isinstance(self.committed_at, str):
            raise ValueError('an exclusion must retain its decision time')
        if self.committed_at is not None:
            at = parse_time(self.committed_at)
            if at is None or format_time(at) != self.committed_at:
                raise ValueError('an exclusion decision time must be canonical UTC')
        if self.instance is not None:
            _hex(self.instance)
        if (not isinstance(self.dependencies, tuple)
                or any(not isinstance(item, ExclusionBinding) for item in self.dependencies)
                or tuple(item.commitment for item in self.dependencies)
                != tuple(sorted({item.commitment for item in self.dependencies}))):
            raise ValueError('exclusion dependencies must have unique ordered commitments')
        if self.kind == 'incarnation':
            if self.succession is None:
                if not self.dependencies:
                    raise ValueError('an exact-instance exclusion needs a surviving succession proof')
            elif not isinstance(self.succession, SuccessionEndpoint) or self.succession != self.succession.as_proof():
                raise ValueError('an exact-instance exclusion needs a surviving succession proof')
        elif self.succession is not None or self.dependencies or self.instance is not None:
            raise ValueError('an identity-only exclusion cannot own an instance or succession proof')

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != {
            'fingerprint', 'family_id', 'kind', 'request_id', 'committed_at', 'succession', 'instance', 'dependencies', 'origin',
        } or not isinstance(value['dependencies'], list):
            raise ValueError('an exclusion proof has incomplete or unknown fields')
        return cls(**{**value, 'succession': (
            SuccessionEndpoint.from_dict(value['succession']) if value['succession'] is not None else None
        ), 'dependencies': tuple(ExclusionBinding.from_dict(item) for item in value['dependencies'])})

    def to_dict(self):
        return {'fingerprint': self.fingerprint, 'family_id': self.family_id, 'kind': self.kind,
                'request_id': self.request_id, 'committed_at': self.committed_at, 'instance': self.instance,
                'succession': self.succession.to_dict() if self.succession is not None else None,
                'dependencies': [item.to_dict() for item in self.dependencies], 'origin': self.origin}

    def identity(self):
        return self.fingerprint, self.family_id, self.kind, self.request_id, self.committed_at, self.origin


class Exclusions:
    """One immutable snapshot shared by authority, restore and transfer admission."""

    def __init__(self, families: Mapping[str, bytes], proofs: Iterable[ExclusionProof],
                 cancellations: Iterable[Cancellation] = ()):
        families = dict(families)
        for identity, key in families.items():
            if identity != comparison_family_id(key):
                raise ValueError('an exclusion comparison key does not match its family')
        self.families = MappingProxyType(families)
        indexed = {}
        for proof in proofs:
            if proof.origin == 'forget' and proof.family_id not in families:
                raise ValueError('an exclusion has no comparison family')
            if proof.fingerprint in indexed:
                raise ValueError('duplicate exclusion proof')
            indexed[proof.fingerprint] = proof
        self.proofs = MappingProxyType(indexed)
        decisions = {}
        for decision in cancellations:
            if decision.correction_id in decisions:
                raise ValueError('duplicate cancellation decision')
            decisions[decision.correction_id] = decision
            decision.validate_exclusions(self)
        ordered_cancellations(tuple(decisions.values()))
        self.cancellations = MappingProxyType(decisions)
        for proof in indexed.values():
            if proof.origin == 'correction_cancel':
                decision = decisions.get(proof.request_id)
                if (decision is None or decision.winner_disposition.value != 'created'
                        or decision.winner.commitment != proof.instance):
                    raise ValueError('a cancellation exclusion lacks its immutable operation evidence')
        for proof in indexed.values():
            for binding in proof.dependencies:
                if any(family not in families for family, _ in binding.comparisons):
                    raise ValueError('an exclusion dependency has an unknown comparison family')
                matched, _unknown = self.binding_targets(binding)
                if not matched:
                    raise ValueError('an exclusion dependency has no retained proof')

    @cached_property
    def instances(self):
        indexed = {}
        for key, proof in self.proofs.items():
            if proof.instance is not None:
                indexed.setdefault(proof.instance, set()).add(key)
        return indexed

    @cached_property
    def legacy_families(self):
        return frozenset(proof.family_id for proof in self.proofs.values()
                         if proof.kind == 'incarnation' and proof.instance is None)

    def matching(self, record_id, incarnation_id=None):
        kind = 'incarnation' if incarnation_id is not None else 'identity'
        matched = set(self.instances.get(instance_commitment(record_id, incarnation_id), ())) if incarnation_id else set()
        for family, key in self.families.items():
            fingerprint = (legacy_instance_fingerprint(key, record_id, incarnation_id)
                           if incarnation_id is not None else legacy_identity_fingerprint(key, record_id))
            proof = self.proofs.get(fingerprint)
            if proof is not None and proof.family_id == family and proof.kind == kind:
                matched.add(fingerprint)
        return tuple(sorted(matched))

    def binding_targets(self, binding):
        matched = set(self.instances.get(binding.commitment, ()))
        for family, fingerprint in binding.comparisons:
            proof = self.proofs.get(fingerprint)
            if proof is not None and proof.family_id == family and proof.kind == 'incarnation':
                if proof.instance is not None and proof.instance != binding.commitment:
                    raise ValueError('a comparison disagrees with its instance commitment')
                matched.add(fingerprint)
        # Keys let us compare supplied identities, not invert another family's
        # historical HMAC. Missing equality evidence must not imply no alias.
        unknown = bool(self.legacy_families - dict(binding.comparisons).keys())
        return tuple(sorted(matched)), unknown

    def inventory(self):
        import hashlib
        import json

        payload = {'families': sorted(self.families),
                   'markers': [self.proofs[key].to_dict() for key in sorted(self.proofs)],
                   'cancellations': [self.cancellations[key].to_dict() for key in sorted(self.cancellations)]}
        encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
        return {'families': len(self.families), 'markers': len(self.proofs), 'cancellations': len(self.cancellations),
                'sha256': hashlib.sha256(encoded).hexdigest()}

    def _routes(self):
        routes = {}
        for identity, proof in self.proofs.items():
            if proof.kind != 'incarnation':
                continue
            alternatives = [proof.succession] if proof.succession is not None else []
            for binding in proof.dependencies:
                matched, unknown = self.binding_targets(binding)
                alternatives.extend(matched)
                if unknown:
                    alternatives.append(UNAVAILABLE_SUCCESSION)
            routes[identity] = tuple(alternatives)
        return routes

    @cached_property
    def resolved_routes(self):
        return compose_successions(self._routes(), self.matching)

    def composed_routes(self, *, observed=None):
        if not observed:
            return dict(self.resolved_routes)
        return compose_successions({**self._routes(), **{f'observed:{key}': route for key, route in observed.items()}},
                                   self.matching)

    def successions_for(self, targets):
        return {identity: route for (identity, _), route in self.instance_successions(targets.items()).items()}

    def instance_successions(self, instances):
        """Keep routes for separate incarnations distinct even when the content identity is shared."""
        routes = self.resolved_routes
        return {pair: merge_succession_proofs([routes[key] for key in matches])
                for pair in instances if (matches := self.matching(*pair))}

    def normalized(self):
        """Replace only erased raw pairs, retaining the equality evidence behind them."""
        proofs = dict(self.proofs)
        for identity, proof in self.proofs.items():
            endpoint = proof.succession
            if endpoint is None or endpoint.state != 'successor':
                continue
            matches = self.matching(endpoint.target_id, endpoint.target_incarnation_id)
            if not matches:
                continue
            binding = ExclusionBinding(instance_commitment(endpoint.target_id, endpoint.target_incarnation_id),
                                       tuple(sorted((family, legacy_instance_fingerprint(key, endpoint.target_id,
                                                                                       endpoint.target_incarnation_id))
                                                    for family, key in self.families.items())))
            bindings = {item.commitment: item for item in proof.dependencies}
            bindings[binding.commitment] = bindings[binding.commitment].union(binding) if binding.commitment in bindings else binding
            proofs[identity] = replace(proofs[identity], succession=None,
                                       dependencies=tuple(bindings[key] for key in sorted(bindings)))
            for matched in matches:
                prior = proofs[matched]
                if prior.instance is not None and prior.instance != binding.commitment:
                    raise ValueError('an exclusion fingerprint disagrees with the supplied instance')
                proofs[matched] = replace(prior, instance=binding.commitment)
        # A descriptor can supply the still-known raw pair behind a historical
        # marker. Seal that equality before privacy minimization removes it.
        for decision in self.cancellations.values():
            for ref in decision.references:
                if ref.record_id is not None:
                    for matched in self.matching(ref.record_id, ref.incarnation_id):
                        prior = proofs[matched]
                        if prior.instance is not None and prior.instance != ref.commitment:
                            raise ValueError('a cancellation reference contradicts exclusion evidence')
                        proofs[matched] = replace(prior, instance=ref.commitment)
        state = Exclusions(self.families, proofs.values(), self.cancellations.values())
        return Exclusions(self.families, proofs.values(),
                          (decision.minimize(state) for decision in self.cancellations.values()))

    def extend_successions(self, targets, observed):
        composed = self.composed_routes(observed=observed)
        resolved = {identity: composed[f'observed:{identity}'] for identity in observed}
        retained = self.successions_for(targets)
        merged = reconcile_successions(resolved, retained)
        changes = {key: observed[identity] for identity, incarnation in targets.items()
                   if identity in merged and identity in retained and retained[identity].state == 'terminal'
                   and merged[identity].state == 'successor' for key in self.matching(identity, incarnation)}
        updated = Exclusions(self.families, (replace(proof, succession=changes[key]) if key in changes else proof
                                           for key, proof in self.proofs.items()), self.cancellations.values()).normalized()
        return updated, reconcile_successions(resolved, updated.successions_for(targets))

    def union(self, other):
        families = {**self.families, **other.families}
        decisions = dict(self.cancellations)
        for identity, decision in other.cancellations.items():
            decisions[identity] = decisions[identity].union(decision) if identity in decisions else decision
        all_proofs = dict(self.proofs)
        for key, proof in other.proofs.items():
            prior = all_proofs.get(key)
            if prior is not None and prior.identity() != proof.identity():
                raise ValueError('conflicting exclusion decision')
            if prior is not None and prior.instance is not None and proof.instance not in {None, prior.instance}:
                raise ValueError('conflicting exact-instance commitment')
            all_proofs.setdefault(key, proof)
        comparison = Exclusions(families, all_proofs.values(), decisions.values())
        # Normalize each copy against the complete marker set before merging
        # alternatives; otherwise raw B and an existing dependency on B differ.
        normalized = []
        for source in (self, other):
            combined = {**all_proofs, **source.proofs}
            normalized.append(Exclusions(families, combined.values(), decisions.values()).normalized())
        proofs = {}
        for key in comparison.proofs:
            left, right = (state.proofs[key] for state in normalized)
            endpoints = [proof.succession for proof in (left, right) if proof.succession is not None]
            bindings = {}
            for binding in (*left.dependencies, *right.dependencies):
                bindings[binding.commitment] = (bindings[binding.commitment].union(binding)
                                                if binding.commitment in bindings else binding)
            proofs[key] = replace(left, instance=left.instance or right.instance,
                                  succession=merge_succession_proofs(endpoints) if endpoints else None,
                                  dependencies=tuple(bindings[item] for item in sorted(bindings)))
        return Exclusions(families, proofs.values(), decisions.values()).normalized()
