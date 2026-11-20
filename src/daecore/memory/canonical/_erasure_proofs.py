"""Opaque erasure proofs, comparison families and surviving routes."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache

from daecore.memory.records.cancellation import Cancellation
from daecore.memory.records.exclusion_identity import (
    comparison_family_id,
    instance_commitment,
    legacy_identity_fingerprint,
    legacy_instance_fingerprint,
)
from daecore.memory.records.exclusions import ExclusionBinding, ExclusionProof, Exclusions
from daecore.memory.records.schema import format_time
from daecore.memory.records.succession import (
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
)

from ._erasure_records import (
    MARKER_IDENTITY,
    MARKER_INCARNATION,
    ErasureAuthorityError,
)


@lru_cache(maxsize=4)
def _fingerprint_key(master_key: bytes) -> bytes:
    from daecore.security.key_material import derive_erasure_fingerprint_key

    return derive_erasure_fingerprint_key(master_key)


def marker_fingerprint(
    master_key: bytes,
    record_id: str,
    incarnation_id: str,
) -> str:
    return legacy_instance_fingerprint(_fingerprint_key(master_key), record_id, incarnation_id)


def identity_fingerprint(master_key: bytes, record_id: str) -> str:
    return legacy_identity_fingerprint(_fingerprint_key(master_key), record_id)


def raw_exclusions(conn) -> Exclusions:
    if conn is None:
        return Exclusions({}, ())
    families = {str(row[0]): bytes(row[1]) for row in conn.execute(
        'SELECT family_id, comparison_key FROM erasure_comparison_families f '
        'WHERE EXISTS (SELECT 1 FROM erasure_markers m WHERE m.comparison_family_id=f.family_id)',
    )}
    proofs = []
    for row in conn.execute(
        'SELECT m.fingerprint,m.comparison_family_id,m.marker_kind,m.request_id,m.committed_at,m.instance_commitment,'
        'r.state,r.target_id,r.target_incarnation_id,r.dependencies,m.origin FROM erasure_markers m '
        'LEFT JOIN erasure_successions r ON r.fingerprint=m.fingerprint',
    ):
        endpoint = SuccessionEndpoint(row[6], row[7], row[8]) if row[6] not in {None, 'derived'} else None
        bindings = json.loads(row[9]) if row[9] is not None else []
        if not isinstance(bindings, list):
            raise ValueError('invalid exclusion dependency set')
        proofs.append(ExclusionProof(str(row[0]), row[1], str(row[2]), str(row[3]), row[4],
                                     endpoint, row[5], tuple(ExclusionBinding.from_dict(item) for item in bindings), row[10]))
    decisions = []
    for row in conn.execute('SELECT correction_id,commitment,descriptor FROM correction_cancellations'):
        decision = Cancellation.from_dict(json.loads(row[2]))
        if decision.correction_id != row[0] or decision.commitment != row[1]:
            raise ValueError('a cancellation does not match its sealed operation identity')
        decisions.append(decision)
    return Exclusions(families, proofs, decisions)


def validate_request_markers(requests, marker_facts):
    """A decision is owned by its comparison family, not by a global request ID."""
    counts = Counter(marker_facts)
    generations = {}
    for family, request_id, generation, _kind in counts:
        generations.setdefault((family, request_id), set()).add(generation)
    for request, family in requests:
        key = family, request.request_id
        if request.status in {'executing', 'completed'}:
            generation = int(request.generation or 0)
            if counts[(*key, generation, MARKER_INCARNATION)] != request.record_count:
                raise ErasureAuthorityError(
                    f'forget request {request.request_id} does not own one exact-incarnation marker per approved target'
                )
            if not 0 <= counts[(*key, generation, MARKER_IDENTITY)] <= request.record_count:
                raise ErasureAuthorityError(f'forget request {request.request_id} owns an invalid number of identity markers')
            if generations.get(key, set()) - {generation}:
                raise ErasureAuthorityError(f'forget request {request.request_id} owns markers at another generation')
        elif key in generations:
            raise ErasureAuthorityError(f'non-executing forget request {request.request_id} owns permanent markers')


def read(conn) -> Exclusions:
    """Read comparison proofs under the public authority's error contract."""
    try:
        return raw_exclusions(conn)
    except (ValueError, TypeError, KeyError) as exc:
        raise ErasureAuthorityError('the exclusion comparison proofs are invalid') from exc


def store_route_proof(conn, proof, *, generation):
    endpoint = proof.succession
    conn.execute(
        'UPDATE erasure_markers SET instance_commitment=? WHERE fingerprint=?',
        (proof.instance, proof.fingerprint),
    )
    conn.execute(
        'INSERT INTO erasure_successions(fingerprint,state,target_id,target_incarnation_id,generation,dependencies) '
        'VALUES (?,?,?,?,?,?) ON CONFLICT(fingerprint) DO UPDATE SET state=excluded.state,'
        'target_id=excluded.target_id,target_incarnation_id=excluded.target_incarnation_id,'
        'generation=excluded.generation,dependencies=excluded.dependencies',
        (proof.fingerprint, endpoint.state if endpoint else 'derived', endpoint.target_id if endpoint else None,
         endpoint.target_incarnation_id if endpoint else None, generation,
         json.dumps([binding.to_dict() for binding in proof.dependencies], sort_keys=True, separators=(',', ':'))),
    )


def write_successions(conn, targets, successions, *, generation, master_key):
    for target in targets:
        endpoint = successions.get(target.record_id, UNAVAILABLE_SUCCESSION).as_proof()
        conn.execute(
            'INSERT INTO erasure_successions(fingerprint,state,target_id,target_incarnation_id,generation,dependencies) '
            'VALUES (?,?,?,?,?,?)',
            (marker_fingerprint(master_key, target.record_id, target.incarnation_id),
             endpoint.state, endpoint.target_id, endpoint.target_incarnation_id, generation, '[]'),
        )
    compose_successions(conn, generation=generation)


def compose_successions(conn, *, generation):
    prior = read(conn)
    normalized = prior.normalized()
    for key, proof in normalized.proofs.items():
        if proof != prior.proofs[key]:
            store_route_proof(conn, proof, generation=generation)
    for identity, decision in normalized.cancellations.items():
        if decision != prior.cancellations[identity]:
            store_cancellation(conn, decision, generation=generation)


def store_cancellation(conn, decision, *, generation):
    conn.execute(
        'INSERT INTO correction_cancellations(correction_id,commitment,descriptor,generation,updated_generation) '
        'VALUES (?,?,?,?,?) ON CONFLICT(correction_id) DO UPDATE SET descriptor=excluded.descriptor,'
        'updated_generation=excluded.updated_generation',
        (decision.correction_id, decision.commitment,
         json.dumps(decision.to_dict(), sort_keys=True, separators=(',', ':')), generation, generation),
    )


def local_family_id(master_key: bytes) -> str:
    return comparison_family_id(_fingerprint_key(master_key))


def ensure_local_family(conn, *, master_key):
    comparison_key = _fingerprint_key(master_key)
    family = local_family_id(master_key)
    conn.execute(
        'INSERT OR IGNORE INTO erasure_comparison_families(family_id,comparison_key) VALUES (?,?)',
        (family, comparison_key),
    )
    conn.execute(
        "UPDATE erasure_meta SET value=(SELECT COUNT(*) FROM erasure_comparison_families) "
        "WHERE key='comparison_family_count'",
    )
    return family



@dataclass(frozen=True)
class MarkerCounts:
    incarnations: int
    identities: int


@dataclass(frozen=True)
class ExecutionSeal:
    """The identity and generation being sealed inside the authority transaction."""

    request_id: str
    family: str
    generation: int
    at: datetime

    def write_markers(self, conn, master_key, targets) -> MarkerCounts:
        inserted = 0
        identities = 0
        for target in targets:
            cursor = conn.execute(
                'INSERT OR IGNORE INTO erasure_markers('
                'fingerprint, marker_kind, generation, committed_at, request_id, comparison_family_id, instance_commitment) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (
                    marker_fingerprint(
                        master_key,
                        target.record_id,
                        target.incarnation_id,
                    ),
                    MARKER_INCARNATION,
                    self.generation,
                    format_time(self.at),
                    self.request_id,
                    self.family,
                    instance_commitment(target.record_id, target.incarnation_id),
                ),
            )
            inserted += max(0, cursor.rowcount)
            # The identity marker is idempotent: forgetting the same
            # content again at a later incarnation seals nothing new.
            cursor = conn.execute(
                'INSERT OR IGNORE INTO erasure_markers('
                'fingerprint, marker_kind, generation, committed_at, request_id, comparison_family_id) '
                'VALUES (?, ?, ?, ?, ?, ?)',
                (
                    identity_fingerprint(master_key, target.record_id),
                    MARKER_IDENTITY,
                    self.generation,
                    format_time(self.at),
                    self.request_id,
                    self.family,
                ),
            )
            identities += max(0, cursor.rowcount)
        if inserted != len(targets):
            raise ErasureAuthorityError(
                f'forget request {self.request_id} could not seal one permanent '
                'marker per approved target'
            )
        return MarkerCounts(inserted, identities)

    def publish_counts(self, conn, counts: MarkerCounts) -> None:
        conn.execute(
            "UPDATE erasure_meta SET value = ? WHERE key = 'generation'",
            (str(self.generation),),
        )
        conn.execute(
            "UPDATE erasure_meta SET value = CAST(value AS INTEGER) + ? "
            "WHERE key = 'marker_count'",
            (counts.incarnations + counts.identities,),
        )
        conn.execute(
            "UPDATE erasure_meta SET value = CAST(value AS INTEGER) + ? "
            "WHERE key = 'incarnation_marker_count'",
            (counts.incarnations,),
        )
        conn.execute(
            "UPDATE erasure_meta SET value = CAST(value AS INTEGER) + ? "
            "WHERE key = 'identity_marker_count'",
            (counts.identities,),
        )
        conn.execute(
            "UPDATE erasure_meta SET value=(SELECT COUNT(*) FROM erasure_comparison_families) "
            "WHERE key='comparison_family_count'",
        )


def store_union(conn, prior: Exclusions, combined: Exclusions, *, generation: int) -> None:
    """Store the already-checked union; the caller owns validation and commit."""
    conn.executemany(
        'INSERT OR IGNORE INTO erasure_comparison_families(family_id,comparison_key) VALUES (?,?)',
        sorted(combined.families.items()),
    )
    for identity, proof in combined.proofs.items():
        if proof == prior.proofs.get(identity):
            continue
        conn.execute(
            'INSERT OR IGNORE INTO erasure_markers('
            'fingerprint,comparison_family_id,marker_kind,generation,committed_at,request_id,origin) VALUES (?,?,?,?,?,?,?)',
            (identity, proof.family_id, proof.kind, generation, proof.committed_at, proof.request_id, proof.origin),
        )
        if proof.kind == MARKER_INCARNATION:
            store_route_proof(conn, proof, generation=generation)
    for identity, decision in combined.cancellations.items():
        if decision != prior.cancellations.get(identity):
            store_cancellation(conn, decision, generation=generation)
    family_count = int(conn.execute('SELECT COUNT(*) FROM erasure_comparison_families').fetchone()[0])
    counts = {'generation': generation, 'comparison_family_count': family_count,
              'marker_count': len(combined.proofs),
              'incarnation_marker_count': sum(p.kind == 'incarnation' for p in combined.proofs.values()),
              'identity_marker_count': sum(p.kind == 'identity' for p in combined.proofs.values()),
              'cancellation_count': len(combined.cancellations)}
    conn.executemany('UPDATE erasure_meta SET value=? WHERE key=?',
                           [(str(value), key) for key, value in counts.items()])
