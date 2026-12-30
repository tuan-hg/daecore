"""Permanent exclusions in the erasure ledger: read, merged from a transfer, and extended by a canceled correction."""
from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext

from daecore.memory.records.cancellation import Cancellation
from daecore.memory.records.exclusions import ExclusionProof, Exclusions
from daecore.memory.records.schema import format_time
from daecore.memory.records.succession import (
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.sqlite_identity import read_snapshot

from . import _erasure_proofs as proofs
from . import _erasure_schema as schema
from ._erasure_connection import OpenLedger
from ._erasure_records import (
    ErasureAuthorityError,
    ErasurePermission,
    ErasureTarget,
    request_from_row,
)


class ExclusionDecisions(OpenLedger):
    """Read what is permanently excluded, and seal new decisions."""

    def exclusions(self) -> Exclusions:
        """Read the same comparison contract used by transfer and restore."""
        return proofs.read(self._conn)

    def preview_exclusions(self, incoming: Exclusions) -> Exclusions:
        """Check the same full authority candidate that the writer will admit."""
        with read_snapshot(self._conn) if self._conn is not None else nullcontext():
            combined = self.exclusions().union(incoming)
            used = {proof.family_id for proof in combined.proofs.values() if proof.family_id is not None}
            if used != combined.families.keys():
                raise ErasureAuthorityError('a transferred comparison family has no exclusion proofs')
            if self._conn is not None:
                self._check_request_markers(combined)
            return combined

    def _check_request_markers(self, combined: Exclusions) -> None:
        generations = self.markers()
        next_generation = self.generation() + 1
        proofs.validate_request_markers(
            ((request_from_row(row), str(row['comparison_family_id']))
             for row in self._conn.execute('SELECT * FROM erasure_requests')),
            ((proof.family_id, proof.request_id, generations.get(key, next_generation), proof.kind)
             for key, proof in combined.proofs.items()),
        )

    def import_exclusions(self, incoming: Exclusions) -> int:
        """Seal an authenticated transfer's checked union before publishing memory.

        This is irreversible authority admission, not a rollbackable payload
        write. The caller must first validate the complete candidate transfer.
        """
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        if self._conn is None:
            raise ErasureAuthorityError('the erasure ledger is not open for writing')
        with self._transaction():
            prior = self.exclusions()
            combined = self.preview_exclusions(incoming)
            generation = self.generation()
            if combined.proofs == prior.proofs and combined.cancellations == prior.cancellations:
                self._conn.rollback()
                return generation
            proofs.store_union(self._conn, prior, combined, generation=generation + 1)
            schema.validate(self._conn)
            return generation + 1

    def succession_routes(self) -> dict[str, SuccessionEndpoint]:
        surviving = self.exclusions()
        if surviving.proofs != surviving.normalized().proofs:
            raise ErasureAuthorityError('surviving succession still references an excluded raw instance')
        return surviving.composed_routes()

    def successions_for(self, targets: Iterable[ErasureTarget]) -> dict[str, SuccessionEndpoint]:
        return self.exclusions().successions_for({target.record_id: target.incarnation_id for target in targets})

    def pending_cancellations(self):
        if self._conn is None:
            return ()
        return tuple(str(row[0]) for row in self._conn.execute(
            'SELECT correction_id FROM correction_cancellations WHERE completed_at IS NULL ORDER BY generation,correction_id',
        ))

    def begin_cancellation(self, decision: Cancellation) -> int:
        """Seal one proven inverse and its optional removal, without a forget request."""
        removal = []
        if decision.winner_disposition.value == 'created':
            commitment = decision.winner.commitment
            removal.append(ExclusionProof(commitment, None, 'incarnation', decision.correction_id,
                                          None, UNAVAILABLE_SUCCESSION, commitment,
                                          origin='correction_cancel'))
        # Dependencies are existing authenticated cancellation decisions. Keep
        # them in the union used by the shared preflight and admission owner.
        current = self.exclusions()
        incoming = Exclusions(current.families, [*current.proofs.values(), *removal],
                              [*current.cancellations.values(), decision]).normalized()
        return self.import_exclusions(incoming)

    def complete_pending_cancellations(self) -> None:
        """Finish each cancellation a published store already reflects, no earlier than its decision."""
        from daecore.time_utils import parse_time, utc_now

        for identity in self.pending_cancellations():
            decision = self.exclusions().cancellations[identity]
            self.complete_cancellation(identity, at=max(utc_now(), parse_time(decision.canceled_at)))

    def complete_cancellation(self, correction_id, *, at):
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        with self._transaction():
            if correction_id not in self.exclusions().cancellations:
                raise ErasureAuthorityError('cancellation completion requires its durable intent')
            self._conn.execute('UPDATE correction_cancellations SET completed_at=COALESCE(completed_at,?) '
                               'WHERE correction_id=?', (format_time(at), correction_id))

    def permission_for(
        self, targets: Iterable[ErasureTarget], observed: dict[str, SuccessionEndpoint],
        *, referenced_instances: Iterable[tuple[str, str]] = (),
    ) -> ErasurePermission:
        """Seal recovered routing and its generation in one authority transaction."""
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        targets = tuple(targets)
        referenced_instances = tuple(referenced_instances)

        with self._transaction():
            self.succession_routes()
            prior = self.exclusions()
            updated, merged = prior.extend_successions(
                {target.record_id: target.incarnation_id for target in targets}, observed,
            )
            generation = self.generation()
            changed = [proof for identity, proof in updated.proofs.items() if proof != prior.proofs[identity]]
            if changed:
                generation += 1
                for proof in changed:
                    proofs.store_route_proof(self._conn, proof, generation=generation)
                self._conn.execute("UPDATE erasure_meta SET value=? WHERE key='generation'", (str(generation),))
            excluded = tuple(updated.instance_successions(referenced_instances).items())
            return ErasurePermission(generation, tuple(merged.items()), excluded)


__all__ = ['ExclusionDecisions']
