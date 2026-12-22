"""Compose cancellation inverses and erasure in one unpublished canonical writer."""
from __future__ import annotations

from daecore.memory.correction_errors import SealedUndoConflict
from daecore.memory.correction_undo import InverseEvidence, prepare_cancellation_inverse
from daecore.memory.records.exclusion_identity import instance_commitment
from daecore.memory.records.validation import validate_record


def converge_exclusions(store, exclusions, *, source_references, deadline, admit, converted_records=(),
                        candidate_writer=None):
    """Reuse the same inverse and cleanup for live recovery, restore and transfer.

    The caller owns source proof and store/publication coordination. Admission
    either records the resulting authority or proves an unpublished candidate;
    it runs only after every participant and dependency has validated. A
    candidate is another device's copy; every other store must hold the
    corrections this device undid.
    """
    instances = None

    def prepare(decision, state, applied, removing):
        nonlocal instances
        if instances is None:
            instances = {instance_commitment(identity, incarnation): identity
                         for identity, incarnation in store.database.record_erasure_target_rows()}
        participants = {key: store.database.get_record(instances[key]) if key in instances else None
                        for key in decision.reference_map}
        changed, events, _result, _dependencies = prepare_cancellation_inverse(
            store, decision, participants,
            InverseEvidence(state, source_references, deadline, applied_cancellations=applied, removing_instances=removing,
                            received_copy=candidate_writer is not None),
            recovery=True,
        )
        for record in changed:
            validate_record(record)
        return changed, events

    write = store.database.converge_exclusions if candidate_writer is None else candidate_writer
    return write(exclusions, prepare, admit, converted_records=converted_records)


__all__ = ['SealedUndoConflict', 'converge_exclusions']
