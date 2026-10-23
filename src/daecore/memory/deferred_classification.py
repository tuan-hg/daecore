"""First classification of a free-form owned write as a durable outbox stage.

A free-form owned write commits with the observation residual and no stamp,
together with one ``classify`` obligation bound to its exact incarnation and
content revision. The projection drainer runs this stage: inference happens
outside the writer lock through the process-wide write classifier, and the
engine applies the result under the lock, fenced on the stage's own sequence.
Publication derives from the completed stage, so a record is projected once,
with its stamp when one was available.

An unavailable classifier completes without a stamp and the record still
publishes, left for ``daecore memory reclassify``. Inference failures follow
the outbox's existing retry policy: environmental waits keep their budget,
while repeated record failures exhaust it and publish without a stamp.
Held records retain their stages for repair and are excluded from worker
batches so they cannot starve later writes.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from daecore.classifier_inputs import memory_input
from daecore.memory.records.remember import ClassificationState
from daecore.memory.records.schema import classification_eligible

_PROCESS_CLASSIFIER = object()


class ClassificationDeferred(RuntimeError):
    """The stage cannot run right now for a reason that says nothing about the record."""


def classify_obligation(
    store: Any, item: Any, *, classifier: Any = _PROCESS_CLASSIFIER, worker_backend: Any = None,
) -> str:
    """Drainer callback for one ``classify`` obligation; returns the outcome name.

    ``classifier`` replaces the process-wide write classifier; ``None`` means
    no classifier is available. Tests inject a stand-in this way instead of
    patching the singleton. A drainer passes its own ``worker_backend`` for
    both reads and completion. The store's writer lock still serializes
    mutations, while request readers cannot see its uncommitted transaction.
    """
    from daecore.memory.records.coordinates import has_complete_facet_stamp

    record = (worker_backend.get_record if worker_backend is not None else store.get)(item.record_id)
    stamps = None
    if (
        record is not None
        and classification_eligible(record)
        and str(record.incarnation_id) == str(item.incarnation_id)
        and str(record.correction_revision_identity) == str(item.content_revision)
        and not has_complete_facet_stamp(
            record.content_types, record.facet_posteriors,
            record.classifier_version, record.tau_version,
        )
    ):
        if classifier is _PROCESS_CLASSIFIER:
            from daecore.memory.write_classifier import get_write_classifier

            classifier = get_write_classifier()
        if classifier is not None:
            stamps = classifier.classify(memory_input(record.content))
    return store.complete_classification(item, stamps, worker_backend=worker_backend)


def classification_state(record: Any, *, pending: Callable[[str], bool]) -> ClassificationState:
    """Readiness derived from the stamp and the durable stage, never a flag.

    ``pending`` says whether a classification stage is still queued for a
    record id; the write result, inspection and browse all answer through
    this one rule.
    """
    from daecore.memory.records.coordinates import has_complete_facet_stamp

    if has_complete_facet_stamp(
        record.content_types, record.facet_posteriors, record.classifier_version, record.tau_version,
    ):
        return ClassificationState.COMPLETE
    if pending(record.id):
        return ClassificationState.PENDING
    return ClassificationState.UNAVAILABLE


__all__ = ['ClassificationDeferred', 'classification_state', 'classify_obligation']
