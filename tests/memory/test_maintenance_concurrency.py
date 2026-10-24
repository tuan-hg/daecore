"""Clobber-safety for concurrent lifecycle writes.

The retired model had two background writers that could overwrite another
record mutation mid-flight. The successor serializes additive annotations and
lifecycle changes under the same store lock, so neither writer may clobber the
other's record fields or event.
"""
from __future__ import annotations

import contextvars
import threading

import pytest

from daecore.memory.correction import annotate_record
from daecore.memory.records.contracts import ANNOTATIONS_CAP, MemoryEventType
from daecore.memory.records.lifecycle import (
    derive_lifecycle,
)
from daecore.memory.records.revisions import MemoryRevisionError
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _derived_matches_stored(store: MemoryStore, record_id: str, *, now) -> bool:
    """Whether the stored projection equals what the record's events derive."""
    record = store.get(record_id)
    state = derive_lifecycle(
        created_at=record.created_at,
        events=store.subject_events_for_record(record_id),
        now=now,
    )
    return (
        record.dormant_at == state.dormant_at
        and record.auto_long_until == state.auto_long_until
        and record.dormancy_basis_event_id == state.dormancy_basis_event_id
        and record.dormancy_basis_event_at == state.dormancy_basis_event_at
    )


def test_concurrent_annotation_and_reaffirmation_never_lose_accepted_events_or_state(
    tmp_path,
) -> None:
    iterations = 30
    # Fill the new-note admission limit while the reaffirmer keeps writing
    # lifecycle events past it. Retained older collections may contain more notes.
    notes = ANNOTATIONS_CAP
    store = MemoryStore(store_config(tmp_path))
    try:
        record = store.remember("a record with concurrent additive notes").record
        start = threading.Barrier(2)
        errors: list[Exception] = []
        accepted, refused = [], []

        def annotator() -> None:
            try:
                start.wait()
                for index in range(notes):
                    content = f'concurrent annotation {index}'
                    try:
                        annotate_record(store, record.id, content=content,
                                        expected_revisions=reviewed_revisions(store, record.id))
                    except MemoryRevisionError as exc:
                        assert exc.code == 'memory_changed'
                        refused.append(content)
                    else:
                        accepted.append(content)
            except Exception as exc:  # noqa: BLE001 - the worker hands its failure to the test, which asserts none
                errors.append(exc)

        def reaffirmer() -> None:
            try:
                start.wait()
                for _ in range(iterations):
                    store.remember(record.content)
            except Exception as exc:  # noqa: BLE001 - the worker hands its failure to the test, which asserts none
                errors.append(exc)

        contexts = [contextvars.copy_context(), contextvars.copy_context()]
        threads = [
            threading.Thread(target=contexts[0].run, args=(annotator,)),
            threading.Thread(target=contexts[1].run, args=(reaffirmer,)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert errors == []
        events = store.subject_events_for_record(record.id)
        annotations = [
            event for event in events
            if event.event_type is MemoryEventType.ANNOTATED
        ]
        assert len(annotations) == len(accepted)
        assert len(accepted) + len(refused) == notes
        assert {event.metadata['content'] for event in annotations} == set(accepted)
        assert {note['content'] for note in store.get(record.id).metadata.get('annotations', [])} == set(accepted)
        assert sum(event.event_type is MemoryEventType.REAFFIRMED for event in events) == iterations
        # Whichever order the two writers interleaved in, the record must end
        # up storing exactly what its own ledger derives.
        assert _derived_matches_stored(
            store, record.id, now=store.get(record.id).updated_at,
        )
    finally:
        store.close()
