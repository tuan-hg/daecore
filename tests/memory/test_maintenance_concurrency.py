"""Clobber-safety for concurrent memory writes.

Additive annotations and reaffirmations serialize under the same store lock, so
neither writer may clobber the other's record fields or event.
"""
from __future__ import annotations

import contextvars
import threading

import pytest

from daecore.memory.annotation_writes import annotate_record
from daecore.memory.records.contracts import ANNOTATIONS_CAP, MemoryEventType
from daecore.memory.records.revisions import MemoryRevisionError
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_concurrent_annotation_and_reaffirmation_never_lose_accepted_notes_or_state(
    tmp_path,
) -> None:
    iterations = 30
    # Fill the new-note admission limit while the reaffirmer keeps writing
    # reaffirmations past it. Retained older collections may contain more notes.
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
        assert len(accepted) + len(refused) == notes
        assert {note['content'] for note in store.get(record.id).metadata.get('annotations', [])} == set(accepted)
        assert sum(event.event_type is MemoryEventType.REAFFIRMED for event in events) == iterations
    finally:
        store.close()
