"""Immutable current-record reads for tests of presentation and optional labels.

Correction and concurrency tests use the real canonical store. This fixture
models only a current record with no correction history and grants no writes.
"""
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

from daecore.memory.records.contracts import MemoryEventType
from tests._helpers.memory_revisions import observation_fixture


class CurrentInspectionStore:
    def __init__(self, record, *, events=(), label_reader=None):
        if not record.is_current or record.closed_by is not None:
            raise ValueError('this presentation fixture requires a current record')
        if any(event.event_type in {MemoryEventType.SUPERSEDED, MemoryEventType.CORRECTION_REVERTED,
                                    MemoryEventType.READOPTED} for event in events):
            raise ValueError('correction history requires a real canonical store fixture')
        self._record, self._events = deepcopy(record), deepcopy(list(events))
        self._label_reader = label_reader
        self.database = self

    @contextmanager
    def query_snapshot(self, **_options):
        yield self

    def get(self, identity):
        return deepcopy(self._record) if identity == self._record.id else None

    def observe(self, identity):
        record = self.get(identity)
        return observation_fixture(record) if record is not None else None

    def observe_record(self, identity):
        return self.observe(identity)

    def get_record(self, identity):
        return self.get(identity)

    def query_revision(self):
        return 0

    def correction_relationships(self, _identity, **_page):
        return SimpleNamespace(rows=(), total=0, corrections=0)

    def predecessors_of(self, _identity):
        return []

    def predecessor_count(self, _identity, *, consent):
        return 0

    def predecessor_ids(self, _identity, **_page):
        return []

    def subject_events_for_record(self, identity):
        return deepcopy(self._events) if identity == self._record.id else []

    def latest_transition_for_record(self, _identity, *, after=0):
        return None

    def retirement_event(self, _identity, _correction_id):
        return None

    def facet_labels(self, digests, *, contract):
        return self._label_reader(digests, contract=contract) if self._label_reader is not None else {}
