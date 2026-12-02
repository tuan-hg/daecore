"""Immutable current-record reads for tests of presentation and optional labels.

Correction and concurrency tests use the real canonical store. This fixture
models only a current record with no correction history and grants no writes.
"""
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.undone_effects import UndoneEffects
from tests._helpers.memory_revisions import observation_fixture


class CurrentInspectionStore:
    def __init__(self, record, *, events=(), label_reader=None):
        if not record.is_current or record.closed_by is not None:
            raise ValueError('this presentation fixture requires a current record')
        if any(event.event_type in {MemoryEventType.SUPERSEDED, MemoryEventType.CORRECTION_PARTICIPANT,
                                    MemoryEventType.CORRECTION_REVERTED, MemoryEventType.CANCELED_CORRECTION,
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

    def recall_return_facts(self, memory_ids):
        return {identity: {'last_returned_by_recall': None, 'times_returned_by_recall': 0, 'distinct_returns': 0}
                for identity in memory_ids if identity == self._record.id and self._record.is_owned}

    def query_occurrence_count_for_record(self, record_id):
        return 0

    def delivery_page(self, record_id, *, limit, after):
        return [], None

    def read_file_place(self, identity):
        """A current imported record is placed in its file, its whole text its own words."""
        if identity != self._record.id or self._record.is_owned:
            return None
        return SimpleNamespace(words=(0, len(self._record.content.encode('utf-8'))), imported_at=0.0)

    def forgotten_predecessors(self, _identity):
        return ()

    def correction_relationships(self, _identity, **_page):
        return SimpleNamespace(rows=(), total=0, corrections=0)

    def correction_chain(self, _identity):
        return ()

    def subject_events_for_record(self, identity):
        return deepcopy(self._events) if identity == self._record.id else []

    def undone_effects(self, record_ids):
        return {identity: UndoneEffects() for identity in record_ids}

    def undone_effects_for_record(self, identity):
        return self.undone_effects((identity,))[identity]

    def name_published_round(self):
        return None  # No code name check has published a result yet.

    def name_round_assertions(self, _round_id, _record_ids):
        return frozenset()

    def name_round_names(self, _round_id, _record_ids):
        return {}

    def timeline_participants(self, _events):
        return {}  # The fixture admits only events outside correction history.

    def latest_transition_for_record(self, _identity, *, after=0):
        return None

    def facet_labels(self, digests, *, contract):
        return self._label_reader(digests, contract=contract) if self._label_reader is not None else {}
