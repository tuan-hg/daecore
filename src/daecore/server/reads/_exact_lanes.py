"""The lanes a page reads: memory, passages and whole documents.

Each lane fetches its ordered rows a batch at a time and turns a row into the
page's entry for it, a confirmed match or an omission, or into nothing when the
record does not meet a condition only its text or links can decide.
"""
from __future__ import annotations

import json
from bisect import bisect_left, bisect_right

from daecore.classifier.labels import classification_state, evidence_roles
from daecore.documents.excerpts import unframed_text
from daecore.evidence_dates import passage_basis
from daecore.memory.filtering import within
from daecore.memory.records.annotations import annotation_previews
from daecore.memory.records.origin_rights import recorded_time
from daecore.request_deadline import check_read_budget
from daecore.server.reads.attribution import read_creators

from ._exact_documents import document_match, document_number, document_rows
from ._exact_population import (
    MemoryColumns,
    MemoryPopulation,
    corpus_rows,
    lifecycle_and_tier,
    matched_note,
    passage_body,
)
from ._exact_types import Creator, ExactMatch, Omission, Position, RecordFacts


class MemoryLane:
    name = 'memory'

    def __init__(self, snapshot, request, selection, *, now_text, matcher, positions):
        from daecore.memory.policy import record_is_consented
        from daecore.memory.read_facts import MemoryRead
        from daecore.retrieval.name_history import current_name_support
        from daecore.server.reads.links import support_view

        self.snapshot, self.request = snapshot, request
        self.now_text, self.matcher = now_text, matcher
        self.positions = positions
        self.memory_read = MemoryRead(snapshot.reader, citations=support_view(
            snapshot.searcher.conn if snapshot.searcher is not None else None,
            selection.workspace_ids, snapshot.policy, roots=snapshot.link_roots()),
            names=current_name_support(snapshot.reader, snapshot.searcher.conn if snapshot.searcher is not None else None),
            admit=lambda record: record_is_consented(record, snapshot.policy['consent']))
        self.link_read = snapshot.link_read(request.where, selection, counting='link_counts' in request.include)
        self.name_read = snapshot.name_read(request.where)
        self.population = MemoryPopulation(snapshot, request.where, now_text, self.link_read, self.name_read)

    def fetch(self, after, size, *, sized=False):
        return self.population.rows(
            MemoryColumns(size=sized), order=self.request.direction,
            after=(after.sort_at, after.id) if after else None, limit=size,
        ).fetchall()

    def valued(self):
        """Every memory of the selection, each with the number the request orders by."""
        by = self.request.by
        for row in self.fetch(None, None, sized=by == 'size'):
            check_read_budget()
            if by == 'lineage_members':
                yield row, self.memory_read.lineage_members(str(row['id']))
            elif by == 'size':
                # A size the record's reader refuses sorts as none; the page names the record as unreadable.
                yield row, int(row['size'] or 0)
            else:
                yield row, int(row['citation_count'] or 0)

    def project(self, rows):
        creators = read_creators(self.snapshot.reader, [str(row['id']) for row in rows])
        for start in range(0, len(rows), self.positions):
            batch = rows[start:start + self.positions]
            if self.link_read is not None:
                self.link_read.prefetch([str(row['id']) for row in batch])
            for row in batch:
                check_read_budget()
                yield row, self._entry(row, creators)

    def _entry(self, row, creators):
        """The page's entry for one row: the record read whole and confirmed, None when a condition its
        words, links, named files or lineage decide does not hold, or an omission when it cannot be read."""
        from daecore.memory.canonical.errors import MemoryStoreIntegrityError
        from daecore.memory.records.origin_rights import mirrored_header_length

        position = Position(str(row['recorded_key']), str(row['id']))
        try:
            observation = self.snapshot.reader.observe_record(position.id)
        except MemoryStoreIntegrityError:
            observation = None
        if observation is None:
            return Omission(position, 'memory_record_unreadable')
        record = observation.record
        body = unframed_text(record.content, mirrored_header_length(record))
        query = self.request.where.query
        span = self.matcher.first_span(query, body) if query else None
        note = None
        if query is not None and span is None:
            note = matched_note(self.matcher, query, annotation_previews(record))
            if note is None:
                return None
        if not self._holds(record):
            return None
        return ExactMatch(position.id, position, body, span, self._facts(row, observation, creators.get(position.id)),
                          matched_note=note)

    def _holds(self, record) -> bool:
        """Whether the record meets the conditions on its links, named files and lineage."""
        lineage = self.request.where.lineage_members
        if self.link_read is not None and not self.link_read.matches(record):
            return False
        if self.name_read is not None and not self.name_read.matches(record.id):
            return False
        return lineage is None or within(self.memory_read.lineage_members(record.id), lineage)

    def _facts(self, row, observation, creator) -> RecordFacts:
        from daecore.memory.records.schema import revision_is_current
        from daecore.time_utils import format_time

        snapshot, record = self.snapshot, observation.record
        link_read, name_read = self.link_read, self.name_read
        owned = str(row['origin']) == 'authored'
        roles = evidence_roles({'facet_posteriors': json.loads(row['facet_posteriors']) if row['facet_posteriors'] else None,
                                'classifier_version': row['classifier_version'], 'tau_version': row['tau_version']})
        lifecycle, tier = lifecycle_and_tier(row, owned=owned, now_text=self.now_text)
        recorded_at, time_basis = recorded_time(record.origin, record.created_at, record.metadata)
        return RecordFacts(
            kind='owned_memory' if owned else 'source_projection', recorded_at=recorded_at,
            time_basis=time_basis, time_precision='instant',
            current=revision_is_current(invalid_at=row['invalid_at'], superseded_by=row['superseded_by'],
                                        pending_winner_for=row['pending_winner_for']),
            roles=tuple(roles) if roles is not None else None,
            content_types=tuple(json.loads(row['content_types'])) if row['content_types'] else None,
            workspace_id=row['workspace_id'], source_provider=row['source_provider'] if not owned else None,
            created_by=Creator(creator.get('client'), creator.get('model')) if creator else None,
            classification=(classification_state(contract=snapshot.contract,
                                                 labeled=row['label_input_digest'] is not None).value
                            if snapshot.labels_readable else None),
            citations=int(row['citation_count'] or 0) if owned else None,
            lifecycle=lifecycle if owned else None, tier=tier if owned else None,
            invalid_at=format_time(record.invalid_at) if record.invalid_at else None,
            memory_revision=observation.memory_revision,
            memory_facts=self.memory_read.facts(observation),
            named_file=next(iter(name_read.files(record.id)), None) if name_read else None,
            named_file_match=next(iter(name_read.files(record.id).values()), None) if name_read else None,
            link_counts=link_read.link_counts(record.id) if link_read else None,
        )


class PassageLane:
    name = 'corpus'

    def __init__(self, snapshot, request, selection, *, matcher, calendar, positions):
        self.snapshot, self.request, self.selection = snapshot, request, selection
        self.matcher, self.calendar, self.positions = matcher, calendar, positions
        query = request.where.query
        self.membership = snapshot.searcher.exact_membership(query) if query else None

    def fetch(self, after, size):
        return corpus_rows(
            self.snapshot.searcher, self.selection, self.request.where, order=self.request.direction,
            after=(after.sort_at, after.id) if after else None, limit=size,
            membership=self.membership, calendar=self.calendar, contract=self.snapshot.label_contract,
        )

    def valued(self):
        """Every passage of the selection with its size, the one number a passage carries."""
        for row in self.fetch(None, None):
            check_read_budget()
            yield row, int(row['content_length']) - int(row['header_length'])

    def project(self, rows):
        from daecore.storage.index.payloads import hydrate_text_rows

        # Text is read as rows are consumed, so a scan that stops early reads
        # little past its last position.
        for start in range(0, len(rows), self.positions):
            for row in hydrate_text_rows(self.snapshot.searcher.conn, rows[start:start + self.positions]):
                check_read_budget()
                yield row, self._entry(row)

    def _entry(self, row):
        """The page's entry for one passage, or None when its own words do not hold the words asked for."""
        snapshot, query = self.snapshot, self.request.where.query
        body = passage_body(row)
        span = self.matcher.first_span(query, body) if query else None
        if query is not None and span is None:
            return None
        position = Position(str(row['recorded_key']), str(row['id']))
        roles = evidence_roles({**row, 'facet_posteriors': json.loads(row['facet_posteriors']) if row['facet_posteriors'] else None})
        types = row.get('content_types')
        facts = RecordFacts(
            kind='source_projection', recorded_at=row['timeline_at'],
            time_basis=passage_basis(row['timeline_basis'], row['stored_basis']),
            time_precision=row['timeline_precision'], current=True,
            roles=tuple(roles) if roles is not None else None,
            content_types=tuple(json.loads(types)) if types else None,
            classification=(classification_state(contract=snapshot.contract,
                                                 labeled=row['label_input_digest'] is not None).value
                            if snapshot.labels_readable else None),
            workspace_id=row['workspace_id'], source_path=row['source_path'], section_path=row['section_path'],
        )
        return ExactMatch(position.id, position, body, span, facts)


class DocumentLane:
    name = 'documents'

    def __init__(self, snapshot, request, selection, *, matcher, calendar):
        self.snapshot, self.request, self.selection = snapshot, request, selection
        self.matcher, self.calendar = matcher, calendar
        self.link_read = snapshot.link_read(request.where, selection, counting='link_counts' in request.include)

    def fetch(self, after, size):
        return document_rows(
            self.snapshot, self.selection, self.request.where, order=self.request.direction,
            after=(after.sort_at, after.id) if after else None, limit=size, calendar=self.calendar,
            count_passages=self.request.by == 'passages',
        )

    def valued(self):
        """Every document of the selection, each with the number the request orders by."""
        for row in self.fetch(None, None):
            check_read_budget()
            yield row, document_number(self.snapshot.searcher.conn, row, self.request.by)

    def project(self, rows):
        # A file's text is read as its row is consumed, so a scan that stops early reads no further file.
        for row in rows:
            check_read_budget()
            yield row, document_match(self.snapshot.searcher.conn, row, matcher=self.matcher,
                                      query=self.request.where.query, size=self.request.where.size,
                                      link_read=self.link_read)


def number_position(value: int) -> str:
    """A number as a sort position: its digits padded, so text order is number order."""
    return f'{value:020d}'


class ByNumber:
    """A lane listed in the order of a number in place of its date.

    No index holds that order, so the lane's whole selection is valued and
    sorted once for the page, and each fetch serves the rows past a position.
    A row's position is its number, with its id to tell equal numbers apart.
    """

    def __init__(self, lane, *, descending):
        self.lane, self.name, self.descending = lane, lane.name, descending
        self._positions: list[tuple[str, str]] | None = None
        self._rows: list = []

    @property
    def ordered(self) -> bool:
        """Whether the lane's whole selection was valued and sorted before the read stopped."""
        return self._positions is not None

    def fetch(self, after, size):
        if self._positions is None:
            valued = sorted(((number_position(value), str(row['id'])), row) for row, value in self.lane.valued())
            self._rows = [row for _, row in valued]
            self._positions = [position for position, _ in valued]
        # Positions run from the smallest up; a descending list reads them from the end.
        if self.descending:
            end = len(self._positions) if after is None else bisect_left(self._positions, (after.sort_at, after.id))
            chosen = range(end - 1, max(end - size, 0) - 1, -1)
        else:
            start = 0 if after is None else bisect_right(self._positions, (after.sort_at, after.id))
            chosen = range(start, min(start + size, len(self._positions)))
        return [{**{key: self._rows[index][key] for key in self._rows[index].keys()},
                 'recorded_key': self._positions[index][0]} for index in chosen]

    def project(self, rows):
        return self.lane.project(rows)
