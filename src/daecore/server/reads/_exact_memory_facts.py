"""The facts a count reads of the memory it selects, and who contributed to each memory."""
from __future__ import annotations

import json
import time
from collections.abc import Mapping
from contextlib import closing, nullcontext
from typing import Any

from daecore.classifier.labels import strong_facets
from daecore.memory.canonical.correction_reads import contribution_metadata_sql
from daecore.memory.filter_sql import (
    EVENT_TYPE_ACTION,
    NOTE_ACTION,
    contribution_sql,
    note_field,
    note_rows,
)
from daecore.memory.filtering import Filters, within
from daecore.memory.records.schema import workspace_origins
from daecore.read_vocabulary import (
    INAPPLICABLE,
    LATEST_RETURN,
    NO_RETURNS,
    RETURN_CLIENT,
    RETURN_COUNTS,
    RETURN_GROUPS,
    RETURN_MONTH,
    bucket,
    return_client_bucket,
)
from daecore.server.reads.dating import DATE_DIMENSIONS, DateBuckets
from daecore.storage.index.text_match import TextMatcher

from ._exact_population import (
    MemoryColumns,
    MemoryPopulation,
    matched_note,
    stored_body,
    stored_notes,
)
from ._exact_types import IncompleteCount, check_deadline


class _MemoryFactProjection:
    """Decode only the fields the requested memory reports will use."""

    def __init__(self, include, dimensions, dates=None, measured=None, sized=False):
        self.dates = dates
        self.measured = measured
        self.size = 'size' in dimensions
        # A size a condition, a split or a measure reads. One that cannot be read leaves the count incomplete.
        self.reads_size = self.size or sized or measured == 'size'
        self.date_dimensions = tuple(dimension for dimension in dimensions if dimension in DATE_DIMENSIONS)
        self.loose = 'labels' in include or 'classification' in include or 'label' in dimensions
        self.strict = 'labels' in include or 'strict_label' in dimensions
        self.classification = 'classification' in include
        self.citations = 'citations' in include
        self.counts_citations = self.citations or measured == 'citations'
        self.retirement = 'retired_how' in dimensions
        self.return_groups = [name for name in dimensions if name in RETURN_GROUPS]
        columns = {RETURN_CLIENT: 'return_clients', RETURN_MONTH: LATEST_RETURN}
        self.return_fields = tuple(dict.fromkeys(columns.get(name, name) for name in (*self.return_groups, measured)
                                                 if name in RETURN_GROUPS))

    def return_values(self, row, owned):
        values = {}
        for group in self.return_groups:
            if not owned:
                values[group] = [INAPPLICABLE]
            elif group == RETURN_MONTH:
                at = row[LATEST_RETURN]
                values[group] = self.dates.keys('month', self.dates.day(at, 'instant') if at else None)
            elif group == RETURN_CLIENT:
                clients = json.loads(row['return_clients'] or '[]')
                values[group] = [return_client_bucket(client) for client in clients] or [NO_RETURNS]
            else:
                values[group] = [bucket(group, row[group] or 0)]
        if self.measured in RETURN_COUNTS:
            values['measured'] = row[self.measured] or 0
        return values

    def project(self, row):
        from daecore.memory.records.schema import revision_is_current

        owned = str(row['origin']) == 'authored'
        current = revision_is_current(invalid_at=row['invalid_at'], superseded_by=row['superseded_by'],
                                      pending_winner_for=row['pending_winner_for'])
        if self.reads_size and row['size'] is None:
            # A mirrored frame the record's reader refuses: a page omits the record as unreadable.
            return None
        # A memory is always dated, by an instant.
        day = self.dates.day(str(row['recorded_key']), 'instant') if self.date_dimensions else None
        facets = json.loads(row['content_types']) if self.loose and row['content_types'] else []
        posteriors = (json.loads(row['facet_posteriors'])
                      if (self.strict or self.classification) and row['facet_posteriors'] else None)
        return {
            'id': str(row['id']), 'type': 'owned' if owned else 'imported', 'current': current,
            'facets': facets,
            # None means the current classifier did not score the record.
            'strict_facets': strong_facets({
                'facet_posteriors': posteriors, 'classifier_version': row['classifier_version'],
                'tau_version': row['tau_version'],
            }) if self.strict else None,
            'source_provider': row['source_provider'],
            'retired_how': row['retired_how'] if self.retirement else None,
            'workspace_ids': workspace_origins(row['workspace_id'], json.loads(row['corroboration_origins'] or '[]')),
            # The same predicate browse items and inspect derive from.
            'labeled': row['label_input_digest'] is not None if self.classification else None,
            'cited': int(row['citation_count'] or 0) > 0 if self.citations else None,
            **{dimension: self.dates.keys(dimension, day) for dimension in self.date_dimensions},
            **self.return_values(row, owned),
            **({'size': bucket('size', int(row['size']))} if self.size else {}),
            **({'measured': int(row['size'])} if self.measured == 'size' else {}),
            **({'measured': int(row['citation_count'] or 0)} if self.measured == 'citations' else {}),
        }


class MemoryFacts:
    """Confirm the memory population and gather the facts its counts and reports use.

    ``measured`` names the number each fact carries for a measure, and
    ``link_rows`` the condition and link splits whose links a count of links
    reads: each fact then carries its links' split values.
    """

    def __init__(self, population: MemoryPopulation, *, include: frozenset[str], dimensions: tuple[str, ...],
                 dates: DateBuckets | None = None, measured: str | None = None,
                 link_rows: tuple[Mapping[str, Any], tuple[str, ...]] | None = None):
        filters = population.filters
        self.population, self.filters = population, filters
        self.link_read, self.name_read = population.link_read, population.name_read
        self.dimensions, self.measured, self.link_rows = dimensions, measured, link_rows
        self.projects = population.snapshot.link_roots().projects
        self.projection = _MemoryFactProjection(include, dimensions, dates, measured,
                                                sized=filters.size is not None)
        # A memory's lineage is read from its correction history, one component at a time.
        self.lineage = None
        if filters.lineage_members is not None or 'lineage_members' in (*dimensions, measured):
            from daecore.memory.read_facts import MemoryRead

            self.lineage = MemoryRead(population.snapshot.reader)

    def read(self, *, deadline: float, clock=time.monotonic) -> list[dict[str, Any]]:
        """The facts of every memory of the population, read before ``deadline``."""
        filters, link_read, projection = self.filters, self.link_read, self.projection
        facts: list[dict[str, Any]] = []
        if self.name_read is not None:
            self.name_read.prepare()
        columns = MemoryColumns(
            payload=link_read is not None, body=filters.query is not None, citations=projection.counts_citations,
            retirement=projection.retirement, size=projection.reads_size,
            return_fields=projection.return_fields if 'mem_' in filters.lanes else ())
        with closing(self.population.rows(columns, order='oldest_first')) as cursor, (
                TextMatcher() if filters.query else nullcontext()
        ) as matcher:
            for batch in iter(lambda: cursor.fetchmany(500), []):
                if link_read is not None:
                    link_read.prefetch([str(row['id']) for row in batch])
                for row in batch:
                    check_deadline(clock, deadline)
                    fact = self._fact(row, matcher)
                    if fact is not None:
                        facts.append(fact)
                check_deadline(clock, deadline)
        return facts

    def _fact(self, row, matcher) -> dict[str, Any] | None:
        """The facts of one candidate row, or None when its record is outside the population."""
        filters, link_read, name_read = self.filters, self.link_read, self.name_read
        # Metadata eligibility is shared with paging. A text predicate
        # confirms the framing-free body, or one note, before it contributes a count.
        if filters.query and not matcher.matches(filters.query, self._body(row)):
            notes = stored_notes(row)
            if notes is None:
                raise IncompleteCount('a candidate memory note could not be read')
            if matched_note(matcher, filters.query, notes) is None:
                return None
        record = self._record(row) if link_read is not None else None
        if link_read is not None and not link_read.matches(record):
            return None
        members = self.lineage.lineage_members(str(row['id'])) if self.lineage is not None else None
        if filters.lineage_members is not None and not within(members, filters.lineage_members):
            return None
        fact = self.projection.project(row)
        if fact is not None:
            fact['workspace_ids'] = frozenset(self.projects.scope(origin) for origin in fact['workspace_ids'])
        if fact is None:
            raise IncompleteCount('a memory record could not be read')
        if 'lineage_members' in self.dimensions:
            fact['lineage_members'] = bucket('lineage_members', members)
        if self.measured == 'lineage_members':
            fact['measured'] = members
        if name_read is not None:
            fact['named_files'] = name_read.files(fact['id'])
        if link_read is not None and link_read.split is not None:
            fact['link_keys'] = link_read.split_keys(record)
        if self.link_rows is not None:
            fact['link_rows'] = link_read.row_values(record, *self.link_rows)
        return fact

    @staticmethod
    def _body(row) -> str:
        body = stored_body(row)
        if body is None:
            raise IncompleteCount('a candidate memory body could not be read')
        return body

    @staticmethod
    def _record(row):
        from daecore.memory.records.schema import MemoryRecord

        try:
            return MemoryRecord.from_dict(json.loads(row['payload']))
        except (KeyError, TypeError, ValueError) as exc:
            raise IncompleteCount('a candidate memory could not be read for its links') from exc


def contributions(reader, record_ids: set[str], *, deadline: float, include_contributors: bool,
                   filters: Filters, clock=time.monotonic) -> dict[str, list[dict[str, Any]]]:
    """Every retained contribution event of the population, correlated per
    event, and with contributors each current note by its last writer.

    Each one says whether it is a contribution the ``contributed_by``
    condition asks for, by the same SQL that selected the records. Events and
    notes are read by record id in chunks, so the work is bounded by the
    population rather than the whole store, and the time budget is checked
    before each chunk and each row.
    """
    conn = reader._connection()
    ordered = sorted(record_ids)
    out: dict[str, list[dict[str, Any]]] = {}
    for start in range(0, len(ordered), 500):
        check_deadline(clock, deadline)
        for sql, params in _contribution_queries(ordered[start:start + 500], filters, include_contributors):
            with closing(conn.execute(sql, params)) as rows:
                for row in rows:
                    check_deadline(clock, deadline)
                    kind = row['kind']
                    out.setdefault(str(row['record_id']), []).append({
                        'action': NOTE_ACTION if kind is None else EVENT_TYPE_ACTION[str(kind)],
                        'client': row['client'], 'model': row['model'],
                        'creator': kind == 'created', 'matched': bool(row['matched']),
                    })
    return out


def _contribution_queries(chunk: list[str], filters: Filters, include_contributors: bool) -> list[tuple[str, tuple]]:
    """The reads of one chunk of records: their events, and with contributors their current notes."""
    event_types = tuple(EVENT_TYPE_ACTION) if include_contributors else ('created',)
    matched = {source: (contribution_sql(filters, source) or ('0', []))
               if filters.contributed_by is not None else ('1', []) for source in ('event', 'note')}
    marks = ','.join('?' for _ in chunk)
    metadata = contribution_metadata_sql() if include_contributors else "json_extract(e.payload,'$.metadata')"
    queries = [(
        f"SELECT record_id, event_type AS kind, json_extract({metadata}, '$.client') AS client, "
        f"json_extract({metadata}, '$.model') AS model, ({matched['event'][0]}) AS matched FROM events e "
        f"WHERE record_id IN ({marks}) AND event_type IN ({','.join('?' for _ in event_types)}) "
        'GROUP BY record_id, event_type, client, model, matched ORDER BY MIN(rowid)',
        (*matched['event'][1], *chunk, *event_types),
    )]
    if include_contributors:
        queries.append((
            f"SELECT rec.id AS record_id, NULL AS kind, {note_field('client')} AS client, "
            f"{note_field('model')} AS model, ({matched['note'][0]}) AS matched "
            f"FROM records rec CROSS JOIN {note_rows('rec.payload')} "
            f'WHERE rec.id IN ({marks}) GROUP BY rec.id, client, model, matched ORDER BY rec.id',
            (*matched['note'][1], *chunk),
        ))
    return queries
