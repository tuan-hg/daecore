"""Counts of the passages a selection holds, taken in SQL over the search view."""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from datetime import date
from itertools import product
from typing import Any

from daecore.memory.filtering import Filters
from daecore.read_vocabulary import INAPPLICABLE, bucket
from daecore.request_deadline import check_read_budget
from daecore.server.reads.dating import DATE_DIMENSIONS, DateBuckets
from daecore.storage.index.text_match import TextMatcher

from . import _exact_reports as reports
from ._exact_population import (
    PASSAGE_PATH_SQL,
    PASSAGE_SIZE_SQL,
    corpus_predicate,
    corpus_rows,
    passage_body,
)
from ._exact_types import check_deadline


class PassageCounts:
    """Count the passages a selection holds, whole and by group, in SQL over the search view.

    ``confirmed_ids`` are the passages whose words were confirmed, when the
    selection asks for words; ``measured`` gives each count the tally of its
    passages' sizes.
    """

    def __init__(self, searcher, selection, filters: Filters, *, dates: DateBuckets | None, measured: bool,
                 confirmed_ids: list[str] | None):
        self.conn, self.dates, self.measured = searcher.conn, dates, measured
        clauses, params = corpus_predicate(filters, selection)
        self.relation = 'search_occurrences c'
        if confirmed_ids is not None:
            # The join order is fixed so that each confirmed passage is looked up; the workspace is never read whole.
            self.relation = f'json_each(?) confirmed CROSS JOIN {self.relation} ON c.id = confirmed.value'
            params = [json.dumps(confirmed_ids), *params]
        self.where, self.params = ' AND '.join(clauses), params

    def counted(self, dimensions: tuple[str, ...]) -> dict[str, Any]:
        """The total and its groups by ``dimensions``."""
        total = int(self.conn.execute(f'SELECT COUNT(*) FROM {self.relation} WHERE {self.where}',
                                      self.params).fetchone()[0])
        counted = {'total': total, 'groups': self.groups(dimensions) if dimensions else []}
        if self.measured:
            # Every passage once, whatever the groups: a record in two overlapping buckets is still one record.
            (whole,) = self.groups(()) or [{'tally': reports.Tally()}]
            counted['tally'] = whole['tally']
        return counted

    def groups(self, dimensions: tuple[str, ...]) -> list[dict[str, Any]]:
        """Count requested joint values on occurrences, under the existing SQL budget.

        A grouping by date is counted per local day and each day then folded into
        its buckets: a passage has one day, so the sums stay exact. A measured
        count is taken per stored size the same way and gives each bucket the
        tally of its passages' sizes.
        """
        dates, measured = self.dates, self.measured
        # A passage is always current; a fact it cannot carry counts as inapplicable.
        expressions = {'id_prefix': "'corp_'", 'state': "'current'", 'origin_workspace': 'c.workspace_id',
                       'document': PASSAGE_PATH_SQL, 'size': PASSAGE_SIZE_SQL}
        # A value SQL groups by as stored and Python then places in its buckets: a day, or a size.
        folds = {'size': lambda value: [bucket('size', int(value))]}
        by_date = any(dimension in DATE_DIMENSIONS for dimension in dimensions)
        if by_date:
            expressions.update(dict.fromkeys(DATE_DIMENSIONS, dates.sql('c')))
            folds.update({dimension: (lambda value, dimension=dimension: dates.keys(
                dimension, None if value is None else date.fromisoformat(value))) for dimension in DATE_DIMENSIONS})
        selected = [expressions.get(dimension, f"'{INAPPLICABLE}'") for dimension in dimensions]
        selected += [PASSAGE_SIZE_SQL] if measured else []
        columns = ', '.join(str(index + 1) for index in range(len(selected)))
        with dates.reading(self.conn) if by_date else nullcontext():
            rows = self.conn.execute(
                f"SELECT {', '.join([*selected, 'COUNT(DISTINCT c.id)'])} FROM {self.relation} "
                f"WHERE {self.where}" + (f' GROUP BY {columns}' if selected else ''),
                self.params,
            ).fetchall()
        return _folded(rows, dimensions, folds, measured=measured)


def _folded(rows, dimensions: tuple[str, ...], folds: Mapping[str, Callable[[Any], list]], *,
            measured: bool) -> list[dict[str, Any]]:
    """Grouped SQL rows as buckets: each stored value placed in the buckets its fold names."""
    counted: Counter[tuple] = Counter()
    tallies: dict[tuple, reports.Tally] = {}
    for row in rows:
        check_read_budget()
        *grouped, records = tuple(row)
        size = grouped.pop() if measured else None
        values = [folds[dimension](value) if dimension in folds else [value]
                  for dimension, value in zip(dimensions, grouped, strict=True)]
        for key in product(*values):
            counted[key] += int(records)
            if measured and records:
                tallies.setdefault(key, reports.Tally()).add(int(size), int(records))
    return [{'key': dict(zip(dimensions, key, strict=True)), 'records': records,
             **({'tally': tallies.get(key, reports.Tally())} if measured else {})}
            for key, records in counted.items()]


def confirmed_passages(searcher, selection, filters, *, deadline, clock):
    """Confirm once; every aggregate and the link-file population use these ids."""
    from daecore.storage.index.payloads import hydrate_text_rows

    membership = searcher.exact_membership(filters.query)
    confirmed = []
    after = None
    with TextMatcher() as matcher:
        while True:
            check_deadline(clock, deadline)
            rows = corpus_rows(searcher, selection, filters, order='oldest_first', after=after,
                                limit=100, membership=membership)
            for row in hydrate_text_rows(searcher.conn, rows):
                check_deadline(clock, deadline)
                if matcher.matches(filters.query, passage_body(row)):
                    confirmed.append(str(row['id']))
                after = str(row['recorded_key']), str(row['id'])
            if len(rows) < 100:
                return confirmed
