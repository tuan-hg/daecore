"""Counts of the passages a selection holds, taken in SQL over the search view."""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from datetime import date
from itertools import product
from typing import Any

from daecore.classifier.facets import CLASSIFIER_LABELS
from daecore.classifier.labels import (
    label_expressions,
    scored_sql,
    strict_labels,
    strong_facet_sql,
)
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
    corpus_relation,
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

    def __init__(self, searcher, selection, filters: Filters, *, contract: str | None,
                 dates: DateBuckets | None, measured: bool, confirmed_ids: list[str] | None):
        self.conn, self.dates, self.measured = searcher.conn, dates, measured
        clauses, params = corpus_predicate(filters, selection, contract=contract)
        if confirmed_ids is not None:
            clauses.append('c.id IN (SELECT value FROM json_each(?))')
            params.append(json.dumps(confirmed_ids))
        self.where, self.params = ' AND '.join(clauses), params
        self.relation, self.relation_params = corpus_relation(contract)

    def counted(self, dimensions: tuple[str, ...], include: frozenset[str]) -> dict[str, Any]:
        """The total, its groups by ``dimensions``, and the label counts when ``include`` asks for them."""
        total = int(self.conn.execute(f'SELECT COUNT(*) FROM {self.relation} WHERE {self.where}',
                                      (*self.relation_params, *self.params)).fetchone()[0])
        counted = {'total': total, 'groups': self.groups(dimensions) if dimensions else []}
        if self.measured:
            # Every passage once, whatever the groups: a record in two overlapping buckets is still one record.
            (whole,) = self.groups(()) or [{'tally': reports.Tally()}]
            counted['tally'] = whole['tally']
        if 'labels' in include:
            counted.update(self._labels(total))
        return counted

    def _labels(self, total: int) -> dict[str, Any]:
        """The passages under each stored label, and under each label of the strict cut."""
        relation, where, params = self.relation, self.where, (*self.relation_params, *self.params)
        by_facet = {
            str(row[0]): int(row[1]) for row in self.conn.execute(
                f'SELECT ct.value, COUNT(DISTINCT c.id) FROM {relation}, json_each(label.content_types) ct '
                f'WHERE {where} GROUP BY ct.value', params,
            )
        }
        # The strict cut of the same occurrences in one pass: one count per
        # label, and the occurrences the current classifier never scored
        # under a null label.
        labels = strict_labels()
        counters: list[str] = []
        counter_params: list[Any] = []
        for facet in labels:
            strong, strong_params = strong_facet_sql(facet, **label_expressions())
            counters.append(f'SUM(CASE WHEN {strong} THEN 1 ELSE 0 END)')
            counter_params.extend(strong_params)
        scored, scored_params = scored_sql(**label_expressions())
        counters.append(f'SUM(CASE WHEN {scored} THEN 1 ELSE 0 END)')
        counter_params.extend(scored_params)
        counts = self.conn.execute(
            f'SELECT {", ".join(counters)} FROM {relation} WHERE {where}', (*counter_params, *params),
        ).fetchone()
        by_strict_facet: dict[str | None, int] = {
            facet: int(counts[index] or 0) for index, facet in enumerate(labels) if int(counts[index] or 0)
        }
        unscored = total - int(counts[len(labels)] or 0)
        if unscored:
            by_strict_facet[None] = unscored
        return {'by_facet': by_facet, 'by_strict_facet': by_strict_facet}

    def groups(self, dimensions: tuple[str, ...]) -> list[dict[str, Any]]:
        """Count requested joint values on occurrences, under the existing SQL budget.

        Multi-label dimensions expand per occurrence before aggregation. Distinct
        identities prevent repeated stored labels from inflating a bucket; no
        product of marginal counts can reconstruct this correlation. A grouping
        by date is counted per local day and each day then folded into its
        buckets: a passage has one day, so the sums stay exact. A measured
        count is taken per stored size the same way and gives each bucket the
        tally of its passages' sizes.
        """
        dates, measured = self.dates, self.measured
        # A passage is always current; a fact it cannot carry counts as inapplicable.
        expressions = {'id_prefix': "'corp_'", 'state': "'current'", 'origin_workspace': 'c.workspace_id',
                       'document': PASSAGE_PATH_SQL, 'size': PASSAGE_SIZE_SQL}
        labels, joins, join_params = _label_expansion(dimensions)
        expressions.update(labels)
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
                f"{' '.join(joins)} WHERE {self.where}" + (f' GROUP BY {columns}' if selected else ''),
                (*self.relation_params, *join_params, *self.params),
            ).fetchall()
        return _folded(rows, dimensions, folds, measured=measured)


def _label_expansion(dimensions: tuple[str, ...]) -> tuple[dict[str, str], list[str], list[Any]]:
    """The joins that give a passage one row per label it carries, for the label groupings asked for:
    the expression each grouping reads, the joins, and their parameters."""
    expressions, joins, params = {}, [], []
    if 'label' in dimensions:
        joins.append('LEFT JOIN json_each(label.content_types) loose ON 1')
        expressions['label'] = 'loose.value'
    if 'strict_label' in dimensions:
        labels = []
        for facet in CLASSIFIER_LABELS:
            strong, strong_params = strong_facet_sql(facet, **label_expressions())
            labels.append(f"CASE WHEN {strong} THEN '{facet}' END")
            params.extend(strong_params)
        joins.append(f"LEFT JOIN json_each(json_array({', '.join(labels)})) strong ON strong.value IS NOT NULL")
        expressions['strict_label'] = 'strong.value'
    return expressions, joins, params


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


def confirmed_passages(searcher, selection, filters, *, deadline, clock, contract: str | None = None):
    """Confirm once; every aggregate and the link-file population use these ids."""
    from daecore.storage.index.payloads import hydrate_text_rows

    membership = searcher.exact_membership(filters.query)
    confirmed = []
    after = None
    with TextMatcher() as matcher:
        while True:
            check_deadline(clock, deadline)
            rows = corpus_rows(searcher, selection, filters, order='oldest_first', after=after,
                                limit=100, membership=membership, contract=contract)
            for row in hydrate_text_rows(searcher.conn, rows):
                check_deadline(clock, deadline)
                if matcher.matches(filters.query, passage_body(row)):
                    confirmed.append(str(row['id']))
                after = str(row['recorded_key']), str(row['id'])
            if len(rows) < 100:
                return confirmed
