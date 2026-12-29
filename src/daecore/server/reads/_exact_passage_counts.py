"""Counts of the passages a selection holds, taken in SQL from the facts stored about each."""
from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

from daecore.memory.filtering import Filters
from daecore.read_vocabulary import INAPPLICABLE
from daecore.server.reads.dating import DATE_DIMENSIONS, DateBuckets
from daecore.storage.index.text_match import TextMatcher

from . import _exact_reports as reports
from ._exact_population import (
    FACT_SIZE_SQL,
    PASSAGE_PATH_SQL,
    PASSAGE_SIZE_SQL,
    corpus_predicate,
    dates_hold_few,
    fact_groups,
    passage_body,
)
from ._exact_types import check_deadline

# What a passage is counted by besides its date, as the facts hold it.
_FACT_COLUMNS = {'origin_workspace': 'c.workspace_id', 'document': 'c.source_path', 'size': FACT_SIZE_SQL}


class PassageCounts:
    """Count the passages a selection holds, whole and by group.

    ``confirmed_ids`` are the passages whose words were confirmed, when the
    selection asks for words; ``measured`` gives each count the tally of its
    passages' sizes.
    """

    def __init__(self, searcher, selection, filters: Filters, *, dates: DateBuckets | None, measured: bool,
                 confirmed_ids: list[str] | None):
        self.conn, self.selection, self.filters = searcher.conn, selection, filters
        self.dates, self.measured, self.confirmed_ids = dates, measured, confirmed_ids

    def counted(self, dimensions: tuple[str, ...]) -> dict[str, Any]:
        """The total and its groups by ``dimensions``.

        SQL counts the passages once by the values it stores, and each is then placed in its buckets.
        """
        with self.dates.reading(self.conn) if self.dates is not None else nullcontext():
            rows = (self._looked_up if self._seeks_rows(dimensions) else self._from_facts)(dimensions).fetchall()
        return reports.folded_counts(rows, dimensions, reports.stored_folds(self.dates), measured=self.measured)

    def _seeks_rows(self, dimensions: tuple[str, ...]) -> bool:
        """Whether the selection names its passages closely enough to look each one up: by words, a file or, when
        nothing asks for a size or a file, a short range of dates."""
        filters = self.filters
        stored = self.measured or filters.size is not None or bool({'size', 'document'} & set(dimensions))
        return (self.confirmed_ids is not None or filters.source_path is not None
                or filters.recorded is not None and not stored and dates_hold_few(self.conn, filters, self.selection))

    def _grouped(self, relation: str, where: str, params: list[Any], values: Mapping[str, str],
                 dimensions: tuple[str, ...], *, alias: str = 'c', given: str = '', records: str = 'COUNT(*)'):
        """The selection's rows by each dimension's stored value and, when it is measured, their size."""
        # A passage is always current; a fact it cannot carry counts as inapplicable.
        values = {'id_prefix': "'corp_'", 'state': "'current'", **values,
                  **(dict.fromkeys(DATE_DIMENSIONS, self.dates.sql(alias)) if self.dates is not None else {})}
        selected = [values.get(dimension, f"'{INAPPLICABLE}'") for dimension in dimensions]
        selected.append(values['size'] if self.measured else 'NULL')
        by = [value for value in dict.fromkeys(selected) if value != 'NULL' and not value.startswith("'")]
        return self.conn.execute(f"{given} SELECT {', '.join(selected)}, {records} FROM {relation} WHERE {where}"
                                 + (f" GROUP BY {', '.join(by)}" if by else ''), params)

    def _looked_up(self, dimensions):
        clauses, params = corpus_predicate(self.filters, self.selection)
        relation = 'search_occurrences c'
        if self.confirmed_ids is not None:
            # The join order is fixed so that each confirmed passage is looked up; the workspace is never read whole.
            relation = f'json_each(?) confirmed CROSS JOIN {relation} ON c.id = confirmed.value'
            params = [json.dumps(self.confirmed_ids), *params]
        values = {'origin_workspace': 'c.workspace_id', 'document': PASSAGE_PATH_SQL, 'size': PASSAGE_SIZE_SQL}
        return self._grouped(relation, ' AND '.join(clauses), params, values, dimensions)

    def _from_facts(self, dimensions):
        """Read the one index that holds every fact a passage is counted by, without opening a passage."""
        wanted = {*dimensions, *(('size',) if self.measured else ())}
        columns = {name: value for name, value in _FACT_COLUMNS.items() if name in wanted}
        groups, dates, params = fact_groups(self.filters, self.selection, columns, by_date=bool(DATE_DIMENSIONS & wanted))
        return self._grouped('held', dates, params, {name: name for name in columns}, dimensions,
                             alias='held', given=groups, records='SUM(records)')


def confirmed_passages(searcher, selection, filters, *, deadline, clock) -> list[str]:
    """The passages whose own words hold the words asked for. Confirmed once: every aggregate and the link-file
    population use these ids."""
    from daecore.storage.index.payloads import TEXT_BATCH, hydrate_text_rows

    clauses, params = corpus_predicate(filters, selection)
    relation = 'search_occurrences c'
    if (membership := searcher.exact_membership(filters.query)) is not None:
        relation = f'daecore_matches(?) m CROSS JOIN {relation} ON c.atom_id=m.atom_id'
        params = [membership, *params]
    candidates = searcher.conn.execute(
        f'SELECT p.id, p.content_ref, p.header_length FROM {relation} CROSS JOIN chunks p ON p.id=c.id '
        f"WHERE {' AND '.join(clauses)}", params)
    confirmed = []
    with TextMatcher() as matcher:
        while rows := candidates.fetchmany(TEXT_BATCH):
            for row in hydrate_text_rows(searcher.conn, rows):
                check_deadline(clock, deadline)
                if matcher.matches(filters.query, passage_body(row)):
                    confirmed.append(str(row['id']))
    return confirmed
