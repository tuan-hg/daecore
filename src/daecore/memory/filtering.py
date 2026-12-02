"""A compiled selection: the closed conditions that exact reads and deliberate memory selection share.

`daecore.memory.filter_request` compiles one from a written request, and
`daecore.memory.filter_sql` writes its SQL over the memory tables.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import date, timedelta
from types import MappingProxyType
from typing import Any

from daecore import read_vocabulary as vocabulary
from daecore.classifier import agent_contract as classifier
from daecore.storage.index.text_match import CompiledQuery
from daecore.time_utils import Calendar, DateSelection


class FilterError(ValueError):
    """An unsupported filter, with the existing public error code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


# Every field a selection can name, the classifier's among them, in one order.
FIELDS = vocabulary.placed(vocabulary.WHERE, classifier.READ_FIELDS, after=classifier.LABEL_FILTERS_FOLLOW)


@dataclass(frozen=True)
class Filters:
    """One compiled, closed filter set. Absent predicates are unrestricted."""

    id_prefix: tuple[str, ...] = vocabulary.RECORDS
    state: str = 'current'
    # How a retired memory ended; any of the named ways.
    retired_how: tuple[str, ...] | None = None
    # Attribution predicates keep only the keys the caller supplied; a
    # supplied null matches unknown attribution explicitly.
    created_by: dict[str, Any] | None = None
    contributed_by: dict[str, Any] | None = None
    source_provider: str | None = None
    recorded_from: str | None = None
    recorded_to: str | None = None
    # The date selections that decide membership. Their outer bounds, which
    # the browse cursor binds, are recorded_from/recorded_to above and
    # contributed_by's from/to.
    recorded: DateSelection | None = None
    contributed: DateSelection | None = None
    returned_by_recall: Mapping[str, Any] | None = None
    return_days: DateSelection | None = None
    last_returned_by_recall: DateSelection | None = None
    times_returned_by_recall: tuple[int | None, int | None] | None = None
    distinct_returns: tuple[int | None, int | None] | None = None
    # Whether the record has a date of its own; memory always has one.
    dated: bool | None = None
    # A rolling span of days ending today. It names no dates until a read
    # knows its instant, so :func:`at_read_day` turns it into ``recorded``.
    recorded_within: str | None = None
    label: str | None = None
    # The cut a label filter selects with: the pinned classifier's contract
    # thresholds over each record's stored posteriors (strict), or the
    # stored recall-leaning labels every record carries (loose).
    strict: bool = True
    # Whether the classifier this installation currently runs scored the
    # record: it stamped the row with both artifact identities and every
    # facet posterior, the precondition of the strict cut. Absent is
    # unrestricted; false lists what ``fetch_stats`` counts as unscored.
    scored: bool | None = None
    origin_workspace: str | None = None
    linked_origins: tuple[str, ...] = ()
    query: CompiledQuery | None = None
    # The compiled link conditions (see compile_links), each of which a
    # record's citations, written links or corrections must meet.
    links: tuple[Mapping[str, Any], ...] | None = None
    named_file: str | None = None
    named_file_match: str | None = None
    # `flagged` selects the memories a code name gone from every workspace flags.
    code_references: str | None = None
    # Numbers, each as the inclusive range asked for; an open end is None.
    size: tuple[int | None, int | None] | None = None
    lineage_members: tuple[int | None, int | None] | None = None
    citations: tuple[int | None, int | None] | None = None
    passages: tuple[int | None, int | None] | None = None
    # The file a passage or a whole document comes from, by its exact path.
    source_path: str | None = None
    # How a whole document was read, and the exact title of a heading it holds.
    format: tuple[str, ...] | None = None
    heading: str | None = None
    public: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        for name in ('created_by', 'contributed_by', 'returned_by_recall', 'links', 'public'):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _freeze(value))

    @property
    def filters_returns(self) -> bool:
        return any(getattr(self, name) is not None for name in (*vocabulary.RETURN_WINDOWS, *vocabulary.RETURN_COUNTS))

    def date_binding(self) -> dict:
        """Bind the written days and their resolved UTC spans, including a repeated or skipped local day."""
        bounds = {}
        for name in ('recorded', 'contributed', 'return_days', 'last_returned_by_recall'):
            dates = getattr(self, name)
            bounds[name] = None if dates is None else [
                [day.isoformat() if day is not None else None for day in dates.days], dates.spans]
        return bounds

    @property
    def wants_memory(self) -> bool:
        return any(prefix in self.lanes for prefix in vocabulary.MEMORY)

    @property
    def wants_corpus(self) -> bool:
        return 'corp_' in self.lanes

    @property
    def wants_documents(self) -> bool:
        return vocabulary.DOCUMENT in self.lanes

    @property
    def wants_sources(self) -> bool:
        """Whether the selection reads the source index: its passages, its whole documents or both."""
        return self.wants_corpus or self.wants_documents

    @property
    def reads_names(self) -> bool:
        """Whether a condition reads the code names memories write: a named file, or flagged ones."""
        return self.named_file is not None or self.code_references is not None

    @property
    def needs_confirmation(self) -> bool:
        """Whether SQL selects candidates that a reader must still confirm.

        Words, links and named files are confirmed in the record. So are two
        numbers no stored column holds: a memory's lineage, and the size of
        a whole document, which is the length of its text.
        """
        return (self.query is not None or self.links is not None or self.named_file is not None
                or self.lineage_members is not None or (self.size is not None and self.wants_documents))

    @property
    def lanes(self) -> tuple[str, ...]:
        """The id prefixes this population selects.

        A condition no record of a kind could meet leaves that kind out of
        the question entirely, so naming it would claim those records were
        considered. A lane that was asked for but could not be opened stays
        named here and is explained by its own notice instead.
        """
        return tuple(prefix for prefix in self.id_prefix if self.excluded_by(prefix) is None)

    def excluded_by(self, kind: str) -> str | None:
        """The first supplied condition no record of ``kind`` could meet.

        A passage or a document is always current, so a retired selection
        leaves both out. Any kind is left out by a condition on a field it
        does not carry, unless the condition asks for exactly the records
        that cannot carry it.
        """
        if kind in vocabulary.SOURCES and self.state == 'retired':
            return 'state: retired'
        return next((row.name for row in FIELDS if kind not in row.carried_by
                     and (value := getattr(self, row.name)) not in (None, _UNSET.get(row.name))
                     and not _asks_inapplicable(row, value)), None)


# What each field holds when the request left it out; such a field selects nothing.
_UNSET = {item.name: item.default for item in fields(Filters)}


def _asks_inapplicable(row: vocabulary.Field, value: Any) -> bool:
    """Whether a condition's value, or one of its values, selects the records that cannot carry its field."""
    return (vocabulary.INAPPLICABLE in row.values
            and vocabulary.INAPPLICABLE in (value if isinstance(value, tuple) else (value,)))


def recorded_windows(today: date) -> dict[str, tuple[date, date]]:
    """The first and last day of each rolling window, both included, for a read made on ``today``."""
    first = {'past_week': today - timedelta(days=6), 'past_month': today - timedelta(days=29),
             'past_year': today - timedelta(days=364), 'year_to_date': date(today.year, 1, 1)}
    return {name: (first[name], today) for name in vocabulary.RECORDED_WINDOWS}


def at_read_day(filters: Filters, today: date, calendar: Calendar) -> Filters:
    """``filters`` with its rolling window resolved to the dates it means on ``today``.

    A window and a named range must both hold, so the dates selected are the
    ones they share; when they share none, nothing is selected.
    """
    if filters.recorded_within is None:
        return filters
    first, last = recorded_windows(today)[filters.recorded_within]
    named_first, named_last = filters.recorded.days if filters.recorded is not None else (None, None)
    if named_first is not None:
        first = max(first, named_first)
    if named_last is not None:
        last = min(last, named_last)
    return replace(filters, recorded=calendar.select(first, last))


def within(value: int, bounds: tuple[int | None, int | None]) -> bool:
    """Whether ``value`` falls in an inclusive range, either end of which may be open."""
    low, high = bounds
    return (low is None or value >= low) and (high is None or value <= high)


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze(item) for item in value)
    return value


def plain_filter(value):
    if isinstance(value, Mapping):
        return {key: plain_filter(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [plain_filter(item) for item in value]
    return value


def requires_a_link(condition: Mapping[str, Any]) -> bool:
    """Whether only a record with a link of the compiled condition's kind and direction can meet it:
    absence, and a range that zero meets, select records without one."""
    if condition.get('absent'):
        return False
    ranges = [condition[name] for name in ('items', 'occurrences') if name in condition]
    return not ranges or any((low or 0) >= 1 for low, _high in ranges)


def requires_labels(filters: Filters) -> bool:
    """Whether answering this explicit filter requires readable classifier labels."""
    return filters.label is not None or filters.scored is not None or 'strict' in filters.public
