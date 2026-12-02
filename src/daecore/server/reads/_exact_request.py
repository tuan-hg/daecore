"""The compiled request of an exact read, and the one compiler of its written form."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from daecore import read_vocabulary as vocabulary
from daecore.classifier import agent_contract as classifier
from daecore.memory.filter_request import compile_filters, compile_link_split
from daecore.memory.filtering import Filters, at_read_day, requires_a_link
from daecore.server.reads.pagination import PageError
from daecore.time_utils import UTC_CALENDAR, Calendar, parse_time

# Every dimension a count can be grouped by, the classifier's among them, in one order.
GROUP_DIMENSIONS = vocabulary.placed(vocabulary.GROUP, classifier.GROUP_DIMENSIONS,
                                     after=classifier.GROUP_DIMENSIONS_FOLLOW)


@dataclass(frozen=True)
class Request:
    """What one exact read selects and how its answer is shaped.

    ``where`` is the compiled selection. A list reads ``order`` and
    ``include``, or ``by`` and ``desc`` when it is ordered by a number in
    place of its date; a count reads ``group``, ``measure`` (an operation and
    the number it reads) and ``reports``. ``calendar`` is the one the
    request's dates were written in: it resolved the selection's days, and
    it places a record on its local day. ``link_split`` is the links the
    count's link splits read, compiled as a condition, when it has any.
    ``rows`` is what one row is: a selected record, or with ``links`` each
    link the one link condition matches on a selected record.
    """

    where: Filters
    rows: str = 'records'
    order: str = 'newest_first'
    include: frozenset[str] = frozenset()
    group: tuple[str, ...] = ()
    reports: frozenset[str] = frozenset()
    calendar: Calendar = UTC_CALENDAR
    by: str | None = None
    desc: bool = True
    measure: tuple[str, str] | None = None
    link_split: Mapping[str, Any] | None = None
    # A name the request must expand under the same read transaction as the population.
    origin_selector: str | None = None

    @property
    def of_links(self) -> bool:
        """Whether each row is a link in place of a record."""
        return self.rows == 'links'

    @property
    def link_groups(self) -> tuple[str, ...]:
        """The count's splits by its records' links, in the order it groups by them."""
        return tuple(dimension for dimension in self.group if dimension in vocabulary.LINK_GROUPS)

    @property
    def descending(self) -> bool:
        """Whether the list runs from the newest or the largest down."""
        return self.desc if self.by is not None else self.order != 'oldest_first'

    @property
    def return_order(self) -> str | None:
        if self.order == vocabulary.LATEST_RETURN_FIRST:
            return vocabulary.LATEST_RETURN
        return self.by if self.by in vocabulary.RETURN_COUNTS else None

    @property
    def reads_returns(self) -> bool:
        return (self.where.filters_returns or self.return_order is not None
                or ('mem_' in self.where.lanes and (
                    'record_facts' in self.include or any(group in vocabulary.RETURN_GROUPS for group in self.group)
                    or (self.measure is not None and self.measure[1] in vocabulary.RETURN_COUNTS))))

    @property
    def direction(self) -> str:
        """The list's direction under the name a date order gives it."""
        return 'newest_first' if self.descending else 'oldest_first'

    def today(self, now_text: str) -> date:
        """The local day of the read instant ``now_text``."""
        return self.calendar.wall(parse_time(now_text)).date()

    def at(self, now_text: str) -> Request:
        """This request as a read made at ``now_text`` answers it: a rolling window becomes its dates."""
        return replace(self, where=at_read_day(self.where, self.today(now_text), self.calendar))


def compile_request(tool: str, raw: Any, *, resolve_workspace=None, calendar: Calendar | None = None) -> Request:
    """Validate the request ``tool`` takes, as agents and programs both write it.

    A key left out or null takes its default. The population snapshot resolves
    project names unless the caller supplies a resolver. Dates use ``calendar``.
    A refusal carries the code the tool reports.
    """
    from daecore.server.reply_contracts import IncludeError, validate_include

    keys = vocabulary.REQUEST[tool]
    raw = {} if raw is None else raw
    if not isinstance(raw, dict):
        raise PageError('invalid_request', 'query must be an object', field='query')
    unknown = set(raw) - set(keys)
    if unknown:
        raise PageError('invalid_request', f'{tool} query takes {", ".join(keys)}; not '
                        + ', '.join(sorted(map(str, unknown))), field='query')
    given = {key: raw[key] for key in keys if raw.get(key) is not None}
    compiled: dict[str, Any] = {'calendar': calendar or UTC_CALENDAR}
    # The optional parts of the answer: sections of a list, reports of a count.
    for key in ('include', 'reports'):
        if key in keys:
            try:
                compiled[key] = validate_include(tool, given.get(key), key=key)
            except IncludeError as exc:
                raise PageError('invalid_request', str(exc), field=f'query.{key}') from exc
    compiled['where'] = compile_filters(given.get('where'), resolve_workspace=resolve_workspace or str, calendar=calendar)
    if resolve_workspace is None:
        compiled['origin_selector'] = compiled['where'].origin_workspace
    if 'from' in given:
        if given['from'] not in vocabulary.ROWS:
            raise PageError('invalid_request', 'from must be one of ' + ', '.join(vocabulary.ROWS), field='query.from')
        compiled['rows'] = given['from']
    if 'order' in given:
        compiled.update(_order(given['order']))
    if 'group' in given:
        compiled['group'] = _group(given['group'])
        if splits := [dimension for dimension in compiled['group'] if dimension in vocabulary.LINK_GROUPS]:
            try:
                compiled['link_split'] = compile_link_split(splits)
            except ValueError as exc:
                raise PageError('invalid_group', str(exc)) from exc
    if 'measure' in given:
        compiled['measure'] = _measure(given['measure'])
    if compiled.get('rows') == 'links':
        _check_link_rows(compiled)
        # A link's own values split it, one link at a time; no record's links are gathered first.
        compiled.pop('link_split', None)
    # A number is read only from the kinds of record that carry it.
    order_field = vocabulary.LATEST_RETURN if compiled.get('order') == vocabulary.LATEST_RETURN_FIRST else compiled.get('by')
    for key, number in (('order', order_field), ('measure', (compiled.get('measure') or (None, None))[1])):
        if number is not None:
            compiled['where'] = _carrying(compiled['where'], number, key)
    return Request(**compiled)


def _check_link_rows(compiled: dict[str, Any]) -> None:
    """Rows of links are the links one condition matches on the records where selects; what describes a
    record alone has no link to describe."""
    links = compiled['where'].links or ()
    if len(links) != 1:
        raise PageError('invalid_request', 'from links lists the links of one condition: give where.links exactly one',
                        field='query.where.links')
    if not requires_a_link(links[0]):
        raise PageError('invalid_request', 'absent, or a range that zero meets, selects records without such a '
                        'link, so they have no links to list; give a condition every selected record has a link of',
                        field='query.where.links')
    if parts := sorted(compiled.get('include', frozenset()) - {'totals'}):
        raise PageError('invalid_request', f'{", ".join(parts)} describe records; with from links, include takes totals',
                        field='query.include')
    group = compiled.get('group', ())
    if 'link_items' in group:
        raise PageError('invalid_group', 'link_items counts the items a record links; with from links each link is '
                        'counted once')
    if set(links[0]) & {'items', 'occurrences'} and set(group) & set(vocabulary.LINK_GROUPS):
        # Adding a bucket's value to the condition would change which records its ranges select.
        raise PageError('invalid_group', 'items and occurrences select records by all their links of the condition, '
                        "so a link split's bucket could not be listed back; group by the records' dimensions or "
                        'leave items and occurrences out')
    if compiled.get('measure') is not None or compiled.get('reports'):
        raise PageError('invalid_request', 'measure and reports describe records; with from links, count the links '
                        'and group them', field='query.measure' if compiled.get('measure') is not None else 'query.reports')


def _order(raw: Any) -> dict[str, Any]:
    """A date order by its name, or a number to list by with its direction."""
    if isinstance(raw, str) and raw in vocabulary.ORDERS:
        return {'order': raw}
    if (isinstance(raw, dict) and raw.get('by') in vocabulary.NUMBERS and not set(raw) - {'by', 'desc'}
            and isinstance(raw.get('desc', True), bool | None)):
        return {'by': raw['by'], 'desc': raw.get('desc') is not False}
    raise PageError('invalid_request', 'order must be one of ' + ', '.join(vocabulary.ORDERS) + ', or an object with by ('
                    + ', '.join(vocabulary.NUMBERS) + ') and optionally desc, which is true unless given', field='query.order')


def _measure(raw: Any) -> tuple[str, str]:
    if (isinstance(raw, dict) and set(raw) == {'op', 'of'} and raw['op'] in vocabulary.MEASURES
            and raw['of'] in vocabulary.NUMBERS):
        return raw['op'], raw['of']
    raise PageError('invalid_request', 'measure must be an object with op (' + ', '.join(vocabulary.MEASURES)
                    + ') and of (' + ', '.join(vocabulary.NUMBERS) + ')', field='query.measure')


def _carrying(where: Filters, number: str, key: str) -> Filters:
    """``where`` reading only the kinds of record that carry ``number``, which ``key`` names."""
    carriers = vocabulary.field(vocabulary.WHERE, number).carried_by
    narrowed = replace(where, id_prefix=tuple(kind for kind in where.id_prefix if kind in carriers))
    if not narrowed.lanes:
        raise PageError('invalid_request', f'{key} reads {number}, which only {" and ".join(carriers)} records '
                        f'carry; name {" or ".join(carriers)} in id_prefix, without a condition that leaves it out',
                        field=f'query.{key}')
    return narrowed


def _group(raw: Any) -> tuple[str, ...]:
    if (not isinstance(raw, list) or not raw or any(dimension not in GROUP_DIMENSIONS for dimension in raw)
            or len(set(raw)) != len(raw)):
        raise PageError('invalid_group', 'group must name distinct dimensions from ' + ', '.join(GROUP_DIMENSIONS))
    if len(raw) > vocabulary.GROUP_MAX:
        raise PageError('group_cardinality', f'group accepts at most {vocabulary.GROUP_MAX} dimensions')
    return tuple(raw)
