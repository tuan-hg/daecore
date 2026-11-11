"""The compiled request of an exact read, and the one compiler of its written form."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from daecore import read_vocabulary as vocabulary
from daecore.classifier import agent_contract as classifier
from daecore.memory.filtering import Filters, at_read_day, compile_filters
from daecore.server.reads.pagination import PageError
from daecore.time_utils import UTC_CALENDAR, Calendar, parse_time

# Every dimension a count can be grouped by, the classifier's among them, in one order.
GROUP_DIMENSIONS = vocabulary.placed(vocabulary.GROUP, classifier.GROUP_DIMENSIONS,
                                     after=classifier.GROUP_DIMENSIONS_FOLLOW)


@dataclass(frozen=True)
class Request:
    """What one exact read selects and how its answer is shaped.

    ``where`` is the compiled selection. A list reads ``order`` and
    ``include``; a count reads ``group`` and ``reports``. ``calendar`` is
    the one the request's dates were written in: it resolved the selection's
    days, and it places a record on its local day.
    """

    where: Filters
    order: str = 'newest_first'
    include: frozenset[str] = frozenset()
    group: tuple[str, ...] = ()
    reports: frozenset[str] = frozenset()
    calendar: Calendar = UTC_CALENDAR

    def today(self, now_text: str) -> date:
        """The local day of the read instant ``now_text``."""
        return self.calendar.wall(parse_time(now_text)).date()

    def at(self, now_text: str) -> Request:
        """This request as a read made at ``now_text`` answers it: a rolling window becomes its dates."""
        return replace(self, where=at_read_day(self.where, self.today(now_text), self.calendar))


def compile_request(tool: str, raw: Any, *, resolve_workspace, calendar: Calendar | None = None) -> Request:
    """Validate the request ``tool`` takes, as agents and programs both write it.

    A key left out or null takes its default. ``resolve_workspace`` and
    ``calendar`` resolve the selection's workspace name and dates. A refusal
    carries the code the tool reports.
    """
    from daecore.server.reply_contracts import IncludeError, validate_include

    keys = vocabulary.REQUEST[tool]
    raw = {} if raw is None else raw
    if not isinstance(raw, dict):
        raise PageError('invalid_request', 'query must be an object')
    unknown = set(raw) - set(keys)
    if unknown:
        raise PageError('invalid_request', f'{tool} query takes {", ".join(keys)}; not '
                        + ', '.join(sorted(map(str, unknown))))
    given = {key: raw[key] for key in keys if raw.get(key) is not None}
    compiled: dict[str, Any] = {'calendar': calendar or UTC_CALENDAR}
    # The optional parts of the answer: sections of a list, reports of a count.
    for key in ('include', 'reports'):
        if key in keys:
            try:
                compiled[key] = validate_include(tool, given.get(key), key=key)
            except IncludeError as exc:
                raise PageError('invalid_request', str(exc)) from exc
    compiled['where'] = compile_filters(given.get('where'), resolve_workspace=resolve_workspace, calendar=calendar)
    if 'order' in given:
        if given['order'] not in vocabulary.ORDERS:
            raise PageError('invalid_request', 'order must be one of ' + ', '.join(vocabulary.ORDERS))
        compiled['order'] = given['order']
    if 'group' in given:
        compiled['group'] = _group(given['group'])
    return Request(**compiled)


def _group(raw: Any) -> tuple[str, ...]:
    if (not isinstance(raw, list) or not raw or any(dimension not in GROUP_DIMENSIONS for dimension in raw)
            or len(set(raw)) != len(raw)):
        raise PageError('invalid_group', 'group must name distinct dimensions from ' + ', '.join(GROUP_DIMENSIONS))
    if len(raw) > vocabulary.GROUP_MAX:
        raise PageError('group_cardinality', f'group accepts at most {vocabulary.GROUP_MAX} dimensions')
    return tuple(raw)
