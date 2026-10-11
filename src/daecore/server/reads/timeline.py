"""Chronology over retained versions, projected from the shared exact reader."""
from __future__ import annotations

from typing import TypedDict

from daecore.memory.filtering import Filters
from daecore.server.reads.exact import ExactPrefix, ExactRequest, continuation_for
from daecore.server.reads.pagination import PageError, date_bound
from daecore.storage.index.text_match import QueryError, QueryLimits, compile_query, excerpt


class TimelineReadPage(TypedDict):
    items: list[dict]
    cursor: str | None
    direction: str
    matching: str
    from_date: str | None
    to_date: str | None
    degradations: list[str]


def timeline_request(text: str, *, match: str = 'all', from_date: str | None = None,
                     to_date: str | None = None, direction: str = 'oldest_first',
                     archived: bool = False) -> ExactRequest:
    if direction not in ('oldest_first', 'newest_first'):
        raise PageError('invalid_request', 'direction must be oldest_first or newest_first')
    try:
        query = compile_query(text, mode=match, limits=QueryLimits(2000))
    except QueryError as exc:
        raise PageError('invalid_request', str(exc)) from exc
    lower, upper = date_bound(from_date), date_bound(to_date, upper=True)
    if lower and upper and lower > upper:
        raise PageError('invalid_request', 'from_date must not be after to_date')
    filters = Filters(state='all', query=query, recorded_from=lower, recorded_to=upper, archived=archived,
                      public={'recorded_from': from_date, 'recorded_to': to_date})
    return ExactRequest(filters, 'timeline', 'recorded_asc' if direction == 'oldest_first' else 'recorded_desc',
                        from_date, to_date)


def timeline_projection(prefix: ExactPrefix) -> TimelineReadPage:
    if prefix.request.preset != 'timeline':
        raise ValueError('timeline projection requires its own preset')
    items = []
    for match in prefix.matches:
        facts = match.facts
        text, shortened = excerpt(match.body, match.first_span, 800)
        item = {'reference': match.id, 'text': text, 'kind': facts.kind,
                'timeline_at': facts.timeline_at, 'sort_at': match.position.sort_at,
                'time_basis': facts.time_basis, 'time_precision': facts.time_precision,
                'workspace_id': facts.workspace_id, 'truncated': shortened}
        if match.id.startswith('corp_'):
            item.update(source_path=facts.source_path, section_path=facts.section_path)
            if facts.archived:
                item['archived'] = True
        else:
            item.update(invalid_at=facts.invalid_at, superseded_by=facts.superseded_by)
        items.append(item)
    request = prefix.request
    return {'items': items, 'cursor': continuation_for(prefix),
            'direction': 'oldest_first' if request.order == 'recorded_asc' else 'newest_first',
            'matching': request.population.query.mode, 'from_date': request.from_date,
            'to_date': request.to_date, 'degradations': list(prefix.degradations)}
