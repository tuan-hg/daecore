"""The exact-search request and its detached browse projection."""
from __future__ import annotations

from typing import NotRequired, TypedDict

from daecore.memory.filtering import Filters
from daecore.server.reads.exact import ExactPrefix, ExactRequest, continuation_for
from daecore.storage.index.text_match import excerpt
from daecore.time_utils import UTC_CALENDAR, Calendar, parse_time


class FullText(TypedDict):
    id: str
    content: str


class BrowseReadPage(TypedDict):
    items: list[dict]
    full_text: list[FullText]
    cursor: str | None
    order: str
    population: dict
    degradations: list[str]
    totals: NotRequired[dict]
    next: NotRequired[str]


def browse_request(filters: Filters, *, order: str = 'newest_first') -> ExactRequest:
    return ExactRequest(filters, order)


def _shown_time(value: str | None, precision: str, calendar: Calendar) -> str | None:
    """A date known only to the day shows as that day; any other time as ``calendar`` shows it."""
    if value is None:
        return None
    if precision == 'day':
        return value[:10]
    parsed = parse_time(value)
    return calendar.show(parsed) if parsed is not None else value


def _empty_next(filters: Filters, *, cursor: str | None, degraded: bool) -> str:
    if cursor:
        return 'Continue browse with the returned cursor and the same filters; this page does not exhaust the listing.'
    if degraded:
        return 'The notices say what this listing could not read, so an empty page is not proof of absence.'
    changes = []
    if filters.query is not None:
        # One identifier can contain several index words but remains one term;
        # changing all to any cannot relax it.
        if len(filters.query.parts) > 1:
            if filters.query.mode != 'any':
                changes.append('try filters.match: "any" for records containing any of those words')
            changes.append('use fewer words in filters.contains')
        else:
            changes.append('try another spelling in filters.contains')
    if filters.wants_memory and filters.state != 'all':
        changes.append('if other memory revisions matter, set filters.state: "all"')
    if filters.wants_corpus and not filters.archived:
        changes.append('if archived documents matter, set filters.archived: true')
    if not changes:
        changes.append('review the filters and remove a restriction only if the task allows it')
    return 'No records matched these filters. To change the listing, ' + '; '.join(changes) + '.'


def browse_projection(prefix: ExactPrefix, *, calendar: Calendar | None = None) -> BrowseReadPage:
    """One page's items, their times shown by ``calendar`` (UTC by default)."""
    calendar = calendar or UTC_CALENDAR
    items = []
    for match in prefix.matches:
        facts = match.facts
        text, shortened = excerpt(match.body, match.first_span, 240)
        item = {'id': match.id, 'recorded_at': _shown_time(facts.recorded_at, facts.time_precision, calendar),
                'time_basis': facts.time_basis, 'time_precision': facts.time_precision, 'current': facts.current,
                'roles': list(facts.roles) if facts.roles is not None else None,
                'content_types': list(facts.content_types) if facts.content_types is not None else None,
                'content': text, 'shortened': shortened,
                'workspace_id': facts.workspace_id}
        if match.id.startswith('corp_'):
            item.update(source_path=facts.source_path, section_path=facts.section_path,
                        source_provider=facts.source_provider)
            if facts.archived:
                item['archived'] = True
        else:
            item.update(facts.memory_facts or {})
            item['memory_revision'] = facts.memory_revision
            creator = facts.created_by
            item['created_by'] = {'client': creator.client if creator else None,
                                  'model': creator.model if creator else None}
            if facts.kind == 'source_projection':
                item['source_provider'] = facts.source_provider
            else:
                item.update(classification=facts.classification, citations=facts.citations,
                            lifecycle=facts.lifecycle, tier=facts.tier)
            # A retired revision says when it stopped being current and what replaced it.
            if not facts.current:
                item.update(invalid_at=_shown_time(facts.invalid_at, 'instant', calendar),
                            replaced_by=((facts.memory_facts or {}).get('correction') or {}).get('replaced_by'))
        items.append(item)
    page: BrowseReadPage = {
        'items': items, 'full_text': [{'id': match.id, 'content': match.body} for match in prefix.matches],
        'cursor': continuation_for(prefix), 'order': prefix.request.order,
        'population': prefix.population(), 'degradations': list(prefix.degradations),
    }
    if prefix.totals is not None:
        page['totals'] = dict(prefix.totals)
    if not items:
        page['next'] = _empty_next(prefix.request.population, cursor=page['cursor'], degraded=bool(prefix.degradations))
    return page
