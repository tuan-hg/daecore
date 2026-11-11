"""The detached browse projection of an exact page."""
from __future__ import annotations

from typing import NotRequired, TypedDict

from daecore.evidence_dates import shown_time
from daecore.memory.filtering import Filters
from daecore.memory.read_facts import show_note_times
from daecore.read_vocabulary import SOURCES
from daecore.server.reads.exact import ExactPrefix, continuation_for
from daecore.storage.index.text_match import excerpt
from daecore.time_utils import UTC_CALENDAR, Calendar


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


def _empty_next(filters: Filters, *, cursor: str | None, degraded: bool) -> str:
    if cursor:
        return 'Continue browse with the returned cursor and the same query; this page does not exhaust the listing.'
    if degraded:
        return 'The notices say what this listing could not read, so an empty page is not proof of absence.'
    changes = []
    if filters.query is not None:
        # One identifier can contain several index words but remains one term;
        # changing all to any cannot relax it.
        if len(filters.query.parts) > 1:
            if filters.query.mode != 'any':
                changes.append('try where.match: "any" for records containing any of those words')
            changes.append('use fewer words in where.contains')
        else:
            changes.append('try another spelling in where.contains')
    if filters.wants_memory and filters.state != 'all':
        changes.append('if other memory revisions matter, set where.state: "all"')
    if not changes:
        changes.append('review where and remove a condition only if the task allows it')
    return 'No records matched this query. To change the listing, ' + '; '.join(changes) + '.'


def browse_projection(prefix: ExactPrefix, *, calendar: Calendar | None = None) -> BrowseReadPage:
    """One page's items, their times shown by ``calendar`` (UTC by default)."""
    calendar = calendar or UTC_CALENDAR
    items = []
    for match in prefix.matches:
        facts = match.facts
        text, shortened = excerpt(match.body, match.first_span, 240)
        item = {'id': match.id, 'recorded_at': shown_time(facts.recorded_at, facts.time_precision, calendar),
                'time_basis': facts.time_basis, 'time_precision': facts.time_precision, 'current': facts.current,
                'roles': list(facts.roles) if facts.roles is not None else None,
                'content_types': list(facts.content_types) if facts.content_types is not None else None,
                'content': text, 'shortened': shortened,
                'workspace_id': facts.workspace_id}
        if match.id.startswith(SOURCES):
            item.update(source_path=facts.source_path, section_path=facts.section_path)
        else:
            item.update(facts.memory_facts or {})
            item['memory_revision'] = facts.memory_revision
            if facts.kind == 'source_projection':
                # An import has the tool it came from, never an author.
                item['source_provider'] = facts.source_provider
            else:
                creator = facts.created_by
                item.update(created_by={'client': creator.client if creator else None,
                                        'model': creator.model if creator else None},
                            classification=facts.classification, citations=facts.citations,
                            lifecycle=facts.lifecycle, tier=facts.tier)
            # A retired revision says when it stopped being current and what replaced it.
            if not facts.current:
                item.update(invalid_at=shown_time(facts.invalid_at, 'instant', calendar),
                            replaced_by=((facts.memory_facts or {}).get('correction') or {}).get('replaced_by'))
        if facts.named_file is not None:
            item.update(named_file=facts.named_file, named_file_match=facts.named_file_match)
        if facts.link_counts is not None:
            item['link_counts'] = {'items': [items for items, _links in facts.link_counts],
                                   'occurrences': [links for _items, links in facts.link_counts]}
        if prefix.request.by is not None:
            # A list ordered by a number shows it: the position each item holds is that number.
            item[prefix.request.by] = int(match.position.sort_at)
        items.append(show_note_times(item, calendar))
    page: BrowseReadPage = {
        'items': items, 'full_text': [{'id': match.id, 'content': match.body} for match in prefix.matches],
        'cursor': continuation_for(prefix), 'order': prefix.request.by or prefix.request.order,
        'population': prefix.population(), 'degradations': list(prefix.degradations),
    }
    if prefix.totals is not None:
        page['totals'] = dict(prefix.totals)
    if prefix.name_metadata is not None:
        page.update(prefix.name_metadata)
    if not items:
        page['next'] = _empty_next(prefix.request.where, cursor=page['cursor'],
                                  degraded=bool(prefix.degradations) or bool((prefix.name_metadata or {}).get('names_unchecked')))
    return page
