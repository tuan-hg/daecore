"""The metadata-search preset and its detached browse projection."""
from __future__ import annotations

from typing import TypedDict

from daecore.memory.filtering import Filters
from daecore.server.reads.exact import ExactPrefix, ExactRequest, continuation_for
from daecore.server.reads.pagination import PageError
from daecore.storage.index.text_match import excerpt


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


def browse_request(filters: Filters, *, order: str = 'recorded_desc') -> ExactRequest:
    if order not in ('recorded_asc', 'recorded_desc'):
        raise PageError('invalid_request', 'order must be recorded_desc or recorded_asc')
    return ExactRequest(filters, 'browse', order)


def browse_projection(prefix: ExactPrefix) -> BrowseReadPage:
    if prefix.request.preset != 'browse':
        raise ValueError('browse projection requires its own preset')
    items = []
    for match in prefix.matches:
        facts = match.facts
        text, shortened = excerpt(match.body, match.first_span, 240)
        item = {'id': match.id, 'recorded_at': facts.recorded_at, 'time_basis': facts.time_basis,
                'current': facts.current, 'roles': list(facts.roles) if facts.roles is not None else None,
                'content_types': list(facts.content_types), 'excerpt': text, 'shortened': shortened,
                'workspace_id': facts.workspace_id}
        if match.id.startswith('corp_'):
            item.update(source_path=facts.source_path, section_path=facts.section_path,
                        source_provider=facts.source_provider)
            if facts.archived:
                item['archived'] = True
        else:
            creator = facts.created_by
            item['created_by'] = {'client': creator.client if creator else None,
                                  'model': creator.model if creator else None}
            if facts.kind == 'source_projection':
                item['source_provider'] = facts.source_provider
            else:
                item.update(classification=facts.classification, citations=facts.citations,
                            lifecycle=facts.lifecycle, tier=facts.tier)
        items.append(item)
    return {'items': items, 'full_text': [{'id': match.id, 'content': match.body} for match in prefix.matches],
            'cursor': continuation_for(prefix), 'order': prefix.request.order,
            'population': prefix.population(), 'degradations': list(prefix.degradations)}
