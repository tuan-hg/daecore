"""The detached browse projection of an exact page."""
from __future__ import annotations

from typing import NotRequired, TypedDict

from daecore.evidence_dates import shown_time
from daecore.memory.filtering import Filters
from daecore.memory.read_facts import show_note_times
from daecore.read_vocabulary import SOURCES
from daecore.server.reads.exact import ExactPrefix, LinkPage, continuation_for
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
    degradations: list[str]
    totals: NotRequired[dict]
    next: NotRequired[str]


def _missing_words(filters: Filters) -> str:
    """What a complete listing without a match shows about its words: which records it read, and that none holds them."""
    searched = [name for wanted, name in (
        (filters.wants_memory, {'current': 'current memory', 'retired': 'retired memory'}.get(filters.state, 'memory')),
        (filters.wants_corpus, 'indexed passage'),
        (filters.wants_documents, 'indexed document'),
    ) if wanted]
    *others, last = searched
    first = filters.query.parts[0]
    words = ({'all': 'all these words', 'any': 'any of these words', 'phrase': 'this phrase'}[filters.query.mode]
             if len(filters.query.parts) > 1 else 'this identifier' if first.identifier else 'this word')
    # Another condition can be what left a record out, so then the words alone are not called missing.
    narrowed = set(filters.public) - {'contains', 'match', 'id_prefix', 'state'}
    return (f'No {", ".join(others) + " or " if others else ""}{last} in this selection contains {words}'
            f'{" and meets the other conditions" if narrowed else ""}.')


def _no_match(filters: Filters, *, cursor: str | None, degraded: bool, unit: str = 'records') -> str | None:
    """What a listing that matched nothing shows and how to change it, or None when the page is not the end of one.

    A cursor continues the listing and a degraded page's notices say what it
    could not read, so only a complete, empty listing shows anything.
    """
    if cursor or degraded:
        return None
    changes = []
    if filters.query is not None:
        # One identifier can contain several index words but remains one term;
        # changing all to any cannot relax it.
        if len(filters.query.parts) == 1:
            changes.append('try another spelling or name in where.contains')
        elif filters.query.mode == 'any':
            changes.append('try other words in where.contains')
        else:
            changes.append('try where.match: "any" for records containing any of those words')
            changes.append('use fewer words in where.contains')
    if filters.wants_memory and filters.state != 'all':
        changes.append('if other memory revisions matter, set where.state: "all"')
    if not changes:
        changes.append('review where and remove a condition only if the task allows it')
    # A link can be missing under a record that holds the words.
    if filters.query is None or unit == 'links':
        return f'No {unit} matched this query. To change the listing, ' + '; '.join(changes) + '.'
    # Told only how to search on, agents did, and then answered with the nearest thing they found.
    return (f'{_missing_words(filters)} To look further, {"; ".join(changes)}. '
            'If nothing turns up, say so instead of answering with something similar.')


def link_item(row) -> dict:
    """One listed link: the record writing it and the held item it lands on, the text it is written in,
    the citation's status or the written link's resolution, and its text as written, an opening of at
    most 512 characters marked shortened when longer. ``direction`` says which end is the selected
    record: ``out`` when it writes the link, ``in`` when the link lands on it."""
    from daecore.server.reads.link_presentation import excerpt

    item = {'from': row.writer, 'kind': row.kind, 'direction': row.side}
    for key, value in (('to', row.target), ('owner', row.owner), ('note_id', row.note_id), ('status', row.status),
                       ('resolution', row.resolution)):
        if value is not None:
            item[key] = value
    if row.written is not None:
        item['written'], shortened = excerpt(row.written)
        if shortened:
            item['shortened'] = True
    return item


def links_projection(page: LinkPage) -> dict:
    """One page of links, in the order of the records they were found on."""
    projected = {'items': [link_item(listed.row) for listed in page.links], 'cursor': continuation_for(page),
                 'order': page.request.by or page.request.order, 'degradations': list(page.degradations)}
    if page.totals is not None:
        projected['totals'] = dict(page.totals)
    if page.name_metadata is not None:
        projected.update(page.name_metadata)
    if not projected['items']:
        projected['no_match'] = _no_match(page.request.where, cursor=projected['cursor'],
                                          degraded=bool(page.degradations)
                                          or bool((page.name_metadata or {}).get('files_unchecked')), unit='links')
    return projected


def browse_projection(prefix: ExactPrefix, *, calendar: Calendar | None = None) -> BrowseReadPage:
    """One page's items, their times shown by ``calendar`` (UTC by default)."""
    calendar = calendar or UTC_CALENDAR
    items = []
    for match in prefix.matches:
        facts = match.facts
        text, shortened = excerpt(match.body, match.first_span, 240)
        item = {'id': match.id, 'recorded_at': shown_time(facts.recorded_at, facts.time_precision, calendar),
                'time_basis': facts.time_basis, 'time_precision': facts.time_precision, 'current': facts.current,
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
                if facts.recall_returns is not None:
                    item.update(facts.recall_returns)
                    item['last_returned_by_recall'] = shown_time(item['last_returned_by_recall'], 'instant', calendar)
                item.update(created_by={'client': creator.client if creator else None,
                                        'model': creator.model if creator else None},
                            citations=facts.citations)
            # A retired revision says when it stopped being current and what replaced it.
            if not facts.current:
                item.update(invalid_at=shown_time(facts.invalid_at, 'instant', calendar),
                            replaced_by=((facts.memory_facts or {}).get('correction') or {}).get('replaced_by'))
        if match.matched_note is not None:
            item['matched_note'] = match.matched_note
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
        'degradations': list(prefix.degradations),
    }
    if prefix.totals is not None:
        page['totals'] = dict(prefix.totals)
    if prefix.name_metadata is not None:
        page.update(prefix.name_metadata)
    if not items:
        page['no_match'] = _no_match(prefix.request.where, cursor=page['cursor'],
                                     degraded=bool(prefix.degradations)
                                     or bool((prefix.name_metadata or {}).get('files_unchecked')))
    return page
