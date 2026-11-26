"""Bounded exact-read pages, aggregate results and chronology replies."""
from collections.abc import Callable

from daecore.documents.excerpts import bounded_prefix
from daecore.memory.read_facts import show_note_time
from daecore.server.next_calls import NextCall
from daecore.server.notices import tool_notice, tool_notices
from daecore.server.reads.pagination import group_cursor, longest_fitting_prefix
from daecore.server.rendering import ReplyView
from daecore.time_utils import UTC_CALENDAR, Calendar, parse_time

from . import packet_contracts as limits
from ._packet_render import (
    _rendered_prefix,
    _rendered_text_bytes,
    reply_body,
    serialized_size,
)
from .packet_contracts import (
    ActivityItem,
    ActivityPacket,
    BrowsePacket,
    ExplorePacket,
    StatsPacket,
    envelope,
    failure_outcome,
)

# The fetch_stats reports, each stating how many records it measured.
_REPORTS = ('attribution', 'classification', 'citations', 'labels', 'links')


def _metadata_packet_fits(packet: dict, budget: int, view: ReplyView | None) -> bool:
    # UTF-8 bytes of the rendered body, as browse measures: characters would
    # understate multibyte text. Reserve timing digits for the final
    # serializer; all other fields are exact.
    return serialized_size({**packet, 'duration_ms': 0}, view, automatic=False) + 32 <= budget


def _excess(packet: dict, view: ReplyView | None, budget: int) -> int:
    # Reserve timing digits for the final serializer; all other fields are exact.
    return len(reply_body({**packet, 'duration_ms': 0}, view, automatic=False).encode('utf-8')) + 32 - budget


def _browse_excess(packet: dict, view: ReplyView | None) -> int:
    return _excess(packet, view, limits.BROWSE_BUDGET_BYTES)


def _name_metadata(packet, source):
    """Publish the same freshness and counted uncertainty on both exact tools."""
    for field in ('files_checked_at', 'checks_published_at'):
        if source.get(field) is not None:
            packet[field] = source[field]
    if count := source.get('files_unchecked'):
        notices = [notice for notice in packet.get('notices', ()) if notice['code'] != 'files_unchecked']
        packet['notices'] = [*notices, tool_notice('files_unchecked', count=count)]
        packet['outcome'] = 'degraded'


def _browse_reply(page: dict | None, *, duration_ms: float, code: str | None = None, error: str | None = None,
                  retryable: bool = False, field: str | None = None) -> BrowsePacket:
    page = dict(page or {})
    items = list(page.get('items') or ())
    if code is not None:
        outcome = failure_outcome(code)
    else:
        # A page whose checking budget ran out can hold no match yet keep a
        # cursor; the listing is empty only once no cursor remains.
        outcome = 'degraded' if page.get('degradations') else 'served' if items or page.get('cursor') else 'empty'
    packet: BrowsePacket = {
        **envelope('browse', outcome=outcome, ok=code is None, code=code, error=error, retryable=retryable,
                   field=field, duration_ms=duration_ms),
        'items': items, 'count': len(items), 'cursor': page.get('cursor'), 'order': page.get('order'),
    }
    if page.get('full_text') is not None:
        packet['full_text'] = [dict(entry) for entry in page['full_text']]
    if page.get('totals') is not None:
        packet['totals'] = dict(page['totals'])
    notices = tool_notices(page.get('degradations') or ())
    if page.get('no_match'):
        notices.append({'code': 'no_match', 'message': page['no_match']})
    if notices:
        packet['notices'] = notices
    _name_metadata(packet, page)
    return packet


def _within_browse_bound(packet: BrowsePacket, view: ReplyView | None) -> BrowsePacket:
    if _browse_excess(packet, view) <= 0:
        return packet
    return {
        **envelope('browse', outcome='refused', ok=False, code='response_limit',
                   error='The metadata page exceeds its response budget; narrow the filters.',
                   duration_ms=packet['duration_ms']),
        'items': [], 'count': 0, 'cursor': None, 'order': packet['order'],
    }


def browse_packet(page: dict | None, *, duration_ms: float, code: str | None = None,
                  error: str | None = None, retryable: bool = False, field: str | None = None,
                  view: ReplyView | None = None) -> BrowsePacket:
    return _within_browse_bound(
        _browse_reply(page, duration_ms=duration_ms, code=code, error=error, retryable=retryable, field=field), view)


def fitted_browse_packet(project: Callable[[int], dict], matches: int, *, duration_ms: float,
                         view: ReplyView | None = None) -> BrowsePacket:
    """Serve the longest prefix of a page's ``matches`` whose reply fits the bound.

    ``project(count)`` reads out the page's first ``count`` matches, its cursor
    continuing after the last one delivered, so a match left off opens the
    next page. Only a full text too large for a page of its own is shortened,
    with its original length; the reply bound never drops an identity.
    """
    packet, count = longest_fitting_prefix(lambda shown: _browse_reply(project(shown), duration_ms=duration_ms),
                                           matches, lambda candidate: _browse_excess(candidate, view) <= 0)
    if count == 1 and view is not None and 'full_text' in view.include:
        _shorten_full_text(packet, view)
    return _within_browse_bound(packet, view)


def _shorten_full_text(packet: BrowsePacket, view: ReplyView) -> None:
    (entry,) = packet['full_text']
    if _browse_excess(packet, view) <= 0:
        return
    entry.update(shortened=True, original_chars=len(entry['content']))
    # Escapes and multibyte characters render larger than one byte each, so
    # the text is cut by its rendered size, which the excess measures.
    while (excess := _browse_excess(packet, view)) > 0 and entry['content']:
        entry['content'] = _rendered_prefix(entry['content'], _rendered_text_bytes(entry['content']) - excess)


def _with_listing(packet: dict, listing: Callable[[list], NextCall | None] | None, view: ReplyView | None) -> dict:
    """``packet`` with the call that lists one of the groups it shows, when it still fits: the call is optional
    help and never displaces a group or a report."""
    if listing is None or not packet.get('ok') or not packet.get('complete', True):
        return packet
    call = listing((packet.get('groups') or {}).get('buckets') or [])
    offered = {**packet, 'next': [call]} if call else packet
    return offered if _metadata_packet_fits(offered, 16_000, view) else packet


def stats_packet(result: dict | None, *, duration_ms: float, code: str | None = None,
                 error: str | None = None, retryable: bool = False, field: str | None = None,
                 view: ReplyView | None = None,
                 listing: Callable[[list], NextCall | None] | None = None) -> StatsPacket:
    """The count reply. ``listing`` gives the call that lists one of the groups a page shows."""
    result = dict(result or {})
    if code is not None:
        outcome = failure_outcome(code)
    elif result.get('degradations') or not result.get('complete', True):
        outcome = 'degraded'
    else:
        outcome = 'served'
    packet: StatsPacket = envelope('fetch_stats', outcome=outcome, ok=code is None, code=code, error=error,
                                   retryable=retryable, field=field, duration_ms=duration_ms)
    for key in ('unit', 'snapshot', 'complete', 'reason', 'totals', 'measure', 'cursor', 'attribution',
                'classification', 'citations', 'labels', 'links', 'groups'):
        if key in result:
            packet[key] = result[key]
    if result.get('degradations'):
        packet['notices'] = tool_notices(result['degradations'])
    _name_metadata(packet, result)
    # A report that measured no record is left out with a notice naming it, never shown as zeros.
    if empty := [name for name in _REPORTS if name in packet and not packet[name]['population']]:
        for name in empty:
            del packet[name]
        packet['notices'] = [*packet.get('notices', []), tool_notice('reports_empty', reason=', '.join(empty))]
    omitted = []
    optional = (*_REPORTS, 'snapshot')
    while not _metadata_packet_fits(packet, 16_000, view):
        if result.get('_group_page') and 'groups' in packet:
            groups = packet['groups']
            buckets = groups['buckets']

            def prefix(size, *, base=packet, grouped=groups, entries=buckets):
                candidate = {**base, 'groups': {**grouped, 'buckets': entries[:size]}}
                if cursor := group_cursor(result['_group_page'], size):
                    candidate['cursor'] = cursor
                else:
                    candidate.pop('cursor', None)
                return candidate

            low, high = 0, len(buckets)
            while low < high:
                size = (low + high + 1) // 2
                if _metadata_packet_fits(prefix(size), 16_000, view):
                    low = size
                else:
                    high = size - 1
            if low:
                packet = prefix(low)
                break
        before = serialized_size(packet, view, automatic=False)
        savings = [(before - serialized_size({key: value for key, value in packet.items() if key != name},
                                             view, automatic=False), name)
                   for name in optional if name in packet]
        saving, name = max(savings, default=(0, ''))
        if saving <= 0:
            break
        del packet[name]
        omitted.append(name)
        notice = tool_notice('reports_omitted', reason=', '.join(omitted))
        packet['notices'] = [item for item in packet.get('notices', []) if item['code'] != 'reports_omitted'] + [notice]
        packet['outcome'] = 'degraded'
    if not _metadata_packet_fits(packet, 16_000, view):
        return {
            **envelope('fetch_stats', outcome='refused', ok=False, code='response_limit',
                       error='The aggregate exceeds its response budget; narrow the filters or grouping.',
                       duration_ms=duration_ms),
            'complete': False,
        }
    return _with_listing(packet, listing, view)


def explore_packet(page: dict | None, *, duration_ms: float, code: str | None = None, error: str | None = None,
                   retryable: bool = False, action: str | None = None, by: str | None = None,
                   field: str | None = None, notices=(),
                   first_page: bool = False, view: ReplyView | None = None, enforce_size: bool = True) -> ExplorePacket:
    """One walk page, or the refusal that replaced it.

    A complete first page that reached nothing beyond its root says so in
    words, with outcome ``empty``, instead of looking like a served walk.
    """
    if page is None:
        return envelope('explore_link', outcome=failure_outcome(code), ok=False, code=code, error=error,
                        retryable=retryable, action=action, by=by, field=field, duration_ms=duration_ms)
    packet = {
        **envelope('explore_link', outcome='served', duration_ms=duration_ms),
        'root': page['root'], 'items': page['items'], 'links': page['links'],
        **({'root_parts': page['root_parts']} if page.get('root_parts') else {}),
        'levels': page['levels'], 'counts': page['counts'], 'complete': page['complete'],
        **({'skipped': dict(page['skipped'])} if page['skipped'] else {}),
        **({'cursor': page['cursor']} if page['cursor'] is not None else {}),
        **({'links_changed': True} if page['links_changed'] else {}),
        **({'reason': page['reason']} if page.get('reason') else {}),
        **({'attention': page['attention']} if page['attention'] else {}),
        **({'attention_total': page['attention_total']} if page['attention_total'] > len(page['attention']) else {}),
    }
    if first_page and page['complete'] and not page['links']:
        packet['outcome'] = 'empty'
        packet['note'] = ('No links were followed from this item'
                          + ('; `skipped` counts the links left out.' if page['skipped'] else '.'))
    if notices:
        packet['notices'] = [dict(notice) for notice in notices]
    if enforce_size and not _metadata_packet_fits(packet, limits.EXPLORE_PACKET_BUDGET_BYTES, view):
        return {
            **envelope('explore_link', outcome='refused', ok=False, code='response_limit',
                       error='The walk page exceeds its response budget.', duration_ms=duration_ms),
        }
    return packet


def _activity_item(row: dict, calendar: Calendar) -> dict:
    # Internal activity rows can grow without expanding or breaking the MCP
    # contract. Copy only declared facts; content and shortening are computed.
    identity = row.get('reference')
    if not isinstance(identity, str) or not identity:
        raise ValueError('chronology evidence requires its record id')
    item = {'id': identity, **{key: row[key] for key in ActivityItem.__annotations__
                               if key not in {'id', 'content', 'shortened', 'original_chars'}
                               and row.get(key) is not None}}
    item.update(recorded_at=row['recorded_at'], time_basis=row['time_basis'])
    at = parse_time(item.get('activity_at'))
    if at is None:
        raise ValueError('chronology evidence requires its activity time')
    item['activity_at'] = calendar.show(at)
    if item.get('note') is not None:
        # A note entry's note is dated like every other time in the reply.
        item['note'] = show_note_time(item['note'], calendar)
    text = row.get('text')
    if text is None:
        return item
    if not isinstance(text, str):
        raise ValueError('chronology evidence must be text')
    item['content'] = bounded_prefix(text, limits.CHRONOLOGY_EXCERPT_CHARS)
    if item['content'] != text:
        item.update(shortened=True, original_chars=len(text))
    return item


def activity_fits(page: dict, *, calendar: Calendar, view: ReplyView | None) -> bool:
    """Whether the recent_context reply holding ``page`` fits its byte bound."""
    return _excess(activity_packet(page, duration_ms=0, calendar=calendar), view, limits.ACTIVITY_BUDGET_BYTES) <= 0


def activity_packet(page: dict | None, *, duration_ms: float, code: str | None = None, error: str | None = None,
                    retryable: bool = False, field: str | None = None,
                    calendar: Calendar = UTC_CALENDAR) -> ActivityPacket:
    """The recent_context reply, its activity times shown by ``calendar``."""
    page = dict(page or {})
    items = [_activity_item(row, calendar) for row in page.get('items') or ()]
    if code is not None:
        outcome = failure_outcome(code)
    else:
        outcome = 'degraded' if page.get('degradations') else 'served' if items else 'empty'
    return {
        **envelope('recent_context', outcome=outcome, ok=code is None, code=code, error=error, retryable=retryable,
                   field=field, duration_ms=duration_ms),
        'items': items, 'count': len(items),
        **({'span': {end: _shown(page['span'][end], calendar) for end in ('from', 'to')}} if page.get('span') else {}),
        **({'newer_changes': page['newer_changes']} if page.get('newer_changes') is not None else {}),
        **({'history_starts': {lane: _shown(start, calendar) for lane, start in page['history_starts'].items()}}
           if page.get('history_starts') else {}),
        **({'cursor': page['cursor']} if page.get('cursor') else {}),
        **({'notices': tool_notices(page['degradations'])} if page.get('degradations') else {}),
    }


def _shown(sortable: str, calendar: Calendar) -> str:
    at = parse_time(sortable)
    if at is None:
        raise ValueError('chronology evidence requires its activity time')
    return calendar.show(at)
