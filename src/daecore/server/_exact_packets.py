"""The replies of the exact reads: browse's pages and fetch_stats' counts."""
from collections.abc import Callable

from daecore.server.next_calls import NextCall
from daecore.server.notices import tool_notice, tool_notices
from daecore.server.reads.pagination import group_cursor, longest_fitting_prefix
from daecore.server.rendering import ReplyView

from . import packet_contracts as limits
from ._packet_render import (
    _rendered_prefix,
    _rendered_text_bytes,
    reply_excess,
    serialized_size,
)
from .packet_contracts import BrowsePacket, StatsPacket, envelope, refusal

# The fetch_stats reports, each stating how many records it measured.
_REPORTS = ('attribution', 'citations', 'links')
_STATS_BUDGET_BYTES = 16_000
_STATS_FIELDS = ('unit', 'snapshot', 'complete', 'reason', 'totals', 'measure', 'cursor', 'attribution', 'citations', 'links',
                 'groups')


def _name_metadata(packet, source):
    """Publish the same freshness and counted uncertainty on both exact tools."""
    for field in ('files_checked_at', 'checks_published_at'):
        if source.get(field) is not None:
            packet[field] = source[field]
    count = source.get('files_unchecked')
    if count:
        notices = [notice for notice in packet.get('notices', ()) if notice['code'] != 'files_unchecked']
        packet['notices'] = [*notices, tool_notice('files_unchecked', count=count)]
        packet['outcome'] = 'degraded'


# -- browse -------------------------------------------------------------------


def browse_refusal(code: str, error: str, *, duration_ms: float, retryable: bool = False,
                   field: str | None = None) -> BrowsePacket:
    return {**refusal('browse', code, error, duration_ms=duration_ms, retryable=retryable, field=field),
            'items': [], 'count': 0, 'cursor': None, 'order': None}


def _browse_outcome(page: dict) -> str:
    if page.get('degradations'):
        return 'degraded'
    # A page whose checking budget ran out can hold no match yet keep a
    # cursor; the listing is empty only once no cursor remains.
    return 'served' if page.get('items') or page.get('cursor') else 'empty'


def _browse_reply(page: dict, *, duration_ms: float) -> BrowsePacket:
    items = list(page.get('items') or ())
    packet: BrowsePacket = {
        **envelope('browse', outcome=_browse_outcome(page), duration_ms=duration_ms),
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


def _browse_excess(packet: dict, view: ReplyView | None) -> int:
    return reply_excess(packet, view, limits.BROWSE_BUDGET_BYTES)


def _within_browse_bound(packet: BrowsePacket, view: ReplyView | None) -> BrowsePacket:
    if _browse_excess(packet, view) <= 0:
        return packet
    refused = browse_refusal('response_limit', 'The metadata page exceeds its response budget; narrow the filters.',
                             duration_ms=packet['duration_ms'])
    return {**refused, 'order': packet['order']}


def browse_packet(page: dict, *, duration_ms: float, view: ReplyView | None = None) -> BrowsePacket:
    return _within_browse_bound(_browse_reply(page, duration_ms=duration_ms), view)


def fitted_browse_packet(project: Callable[[int], dict], matches: int, *, duration_ms: float,
                         view: ReplyView | None = None) -> BrowsePacket:
    """The longest prefix of a page's ``matches`` whose reply fits, as ``project(count)`` reads it out, so a match left
    off opens the next page. Only a full text too large for a page of its own is shortened; no identity is dropped."""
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


# -- fetch_stats --------------------------------------------------------------


def stats_refusal(code: str, error: str, *, duration_ms: float, retryable: bool = False,
                  field: str | None = None) -> StatsPacket:
    return refusal('fetch_stats', code, error, duration_ms=duration_ms, retryable=retryable, field=field)


def stats_packet(result: dict, *, duration_ms: float, view: ReplyView | None = None,
                 listing: Callable[[list], NextCall | None] | None = None) -> StatsPacket:
    """The count reply. ``listing`` gives the call that lists one of the groups a page shows."""
    packet = _fitted_stats(_stats_reply(result, duration_ms), result.get('_group_page'), view)
    if packet is None:
        refused = stats_refusal('response_limit', 'The aggregate exceeds its response budget; narrow the filters or grouping.',
                                duration_ms=duration_ms)
        return {**refused, 'complete': False}
    return _with_listing(packet, listing, view)


def _stats_reply(result: dict, duration_ms: float) -> StatsPacket:
    reduced = result.get('degradations') or not result.get('complete', True)
    packet: StatsPacket = envelope('fetch_stats', outcome='degraded' if reduced else 'served', duration_ms=duration_ms)
    packet.update({key: result[key] for key in _STATS_FIELDS if key in result})
    if result.get('degradations'):
        packet['notices'] = tool_notices(result['degradations'])
    _name_metadata(packet, result)
    # A report that measured no record is left out with a notice naming it, never shown as zeros.
    if empty := [name for name in _REPORTS if name in packet and not packet[name]['population']]:
        for name in empty:
            del packet[name]
        packet['notices'] = [*packet.get('notices', []), tool_notice('reports_empty', reason=', '.join(empty))]
    return packet


def _stats_fit(packet: dict, view: ReplyView | None) -> bool:
    return reply_excess(packet, view, _STATS_BUDGET_BYTES) <= 0


def _fitted_stats(packet: StatsPacket, group_page: dict | None, view: ReplyView | None) -> StatsPacket | None:
    """``packet`` with its groups cut to a page that fits, or else with its largest reports left out and named in
    a notice; None when neither is enough."""
    omitted = []
    while not _stats_fit(packet, view):
        if (paged := _fitting_groups(packet, group_page, view)) is not None:
            return paged
        if (name := _largest_report(packet, view)) is None:
            return None
        del packet[name]
        omitted.append(name)
        notice = tool_notice('reports_omitted', reason=', '.join(omitted))
        packet['notices'] = [item for item in packet.get('notices', []) if item['code'] != 'reports_omitted'] + [notice]
        packet['outcome'] = 'degraded'
    return packet


def _fitting_groups(packet: StatsPacket, group_page: dict | None, view: ReplyView | None) -> StatsPacket | None:
    """The most groups one reply can hold, with the cursor that continues after them; None when not even one fits."""
    if not group_page or 'groups' not in packet:
        return None
    groups, buckets = packet['groups'], packet['groups']['buckets']

    def prefix(size: int) -> dict:
        shown = {**packet, 'groups': {**groups, 'buckets': buckets[:size]}}
        if cursor := group_cursor(group_page, size):
            shown['cursor'] = cursor
        else:
            shown.pop('cursor', None)
        return shown

    low, high = 0, len(buckets)
    while low < high:
        size = (low + high + 1) // 2
        if _stats_fit(prefix(size), view):
            low = size
        else:
            high = size - 1
    return prefix(low) if low else None


def _largest_report(packet: StatsPacket, view: ReplyView | None) -> str | None:
    """The optional part whose removal makes the reply shortest, or None when removing any would not help."""
    before = serialized_size(packet, view, automatic=False)
    savings = [(before - serialized_size({key: value for key, value in packet.items() if key != name}, view, automatic=False),
                name) for name in (*_REPORTS, 'snapshot') if name in packet]
    saving, name = max(savings, default=(0, ''))
    return name if saving > 0 else None


def _with_listing(packet: dict, listing: Callable[[list], NextCall | None] | None, view: ReplyView | None) -> dict:
    """``packet`` with the call that lists one of the groups it shows, when it still fits: the call is optional
    help and never displaces a group or a report."""
    if listing is None or not packet.get('complete', True):
        return packet
    call = listing((packet.get('groups') or {}).get('buckets') or [])
    offered = {**packet, 'next': [call]} if call else packet
    return offered if _stats_fit(offered, view) else packet
