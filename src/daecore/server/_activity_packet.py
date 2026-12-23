"""The reply of recent_context: recent changes, newest first."""
from daecore.documents.excerpts import bounded_prefix
from daecore.memory.read_facts import show_note_time
from daecore.server.notices import tool_notices
from daecore.server.rendering import ReplyView
from daecore.time_utils import UTC_CALENDAR, Calendar, parse_time

from . import packet_contracts as limits
from ._packet_render import reply_excess
from .packet_contracts import ActivityItem, ActivityPacket, envelope, refusal

# What an entry states as it was read; its content and any shortening are computed here.
_READ_FACTS = tuple(key for key in ActivityItem.__annotations__ if key not in {'id', 'content', 'shortened', 'original_chars'})


def activity_refusal(code: str, error: str, *, duration_ms: float, retryable: bool = False,
                     field: str | None = None) -> ActivityPacket:
    return {**refusal('recent_context', code, error, duration_ms=duration_ms, retryable=retryable, field=field),
            'items': [], 'count': 0}


def activity_packet(page: dict, *, duration_ms: float, calendar: Calendar = UTC_CALENDAR) -> ActivityPacket:
    """The recent_context reply, its activity times shown by ``calendar``."""
    items = [_activity_item(row, calendar) for row in page.get('items') or ()]
    outcome = 'degraded' if page.get('degradations') else 'served' if items else 'empty'
    packet: ActivityPacket = {**envelope('recent_context', outcome=outcome, duration_ms=duration_ms),
                              'items': items, 'count': len(items)}
    if page.get('span'):
        packet['span'] = {end: _shown(page['span'][end], calendar) for end in ('from', 'to')}
    if page.get('newer_changes') is not None:
        packet['newer_changes'] = page['newer_changes']
    if page.get('history_starts'):
        packet['history_starts'] = {lane: _shown(start, calendar) for lane, start in page['history_starts'].items()}
    if page.get('cursor'):
        packet['cursor'] = page['cursor']
    if page.get('degradations'):
        packet['notices'] = tool_notices(page['degradations'])
    return packet


def activity_fits(page: dict, *, calendar: Calendar, view: ReplyView | None) -> bool:
    """Whether the recent_context reply holding ``page`` fits its byte bound."""
    return reply_excess(activity_packet(page, duration_ms=0, calendar=calendar), view, limits.ACTIVITY_BUDGET_BYTES) <= 0


def _activity_item(row: dict, calendar: Calendar) -> dict:
    # Internal activity rows can grow without expanding or breaking the MCP
    # contract. Copy only declared facts; content and shortening are computed.
    identity = row.get('reference')
    if not isinstance(identity, str) or not identity:
        raise ValueError('chronology evidence requires its record id')
    item = {'id': identity, **{key: row[key] for key in _READ_FACTS if row.get(key) is not None}}
    item.update(recorded_at=row['recorded_at'], time_basis=row['time_basis'])
    item['activity_at'] = _shown(item.get('activity_at'), calendar)
    if item.get('note') is not None:
        # A note entry's note is dated like every other time in the reply.
        item['note'] = show_note_time(item['note'], calendar)
    return {**item, **_excerpt(row.get('text'))}


def _excerpt(text) -> dict:
    """The opening of an entry's words; a retirement has none."""
    if text is None:
        return {}
    if not isinstance(text, str):
        raise ValueError('chronology evidence must be text')
    content = bounded_prefix(text, limits.CHRONOLOGY_EXCERPT_CHARS)
    return {'content': content, **({'shortened': True, 'original_chars': len(text)} if content != text else {})}


def _shown(sortable: str, calendar: Calendar) -> str:
    at = parse_time(sortable)
    if at is None:
        raise ValueError('chronology evidence requires its activity time')
    return calendar.show(at)
