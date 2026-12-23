"""The reply of explore_link: one page of a walk, or the refusal that replaced it."""
from daecore.server.rendering import ReplyView

from . import packet_contracts as limits
from ._packet_render import reply_excess
from .packet_contracts import ExplorePacket, envelope, refusal


def explore_refusal(code: str, error: str, *, duration_ms: float, retryable: bool = False, action: str | None = None,
                    by: str | None = None, field: str | None = None) -> ExplorePacket:
    return refusal('explore_link', code, error, duration_ms=duration_ms, retryable=retryable, action=action, by=by, field=field)


def explore_packet(page: dict, *, duration_ms: float, notices=(), first_page: bool = False,
                   view: ReplyView | None = None, enforce_size: bool = True) -> ExplorePacket:
    """One walk page. A complete first page that reached nothing beyond its root says so in words, with outcome
    ``empty``, instead of looking like a served walk."""
    packet = {
        **envelope('explore_link', outcome='served', duration_ms=duration_ms),
        **{key: page[key] for key in ('root', 'items', 'links')},
        **_given(page, 'root_parts'),
        **{key: page[key] for key in ('levels', 'counts', 'complete')},
        **({'skipped': dict(page['skipped'])} if page['skipped'] else {}),
        **({'cursor': page['cursor']} if page['cursor'] is not None else {}),
        **({'links_changed': True} if page['links_changed'] else {}),
        **_given(page, 'reason', 'attention'),
        **({'attention_total': page['attention_total']} if page['attention_total'] > len(page['attention']) else {}),
    }
    if first_page and page['complete'] and not page['links']:
        packet['outcome'] = 'empty'
        packet['note'] = ('No links were followed from this item'
                          + ('; `skipped` counts the links left out.' if page['skipped'] else '.'))
    if notices:
        packet['notices'] = [dict(notice) for notice in notices]
    if enforce_size and reply_excess(packet, view, limits.EXPLORE_PACKET_BUDGET_BYTES) > 0:
        return explore_refusal('response_limit', 'The walk page exceeds its response budget.', duration_ms=duration_ms)
    return packet


def _given(page: dict, *names: str) -> dict:
    """The named parts of a page that hold something."""
    return {name: page[name] for name in names if page.get(name)}
