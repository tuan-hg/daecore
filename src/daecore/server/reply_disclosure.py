"""What a fitted reply says about itself: what it left out, why an item is flagged and which call reads more."""
from __future__ import annotations

# Reads whose shown items can each leave something for a fuller read.
_ITEM_READS = frozenset({'recall', 'browse', 'recent_context', 'explore_link'})


def final_disclosure(body: dict, packet: dict) -> dict:
    """Keep omissions, explanations and suggested calls truthful after each candidate without altering saved facts."""
    tool = packet['tool']
    if not packet['ok']:
        return body
    if tool in _ITEM_READS:
        _suggest(body, _disclose_items(body, packet))
    elif tool == 'inspect' and str(body.get('id', '')).startswith(('mem_', 'imp_')):
        _suggest(body, _disclose_memory(body))
    elif tool == 'health':
        # Its review lists flagged memories; a count alone, as the operator's figures give, explains nothing.
        _explain_missing_code(body, bool((body.get('code_references') or {}).get('review')))
    return body


def _suggest(body: dict, calls: list) -> None:
    if calls:
        body['next'] = calls
    else:
        body.pop('next', None)


def _disclose_items(body: dict, packet: dict) -> list:
    """Settle the items of a listing, and return the calls that read what it left out."""
    from daecore.server.next_calls import items_next

    recalled = packet['tool'] == 'recall'
    for item in _rows(body, 'items'):
        _lean(item, always_current=recalled)
    items = [*_rows(body, 'items'), *_rows(body, 'full_text')]
    left_out = bool(packet.get('metadata_omitted'))
    if recalled:
        _state_omissions(body, items, details_left_out=left_out)
    _explain_missing_code(body, _flags_missing_code(items))
    return items_next(items, first=packet.get('next') or (), left_out=left_out)


def _disclose_memory(body: dict) -> list:
    from daecore.server.next_calls import item_next

    _lean(body)
    _explain_missing_code(body, _flags_missing_code((body,)))
    return item_next(body, shown=body.keys())


def _rows(body: dict, field: str) -> list[dict]:
    return [item for item in body.get(field) or () if isinstance(item, dict)]


def _lean(item: dict, *, always_current: bool = False) -> None:
    """Leave out of one shown item what a reader already knows, on copies of its blocks."""
    if item.get('correction'):
        item['correction'] = _lean_correction(item['correction'], item.get('id'))
    notes = item.get('annotations') or {}
    if 'items' in notes and not notes['items']:
        item['annotations'] = {key: value for key, value in notes.items() if key != 'items'}
    if always_current and item.get('current') is True:
        # Recall serves only current memory, so its state says nothing.
        del item['current']


def _lean_correction(correction: dict, item_id) -> dict:
    """A correction block without what a reader already knows: its fixed scope, a resolution of
    `current`, counts equal to what it shows, and a replacement naming the item itself."""
    lean = {key: value for key, value in correction.items() if key != 'scope'}
    if lean.get('resolution') == 'current':
        del lean['resolution']
    events = [_lean_event(event, item_id) for event in lean.get('events') or ()]
    if 'events' in lean:
        lean['events'] = events
    if lean.get('events_total') == len(events):
        del lean['events_total']
    if 'relationships_total' in lean and lean['relationships_total'] == lean.get('relationships_shown'):
        del lean['relationships_total']
        lean.pop('relationships_shown', None)
    return lean


def _lean_event(event: dict, item_id) -> dict:
    return {key: value for key, value in event.items() if not (key == 'replacement' and value == item_id)}


def _state_omissions(body: dict, items: list[dict], *, details_left_out: bool) -> None:
    """One notice saying what recall left out to fit its reply, in place of a bare flag.

    It names only what is missing; the reply's `next` says how to read it.
    """
    parts = []
    if details_left_out or any(item.get('metadata_omitted') for item in items):
        parts.append('links or heading paths of some results')
    if any(_notes_left_out(item) for item in items):
        parts.append('notes past a preview')
    _keep_one_notice(body, 'metadata_omitted', {
        'code': 'metadata_omitted', 'message': 'Left out to fit: ' + '; '.join(parts) + '.'} if parts else None)


def _notes_left_out(item: dict) -> bool:
    # A note block carries its hint exactly while some notes are not shown.
    return bool((item.get('annotations') or {}).get('hint'))


def _flags_missing_code(items) -> bool:
    return any((item.get('support') or {}).get('code_references') for item in items)


def _explain_missing_code(body: dict, flagged: bool) -> None:
    """One explanation in a reply that shows a memory flagged for missing code references, and none otherwise."""
    from daecore.server.notices import tool_notice

    _keep_one_notice(body, 'missing_code_references', tool_notice('missing_code_references') if flagged else None)


def _keep_one_notice(body: dict, code: str, notice: dict | None) -> None:
    """Make ``notice`` the reply's only one with ``code``, or remove them all when it is None."""
    notices = [kept for kept in body.get('notices') or () if kept.get('code') != code]
    if notice is not None:
        notices.append(notice)
    if notices:
        body['notices'] = notices
    else:
        body.pop('notices', None)


__all__ = ['final_disclosure']
