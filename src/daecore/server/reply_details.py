"""The optional details of a reply: what the packet holds beyond the required facts, offered while the reply has room.

Each detail is one whole unit, which ``reply_contracts.admit_details`` tries on the reply and keeps if it fits.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import partial

from daecore.server.rendering import ReplyView, render
from daecore.server.reply_contracts import DetailUnit, admit_details, baseline_notes_fit

_DETAILED_TOOLS = frozenset({'recall', 'browse', 'recent_context', 'explore_link', 'inspect'})
# Views that preview note text in the space a reply has left, from notes their
# packets dated. Recent context shows a noted entry's newest note as its
# content; the lists that point at inspection show only the count.
_NOTE_PREVIEW_TOOLS = frozenset({'recall', 'browse'})
# The order in which units are tried.
_NOTE, _CORRECTION, _ORIGINS, _WHOLE_TEXT = range(4)


@dataclass(frozen=True)
class _Holder:
    """One item that a reply shows, with the facts its packet holds about it."""

    identity: str
    facts: dict
    # None when the item is the reply itself, as in an inspection.
    position: int | None = None

    def shown(self, reply: dict) -> dict:
        return reply if self.position is None else reply['items'][self.position]


def detail_units(packet: dict, view: ReplyView, body: dict) -> list[DetailUnit]:
    """Pure candidates from captured facts; no diagnostics or additional reads."""
    tool = packet['tool']
    if not packet['ok'] or tool not in _DETAILED_TOOLS:
        return []
    units = [unit for holder in _holders(packet, body) for unit in _item_units(tool, holder, view, body)]
    if tool == 'browse':
        units.extend(_whole_texts(packet, view, body))
    if tool == 'inspect':
        units.extend(_source_context(packet, view, body))
    return units


def _holders(packet: dict, body: dict) -> Iterator[_Holder]:
    # A listed link names no item of its own and carries no details.
    facts = {item['id']: item for item in packet.get('items', ()) if 'id' in item}
    for position, item in enumerate(body.get('items', ())):
        if item.get('id') in facts:
            yield _Holder(item['id'], facts[item['id']], position)
    payload = packet.get('inspection') or {}
    if packet['tool'] == 'inspect' and payload.get('record'):
        yield _Holder(body['id'], payload.get('read_facts', {}))


def _item_units(tool: str, holder: _Holder, view: ReplyView, body: dict) -> Iterator[DetailUnit]:
    details = holder.facts.get('details') or {}
    if tool in _NOTE_PREVIEW_TOOLS:
        previewed = len(holder.shown(body).get('annotations', {}).get('items', ()))
        for number, note in enumerate(details.get('notes', ())[previewed:], start=previewed):
            yield DetailUnit(_NOTE, holder.identity, partial(_add_note, holder, note), round=number)
    if correction := details.get('correction'):
        yield DetailUnit(_CORRECTION, holder.identity, partial(_add_correction, holder, _dated(correction, view)))
    origins = _origins(tool, holder.facts, view)
    if len(origins) > len(holder.shown(body).get('origin_workspaces', ())):
        yield DetailUnit(_ORIGINS, holder.identity, partial(_add_origins, holder, origins))


def _dated(correction: dict, view: ReplyView) -> dict:
    from daecore.memory.read_facts import READ_FACT_TIME_PATHS
    from daecore.time_utils import UTC_CALENDAR, shown_times

    return shown_times({'correction': correction}, READ_FACT_TIME_PATHS, view.calendar or UTC_CALENDAR)['correction']


def _origins(tool: str, facts: dict, view: ReplyView) -> list[str]:
    """Every workspace that saved the item's exact text, by public name."""
    from daecore.server.scoping import origin_workspace_names

    if tool == 'inspect' and view.inspection is not None:
        return list(view.inspection.origin_workspaces)
    return origin_workspace_names(facts.get('origin_workspace_ids', ()), view.workspace_names or {},
                                  include_single=facts.get('workspace_id') is None)


def _add_note(holder: _Holder, note: dict, reply: dict) -> None:
    block = holder.shown(reply)['annotations']
    block.setdefault('items', []).append({'note_id': note['note_id'], 'content': note['content'], 'at': note['at']})
    _note_header(block)


def _add_correction(holder: _Holder, correction: dict, reply: dict) -> None:
    holder.shown(reply).update(correction=correction)


def _add_origins(holder: _Holder, origins: list[str], reply: dict) -> None:
    item = holder.shown(reply)
    item['origin_workspaces'] = origins
    item.pop('origin_workspaces_total', None)


def _whole_texts(packet: dict, view: ReplyView, body: dict) -> Iterator[DetailUnit]:
    """The whole text of each listed item that shows an excerpt."""
    # A page of links holds no full text to complete.
    if 'full_text' in view.include or not packet.get('full_text'):
        return
    bodies = {item['id']: item for item in packet['full_text']}
    for position, item in enumerate(body.get('items', ())):
        whole = bodies.get(item['id'])
        if whole is not None and _completes(whole, item):
            yield DetailUnit(_WHOLE_TEXT, item['id'], partial(_add_whole_text, bodies, position, whole))


def _completes(whole: dict, item: dict) -> bool:
    return not whole.get('shortened') and whole['content'] != item.get('content')


def _add_whole_text(bodies: dict, position: int, whole: dict, reply: dict) -> None:
    item = reply['items'][position]
    item['content'] = whole['content']
    item.pop('shortened', None)
    item.pop('original_chars', None)
    if all(row.get('content') == bodies.get(row['id'], {}).get('content') for row in reply['items']):
        _remove_more(reply, 'full_text')


def _source_context(packet: dict, view: ReplyView, body: dict) -> Iterator[DetailUnit]:
    """What stands around an inspected passage in its file."""
    if 'context' not in body.get('more', ()):
        return
    expanded = render(packet, replace(view, include=view.include | {'context'}))
    if expanded.get('context'):
        yield DetailUnit(_WHOLE_TEXT, body['id'], partial(_add_context, expanded['context']))


def _add_context(context, reply: dict) -> None:
    reply['context'] = context
    _remove_more(reply, 'context')


def _remove_more(reply: dict, section: str) -> None:
    if section in reply.get('more', ()):
        reply['more'].remove(section)
        if not reply['more']:
            reply.pop('more')


def seed_note_previews(packet: dict, view: ReplyView) -> None:
    """Use the shared policy for the existing baseline, before evidence fitting."""
    body = render(packet, view)
    units = [unit for unit in detail_units(packet, view, body) if unit.priority == _NOTE]
    selected = admit_details(body, units, fits=baseline_notes_fit)
    for item, shown in zip(packet['items'], selected.get('items', ()), strict=True):
        if 'annotations' in shown:
            item['annotations'] = shown['annotations']


def trim_note_preview(items: list[dict]) -> dict | None:
    """Drop and return the last shown note of the lowest-ranked item in ``items`` that shows one.

    A note is shown whole or not at all; its block's count and hint stay, so the reply still says notes exist.
    """
    for item in reversed(items):
        block = item.get('annotations')
        if block and block.get('items'):
            note = block['items'].pop()
            _note_header(block)
            return note
    return None


def _note_header(block: dict) -> None:
    from daecore.memory.records.annotations import set_note_hint

    set_note_hint(block, len(block['items']))


__all__ = ['detail_units', 'seed_note_previews', 'trim_note_preview']
