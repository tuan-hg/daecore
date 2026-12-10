"""The calls a reply suggests next: one reply-level list an agent can run as written.

A reply carries at most three entries. An entry for a mark only one shown
item carries names that item's id, or for a listed link the record writing
it; an entry for several leaves `id` out of its arguments, and its reason
names the mark those items carry, so an entry's size never depends on how
many items carry the mark. The list is derived from the reply as it is
finally shown, so every size bound measures it and detail added or trimmed
later changes it.
"""
from __future__ import annotations

from typing import Any, TypedDict

NEXT_LIMIT = 3


class NextCall(TypedDict):
    tool: str
    arguments: dict[str, Any]
    reason: str


# What an item leaves for a fuller read, in the order a reply keeps them:
# the mark, the inspect sections that answer it, and the reason for several
# items and for the one item a reply shows.
_FULLER_READS: tuple[tuple[str, tuple[str, ...], str, str], ...] = (
    ('corrected', ('lineage', 'bodies'),
     'For a result marked corrected, add its id: how it replaced earlier memories.',
     'How this memory replaced earlier memories.'),
    ('whole', (),
     'For a result marked shortened, or whose notes or metadata were left out, add its id: all of it.',
     'All of this item.'),
    ('code_references', ('code_references',),
     'For an item whose support lists missing code references, add its id: each one, with its dates and any '
     'exact-move hint.',
     'Each missing code reference, with its dates and any exact-move hint.'),
    ('provenance', ('provenance',),
     'For an item naming more origin workspaces than it shows, add its id: all of them.',
     'Every workspace that saved this text.'),
)


def _marks(item: dict) -> set[str]:
    """What a shown item leaves for a fuller read."""
    marks = set()
    if item.get('corrected'):
        marks.add('corrected')
    # A note block carries its hint exactly while some notes are not shown.
    left_out = item.get('shortened') or item.get('metadata_omitted') or (item.get('annotations') or {}).get('hint')
    if left_out:
        marks.add('whole')
    if (item.get('support') or {}).get('code_references'):
        marks.add('code_references')
    if item.get('origin_workspaces_total'):
        marks.add('provenance')
    return marks


def _inspect(include: tuple[str, ...], reason: str, *, memory_id: str | None = None) -> NextCall:
    arguments: dict[str, Any] = {} if memory_id is None else {'id': memory_id}
    if include:
        arguments['include'] = list(include)
    return {'tool': 'inspect', 'arguments': arguments, 'reason': reason}


def items_next(items, *, first=(), left_out: bool = False) -> list[NextCall]:
    """``first``, the tool's own suggestions, then a fuller read for what the shown items leave out;
    ``left_out`` says the reply left out some item's metadata, without naming the item."""
    holders: dict[str, set] = {mark: set() for mark, *_reads in _FULLER_READS}
    for item in items or ():
        for mark in _marks(item):
            holders[mark].add(item.get('id', item.get('from')))
    if left_out:
        holders['whole'].add(None)
    calls = list(first)
    for mark, include, several, one in _FULLER_READS:
        ids = holders[mark]
        if len(ids) == 1 and None not in ids:
            calls.append(_inspect(include, one, memory_id=next(iter(ids))))
        elif ids:
            calls.append(_inspect(include, several))
    return calls[:NEXT_LIMIT]


def item_next(item: dict, *, shown: frozenset[str] | set[str] = frozenset()) -> list[NextCall]:
    """A fuller read of the one item a reply shows, for what it leaves out and has not already ``shown``."""
    marks = _marks(item) - {'whole'}
    calls = [_inspect(include, one, memory_id=item['id']) for mark, include, _several, one in _FULLER_READS
             if mark in marks and include[0] not in shown]
    return calls[:NEXT_LIMIT]


__all__ = ['NEXT_LIMIT', 'NextCall', 'item_next', 'items_next']
