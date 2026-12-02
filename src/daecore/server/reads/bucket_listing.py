"""The browse query that lists what a count counted, offered in the count's reply.

A count names a group by its dimensions' values, and some of those values select
other records when copied into ``where`` as they are: a client name also matches
longer names that begin with it, a week is a span of days, a document groups only
its passages, and a link value belongs inside a link condition. This module owns
how each value becomes conditions that select exactly the group. A listing must
also keep every condition the count applied, so a group of a field the count
already filters gets one only where writing its value can only narrow that
condition; otherwise, or for a null no condition selects, there is none.
"""
from __future__ import annotations

import calendar as _calendar
from datetime import date, timedelta
from typing import Any

from daecore import read_vocabulary as vocabulary
from daecore.read_vocabulary import (
    DATE_GROUPS,
    INAPPLICABLE,
    LATEST_RETURN,
    LINK_GROUPS,
    NO_LINK,
    NO_RETURNS,
    RECORDS,
    RETURN_CLIENT,
    RETURN_CLIENT_PREFIX,
    RETURN_COUNTS,
    RETURN_GROUPS,
    RETURN_MONTH,
)
from daecore.server.next_calls import NextCall
from daecore.time_utils import FIRST_FILTER_DATE, LAST_FILTER_DATE

# The author and contribution conditions, and the part of each a dimension names.
_PARTS = {'creator_client': ('created_by', 'client'), 'creator_model': ('created_by', 'model'),
          'contributor_client': ('contributed_by', 'client'), 'contributor_model': ('contributed_by', 'model'),
          'contributor_action': ('contributed_by', 'action')}
# Link condition keys that take a list of values, and the splits that read only the links a record writes.
_LISTED_LINK_KEYS = frozenset({'status', 'resolution', 'owner'})
_OUTGOING_SPLITS = frozenset({'link_status', 'link_resolution', 'link_target'})
# The dimensions whose null group a condition selects: unknown authors, undated records and unscored ones.
# A null group of any other dimension, such as memory saved outside any workspace, has no condition.
_NULL_LISTED = frozenset({*_PARTS, *DATE_GROUPS, 'strict_label', RETURN_MONTH, RETURN_CLIENT}) - {'contributor_action'}
# The conditions a listing may write although the count already sets them, because a group's value can only
# narrow them: the kinds read, one state, retirement or format of those allowed, days within the bounds, a part
# of the same author or contribution, and a link condition beside or inside the count's own. Every other
# condition the count sets a listing keeps exactly, or the group gets no listing.
NARROWED = frozenset({'id_prefix', 'state', 'retired_how', 'format', 'recorded_from', 'recorded_to',
                      'created_by', 'contributed_by', 'links', *RETURN_COUNTS, LATEST_RETURN, 'returned_by_recall'})
# What a reason says about each grouped dimension whose values a key cannot carry into where as they are.
_NOTES = {
    'client': '`exact` true keeps out longer client names that begin with it, and an unknown one is null',
    'date': 'a week, month or year is the `recorded_from` and `recorded_to` days it spans, and its null group '
            '`dated` false',
    'document': 'a `document` group counts passages, so `id_prefix` is [`corp_`]',
    'link': 'a link group is one `links` condition with its values: `none` is `absent` true, and `items` 0 '
            'beside another link value adds `occurrences` min 1',
    'label': 'a `label` group lists with `strict` false',
    'strict_label': 'a `strict_label` group lists with `strict` true, its unscored null group `scored` false',
    'inapplicable': '`inapplicable` lists as the kinds of record that cannot carry the field',
    'measure': 'ordering by the measured number keeps only the kinds that carry it',
    'return_count': "use the count bucket's inclusive min and max, omitting max for 10+",
    'return_month': "use the local month's days in `last_returned_by_recall`, or `times_returned_by_recall` max 0 for null",
    'return_client': 'use `returned_by_recall.client` for the app (null for unknown), or `times_returned_by_recall` '
                     'max 0 for `none`. Remove one leading `client:` from an app key. A bucket requiring a second '
                     'reply condition has no listing',
}
_DIMENSION_NOTES = {'creator_client': 'client', 'contributor_client': 'client', 'document': 'document',
                    'label': 'label', 'strict_label': 'strict_label',
                    **dict.fromkeys(DATE_GROUPS, 'date'), **dict.fromkeys(LINK_GROUPS, 'link'),
                    **dict.fromkeys(RETURN_COUNTS, 'return_count'), RETURN_MONTH: 'return_month', RETURN_CLIENT: 'return_client'}


class _Unlisted(Exception):
    """No browse condition selects exactly the group within what the count read."""


def _field(name: str) -> vocabulary.Field | None:
    """The where row ``name``, the classifier's among them: its groupings exist only when it is installed."""
    from daecore.classifier.agent_contract import READ_FIELDS

    return next((row for row in (*vocabulary.WHERE, *READ_FIELDS) if row.name == name), None)


def _carriers(dimension: str) -> tuple[str, ...]:
    """The kinds of record that carry a value of ``dimension``; the others count as ``inapplicable``."""
    if dimension == 'document':
        return ('corp_',)  # A whole document is not one of its own passages.
    if dimension in RETURN_GROUPS:
        return ('mem_',)
    if dimension in LINK_GROUPS:
        return vocabulary.field(vocabulary.LINK, LINK_GROUPS[dimension]).carried_by
    row = _field(_PARTS.get(dimension, ('label' if dimension == 'strict_label' else dimension,))[0])
    return row.carried_by if row is not None else vocabulary.KINDS


def _days(dimension: str, key: str) -> tuple[str, str]:
    """The first and last local days of a week named by its Monday, a month or a year, within the dates a
    filter accepts: a dated record lies inside them, so the group's records do too."""
    if dimension == 'week':
        first = date.fromisoformat(key)
        last = min(first, LAST_FILTER_DATE - timedelta(days=6)) + timedelta(days=6)
    elif dimension in ('month', RETURN_MONTH):
        year, month = map(int, key.split('-'))
        first, last = date(year, month, 1), date(year, month, _calendar.monthrange(year, month)[1])
        if dimension == RETURN_MONTH:
            # Delivery instants can lie beyond selectable days. Clip only to the count's own conditions.
            return first.isoformat(), last.isoformat()
    else:
        first, last = date(int(key), 1, 1), date(int(key), 12, 31)
    return max(first, FIRST_FILTER_DATE).isoformat(), min(last, LAST_FILTER_DATE).isoformat()


def _link_condition(values: dict[str, Any]) -> dict[str, Any]:
    """The one link condition holding a group's link values."""
    if NO_LINK in values.values():
        return {'absent': True}
    condition = {LINK_GROUPS[split]: [value] if LINK_GROUPS[split] in _LISTED_LINK_KEYS else value
                 for split, value in values.items()}
    # Beside another link value, no held item still means at least one such link.
    if condition.get('items') == '0' and len(values) > 1:
        condition['occurrences'] = {'min': 1}
    return condition


class _Listing:
    """The conditions of one group's listing, written over a copy of the count's own."""

    def __init__(self, query: dict[str, Any]):
        self.query = query
        self.base = {name: value for name, value in (query.get('where') or {}).items() if value is not None}
        self.where = dict(self.base)
        self.selected = list(self.base.get('id_prefix') or RECORDS)
        self.kinds = list(self.selected)
        self.notes: set[str] = set()

    def put(self, name: str, value: Any) -> None:
        """Write a condition the count does not set otherwise."""
        if name in self.base and self.base[name] != value:
            raise _Unlisted(name)
        self.where[name] = value

    def narrow_kinds(self, kept) -> None:
        self.kinds = [kind for kind in self.kinds if kind in kept]
        if not self.kinds:
            raise _Unlisted('id_prefix')

    def within(self, name: str, value: str) -> None:
        """One value of a condition that may list several, such as a state, a retirement or a format."""
        given = self.base.get(name)
        allowed = given if isinstance(given, list) else [given] if given not in (None, 'all') else None
        if allowed is not None and value not in allowed:
            raise _Unlisted(name)
        self.where[name] = [value] if isinstance(given, list) or _field(name).shape == 'choices' else value

    def days(self, first: str, last: str) -> None:
        """Days within the bounds written so far: the count's own, and another calendar group's."""
        self.where['recorded_from'] = max(first, self.where.get('recorded_from', first))
        self.where['recorded_to'] = min(last, self.where.get('recorded_to', last))
        if self.where['recorded_from'] > self.where['recorded_to']:
            raise _Unlisted('recorded_from')

    def part(self, dimension: str, value: Any) -> None:
        condition, part = _PARTS[dimension]
        merged = {**self.where.get(condition, {}), part: value}
        if part == 'client':
            if value is None:
                merged.pop('exact', None)
            else:
                merged['exact'] = True
        self.where[condition] = merged

    def return_client(self, key: str | None) -> None:
        client = key.removeprefix(RETURN_CLIENT_PREFIX) if key is not None else None
        client_field = vocabulary.field(vocabulary.RETURN_WINDOWS['returned_by_recall'], 'client')
        if client is not None and (not client or client != client.strip() or len(client) > client_field.limit):
            raise _Unlisted(RETURN_CLIENT)
        condition = self.base.get('returned_by_recall', {})
        if 'client' in condition:
            given = condition['client']
            if (given.strip() if given is not None else None) != client:
                raise _Unlisted(RETURN_CLIENT)
        elif condition and self.where.get('times_returned_by_recall', {}).get('max') != 1:
            # With multiple replies the app and date can come from different deliveries.
            # A latest return already confined to the original days independently satisfies that condition.
            latest = self.where.get(LATEST_RETURN, {})
            if any(k not in latest or (latest[k] < day if k == 'from' else latest[k] > day)
                   for k, day in condition.items()):
                raise _Unlisted(RETURN_CLIENT)
            condition = {}
        self.where['returned_by_recall'] = {**condition, 'client': client}

    def return_bucket(self, dimension: str, value: Any) -> None:
        if dimension == RETURN_CLIENT and value != NO_RETURNS:
            self.return_client(value)
            return
        if dimension == RETURN_MONTH and value is not None:
            first, last = _days(dimension, value)
            given = self.where.get(LATEST_RETURN, {})
            first, last = max(first, given.get('from', first)), min(last, given.get('to', last))
            if not FIRST_FILTER_DATE.isoformat() <= first <= last <= LAST_FILTER_DATE.isoformat():
                raise _Unlisted(dimension)
            self.where[LATEST_RETURN] = {'from': first, 'to': last}
            return
        # A null month or an app bucket for memories with no recall returns selects a saved memory with zero replies.
        count = dimension if dimension in RETURN_COUNTS else 'times_returned_by_recall'
        low, end = vocabulary.BUCKETS[count][value if dimension in RETURN_COUNTS else '0']
        bounds = {key: n for key, n in self.where.get(count, {}).items() if n is not None}
        bounds['min'] = max(low, bounds.get('min', 0))
        if end is not None:
            bounds['max'] = min(end - 1, bounds.get('max', end - 1))
        if bounds.get('max', bounds['min']) < bounds['min']:
            raise _Unlisted(dimension)
        self.where[count] = bounds

    def labels(self, key: dict[str, Any]) -> None:
        loose, strict = key.get('label', ...), key.get('strict_label', ...)
        if loose is not ...:
            if strict is not ... and strict is not None:
                raise _Unlisted('label')  # One label condition cannot hold a label of each cut.
            self.put('label', loose)
            self.put('strict', False)
            if strict is None:
                self.put('scored', False)
        elif strict is not None:
            self.put('label', strict)
            self.put('strict', True)
        else:
            self.put('scored', False)

    def links(self, values: dict[str, Any]) -> None:
        if INAPPLICABLE in values.values():
            # The link splits of one count read one link, so a kind that cannot carry any of them carries none.
            carriers = set.intersection(*(set(_carriers(dimension)) for dimension in values))
            self.narrow_kinds([kind for kind in self.kinds if kind not in carriers])
            self.notes.add('inapplicable')
            return
        condition = _link_condition(values)
        if self.query.get('from') == 'links':
            refined = {**self.where['links'][0], **condition}
            # These splits read only the links a record writes, so their groups hold no other direction.
            if _OUTGOING_SPLITS & set(values) and refined.get('direction') == 'both':
                refined['direction'] = 'out'
            self.where['links'] = [refined]
        else:
            self.where['links'] = [*self.where.get('links', ()), condition]

    def value(self, dimension: str, value: Any) -> None:
        row = _field(dimension)
        if value is None and dimension not in _NULL_LISTED:
            raise _Unlisted(dimension)
        if value == INAPPLICABLE and not (row is not None and INAPPLICABLE in row.values):
            self.narrow_kinds([kind for kind in self.kinds if kind not in _carriers(dimension)])
            self.notes.add('inapplicable')
        elif dimension in RETURN_GROUPS:
            self.return_bucket(dimension, value)
        elif dimension in DATE_GROUPS:
            if value is None:
                self.put('dated', False)
            else:
                self.days(*_days(dimension, value))
        elif dimension in _PARTS:
            self.part(dimension, value)
        elif dimension == 'id_prefix':
            self.narrow_kinds([value])
        elif dimension == 'document':
            self.put('source_path', value)
            self.narrow_kinds(['corp_'])
        elif dimension in ('state', 'retired_how', 'format'):
            self.within(dimension, value)
        else:
            self.put(dimension, [value] if row is not None and row.shape == 'choices' else value)

    def built(self) -> dict[str, Any]:
        if self.kinds != self.selected:
            self.where['id_prefix'] = self.kinds
        listing: dict[str, Any] = {'where': self.where}
        if self.query.get('from') == 'links':
            listing = {'from': 'links', **listing}
        if measure := self.query.get('measure'):
            carriers = vocabulary.field(vocabulary.WHERE, measure['of']).carried_by
            if any(kind not in carriers for kind in self.kinds):
                listing['order'] = {'by': measure['of']}
                self.notes.add('measure')
        return listing


def group_listing(query: dict[str, Any] | None, key: dict[str, Any] | None = None) -> tuple[dict[str, Any], set[str]] | None:
    """The browse query that lists exactly the records a count of ``query`` placed in the group ``key``, or
    all it counted without one, with the conditional notes its reason needs; None when no browse condition
    selects the group within the count's own conditions."""
    query, key = query or {}, key or {}
    listing = _Listing(query)
    try:
        if links := {dimension: value for dimension, value in key.items() if dimension in LINK_GROUPS}:
            listing.links(links)
        if {'label', 'strict_label'} & set(key):
            if key.get('label', '') is None:
                raise _Unlisted('label')
            listing.labels(key)
        for dimension, value in key.items():
            if dimension not in LINK_GROUPS and dimension not in ('label', 'strict_label', RETURN_CLIENT):
                listing.value(dimension, value)
        if RETURN_CLIENT in key:
            # The paired count or month can determine whether one reply condition suffices.
            listing.value(RETURN_CLIENT, key[RETURN_CLIENT])
        return listing.built(), listing.notes
    except _Unlisted:
        return None


def _copied(query: dict[str, Any], key: dict[str, Any] | None) -> dict[str, Any]:
    """The listing an agent would write by copying the count's where and the group's key."""
    where = {name: value for name, value in (query.get('where') or {}).items() if value is not None}
    copied: dict[str, Any] = {'where': {**where, **(key or {})}}
    return {'from': 'links', **copied} if query.get('from') == 'links' else copied


def _null_author(key: dict[str, Any] | None) -> bool:
    return any(value is None for dimension, value in (key or {}).items() if dimension in _PARTS)


def count_next(query: dict[str, Any] | None, workspaces: Any, buckets: list[dict[str, Any]]) -> NextCall | None:
    """The call that lists one group of a count's page exactly, or with a measure what it counted, when
    copying the count's where and the group's key would not; None otherwise. The example prefers a group
    with a known author, and the reason states the rules of every grouped dimension."""
    query = query or {}
    keys = [bucket['key'] for bucket in buckets] if query.get('group') else [None] if query.get('measure') else []
    found = [(key, listed) for key in keys if (listed := group_listing(query, key)) is not None]
    differing = [(key, listed) for key, listed in found if listed[0] != _copied(query, key)]
    if not differing:
        return None
    key, (listing, _notes) = min(differing, key=lambda pair: _null_author(pair[0]))
    notes = {_DIMENSION_NOTES[dimension] for dimension in query.get('group') or () if dimension in _DIMENSION_NOTES}
    notes |= set().union(*(listed[1] for _key, listed in found))
    details = '; '.join(_NOTES[note] for note in _NOTES if note in notes)
    reason = ('Lists what the count counted' if key is None else
              'Lists what this group counted; list another by putting its values in the same places')
    return {'tool': 'browse', 'arguments': {'query': listing, 'workspaces': workspaces},
            'reason': f'{reason}: {details}.' if details else f'{reason}.'}


__all__ = ['NARROWED', 'count_next', 'group_listing']
