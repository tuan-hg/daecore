"""Detached statistics reports and correlated grouping of exact populations."""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

from daecore.memory.records.authoring import model_key
from daecore.read_vocabulary import INAPPLICABLE, LINK_GROUPS, NAME_MATCHES
from daecore.request_deadline import check_read_budget
from daecore.server.reads.dating import DATE_DIMENSIONS

from ._exact_types import _CONTRIBUTOR_DIMENSIONS

# A memory fact's kind, as the id prefix agents see.
_FACT_PREFIXES = {'owned': 'mem_', 'imported': 'imp_'}


@dataclass
class Tally:
    """What one number adds up to over the records of a bucket, or of the whole population."""

    records: int = 0
    total: int = 0
    low: int | None = None
    high: int | None = None

    def add(self, value: int, records: int = 1) -> None:
        """Count ``records`` records that each hold ``value``."""
        self.records += records
        self.total += value * records
        self.low = value if self.low is None else min(self.low, value)
        self.high = value if self.high is None else max(self.high, value)

    def merge(self, other: Tally) -> None:
        """Take in the records another tally measured."""
        if not other.records:
            return
        self.records += other.records
        self.total += other.total
        self.low = other.low if self.low is None else min(self.low, other.low)
        self.high = other.high if self.high is None else max(self.high, other.high)

    def value(self, operation: str) -> int | float | None:
        """The measure asked for; nothing when no record was measured."""
        if not self.records:
            return None
        if operation == 'avg':
            return round(self.total / self.records, 2)
        return {'sum': self.total, 'min': self.low, 'max': self.high}[operation]


def _label_report(facts: list[dict[str, Any]], corpus: dict[str, Any] | None) -> dict[str, Any]:
    """Both label cuts of the whole population, side by side.

    ``loose`` counts the stored recall-leaning labels; ``strict`` counts the
    contract cut over the stored posteriors, with records lacking usable scores
    from the current classifier reported as ``unscored`` rather than guessed.
    """
    loose: dict[str, int] = {}
    strict: dict[str, int] = {}
    unscored = 0
    for fact in facts:
        check_read_budget()
        for label in dict.fromkeys(fact['facets']):
            loose[label] = loose.get(label, 0) + 1
        if fact['strict_facets'] is None:
            unscored += 1
        else:
            for label in fact['strict_facets']:
                strict[label] = strict.get(label, 0) + 1
    if corpus:
        for label, count in corpus['by_facet'].items():
            loose[label] = loose.get(label, 0) + count
        for label, count in corpus['by_strict_facet'].items():
            if label is None:
                unscored += count
            else:
                strict[label] = strict.get(label, 0) + count
    return {
        'loose': dict(sorted(loose.items())), 'strict': dict(sorted(strict.items())), 'unscored': unscored,
        'population': len(facts) + (corpus['total'] if corpus else 0),
        'unit': 'records carrying the label under each cut; a record can carry several',
    }


# What one memory fact says for each grouping it carries a value of; several values for overlapping ones.
_FACT_VALUES: dict[str, Callable[[dict[str, Any]], list[Any]]] = {
    'id_prefix': lambda fact: [_FACT_PREFIXES[fact['type']]],
    'state': lambda fact: ['current' if fact['current'] else 'retired'],
    'retired_how': lambda fact: [fact['retired_how']],
    'source_provider': lambda fact: [fact['source_provider'] if fact['type'] != 'owned' else INAPPLICABLE],
    # A record not labeled yet is an explicit null bucket, as a passage is.
    'label': lambda fact: list(dict.fromkeys(fact['facets'])) or [None],
    # A record the current classifier never scored is an explicit null bucket, like unknown attribution.
    'strict_label': lambda fact: [None] if fact['strict_facets'] is None else list(fact['strict_facets']),
    'lifecycle': lambda fact: [fact['lifecycle']],
    'tier': lambda fact: [fact['tier']],
    'origin_workspace': lambda fact: list(fact['workspace_ids']),
    'named_file': lambda fact: list(fact.get('named_files', {})),
    'size': lambda fact: [fact['size']],
    'lineage_members': lambda fact: [fact['lineage_members']],
    # Facts of a file: its passages name their document, and a whole document its format.
    'document': lambda fact: [INAPPLICABLE],
    'format': lambda fact: [INAPPLICABLE],
    **{dimension: (lambda fact, dimension=dimension: fact[dimension]) for dimension in DATE_DIMENSIONS},
}


def _bucket_keys(dimension: str, fact: dict[str, Any], contributions: list[dict[str, Any]]) -> list[Any]:
    """The values one record contributes to a dimension; several for overlapping ones."""
    if dimension in ('creator_client', 'creator_model'):
        return _creator_value(dimension, fact, contributions)
    if dimension not in _FACT_VALUES:
        raise ValueError(dimension)
    return _FACT_VALUES[dimension](fact)


def _creator_value(dimension: str, fact: dict[str, Any], contributions: list[dict[str, Any]]) -> list[Any]:
    if fact['type'] != 'owned':
        # Only owned memory has an author; an import has the tool it came from instead.
        return [INAPPLICABLE]
    creators = [item for item in contributions if item['creator']]
    if not creators:
        return [None]
    return [creators[0]['client' if dimension == 'creator_client' else 'model']]


def _spelled_models(contributions: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """Contributions with each model shown in its key's most frequent spelling.

    Spellings that differ only in case or separators group as one model; the
    group shows the spelling the population used most (the first in sorted
    order on a tie). Stored values are untouched.
    """
    spellings: dict[str, Counter] = {}
    for items in contributions.values():
        check_read_budget()
        for item in items:
            if isinstance(item.get('model'), str):
                spellings.setdefault(model_key(item['model']), Counter())[item['model']] += 1
    shown = {key: min(counts.items(), key=lambda pair: (-pair[1], pair[0]))[0] for key, counts in spellings.items()}
    return {record_id: [{**item, 'model': shown[model_key(item['model'])]} if isinstance(item.get('model'), str)
                        else item for item in items]
            for record_id, items in contributions.items()}


class _Grouping:
    """One count's buckets while its records are placed in them."""

    def __init__(self, dimensions: tuple[str, ...], operation: str | None, unit: str):
        self.dimensions, self.operation, self.unit = dimensions, operation, unit
        self.contributor_dims = tuple(dimension for dimension in dimensions if dimension in _CONTRIBUTOR_DIMENSIONS)
        self.link_dims = tuple(dimension for dimension in dimensions if dimension in LINK_GROUPS)
        self.plain_dims = [dimension for dimension in dimensions
                           if dimension not in (*self.contributor_dims, *self.link_dims)]
        self.buckets: Counter[tuple] = Counter()
        self.name_matches: Counter[tuple] = Counter()
        self.tallies: dict[tuple, Tally] = {}

    def place(self, fact: dict[str, Any], items: list[dict[str, Any]]) -> None:
        """Count one record, or with ``unit`` links each of its links, in every bucket it falls in."""
        joint = []
        if self.contributor_dims:
            # With a contributed_by condition, only the contributions it matched.
            joint.append((self.contributor_dims, {
                tuple(item[dimension[len('contributor_'):]] for dimension in self.contributor_dims)
                for item in items if item['matched']
            } or {tuple(None for _ in self.contributor_dims)}))
        plain = {dimension: _bucket_keys(dimension, fact, items) for dimension in self.plain_dims}
        if self.unit == 'links':
            # Each link once in each bucket its record's values and its own reach; a link without a value
            # of a grouped split is in none of that split's buckets.
            for values in fact['link_rows']:
                if None not in values:
                    self._count(fact, bucket_keys(self.dimensions, plain, [*joint, (self.link_dims, [values])]))
            return
        if self.link_dims:
            joint.append((self.link_dims, fact['link_keys']))
        keys = bucket_keys(self.dimensions, plain, joint)
        self._count(fact, keys)
        if self.operation is not None:
            for key in keys:
                self.tallies.setdefault(key, Tally()).add(fact['measured'])

    def _count(self, fact: dict[str, Any], keys: set[tuple]) -> None:
        self.buckets.update(keys)
        if 'named_file' in self.dimensions:
            for key in keys:
                self.name_matches[key, fact['named_files'][key[self.dimensions.index('named_file')]]] += 1

    @property
    def overlapping(self) -> bool:
        """Whether one record can fall in several buckets, so the buckets add up to more than the records."""
        # A record is in one bucket of the items it links, and in each bucket of every other link split; a link
        # is in one bucket of each link split.
        return bool(self.contributor_dims) or (
            self.unit == 'records' and self.link_dims not in ((), ('link_items',))) or bool(
            {'label', 'strict_label', 'origin_workspace', 'named_file', 'recorded_within'} & set(self.dimensions))

    def _merged(self, source_groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """One bucket per key: several lanes can carry one key, and their records count together."""
        measured = self.operation is not None
        merged: dict[str, dict[str, Any]] = {}
        for bucket in [
            {'key': dict(zip(self.dimensions, key, strict=True)), 'records': count,
             **({'tally': self.tallies[key]} if measured else {}),
             **({'matches': {match: self.name_matches[key, match] for match in NAME_MATCHES}}
                if 'named_file' in self.dimensions else {})}
            for key, count in self.buckets.items()
        ] + source_groups:
            slot = merged.setdefault(json.dumps(bucket['key'], sort_keys=True, default=str),
                                     {**bucket, 'records': 0, **({'tally': Tally()} if measured else {})})
            slot['records'] += bucket['records']
            if measured:
                slot['tally'].merge(bucket['tally'])
            check_read_budget()
        return list(merged.values())

    def rendered(self, source_groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The buckets as a reply shows them, from the largest measure or count down."""
        operation, unit = self.operation, self.unit
        rendered = self._merged(source_groups)
        for bucket in rendered:
            if operation is not None:
                bucket['value'] = bucket.pop('tally').value(operation)
            if unit == 'links':
                bucket['links'] = bucket.pop('records')
        # Files named clearly lead: a possible match may mean another file, and one
        # bare name counts toward every file of that name.
        rendered.sort(key=lambda bucket: (
            -(bucket['value'] or 0) if operation is not None else -bucket.get('matches', {}).get('clear', 0),
            0 if operation is not None else -bucket[unit],
            json.dumps(bucket['key'], sort_keys=True, default=str)))
        return rendered


def _group(facts: list[dict[str, Any]], contributions: dict[str, list[dict[str, Any]]],
           dimensions: tuple[str, ...], source_groups: list[dict[str, Any]],
           operation: str | None = None, unit: str = 'records') -> dict[str, Any]:
    """The population's buckets. With ``operation`` each also carries that measure of its records'
    number, and the buckets run from the largest measure down in place of the largest count. With
    ``unit`` links, each counts the links of its records that carry its link values, once a link."""
    if {'creator_model', 'contributor_model'} & set(dimensions):
        contributions = _spelled_models(contributions)
    grouping = _Grouping(dimensions, operation, unit)
    for fact in facts:
        check_read_budget()
        grouping.place(fact, contributions.get(fact['id'], []))
    return {'dimensions': list(dimensions), 'buckets': grouping.rendered(source_groups),
            'overlapping': grouping.overlapping}


def bucket_keys(dimensions: Sequence[str], plain: Mapping[str, Iterable[Any]],
                joint: Sequence[tuple[Sequence[str], Iterable[tuple]]] = ()) -> set[tuple]:
    """The buckets one record falls in, each a value per dimension in ``dimensions``' order.

    Each plain dimension's values cross every other's. A joint family's
    dimensions take their values together, a tuple at a time, from one
    event or one link, so its buckets never mix two. A dimension or family
    with no value puts the record in no bucket.
    """
    families = [((dimension,), [(value,) for value in values]) for dimension, values in plain.items()]
    families += [(tuple(names), list(values)) for names, values in joint]
    keys = set()
    for choice in product(*(values for _names, values in families)):
        chosen: dict[str, Any] = {}
        for (names, _values), value in zip(families, choice, strict=True):
            chosen.update(zip(names, value, strict=True))
        keys.add(tuple(chosen[dimension] for dimension in dimensions))
    return keys


def _attribution(count):
    facts, contributions = count.facts, count.contributions
    # Only owned memory has an author: imports, passages and documents cannot carry one.
    owned = [fact for fact in facts if fact['type'] == 'owned']
    inapplicable = len(facts) - len(owned) + count.source_total
    creators = {fact['id']: next((item for item in contributions.get(fact['id'], []) if item['creator']), None)
                for fact in owned}
    known_model = sum(1 for fact in owned if creators[fact['id']] and creators[fact['id']]['model'] is not None)
    known_client = sum(1 for fact in owned if creators[fact['id']] and creators[fact['id']]['client'] is not None)
    return {
        'creator_model': {'known': known_model, 'unknown': len(owned) - known_model, 'inapplicable': inapplicable},
        'creator_client': {'known': known_client, 'unknown': len(owned) - known_client, 'inapplicable': inapplicable},
        'population': len(facts) + count.source_total,
        'note': ('the generic host-agent producer fallback counts as unknown client unless a retained '
                 'event names the actual client'),
    }


def _classification(facts):
    current = [fact for fact in facts if fact['current']]
    return {
        'labeled': sum(1 for fact in current if fact['labeled']),
        'unlabeled': sum(1 for fact in current if not fact['labeled']),
        'population': len(current),
        'unit': 'current records whose text is labeled under the current classifier',
    }


def _citations(facts):
    owned = [fact for fact in facts if fact['type'] == 'owned']
    return {
        'cited': sum(1 for fact in owned if fact['cited']), 'population': len(owned),
        'unit': 'owned records of the population with at least one citation',
    }


def _measure(count, measure: tuple[str, str]) -> dict[str, Any]:
    """One number over every record of the population, each record once."""
    operation, number = measure
    tally = Tally()
    for fact in count.facts:
        check_read_budget()
        tally.add(fact['measured'])
    for lane in (count.corpus, count.documents):
        if lane is not None:
            tally.merge(lane['tally'])
    # A reply shows the key `of` under another name, which belongs to link listings, so the number has its own key.
    return {'op': operation, 'number': number, 'value': tally.value(operation), 'records': tally.records}


def measurements(count, *, include, group_by, measure=None):
    """Build only requested reports, after the population has been fully counted."""
    result = {'totals': count.totals}
    if measure is not None:
        result['measure'] = _measure(count, measure)
    if 'attribution' in include:
        result['attribution'] = _attribution(count)
    if 'classification' in include:
        result['classification'] = _classification(count.facts)
    if 'citations' in include:
        result['citations'] = _citations(count.facts)
    if 'labels' in include:
        result['labels'] = _label_report(count.facts, count.corpus)
    if group_by:
        result['groups'] = _group(count.facts, count.contributions, group_by, count.source_groups,
                                  measure[0] if measure is not None else None, unit=count.unit)
    return result
