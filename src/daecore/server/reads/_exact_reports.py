"""Detached statistics reports and correlated grouping of exact populations."""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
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


def _bucket_keys(dimension: str, fact: dict[str, Any], contributions: list[dict[str, Any]]) -> list[Any]:
    """The values one record contributes to a dimension; several for overlapping ones."""
    if dimension == 'id_prefix':
        return [_FACT_PREFIXES[fact['type']]]
    if dimension == 'state':
        return ['current' if fact['current'] else 'retired']
    if dimension == 'retired_how':
        return [fact['retired_how']]
    if dimension == 'source_provider':
        return [fact['source_provider'] if fact['type'] != 'owned' else INAPPLICABLE]
    if dimension == 'label':
        # A record not labeled yet is an explicit null bucket, as a passage is.
        return list(dict.fromkeys(fact['facets'])) or [None]
    if dimension == 'strict_label':
        # A record the current classifier never scored is an explicit null
        # bucket, like unknown attribution.
        return [None] if fact['strict_facets'] is None else list(fact['strict_facets'])
    if dimension == 'lifecycle':
        return [fact['lifecycle']]
    if dimension == 'tier':
        return [fact['tier']]
    if dimension == 'origin_workspace':
        return list(fact['workspace_ids'])
    if dimension == 'named_file':
        return list(fact.get('named_files', {}))
    if dimension in DATE_DIMENSIONS:
        return fact[dimension]
    if dimension in ('size', 'lineage_members'):
        return [fact[dimension]]
    if dimension in ('document', 'format'):
        # Facts of a file: its passages name their document, and a whole document its format.
        return [INAPPLICABLE]
    if dimension in ('creator_client', 'creator_model'):
        if fact['type'] != 'owned':
            # Only owned memory has an author; an import has the tool it came from instead.
            return [INAPPLICABLE]
        creators = [item for item in contributions if item['creator']]
        if not creators:
            return [None]
        return [creators[0]['client' if dimension == 'creator_client' else 'model']]
    raise ValueError(dimension)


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


def _group(facts: list[dict[str, Any]], contributions: dict[str, list[dict[str, Any]]],
           dimensions: tuple[str, ...], source_groups: list[dict[str, Any]],
           operation: str | None = None, unit: str = 'records') -> dict[str, Any]:
    """The population's buckets. With ``operation`` each also carries that measure of its records'
    number, and the buckets run from the largest measure down in place of the largest count. With
    ``unit`` links, each counts the links of its records that carry its link values, once a link."""
    if {'creator_model', 'contributor_model'} & set(dimensions):
        contributions = _spelled_models(contributions)
    contributor_dims = tuple(dimension for dimension in dimensions if dimension in _CONTRIBUTOR_DIMENSIONS)
    link_dims = tuple(dimension for dimension in dimensions if dimension in LINK_GROUPS)
    plain_dims = [dimension for dimension in dimensions if dimension not in (*contributor_dims, *link_dims)]
    buckets: Counter[tuple] = Counter()
    name_matches: Counter[tuple] = Counter()
    tallies: dict[tuple, Tally] = {}
    for fact in facts:
        check_read_budget()
        items = contributions.get(fact['id'], [])
        joint = []
        if contributor_dims:
            # With a contributed_by condition, only the contributions it matched.
            joint.append((contributor_dims, {
                tuple(item[dimension[len('contributor_'):]] for dimension in contributor_dims)
                for item in items if item['matched']
            } or {tuple(None for _ in contributor_dims)}))
        plain = {dimension: _bucket_keys(dimension, fact, items) for dimension in plain_dims}
        if unit == 'links':
            # Each link once in each bucket its record's values and its own reach; a link without a value
            # of a grouped split is in none of that split's buckets.
            for values in fact['link_rows']:
                if None in values:
                    continue
                keys = bucket_keys(dimensions, plain, [*joint, (link_dims, [values])])
                buckets.update(keys)
                if 'named_file' in dimensions:
                    for key in keys:
                        name_matches[key, fact['named_files'][key[dimensions.index('named_file')]]] += 1
            continue
        if link_dims:
            joint.append((link_dims, fact['link_keys']))
        keys = bucket_keys(dimensions, plain, joint)
        buckets.update(keys)
        if operation is not None:
            for key in keys:
                tallies.setdefault(key, Tally()).add(fact['measured'])
        if 'named_file' in dimensions:
            for key in keys:
                name_matches[key, fact['named_files'][key[dimensions.index('named_file')]]] += 1
    # A record is in one bucket of the items it links, and in each bucket of every other link split; a link
    # is in one bucket of each link split.
    overlapping = bool(contributor_dims) or (unit == 'records' and link_dims not in ((), ('link_items',))) or bool(
        {'label', 'strict_label', 'origin_workspace', 'named_file', 'recorded_within'} & set(dimensions))
    merged: dict[str, dict[str, Any]] = {}
    for bucket in [
        {'key': dict(zip(dimensions, key, strict=True)), 'records': count,
         **({'tally': tallies[key]} if operation is not None else {}),
         **({'matches': {match: name_matches[key, match] for match in NAME_MATCHES}} if 'named_file' in dimensions else {})}
        for key, count in buckets.items()
    ] + source_groups:
        # Several lanes can carry one key; one bucket per key counts them together.
        slot = merged.setdefault(json.dumps(bucket['key'], sort_keys=True, default=str),
                                 {**bucket, 'records': 0, **({'tally': Tally()} if operation is not None else {})})
        slot['records'] += bucket['records']
        if operation is not None:
            slot['tally'].merge(bucket['tally'])
        check_read_budget()
    rendered = list(merged.values())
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
    return {'dimensions': list(dimensions), 'buckets': rendered, 'overlapping': overlapping}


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


def measurements(count, *, include, group_by, links, measure=None):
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
    if links is not None:
        result['links'] = links
    if group_by:
        result['groups'] = _group(count.facts, count.contributions, group_by, count.source_groups,
                                  measure[0] if measure is not None else None, unit=count.unit)
    return result
