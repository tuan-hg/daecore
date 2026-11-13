"""The questions an exact read asks of the links of the records it selects.

SQL narrows the memories that can meet a links condition; the rows of
`daecore.server.reads.link_rows` decide. The links filter asks whether any
row matches, a count's link splits ask which buckets a record falls in, and a
listing of links shows the rows themselves.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import Any

from daecore.link_contract import WRITTEN_KINDS
from daecore.memory.filtering import requires_a_link
from daecore.storage.index.memory_links import incoming_memory_mentions_sql

from .link_rows import HolderLinks, LinkedDocument, LinkRow, may_replace_sql


def link_candidates_sql(conditions: Sequence[Mapping[str, Any]], *, consent: dict,
                        landed=tuple) -> tuple[str, list[Any]]:
    """A superset of the memories that can meet every condition; the shared readers decide membership.

    A condition that a memory without links can meet, absence among them,
    narrows nothing. Retired text, text saved since the index last caught up
    and retained correction events stay candidates without an index
    projection or a surviving replacement route. ``landed`` gives the
    memories that such unindexed text links to, which no index row names;
    it is asked only when a condition reads written links into a memory.
    """
    clauses, parameters = [], []
    for condition in conditions:
        if requires_a_link(condition):
            clause, values = _condition_candidates_sql(condition, consent=consent, landed=landed)
            clauses.append(clause)
            parameters.extend(values)
    return ' AND '.join(clauses) or '1', parameters


def _condition_candidates_sql(condition: Mapping[str, Any], *, consent: dict, landed) -> tuple[str, list[Any]]:
    from daecore.memory.policy import canonical_selection_sql, indexed_memory_selection
    from daecore.storage.index.memory_links import unindexed_owner_sql

    out, into = condition['direction'] in ('out', 'both'), condition['direction'] in ('in', 'both')
    kinds = condition['kinds']
    clauses, parameters = [], []
    if 'cites' in kinds:
        if out:
            clauses.append('EXISTS (SELECT 1 FROM canonical_memory.canonical_citations c WHERE c.holder_id=rec.id)')
        if into:
            eligible, values = canonical_selection_sql(consent, current=True, alias='w', database='canonical_memory')
            clauses.append('EXISTS (SELECT 1 FROM canonical_memory.canonical_citations c '
                           'JOIN canonical_memory.record_queries w ON w.id=c.holder_id '
                           f'WHERE c.target_id=rec.id AND {eligible})')
            parameters.extend(values)
    if set(kinds) & set(WRITTEN_KINDS):
        if out:
            clauses.append(f'(EXISTS (SELECT 1 FROM memory_links l WHERE l.memory_id=rec.id) OR {unindexed_owner_sql()})')
        if into:
            clause, values = incoming_memory_mentions_sql(indexed_memory_selection(consent, current=True),
                                                          targets=indexed_memory_selection(consent, current=False))
            clauses.append(clause)
            parameters.extend(values)
            if unindexed := landed():
                clauses.append('rec.id IN (SELECT value FROM json_each(?))')
                parameters.append(json.dumps(unindexed))
    if 'replaces' in kinds:
        clauses.append(may_replace_sql(database='canonical_memory', query='r', record='rec'))
    return '(' + ' OR '.join(clauses) + ')', parameters


def _holds(condition: Mapping[str, Any], items: int, occurrences: int) -> bool:
    """Whether a record whose links of the condition hold ``items`` distinct held items in
    ``occurrences`` links meets it."""
    from daecore.memory.filtering import within

    if condition.get('absent'):
        return occurrences == 0
    ranges = [(condition[name], value) for name, value in (('items', items), ('occurrences', occurrences))
              if name in condition]
    return all(within(value, bounds) for bounds, value in ranges) if ranges else occurrences > 0


# What an unresolvable target or document names: nothing a link can land on.
_NOTHING = object()


def _counterpart(row: LinkRow) -> str | None:
    """The held item at the link's other end: what the record links to, or the record linking to it."""
    return row.target if row.side == 'out' else row.writer


class LinkFilterRead:
    """What one page or count asks of each record's links, read from ``links``.

    With ``counting`` it keeps each matched record's numbers for every
    condition. ``split`` names a count's link splits, in its group order, and
    the links they read compiled as a condition, so each bucket lists back by
    it.
    """

    def __init__(self, links: HolderLinks, *, conditions=(), counting=False,
                 split: tuple[tuple[str, ...], Mapping[str, Any]] | None = None):
        self.links, self.conn = links, links.conn
        self.conditions, self.counting, self.split = tuple(conditions), counting, split
        self._named: dict[str, Any] = {}
        self._counts: dict[str, tuple[tuple[int, int], ...]] = {}

    def prefetch(self, references):
        """Batch what the conditions and the split ask of a batch of memories, and nothing they do not."""
        read = (*self.conditions, *((self.split[1],) if self.split is not None else ()))
        out = [condition for condition in read if condition['direction'] in ('out', 'both')]
        into = [condition for condition in read if condition['direction'] in ('in', 'both')]
        self.links.prefetch(
            references, cites_out=any('cites' in item['kinds'] for item in out),
            cites_in=any('cites' in item['kinds'] for item in into),
            replaces=any('replaces' in item['kinds'] for item in read),
            written=not read or any(set(condition['kinds']) & set(WRITTEN_KINDS) for condition in out))

    def get(self, reference):
        """The memory ``reference`` names, as this reader may see it."""
        return self.links.get(reference)

    def landed_memories(self) -> list[str]:
        """The memories that a current memory's unindexed text links to."""
        return self.links.landed_memories()

    def _named_by(self, key: str, value: str):
        """What a condition's target, or the file of its target_in, names; nothing a link reaches if neither."""
        if (key, value) not in self._named:
            target, file = self.links.held(value)
            self._named[key, value] = (target if key == 'target' else file) or _NOTHING
        return self._named[key, value]

    def _rows(self, holder, condition: Mapping[str, Any], *, place: bool, judge: bool = False) -> Iterator[LinkRow]:
        """The holder's links of the condition's kinds and direction; with ``place``, each citation
        with the held item it names, and with ``judge`` with its status, which a status condition
        always reads."""
        kinds, direction = condition['kinds'], condition['direction']
        out, into = direction in ('out', 'both'), direction in ('in', 'both')
        document = isinstance(holder, LinkedDocument)
        # Without a memory store nothing cites anything.
        if 'cites' in kinds and self.links.database is not None:
            if out and not document:
                yield from self.links.citations_out(holder, judge=judge or 'status' in condition, place=place)
            if into:
                yield from self.links.citations_in(holder)
        written = tuple(kind for kind in kinds if kind in WRITTEN_KINDS)
        if written:
            if out:
                yield from self.links.written_out(holder, kinds=written, classify=True)
            if into:
                yield from self.links.written_in(holder, kinds=written)
        if 'replaces' in kinds and not document:
            yield from self.links.replacements(holder, out=out, into=into)

    def _fits(self, row: LinkRow, condition: Mapping[str, Any]) -> bool:
        # A reference to something outside Daecore is no link unless a resolution names it.
        return (('status' not in condition or row.status in condition['status'])
                and ('owner' not in condition or row.owner in condition['owner'])
                and (row.resolution in condition['resolution'] if 'resolution' in condition
                     else row.resolution != 'outside')
                and ('target' not in condition or row.target == self._named_by('target', condition['target']))
                and ('target_in' not in condition
                     or row.target_file == self._named_by('target_in', condition['target_in'])))

    def _measure(self, holder, condition: Mapping[str, Any]) -> tuple[int, int]:
        """The distinct held items the holder links as ``condition`` asks, and
        those links; the first link is enough when no number is asked for."""
        full = self.counting or 'items' in condition or 'occurrences' in condition
        place = self.counting or any(name in condition for name in ('items', 'target', 'target_in'))
        items, occurrences = set(), 0
        for row in self._rows(holder, condition, place=place):
            if not self._fits(row, condition):
                continue
            occurrences += 1
            if (counterpart := _counterpart(row)) is not None:
                items.add(counterpart)
            if not full:
                break
        return len(items), occurrences

    def split_keys(self, holder) -> frozenset[tuple]:
        """The values of the count's link splits for ``holder``, one tuple for each bucket it falls in.

        Two link splits take their values from one link. Items count the
        distinct held items among the links sharing the other split's value,
        or among all of them. A holder that no link split can describe reads
        inapplicable; one without a link the splits read falls in no bucket,
        unless only kind and items split it, which then read none and 0.
        """
        from daecore.memory.records.coordinates import Origin
        from daecore.read_vocabulary import INAPPLICABLE, LINK, LINK_GROUPS, NO_LINK, bucket, field

        dimensions, scope = self.split
        prefix = 'doc_' if isinstance(holder, LinkedDocument) else 'imp_' if holder.origin is Origin.IMPORTED else 'mem_'
        if any(prefix not in field(LINK, LINK_GROUPS[dimension]).carried_by for dimension in dimensions):
            return frozenset({(INAPPLICABLE,) * len(dimensions)})
        self.links.keep(holder)
        counterparts = self._split_counterparts(holder)
        if not counterparts:
            if set(dimensions) <= {'link_kind', 'link_items'}:
                none = {'link_kind': NO_LINK, 'link_items': bucket('items', 0)}
                return frozenset({tuple(none[dimension] for dimension in dimensions)})
            return frozenset()
        if 'link_items' not in dimensions:
            return frozenset(counterparts)
        at = dimensions.index('link_items')
        return frozenset((*value[:at], bucket('items', len(found)), *value[at:]) for value, found in counterparts.items())

    def _split_counterparts(self, holder) -> dict[tuple, set[str]]:
        """The held items at the other end of the holder's links, by the links' values of every split but items."""
        from daecore.read_vocabulary import LINK_GROUPS

        dimensions, scope = self.split
        valued = tuple(dimension for dimension in dimensions if dimension != 'link_items')
        counterparts: dict[tuple, set[str]] = {}
        place = 'link_items' in dimensions or 'link_target' in dimensions
        for row in self._rows(holder, scope, place=place):
            if not self._fits(row, scope):
                continue
            value = tuple(getattr(row, LINK_GROUPS[dimension]) for dimension in valued)
            # A link that reaches no held item has no target to split by.
            if None in value:
                continue
            found = counterparts.setdefault(value, set())
            if (counterpart := _counterpart(row)) is not None:
                found.add(counterpart)
        return counterparts

    def links_of(self, holder, condition: Mapping[str, Any]) -> list[LinkRow]:
        """The holder's links that meet ``condition``, as a listing of links shows them: each citation
        judged and placed, in the order the holder's links are read."""
        self.links.keep(holder)
        return [row for row in self._rows(holder, condition, place=True, judge=True) if self._fits(row, condition)]

    def row_values(self, holder, condition: Mapping[str, Any], dimensions: Sequence[str]) -> list[tuple]:
        """Each link of ``holder`` that meets ``condition``, as its values of the link splits ``dimensions``.

        A status, a resolution and a target describe a link the record writes, so a link into the record
        has none of them, and a count of links leaves it out of those splits' buckets, as the condition
        that lists a bucket back reads direction out.
        """
        from daecore.read_vocabulary import LINK_GROUPS

        def value(row: LinkRow, dimension: str):
            key = LINK_GROUPS[dimension]
            return getattr(row, key) if row.side == 'out' or key in ('kind', 'owner') else None

        return [tuple(value(row, dimension) for dimension in dimensions) for row in self.links_of(holder, condition)]

    def matches(self, holder) -> bool:
        """Whether ``holder``, a memory or a whole document, meets every condition."""
        self.links.keep(holder)
        measured = []
        for condition in self.conditions:
            items, occurrences = self._measure(holder, condition)
            if not _holds(condition, items, occurrences):
                return False
            measured.append((items, occurrences))
        if self.counting:
            self._counts[holder.id] = tuple(measured)
        return True

    def link_counts(self, holder_id: str) -> tuple[tuple[int, int], ...] | None:
        """Each condition's held items and links for a matched holder, when counting."""
        return self._counts.get(holder_id)


def cited_memories(conn, memory_ids: Collection[str], *, consent: dict) -> set[str]:
    """Targets a current visible memory's body cites."""
    from daecore.memory.citation_lookup import cited_targets
    from daecore.memory.policy import canonical_selection_sql

    return cited_targets(conn, memory_ids, database='canonical_memory', selection=canonical_selection_sql(
        consent, current=True, database='canonical_memory',
    ))


def incoming_written_kinds(conn, memory_ids: Collection[str], *, consent: dict) -> dict[str, set[str]]:
    """Current visible writers by written form, using the indexed ID predicate."""
    if not memory_ids:
        return {}
    from daecore.memory.policy import indexed_memory_selection

    found = {}
    for form, kind in (('explicit', 'points_to'), ('mention', 'mentions')):
        predicate, params = incoming_memory_mentions_sql(indexed_memory_selection(consent, current=True),
                                                         targets=indexed_memory_selection(consent, current=False), form=form)
        for row in conn.execute(
            f'SELECT rec.id FROM (SELECT value AS id FROM json_each(?)) rec WHERE {predicate}',
            (json.dumps(sorted(memory_ids)), *params),
        ):
            found.setdefault(str(row[0]), set()).add(kind)
    return found


__all__ = [
    'LinkFilterRead',
    'cited_memories',
    'incoming_written_kinds',
    'link_candidates_sql',
]
