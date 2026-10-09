"""The links filter of ``browse`` and the link counts of ``fetch_stats``.

Both read what the index holds about links beside canonical memory, for one
reader: the status cache of document citations and the links written in owned
memory bodies and active local notes. A citation of a scope the reader may not see is unresolved
whatever the cache says, and a memory at the other end of a citation or a
correction counts only where the eligibility rule lets the reader see it.
Statuses are read as the index last judged them and never judged afresh here,
so a memory still waiting to be indexed has citations of no status yet. A
memory's body never changes in place, so a citation of owned memory is
current, stale or unresolved by the state of the memory it names.
"""

from __future__ import annotations

import json
import time
from collections.abc import Collection, Mapping, Sequence
from contextlib import closing
from typing import Any

LINK_TYPES = ('cites', 'links_to', 'replaced_by', 'any')
LINK_DIRECTIONS = ('out', 'in', 'both')
CITATION_STATUSES = ('current', 'modified', 'stale', 'unresolved')
_LINK_KEYS = frozenset({'type', 'direction', 'status', 'moved', 'absent'})
_CHUNK = 500
_DEADLINE_EVERY = 256
# A citation that binds an owned memory's revision rather than a locator.
_CITES_MEMORY = "json_type(c.value, '$.target_binding.incarnation_id') IS NOT NULL"


def compile_links(raw: Any) -> dict[str, Any]:
    """The closed links filter with its defaults; ValueError names what is wrong.

    ``type`` (default any) and ``direction`` (default out) select the links; a
    record matches when it has one, or with ``absent`` when it has none.
    ``status`` and ``moved`` describe a citation the memory makes itself.
    """
    if not isinstance(raw, dict):
        raise ValueError('links must be an object')
    unknown = set(raw) - _LINK_KEYS
    if unknown:
        raise ValueError('unknown field(s): ' + ', '.join(sorted(map(str, unknown))))
    kind, direction = raw.get('type', 'any'), raw.get('direction', 'out')
    if kind not in LINK_TYPES:
        raise ValueError('type must be one of ' + ', '.join(LINK_TYPES))
    if direction not in LINK_DIRECTIONS:
        raise ValueError('direction must be one of ' + ', '.join(LINK_DIRECTIONS))
    status, moved, absent = raw.get('status'), raw.get('moved'), raw.get('absent', False)
    if status is not None and status not in CITATION_STATUSES:
        raise ValueError('status must be one of ' + ', '.join(CITATION_STATUSES))
    if moved is not None and moved is not True:
        raise ValueError('moved must be true')
    if not isinstance(absent, bool):
        raise ValueError('absent must be true or false')
    if (status is not None or moved) and (kind != 'cites' or direction != 'out'):
        raise ValueError(
            'status and moved describe a citation a memory makes: use type cites with direction out; '
            'a written link has no status until it is read, and inspect or explore_link show why one '
            'does not resolve',
        )
    if (status is not None or moved) and absent:
        raise ValueError('absent takes no status or moved')
    if status == 'unresolved' and moved:
        raise ValueError('an unresolved citation has no location to have moved to')
    if kind == 'links_to' and direction == 'in':
        raise ValueError('written links land on files and headings, never on memories; '
                         'explore_link follows the links into a file')
    compiled: dict[str, Any] = {'type': kind, 'direction': direction}
    if status is not None:
        compiled['status'] = status
    if moved:
        compiled['moved'] = True
    if absent:
        compiled['absent'] = True
    return compiled


def _any_citation(payload: str, condition: str) -> str:
    """SQL true when a body or active-note citation in ``payload``, as ``c``, meets ``condition``."""
    return (
        f"(EXISTS (SELECT 1 FROM json_each({payload}, '$.citations') c WHERE {condition}) OR "
        f"EXISTS (SELECT 1 FROM json_each({payload}, '$.metadata.annotations') n, "
        f"json_each(n.value, '$.citations') c WHERE {condition}))"
    )


def _cached_status_sql(links: Mapping[str, Any], scopes: Collection[str], roots: Mapping[str, str]) -> tuple[str, list[Any]]:
    """Status cache rows holding the status or move a links filter asks for, for this reader."""
    from daecore.storage.index.citation_reading import citation_visibility_keys

    visible = 's.scope IN (SELECT key FROM json_each(?))'
    policies = json.dumps(citation_visibility_keys(scopes, roots))
    params: list[Any] = [policies]
    if links.get('status') == 'unresolved':
        return f's.history = 0 AND NOT {visible}', params
    clauses = ['s.history = 0', visible, 's.visibility = (SELECT value FROM json_each(?) WHERE key=s.scope)']
    params.append(policies)
    if 'status' in links:
        clauses.append('status = ?')
        params.append(links['status'])
    if links.get('moved'):
        clauses.append('resolved_document_id IS NOT NULL AND resolved_document_id <> cited_document_id')
    return ' AND '.join(clauses), params


def _same_binding_sql() -> str:
    """Compare the whole locator, independent of JSON key order and escaping."""
    cached = 'SELECT fullkey, type, atom FROM json_tree(s.locator)'
    asserted = "SELECT fullkey, type, atom FROM json_tree(json_extract(c.value, '$.target_binding'))"
    return f'NOT EXISTS ({cached} EXCEPT {asserted}) AND NOT EXISTS ({asserted} EXCEPT {cached})'


def _current_owner_sql() -> str:
    """The projected owner ``o`` still belongs to canonical record ``rec``."""
    return (
        "((o.owner = 'body' AND o.revision = json_extract(rec.payload, '$.correction_revision_identity')) OR "
        "EXISTS (SELECT 1 FROM json_each(rec.payload, '$.metadata.annotations') n "
        "WHERE json_extract(n.value, '$.event_id') = o.owner "
        "AND json_extract(n.value, '$.revision') = o.revision))"
    )


def _cited_memory_sql(status: str | None, consent: dict) -> tuple[str, list[Any]] | None:
    """A citation of owned memory, as ``c``, in the status asked for."""
    from daecore.memory.policy import canonical_selection_sql

    eligible, params = canonical_selection_sql(consent, alias='t', database='canonical_memory')
    target = "t.id = json_extract(c.value, '$.target_id')"
    current = 't.invalid_at IS NULL AND t.superseded_by IS NULL'
    if status == 'current':
        condition = f'EXISTS (SELECT 1 FROM canonical_memory.record_queries t WHERE {target} AND {eligible} AND {current})'
    elif status == 'stale':
        condition = f'EXISTS (SELECT 1 FROM canonical_memory.record_queries t WHERE {target} AND {eligible} AND NOT ({current}))'
    elif status == 'unresolved':
        condition = f'NOT EXISTS (SELECT 1 FROM canonical_memory.record_queries t WHERE {target} AND {eligible})'
    else:
        return None
    return f'{_CITES_MEMORY} AND {condition}', list(params)


def links_sql(links: Mapping[str, Any], *, consent: dict, scopes: Collection[str], roots: Mapping[str, str]) -> tuple[str, list[Any]]:
    """Probe links for each canonical ``rec`` inside the ordered page query.

    The canonical snapshot is attached to the index connection. No complete
    population of matching ids is copied into Python before the page limit.
    """
    from daecore.documents.links import PROSE_PATHS_QUALIFIED
    from daecore.memory.policy import canonical_selection_sql

    out = links['direction'] in ('out', 'both')
    into = links['direction'] in ('in', 'both')
    kind = links['type']
    parts: list[str] = []
    params: list[Any] = []
    if kind in ('cites', 'any') and out:
        if 'status' in links or links.get('moved'):
            where, cached_params = _cached_status_sql(links, scopes, roots)
            matches = _any_citation('rec.payload',
                "json_extract(c.value, '$.edge_id') = s.edge_id AND "
                "json_extract(c.value, '$.target_quote') IS s.quote AND " + _same_binding_sql())
            parts.append('EXISTS (SELECT 1 FROM citation_statuses s '
                         f'WHERE s.memory_id = rec.id AND {where} AND {matches})')
            params.extend(cached_params)
            memory = None if links.get('moved') else _cited_memory_sql(links.get('status'), consent)
            if memory is not None:
                parts.append(_any_citation('rec.payload', memory[0]))
                params.extend(memory[1] * 2)
        else:
            parts.append(_any_citation('rec.payload', '1'))
    if kind in ('cites', 'any') and into:
        # A current citer the reader may see whose body or active notes cite
        # the record; the reference index narrows, the citer's payload decides.
        eligible, eligible_params = canonical_selection_sql(consent, current=True, alias='w', database='canonical_memory')
        names = "json_extract(c.value, '$.target_id') = rec.id"
        parts.append(
            'EXISTS (SELECT 1 FROM canonical_memory.durable_reference_index x '
            'JOIN canonical_memory.record_queries w ON w.id = x.owner_id '
            "JOIN canonical_memory.records cr ON cr.id = x.owner_id WHERE x.target_id = rec.id AND x.owner_kind = 'record' "
            f"AND x.owner IN ('body', 'note') AND {eligible} AND {_any_citation('cr.payload', names)})"
        )
        params.extend(eligible_params)
    if kind in ('links_to', 'any') and out:
        prose = '' if PROSE_PATHS_QUALIFIED else " AND l.kind <> 'prose'"
        parts.append('EXISTS (SELECT 1 FROM memory_links l JOIN memory_link_owners o '
                     'ON o.memory_id = l.memory_id AND o.owner = l.owner '
                     f"WHERE l.memory_id = rec.id AND l.target_kind <> 'address'{prose} AND {_current_owner_sql()})")
    if kind in ('replaced_by', 'any'):
        eligible, eligible_params = canonical_selection_sql(consent, alias='w', database='canonical_memory')
        if out:
            parts.append(f'EXISTS (SELECT 1 FROM canonical_memory.record_queries w WHERE w.id = rec.superseded_by AND {eligible})')
            params.extend(eligible_params)
        if into:
            parts.append(f'EXISTS (SELECT 1 FROM canonical_memory.record_queries w WHERE w.superseded_by = rec.id AND {eligible})')
            params.extend(eligible_params)
    matched = '(' + ' OR '.join(parts) + ')'
    return (f'NOT {matched}' if links.get('absent') else matched), params


def cited_memories(conn, memory_ids: Collection[str], *, consent: dict) -> set[str]:
    """Which of ``memory_ids`` a current memory the reader may see cites in its
    body or active notes: the incoming citations browse's links filter means."""
    if not memory_ids:
        return set()
    predicate, params = links_sql({'type': 'cites', 'direction': 'in'}, consent=consent, scopes=(), roots={})
    return {str(row[0]) for row in conn.execute(
        f'SELECT rec.id FROM (SELECT value AS id FROM json_each(?)) rec WHERE {predicate}',
        (json.dumps(sorted(memory_ids)), *params),
    )}


# -- fetch_stats ---------------------------------------------------------------


class LinkCountDeadline(Exception):
    """The link counts passed the aggregate's deadline."""


def _chunks(values: Sequence[Any]):
    for start in range(0, len(values), _CHUNK):
        yield values[start:start + _CHUNK]


_CITATIONS_SQL = (
    "SELECT 'body', json_extract(c.value, '$.edge_id'), json_extract(c.value, '$.target_id'), "
    f"{_CITES_MEMORY}, c.value FROM records rec, json_each(rec.payload, '$.citations') c "
    'WHERE rec.id IN (SELECT value FROM json_each(?)) '
    "UNION ALL SELECT 'note', json_extract(c.value, '$.edge_id'), json_extract(c.value, '$.target_id'), "
    f"{_CITES_MEMORY}, c.value FROM records rec, json_each(rec.payload, '$.metadata.annotations') n, "
    "json_each(n.value, '$.citations') c WHERE rec.id IN (SELECT value FROM json_each(?))"
)


def citation_counts(
    store_conn, index_conn, memory_ids: Sequence[str], *, scopes: Collection[str], consent: dict, deadline: float,
    roots: Mapping[str, str], clock=time.monotonic,
) -> dict[str, Any]:
    """The citations the bodies and active notes of ``memory_ids`` make, by
    status as this reader sees it, with how many probably moved and how many
    each owner makes. ``pending`` counts document citations the index has not
    judged yet. Raises :class:`LinkCountDeadline` past ``deadline``."""
    from daecore.memory.policy import canonical_selection_sql
    from daecore.storage.index.citation_reading import IndexCitationView

    statuses = dict.fromkeys((*CITATION_STATUSES, 'pending'), 0)
    owners = {'body': 0, 'note': 0}
    documents: dict[str, dict] = {}
    memories: list[str] = []
    for chunk in _chunks(list(memory_ids)):
        if clock() >= deadline:
            raise LinkCountDeadline
        encoded = json.dumps(chunk)
        for owner, edge_id, target_id, cites_memory, entry in store_conn.execute(_CITATIONS_SQL, (encoded, encoded)):
            owners[str(owner)] += 1
            if cites_memory:
                memories.append(str(target_id))
            else:
                documents[str(edge_id)] = json.loads(entry)
    view = IndexCitationView(index_conn, scopes, roots=roots)
    moved = 0
    judged: set[str] = set()
    for chunk in _chunks(list(documents)):
        if clock() >= deadline:
            raise LinkCountDeadline
        view.prefetch(documents[edge] for edge in chunk)
        for edge_id in chunk:
            current = documents[edge_id]
            reading = view.cached(current['target_binding'], quote=current['target_quote'], edge_id=edge_id)
            if reading is None:
                continue
            judged.add(edge_id)
            statuses[reading.status or 'unresolved'] += 1
            moved += int(reading.moved)
    statuses['pending'] += len(documents) - len(judged)
    eligible, params = canonical_selection_sql(consent, alias='t')
    for chunk in _chunks(memories):
        if clock() >= deadline:
            raise LinkCountDeadline
        found = dict(store_conn.execute(
            'SELECT t.id, t.invalid_at IS NULL AND t.superseded_by IS NULL FROM record_queries t '
            f'WHERE t.id IN (SELECT value FROM json_each(?)) AND {eligible}',
            (json.dumps(sorted(set(chunk))), *params),
        ).fetchall())
        for target_id in chunk:
            state = found.get(target_id)
            statuses['unresolved' if state is None else 'current' if state else 'stale'] += 1
    return {**statuses, 'moved': moved, 'by_owner': owners}


def written_link_counts(
    index_conn, *, memory_ids: Sequence[str], files: Sequence[tuple[str, str]], selected: Sequence[str],
    imports: Sequence[str], roots: Mapping[str, str], deadline: float, clock=time.monotonic,
    history: bool = False,
) -> dict[str, int]:
    """The written links of visible ``memory_ids`` and of ``files`` (workspace,
    path) by what each resolves to for this reader: ``resolved``, or the
    reason it does not. With ``history`` archived documents resolve too.
    Forms that are not links, such as unqualified prose paths, are not
    counted. Raises :class:`LinkCountDeadline` past ``deadline``."""
    from daecore.documents.identity import document_id
    from daecore.documents.resolution import LinkSource, resolve_link
    from daecore.storage.index.document_state import IndexLinkView, document_links_of

    view = IndexLinkView(index_conn, selected, roots=roots, imports=imports, history=history)
    counts: dict[str, int] = {'resolved': 0, 'not available here': 0, 'ambiguous': 0, 'web address': 0}
    sources = {document_id(workspace, path): LinkSource(workspace, path) for workspace, path in files}

    def written():
        for chunk in _chunks(list(memory_ids)):
            from daecore.storage.index.document_state import link_from_row

            with closing(index_conn.execute(
                'SELECT l.ordinal, 0, l.start_byte, l.end_byte, l.form, l.kind, l.written, '
                'l.target_kind, l.target, l.fragment, l.section FROM memory_links l '
                'JOIN memory_link_owners o ON o.memory_id = l.memory_id AND o.owner = l.owner '
                'JOIN canonical_memory.records rec ON rec.id = l.memory_id '
                f'WHERE l.memory_id IN (SELECT value FROM json_each(?)) AND {_current_owner_sql()} '
                'ORDER BY l.memory_id, l.owner, l.ordinal', (json.dumps(chunk),),
            )) as rows:
                for row in rows:
                    yield LinkSource(), link_from_row(row)
        for chunk in _chunks(sorted(sources)):
            with closing(document_links_of(index_conn, chunk)) as links:
                for doc_id, link in links:
                    yield sources[doc_id], link

    if clock() >= deadline:
        raise LinkCountDeadline
    with closing(written()) as links:
        for seen, (source, link) in enumerate(links, 1):
            if seen % _DEADLINE_EVERY == 0 and clock() >= deadline:
                raise LinkCountDeadline
            resolution = resolve_link(link, source, view)
            if resolution.counted:
                counts['resolved' if resolution.resolved else str(resolution.reason)] += 1
    if clock() >= deadline:
        raise LinkCountDeadline
    return counts


__all__ = [
    'CITATION_STATUSES',
    'LINK_DIRECTIONS',
    'LINK_TYPES',
    'LinkCountDeadline',
    'citation_counts',
    'cited_memories',
    'compile_links',
    'links_sql',
    'written_link_counts',
]
