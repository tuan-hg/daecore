"""The links filter of ``browse`` and ``fetch_stats``.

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
from collections.abc import Collection, Mapping
from typing import Any

LINK_TYPES = ('cites', 'links_to', 'replaced_by', 'any')
LINK_DIRECTIONS = ('out', 'in', 'both')
CITATION_STATUSES = ('current', 'modified', 'stale', 'unresolved')
_LINK_KEYS = frozenset({'type', 'direction', 'status', 'moved', 'absent'})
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
            'a written link has no status until it is read, and inspect or explore_links show why one '
            'does not resolve',
        )
    if (status is not None or moved) and absent:
        raise ValueError('absent takes no status or moved')
    if status == 'unresolved' and moved:
        raise ValueError('an unresolved citation has no location to have moved to')
    if kind == 'links_to' and direction == 'in':
        raise ValueError('written links land on files and headings, never on memories; '
                         'explore_links follows the links into a file')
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


def _cached_status_sql(links: Mapping[str, Any], scopes: Collection[str]) -> tuple[str, list[Any]]:
    """Status cache rows holding the status or move a links filter asks for, for this reader."""
    visible = 'scope IN (SELECT value FROM json_each(?))'
    params: list[Any] = [json.dumps(sorted(scopes))]
    if links.get('status') == 'unresolved':
        return f'NOT {visible}', params
    clauses = [visible]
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


def links_sql(links: Mapping[str, Any], *, consent: dict, scopes: Collection[str]) -> tuple[str, list[Any]]:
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
            where, cached_params = _cached_status_sql(links, scopes)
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


__all__ = ['CITATION_STATUSES', 'LINK_DIRECTIONS', 'LINK_TYPES', 'compile_links', 'links_sql']
