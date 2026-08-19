"""Coactivation-driven memory synthesis."""
from __future__ import annotations

import logging
from datetime import datetime

from daecore.memory.coordinates import Origin
from daecore.memory.policy import may_earn_lifecycle_events
from daecore.memory.schema import (
    MemoryEdgeType,
    MemoryEventType,
    validate_memory_content,
)
from daecore.time_utils import utc_now

logger = logging.getLogger(__name__)


def synthesize_coactivations(
    store,
    *,
    now: datetime | None = None,
    threshold: int = 2,
    apply: bool = False,
) -> list:
    now = now or utc_now()
    groups = _edge_groups(store, threshold)
    created = []
    existing_links = {
        tuple(sorted(r.linked_memory_ids))
        for r in store.list_records(include_inactive=True)
        if r.origin is Origin.DERIVED
        and r.origin_subtype == 'coactivation'
        and r.linked_memory_ids
    }
    for group, graph in groups.items():
        if group in existing_links:
            continue
        records = [store.get(record_id) for record_id in group]
        records = [
            r for r in records
            if r is not None and may_earn_lifecycle_events(r)
        ]
        if len(records) < 2:
            continue
        count = graph['coactivation_count']
        content = (
            'Repeatedly co-activated memory cluster. '
            'Agents should consider these memories together:\n'
            + '\n'.join(f'- {r.content}' for r in records)
        )
        # Members are individually within the content ceiling, but their
        # concatenation need not be. Skip such a cluster and keep going: raising
        # here would abandon every later group and repeat on each scheduled run.
        try:
            validate_memory_content(content)
        except ValueError as exc:
            logger.warning(
                'coactivation synthesis skipped an oversized cluster of %d '
                'memories (%s)',
                len(records),
                exc,
            )
            continue
        if apply:
            # No tier pin: synthesis is not an operator judgment and no
            # evaluated automatic importance policy exists, so derived
            # records take the conservative short derivation.
            synthesized = store.remember(
                content,
                producer_kind='coactivation',
                producer_id='coactivation',
                linked_memory_ids=list(group),
                tags=['coactivation', 'synthesis'],
                now=now,
                metadata={'coactivation_count': count, 'edge_ids': graph['edge_ids']},
            )
            store.append_event_type(
                synthesized.id,
                MemoryEventType.SYNTHESIZED,
                created_at=now,
                reason='created from repeated coactivation',
                metadata={'coactivated_ids': list(group)},
            )
            created.append(synthesized)
        else:
            created.append({
                'linked_memory_ids': list(group),
                'coactivation_count': count,
                'edge_ids': graph['edge_ids'],
                'content': content,
            })
    return created


def _edge_groups(store, threshold: int) -> dict[tuple[str, ...], dict]:
    edges = [
        edge for edge in store.list_edges()
        if edge.edge_type == MemoryEdgeType.COACTIVATED
        and edge.activation_count >= threshold
    ]
    adjacency: dict[str, set[str]] = {}
    edge_map: dict[tuple[str, str], str] = {}
    for edge in edges:
        left = store.get(edge.source_id)
        right = store.get(edge.target_id)
        if (
            left is None
            or right is None
            or not may_earn_lifecycle_events(left)
            or not may_earn_lifecycle_events(right)
        ):
            continue
        adjacency.setdefault(edge.source_id, set()).add(edge.target_id)
        adjacency.setdefault(edge.target_id, set()).add(edge.source_id)
        edge_map[tuple(sorted([edge.source_id, edge.target_id]))] = edge.id

    groups: dict[tuple[str, ...], dict] = {}
    seen: set[str] = set()
    for record_id in sorted(adjacency):
        if record_id in seen:
            continue
        stack = [record_id]
        component: set[str] = set()
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            component.add(current)
            stack.extend(sorted(adjacency.get(current, set()) - seen))
        if len(component) < 2:
            continue
        group = tuple(sorted(component))
        edge_ids = sorted(
            edge_id
            for pair, edge_id in edge_map.items()
            if pair[0] in component and pair[1] in component
        )
        counts = [
            edge.activation_count
            for edge in edges
            if edge.id in edge_ids
        ]
        groups[group] = {
            'edge_ids': edge_ids,
            'coactivation_count': min(counts) if counts else threshold,
        }
    return groups
