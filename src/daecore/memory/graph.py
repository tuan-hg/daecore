"""Durable memory graph reporting."""
from __future__ import annotations

from typing import Any

from daecore.memory.schema import MemoryEdgeType, MemoryState

GRAPH_ALLOWED_STATES = {MemoryState.ACTIVE, MemoryState.CANDIDATE, MemoryState.DECAYED}


def memory_graph_report(store, *, min_count: int = 1) -> dict[str, Any]:
    edges = [
        edge for edge in store.list_edges()
        if edge.edge_type == MemoryEdgeType.COACTIVATED
        and edge.activation_count >= min_count
    ]
    return {
        'edge_count': len(edges),
        'edges': [edge.to_dict() for edge in edges],
        'clusters': _clusters(store, edges),
    }


def _clusters(store, edges) -> list[dict[str, Any]]:
    adjacency: dict[str, set[str]] = {}
    for edge in edges:
        left = store.get(edge.source_id)
        right = store.get(edge.target_id)
        if (
            left is None
            or right is None
            or left.state not in GRAPH_ALLOWED_STATES
            or right.state not in GRAPH_ALLOWED_STATES
        ):
            continue
        adjacency.setdefault(edge.source_id, set()).add(edge.target_id)
        adjacency.setdefault(edge.target_id, set()).add(edge.source_id)
    seen: set[str] = set()
    clusters = []
    for record_id in sorted(adjacency):
        if record_id in seen:
            continue
        stack = [record_id]
        members: set[str] = set()
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            members.add(current)
            stack.extend(sorted(adjacency.get(current, set()) - seen))
        if len(members) >= 2:
            clusters.append({
                'record_ids': sorted(members),
                'size': len(members),
            })
    return clusters
