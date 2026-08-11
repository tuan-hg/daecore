"""Durable memory graph reporting."""
from __future__ import annotations

from typing import Any

from daecore.memory.policy import is_activatable
from daecore.memory.schema import MemoryEdgeType


def memory_graph_report(records, edges, *, min_count: int = 1) -> dict[str, Any]:
    edges = [
        edge for edge in edges
        if edge.edge_type == MemoryEdgeType.COACTIVATED
        and edge.activation_count >= min_count
    ]
    return {
        'edge_count': len(edges),
        'edges': [edge.to_dict() for edge in edges],
        'clusters': _clusters({record.id: record for record in records}, edges),
    }


def _clusters(records_by_id, edges) -> list[dict[str, Any]]:
    adjacency: dict[str, set[str]] = {}
    for edge in edges:
        left = records_by_id.get(edge.source_id)
        right = records_by_id.get(edge.target_id)
        if (
            left is None
            or right is None
            or not is_activatable(left)
            or not is_activatable(right)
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
