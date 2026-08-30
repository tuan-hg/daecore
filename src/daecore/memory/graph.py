"""Read-only reporting for retained historical memory topology."""
from __future__ import annotations

from daecore.memory.schema import MemoryEdgeType


def memory_graph_summary(records, edges, *, min_count: int = 1) -> dict[str, int]:
    """Return content-free topology arithmetic without serializing every edge."""
    eligible = _eligible_edges(edges, min_count=min_count)
    cluster_sizes = _cluster_sizes(
        {record.id: record for record in records},
        eligible,
    )
    return {
        'edges': len(eligible),
        'clusters': len(cluster_sizes),
        'largest_cluster': max(cluster_sizes, default=0),
    }


def _eligible_edges(edges, *, min_count: int):
    return [
        edge for edge in edges
        if edge.edge_type == MemoryEdgeType.COACTIVATED
        and edge.activation_count >= min_count
    ]


def _cluster_sizes(records_by_id, edges) -> list[int]:
    adjacency: dict[str, set[str]] = {}
    for edge in edges:
        left = records_by_id.get(edge.source_id)
        right = records_by_id.get(edge.target_id)
        if (
            left is None
            or right is None
            or not left.is_current
            or not right.is_current
        ):
            continue
        adjacency.setdefault(edge.source_id, set()).add(edge.target_id)
        adjacency.setdefault(edge.target_id, set()).add(edge.source_id)
    seen: set[str] = set()
    sizes: list[int] = []
    for record_id in sorted(adjacency):
        if record_id in seen:
            continue
        stack = [record_id]
        size = 0
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            size += 1
            stack.extend(sorted(adjacency.get(current, set()) - seen))
        if size >= 2:
            sizes.append(size)
    return sizes
