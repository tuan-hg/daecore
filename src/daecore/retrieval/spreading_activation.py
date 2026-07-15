"""Opt-in 1-hop generated-memory spreading activation.

Spreading activation is strictly 1-hop. Only the records passed in as
the initial `results` set participate as edge sources. Newly-added
neighbors never promote to sources in the same call — that was the
multi-hop bug fixed during stabilization. CFGT zone-fence plus the
1.5× max_results cap remain unchanged.

RFDP outcome (`grounded` / `ignored` / `corrected`) is left as
`"unobserved"` at spread time; callers wire downstream consumption to
the optional `on_outcome` callback to record actual outcomes.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from daecore.memory.schema import admits


def spreading_activation_enabled() -> bool:
    return os.environ.get("DAECORE_SPREADING_ACTIVATION", "off").strip().lower() in {"1", "true", "yes", "on"}


def spread_memory_results(
    store,
    results: list[dict[str, Any]],
    *,
    max_results: int,
    workspace_filter: frozenset | None = None,
    on_outcome: Callable[[str, bool], None] | None = None,
) -> list[dict[str, Any]]:
    """Surface 1-hop coactivation neighbors within the same CFGT zone.

    The function returns up to `1.5 * max_results` records: every input
    record (in the order received) followed by spread-surfaced
    neighbors, ranked by edge weight / activation_count / updated_at.

    `workspace_filter` is the caller's containment admit-set. A neighbor is
    loaded from the store by edge, so it inherits none of the seed's
    admission: an edge is free to cross workspaces, which would make any
    coactivation a disclosure channel out of the seed's workspace. A neighbor
    that cannot be loaded is dropped rather than surfaced unverified.

    `on_outcome` is an optional callable the caller may invoke later to
    record whether a spread-surfaced neighbor was grounded by downstream
    consumption (RFDP signal capture). It is plumbed through to the
    caller — `spread_memory_results` does NOT invoke it
    itself, because the "use" event has not happened at spread time.
    Callers receive a fresh copy of the callable on each spread item
    via the private `_rfdp_record_outcome` key so the wiring point is
    discoverable without forcing the caller to track the original
    callback reference.
    """
    if not spreading_activation_enabled() or not results:
        return list(results)[:max_results]
    cap = max(max_results, int(max_results * 1.5))
    # Capture the original seed IDs at function entry. Only these IDs are
    # valid spread sources; newly-added targets MUST NOT become sources
    # of further edges within the same call. The earlier implementation
    # re-used `by_id` for both seed-tracking and visited-marking, which
    # let a hop-2 target turn into a hop-1 source the next time the edge
    # loop saw an edge from it.
    original_sources: frozenset[str] = frozenset(
        str(item["memory_id"]) for item in results if item.get("memory_id")
    )
    by_id: dict[str, dict[str, Any]] = {
        str(item["memory_id"]): dict(item)
        for item in results
        if item.get("memory_id")
    }
    ordered: list[dict[str, Any]] = [
        dict(item) for item in results if item.get("memory_id")
    ]
    source_zones: dict[str, str | None] = {
        str(item["memory_id"]): item.get("zone") or _record_zone(store, str(item["memory_id"]))
        for item in ordered
    }
    edges = sorted(
        store.list_edges(),
        key=lambda edge: (edge.weight, edge.activation_count, edge.updated_at),
        reverse=True,
    )
    for edge in edges:
        for source_id, target_id in (
            (edge.source_id, edge.target_id),
            (edge.target_id, edge.source_id),
        ):
            # 1-hop guard: only edges anchored to an ORIGINAL seed
            # produce surfacing. `target_id in by_id` is the visited-
            # check that prevents surfacing the same target twice.
            if source_id not in original_sources or target_id in by_id:
                continue
            zone = _record_zone(store, target_id)
            if source_zones.get(source_id) and zone and zone != source_zones[source_id]:
                continue
            target_record = store.get(target_id)
            if target_record is None or not admits(target_record, workspace_filter):
                # Containment: an edge may cross workspaces, so a neighbor's
                # own origin set decides — never the seed's. A target that
                # will not load cannot be checked at all, so it is dropped
                # rather than surfaced unverified.
                continue
            if (getattr(target_record, 'metadata', None) or {}).get('scanner_flagged') is True:
                # Content-safety: never surface a scanner-flagged coactivation
                # neighbor (see memory.policy.is_scanner_flagged).
                continue
            base = by_id[source_id]
            score = float(base.get("score") or 0.0) * float(edge.weight) * 0.75
            item: dict[str, Any] = {
                "memory_id": target_id,
                "score": round(score, 6),
                "composite_score": round(score, 6),
                "text": getattr(store.get(target_id), "content", ""),
                "tier": getattr(getattr(store.get(target_id), "tier", None), "value", None),
                "state": getattr(getattr(store.get(target_id), "state", None), "value", None),
                "zone": zone,
                "spread": True,
                "spread_from": source_id,
                "edge_id": edge.id,
                "rfdp_outcome": "unobserved",
            }
            if on_outcome is not None:
                # Discoverable handle for downstream consumers to wire
                # the RFDP outcome event. The callable is the same
                # reference passed in by the caller; do NOT invoke
                # it here because the "use" event has not happened at
                # spread time.
                item["_rfdp_record_outcome"] = on_outcome
            by_id[target_id] = item
            ordered.append(item)
            if len(ordered) >= cap:
                return ordered[:cap]
    return ordered[:cap]


def _record_zone(store, memory_id: str) -> str | None:
    record = store.get(memory_id)
    return getattr(record, "zone", None) if record is not None else None


__all__ = ["spread_memory_results", "spreading_activation_enabled"]
