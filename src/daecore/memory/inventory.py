"""Generated-memory inventory: facet/tier/attention/origin/workspace breakdown
and a filtered record listing.

Mirrors the read/aggregation shape of :mod:`daecore.memory.budget` — one
``store.list_records(include_inactive=True)`` read, then a single counting
pass over the in-memory list. Complements, and deliberately does not
duplicate, its neighbors:
  * ``memory_budget_report`` (budget.py) — size and active-cap pressure.
  * ``memory_graph_report`` (graph.py)   — coactivation edges/clusters.
  * ``report stats``                     — corpus/index health, not
                                            memory-record content.
This module answers a different question: what is actually IN the store,
broken down by facet/tier/attention/origin/workspace, plus enough temporal and
safety signal to spot a stale or under-scanned store at a glance. The facet
breakdown counts every member of each record's multi-label ``content_types``
set, so its total can exceed the record count. Workspace buckets render
registry display names; records written outside every registered workspace
bucket as ``(unattributed)``.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from daecore.memory.coordinates import Attention, governance
from daecore.memory.schema import MemoryRecord, has_complete_facet_stamp
from daecore.time_utils import format_time, utc_now

DEFAULT_LISTING_LIMIT = 50

UNATTRIBUTED_LABEL = '(unattributed)'


def _workspace_display_map() -> dict[str, str]:
    """workspace_id → display name from the registry; empty when unreadable."""
    try:
        from daecore.workspace.registry import load_registry

        return {e.workspace_id: e.display_name for e in load_registry().workspaces}
    except Exception:  # noqa: BLE001 — labeling enrichment only
        return {}


def _workspace_bucket(workspace_id: str | None, display: dict[str, str]) -> str:
    """Bucket label for a record's origin workspace: display name when
    registered, the raw ws-id when not (still real attribution), the
    unattributed sentinel when absent."""
    if workspace_id is None:
        return UNATTRIBUTED_LABEL
    return display.get(workspace_id, workspace_id)


def count_content_type_memberships(
    records: Iterable[MemoryRecord],
) -> Counter[str]:
    """Count every routing-facet membership across multi-label records."""

    return Counter(
        content_type
        for record in records
        for content_type in record.content_types
    )


def memory_inventory_report(store, *, now=None) -> dict[str, Any]:
    """Aggregate the live store into a facet/tier/lifecycle/workspace inventory.

    One ``store.list_records(include_inactive=True)`` read (same shape as
    :func:`daecore.memory.budget.memory_budget_report`), then a single
    counting pass. ``by_type`` counts multi-label memberships, not only the
    derived primary type. Returns a plain, JSON-serializable dict — enums and
    datetimes are stringified so the CLI's ``--json`` path needs no further
    conversion.
    """
    now = now or utc_now()
    records = store.list_records(include_inactive=True)

    by_type = count_content_type_memberships(records)
    by_tier: Counter[str] = Counter()
    by_attention: Counter[str] = Counter()
    by_origin: Counter[str] = Counter()
    by_governance: Counter[str] = Counter()
    by_workspace: Counter[str] = Counter()
    display = _workspace_display_map()
    flagged = 0
    unavailable = 0
    classification_pending = 0
    legacy_content_truncated = 0
    oldest = None
    newest = None
    recent_7d = 0

    for record in records:
        by_tier[record.tier.value] += 1
        by_attention[record.attention.value] += 1
        by_origin[record.origin.value] += 1
        by_governance[governance(record.origin).value] += 1
        by_workspace[_workspace_bucket(record.workspace_id, display)] += 1
        if record.metadata.get('scanner_flagged') is True:
            flagged += 1
        if record.metadata.get('scanner_unavailable') is True:
            unavailable += 1
        if not has_complete_facet_stamp(
            record.content_types,
            record.facet_posteriors,
            record.classifier_version,
            record.tau_version,
        ):
            classification_pending += 1
        content_budget = record.metadata.get('content_budget')
        if (
            isinstance(content_budget, dict)
            and content_budget.get('truncated') is True
        ):
            legacy_content_truncated += 1
        if oldest is None or record.created_at < oldest:
            oldest = record.created_at
        if newest is None or record.created_at > newest:
            newest = record.created_at
        if (now - record.created_at).days < 7:
            recent_7d += 1

    store_bytes, store_name = _resolve_store_size(store)

    return {
        'totals': {
            'total_records': len(records),
            'current_records': sum(record.is_current for record in records),
            'working_records': sum(
                record.is_current and record.attention is not Attention.DORMANT
                for record in records
            ),
        },
        'by_type': dict(by_type),
        'by_tier': dict(by_tier),
        'by_attention': dict(by_attention),
        'by_origin': dict(by_origin),
        'by_governance': dict(by_governance),
        'by_workspace': dict(by_workspace),
        'safety': {
            'flagged': flagged,
            'unavailable': unavailable,
            'classification_pending': classification_pending,
            'legacy_content_truncated': legacy_content_truncated,
        },
        'temporal': {
            'oldest_created_at': format_time(oldest) if oldest is not None else None,
            'newest_created_at': format_time(newest) if newest is not None else None,
            'created_last_7d': recent_7d,
        },
        'storage': {
            'name': store_name,
            'bytes': store_bytes,
            # Index generation is a CORPUS-index concept resolved through the
            # retrieval/indexer generation pointer, not a property of a
            # MemoryStore handle — surfacing it here would mean reaching past
            # this module's boundary into the indexer for a value the CLI
            # spec marks optional. Omitted rather than guessed; `report
            # stats` is the index-health surface for corpus/index generation.
        },
    }


def filter_memory_records(
    records: list[MemoryRecord],
    *,
    content_type: str | None = None,
    tier: str | None = None,
    attention: str | None = None,
    current: bool | None = None,
    workspace: str | None = None,
    flagged: bool = False,
    limit: int | None = DEFAULT_LISTING_LIMIT,
) -> list[dict[str, Any]]:
    """Filter ``records`` and shape matches into ``memory map`` listing rows.

    Filters AND-combine. ``content_type`` matches membership in the record's
    multi-label ``content_types`` set. ``--workspace '(unattributed)'`` matches
    a record with no origin workspace; a workspace id or display name matches
    its bucket. Matches sort newest-first before ``limit`` applies
    (``limit=None`` returns every match — the CLI's ``--all``), so a capped
    listing always shows the most recent records rather than an arbitrary
    store-order prefix.
    """
    display = _workspace_display_map()
    matched = [
        record for record in records
        if (content_type is None or content_type in record.content_types)
        and (tier is None or record.tier.value == tier)
        and (attention is None or record.attention.value == attention)
        and (current is None or record.is_current is current)
        and (
            workspace is None
            or _workspace_bucket(record.workspace_id, display) == workspace
            or record.workspace_id == workspace
        )
        and (not flagged or record.metadata.get('scanner_flagged') is True)
    ]
    matched.sort(key=lambda record: record.created_at, reverse=True)
    if limit is not None:
        matched = matched[:limit]
    return [_row(record, display) for record in matched]


def _row(record: MemoryRecord, display: dict[str, str]) -> dict[str, Any]:
    return {
        'id': record.id,
        'content_type': record.content_type,
        'content_types': list(record.content_types),
        'tier': record.tier.value,
        'attention': record.attention.value,
        'current': record.is_current,
        'workspace': _workspace_bucket(record.workspace_id, display),
        'created_at': format_time(record.created_at),
        'flagged': record.metadata.get('scanner_flagged') is True,
        'summary': record.content[:160],
    }


def _resolve_store_size(store) -> tuple[int | None, str | None]:
    """Best-effort on-disk size of the store's primary backing file.

    Any resolution failure (attribute absent, file missing, permission error)
    yields ``(None, None)``; size is a reporting nicety, not a load-bearing
    read.
    """
    backend = getattr(store, 'backend', None)
    path = getattr(backend, 'store_path', None)
    if path is None:
        return None, None
    try:
        path = Path(path)
        if path.exists():
            return path.stat().st_size, path.name
    except OSError:
        pass
    return None, None


__all__ = [
    'count_content_type_memberships',
    'filter_memory_records',
    'memory_inventory_report',
]
