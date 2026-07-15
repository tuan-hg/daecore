"""Generated-memory inventory: type/tier/lifecycle/workspace/class breakdown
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
broken down by type/tier/lifecycle/workspace/class, plus enough temporal and
safety signal to spot a stale or under-scanned store at a glance. Workspace
buckets render registry display names; records written outside every
registered workspace bucket as ``(unattributed)``.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from daecore.memory.coordinates import memory_class_for_epistemic
from daecore.memory.schema import MemoryRecord, MemoryState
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


def memory_inventory_report(store, *, now=None) -> dict[str, Any]:
    """Aggregate the live memory store into a type/tier/lifecycle/workspace/class inventory.

    One ``store.list_records(include_inactive=True)`` read (same shape as
    :func:`daecore.memory.budget.memory_budget_report`), then a single
    counting pass. Returns a plain, JSON-serializable dict — enums and
    datetimes are stringified so the CLI's ``--json`` path needs no further
    conversion.
    """
    now = now or utc_now()
    records = store.list_records(include_inactive=True)

    by_type: Counter[str] = Counter()
    by_tier: Counter[str] = Counter()
    by_lifecycle: Counter[str] = Counter()
    by_class: Counter[str] = Counter()
    by_workspace: Counter[str] = Counter()
    display = _workspace_display_map()
    flagged = 0
    unavailable = 0
    oldest = None
    newest = None
    recent_7d = 0

    for record in records:
        by_type[record.content_type or 'other'] += 1
        by_tier[record.tier.value] += 1
        # `record.state` (MemoryState: active/candidate/decayed/expired/
        # archived/superseded/quarantined) and `record.lifecycle_state`
        # (LifecycleState: active/superseded/pending_validation/deprecated/
        # archived/refuted) are two orthogonal axes — schema.py's
        # LifecycleState docstring says so explicitly. Both were inspected.
        # `state` is used for the "Lifecycle" bucket: it is the axis every
        # other memory module keys off (decay.py, budget.py), the decay
        # engine's active->decayed->expired transitions only ever touch
        # `state`, and SAC supersession (correction.py) sets BOTH fields
        # together, so a 'superseded' count is never lost by preferring
        # `state`. `lifecycle_state` has no decayed/expired/candidate
        # values at all, so it cannot carry the same signal here.
        by_lifecycle[record.state.value] += 1
        # memory_class_for_epistemic is the SINGLE bridge the recall layer
        # already uses for the corpus/written/imported/derived split
        # (coordinates.py); reused rather than re-derived so this report can
        # never drift from what `recall_*(memory_class=...)` filters on.
        # Every record read via list_records() is a store-owned MEMORY
        # record, never a corpus chunk, so MemoryClass.CORPUS never appears
        # here by construction (see memory_class_for_epistemic's docstring).
        by_class[memory_class_for_epistemic(record.epistemic_class).value] += 1
        by_workspace[_workspace_bucket(record.workspace_id, display)] += 1
        if record.metadata.get('scanner_flagged') is True:
            flagged += 1
        if record.metadata.get('scanner_unavailable') is True:
            unavailable += 1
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
            # Deliberately `by_lifecycle[ACTIVE]`, not budget.py's broader
            # ACTIVE_RETRIEVAL_STATES (active/candidate/decayed) — an
            # inventory's headline "active" means state==active, matching
            # the Lifecycle breakdown shown alongside it. Budget's wider
            # set is a cap-tracking policy concept, not an inventory count.
            'active_records': by_lifecycle.get(MemoryState.ACTIVE.value, 0),
        },
        'by_type': dict(by_type),
        'by_tier': dict(by_tier),
        'by_lifecycle': dict(by_lifecycle),
        'by_class': dict(by_class),
        'by_workspace': dict(by_workspace),
        'safety': {
            'flagged': flagged,
            'unavailable': unavailable,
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
    lifecycle: str | None = None,
    workspace: str | None = None,
    flagged: bool = False,
    limit: int | None = DEFAULT_LISTING_LIMIT,
) -> list[dict[str, Any]]:
    """Filter ``records`` and shape matches into ``memory map`` listing rows.

    Filters AND-combine. ``content_type``/``workspace`` match the same
    residual bucketing the dashboard uses (``--type other`` matches a
    record with ``content_type=None``; ``--workspace '(unattributed)'``
    matches a record with no origin workspace; a workspace id or display
    name matches its bucket). Matches sort newest-first before
    ``limit`` applies (``limit=None`` returns every match — the CLI's
    ``--all``), so a capped listing always shows the most recent records
    rather than an arbitrary store-order prefix.
    """
    display = _workspace_display_map()
    matched = [
        record for record in records
        if (content_type is None or (record.content_type or 'other') == content_type)
        and (tier is None or record.tier.value == tier)
        and (lifecycle is None or record.state.value == lifecycle)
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
        'content_type': record.content_type or 'other',
        'tier': record.tier.value,
        'lifecycle': record.state.value,
        'workspace': _workspace_bucket(record.workspace_id, display),
        'created_at': format_time(record.created_at),
        'flagged': record.metadata.get('scanner_flagged') is True,
        'summary': record.content[:160],
    }


def _resolve_store_size(store) -> tuple[int | None, str | None]:
    """Best-effort on-disk size of the store's primary backing file.

    The two backends name their canonical file differently: the JSONL
    backend's ``records_path`` IS its live data file, but the encrypted
    (SQLCipher) backend's ``records_path`` is a diagnostic stub only —
    its own constructor comment says "none of these are written for the
    sqlcipher backend" — and its real file is ``backend.store_path``
    (``store.enc``, ``sqlcipher_backend.STORE_FILENAME``). The
    encrypted-specific attribute is tried first, then ``records_path`` for
    the JSONL backend. Any resolution failure (attribute absent, file
    missing, permission error) yields ``(None, None)`` — a reporting
    nicety per the CLI spec, not a load-bearing read.
    """
    backend = getattr(store, 'backend', None)
    path = getattr(backend, 'store_path', None) or getattr(store, 'records_path', None)
    if path is None:
        return None, None
    try:
        path = Path(path)
        if path.exists():
            return path.stat().st_size, path.name
    except OSError:
        pass
    return None, None


__all__ = ['filter_memory_records', 'memory_inventory_report']
