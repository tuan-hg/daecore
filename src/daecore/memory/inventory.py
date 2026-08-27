"""Generated-memory inventory: facet/tier/attention/origin/workspace breakdown
and a filtered record listing.

Aggregates a caller-owned record snapshot in one counting pass. Tier and
attention are DERIVED from each record's materialized lifecycle deadlines at
the report clock, never stored verdicts. There are no population caps: a
breakdown here is a description of the store, never a pressure signal or an
eviction input. Complements its neighbors:
  * ``memory_graph_report`` (graph.py)   — retained historical topology.
  * ``reports stats``                    — corpus/index health, not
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

from daecore.memory.coordinates import Attention, TierMode, governance
from daecore.memory.correction import (
    SAC_CORRECTION_PROVENANCE_KEY,
    annotations_for,
)
from daecore.memory.schema import MemoryRecord, has_complete_facet_stamp
from daecore.time_utils import format_time, utc_now

DEFAULT_LISTING_LIMIT = 50

UNATTRIBUTED_LABEL = '(unattributed)'


def _workspace_display_map() -> dict[str, str]:
    """workspace_id → unique human label; empty when unreadable."""
    try:
        from daecore.workspace.registry import load_registry
        from daecore.workspace.scope import display_label

        registry = load_registry()
        return {
            entry.workspace_id: display_label(entry, registry)
            for entry in registry.workspaces
        }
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


def _projection_health(
    projectable_ids: set[str],
    *,
    index_path: Path | str | None = None,
) -> dict[str, Any]:
    """Compare projectable store records against rows in the served index.

    The index is a derived projection: every current record belongs
    in it, dormant included — dormancy is an attention state, not a liveness
    one, and recall reaches dormant rows through ``include_dormant``.

    Best-effort and genuinely read-only. It opens the served generation through
    the evidence-probe boundary, which never creates a database, sets writer
    pragmas, or changes journal mode — an inventory read must not be the reason
    a served index acquires a WAL. Operational telemetry includes SQLite's
    committed WAL snapshot so a normal serving daemon does not make the
    projection signal unavailable.

    An absent or unreadable index reports ``indexed_rows=None`` rather than
    raising: this is inventory telemetry, and a missing corpus index is a
    normal memory-only posture, not a fault.
    """
    projectable = {str(memory_id) for memory_id in projectable_ids}
    health: dict[str, Any] = {
        'projectable_records': len(projectable),
        'indexed_rows': None,
        'missing_from_index': None,
        'extra_in_index': None,
    }
    try:
        from daecore import storage
        from daecore.storage.index_generations import index_exists

        if index_path is None:
            from daecore.config import load_config
            index_path = load_config().index_path
        if not index_exists(index_path):
            return health
        conn = storage.open_db_readonly(index_path, allow_wal=True)
        try:
            rows = conn.execute(
                'SELECT memory_id FROM chunks WHERE memory_id IS NOT NULL'
            ).fetchall()
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 — telemetry must never break `memory map`
        return health
    indexed = {str(row[0]) for row in rows if row and row[0] is not None}
    health['indexed_rows'] = len(indexed)
    health['missing_from_index'] = len(projectable - indexed)
    health['extra_in_index'] = len(indexed - projectable)
    return health


def memory_inventory_report(
    records: list[MemoryRecord],
    *,
    now=None,
    index_path: Path | str | None = None,
    store_path: Path | str | None = None,
) -> dict[str, Any]:
    """Aggregate the live store into a facet/tier/lifecycle/workspace inventory.

    ``by_type`` counts multi-label memberships, not only the derived primary
    type. Returns a plain, JSON-serializable dict — enums and datetimes are
    stringified so the CLI's ``--json`` path needs no further conversion.
    """
    now = now or utc_now()

    by_type = count_content_type_memberships(records)
    by_tier: Counter[str] = Counter()
    by_attention: Counter[str] = Counter()
    by_origin: Counter[str] = Counter()
    by_governance: Counter[str] = Counter()
    by_workspace: Counter[str] = Counter()
    current_by_type: Counter[str] = Counter()
    current_by_tier: Counter[str] = Counter()
    current_by_attention: Counter[str] = Counter()
    current_by_origin: Counter[str] = Counter()
    current_by_governance: Counter[str] = Counter()
    current_by_workspace: Counter[str] = Counter()
    display = _workspace_display_map()
    classification_pending = 0
    legacy_content_truncated = 0
    current_classification_pending = 0
    current_legacy_content_truncated = 0
    oldest = None
    newest = None
    recent_7d = 0
    current_oldest = None
    current_newest = None
    current_recent_7d = 0
    retired_records = 0
    superseding = 0          # current records carrying correction provenance
    superseded_out = 0       # retired revisions linked to a successor
    annotation_classes: Counter[str] = Counter()
    annotated_records = 0
    annotated_current_records = 0
    by_tier_mode: Counter[str] = Counter()
    current_by_tier_mode: Counter[str] = Counter()
    auto_long_records = 0

    for record in records:
        stamp_pending = not has_complete_facet_stamp(
            record.content_types,
            record.facet_posteriors,
            record.classifier_version,
            record.tau_version,
        )
        content_budget = record.metadata.get('content_budget')
        content_truncated = (
            isinstance(content_budget, dict)
            and content_budget.get('truncated') is True
        )
        if not record.is_current:
            retired_records += 1
            if record.superseded_by:
                superseded_out += 1
        else:
            # A winner is identified by its denormalized correction provenance
            # (the same O(1) metadata read `correction_summary` performs), not
            # by a field on the record.
            if record.metadata.get(SAC_CORRECTION_PROVENANCE_KEY):
                superseding += 1
            current_by_type.update(record.content_types)
            if (current_tier := record.effective_tier(now)) is not None:
                current_by_tier[current_tier.value] += 1
            if (current_mode := record.tier_mode) is not None:
                current_by_tier_mode[current_mode.value] += 1
            if (current_attention := record.attention_state(now)) is not None:
                current_by_attention[current_attention.value] += 1
            # Delivery-earned promotion only, which is why the pins are
            # excluded rather than merely redundant: a pinned-short record
            # can still carry a live `auto_long_until`, and `tier_for_mode`
            # keeps it SHORT, so counting it would report a record as held
            # long that in fact goes dormant at the short deadline. A
            # pinned-long record is held by the pin, not by delivery.
            if (
                record.tier_mode is TierMode.AUTO
                and record.auto_long_until is not None
                and now < record.auto_long_until
            ):
                auto_long_records += 1
            current_by_origin[record.origin.value] += 1
            current_by_governance[governance(record.origin).value] += 1
            current_by_workspace[
                _workspace_bucket(record.workspace_id, display)
            ] += 1
            current_classification_pending += stamp_pending
            current_legacy_content_truncated += content_truncated
            if current_oldest is None or record.created_at < current_oldest:
                current_oldest = record.created_at
            if current_newest is None or record.created_at > current_newest:
                current_newest = record.created_at
            if (now - record.created_at).days < 7:
                current_recent_7d += 1
        # `annotations_for` owns the storage shape; its entries key the class
        # as 'class'. Reading metadata directly here is what produced an
        # all-"unclassified" tally against real annotated records.
        annotations = annotations_for(record)
        if annotations:
            annotated_records += 1
            if record.is_current:
                annotated_current_records += 1
            for annotation in annotations:
                annotation_classes[
                    str(annotation.get('class') or 'unclassified')
                ] += 1
        if (record_tier := record.effective_tier(now)) is not None:
            by_tier[record_tier.value] += 1
        if (record_mode := record.tier_mode) is not None:
            by_tier_mode[record_mode.value] += 1
        if (record_attention := record.attention_state(now)) is not None:
            by_attention[record_attention.value] += 1
        by_origin[record.origin.value] += 1
        by_governance[governance(record.origin).value] += 1
        by_workspace[_workspace_bucket(record.workspace_id, display)] += 1
        if stamp_pending:
            classification_pending += 1
        if content_truncated:
            legacy_content_truncated += 1
        if oldest is None or record.created_at < oldest:
            oldest = record.created_at
        if newest is None or record.created_at > newest:
            newest = record.created_at
        if (now - record.created_at).days < 7:
            recent_7d += 1

    store_bytes, store_name = _resolve_store_size(store_path)
    current_records = sum(record.is_current for record in records)
    projectable_ids = {record.id for record in records if record.is_current}

    return {
        'totals': {
            'total_records': len(records),
            'current_records': current_records,
            # Active current owned revisions. Dormant memory is neither
            # deleted nor unsearchable, so this is a working-set view, never
            # a cap or an eviction target.
            'active_records': sum(
                record.is_current
                and record.attention_state(now) is Attention.ACTIVE
                for record in records
            ),
        },
        # Lifecycle: how much of the store is a revision of something else,
        # plus the derived owned-memory tier state.
        'lifecycle': {
            'retired_revisions': retired_records,
            'retired_with_successor': superseded_out,
            'current_correction_results': superseding,
            'current_by_tier_mode': dict(current_by_tier_mode),
            'auto_promoted_long': auto_long_records,
        },
        # What has been validated versus contested. Annotations are evidence
        # ABOUT a record, so an unannotated record is untested, not wrong.
        'annotations': {
            'annotated_records': annotated_records,
            'unannotated_current': max(
                0,
                current_records - annotated_current_records,
            ),
            'by_class': dict(annotation_classes),
        },
        # Store versus served index. The index is a projection: every current
        # record belongs in it. A mismatch here is the signal that a
        # published generation silently dropped a population — the telemetry
        # whose absence let exactly that go unnoticed.
        'projection': _projection_health(
            projectable_ids,
            index_path=index_path,
        ),
        # Additive operational view for the human dashboard. Existing top-level
        # ``by_*`` / ``safety`` / ``temporal`` fields remain lifetime-scoped for
        # machine-output compatibility.
        'current': {
            'by_type': dict(current_by_type),
            'by_tier': dict(current_by_tier),
            'by_attention': dict(current_by_attention),
            'by_origin': dict(current_by_origin),
            'by_governance': dict(current_by_governance),
            'by_workspace': dict(current_by_workspace),
            'safety': {
                'classification_pending': current_classification_pending,
                'legacy_content_truncated': current_legacy_content_truncated,
            },
            'temporal': {
                'oldest_created_at': (
                    format_time(current_oldest)
                    if current_oldest is not None
                    else None
                ),
                'newest_created_at': (
                    format_time(current_newest)
                    if current_newest is not None
                    else None
                ),
                'created_last_7d': current_recent_7d,
            },
        },
        'by_type': dict(by_type),
        'by_tier': dict(by_tier),
        'by_tier_mode': dict(by_tier_mode),
        'by_attention': dict(by_attention),
        'by_origin': dict(by_origin),
        'by_governance': dict(by_governance),
        'by_workspace': dict(by_workspace),
        'safety': {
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
    tier_mode: str | None = None,
    attention: str | None = None,
    current: bool | None = None,
    workspace: str | None = None,
    limit: int | None = DEFAULT_LISTING_LIMIT,
    now=None,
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
    now = now or utc_now()
    display = _workspace_display_map()
    matched = [
        record for record in records
        if (content_type is None or content_type in record.content_types)
        and (
            tier is None
            or ((t := record.effective_tier(now)) is not None and t.value == tier)
        )
        and (
            # Mode is what the operator SET; tier is what it derives to now.
            # Both are offered because they answer different questions: which
            # records are pinned, versus which are being retained long.
            tier_mode is None
            or (record.tier_mode is not None and record.tier_mode.value == tier_mode)
        )
        and (
            attention is None
            or (
                (a := record.attention_state(now)) is not None
                and a.value == attention
            )
        )
        and (current is None or record.is_current is current)
        and (
            workspace is None
            or _workspace_bucket(record.workspace_id, display) == workspace
            or record.workspace_id == workspace
        )
    ]
    matched.sort(key=lambda record: record.created_at, reverse=True)
    if limit is not None:
        matched = matched[:limit]
    return [_row(record, display, now=now) for record in matched]


def _row(
    record: MemoryRecord,
    display: dict[str, str],
    *,
    now=None,
) -> dict[str, Any]:
    return {
        'id': record.id,
        'content_type': record.content_type,
        'content_types': list(record.content_types),
        'tier_mode': record.tier_mode.value if record.tier_mode else None,
        'tier': (tier.value if (tier := record.effective_tier(now)) else None),
        'attention': (
            attention.value if (attention := record.attention_state(now)) else None
        ),
        'current': record.is_current,
        'workspace': _workspace_bucket(record.workspace_id, display),
        'created_at': format_time(record.created_at),
        'summary': record.content[:160],
    }


def _resolve_store_size(store_path: Path | str | None) -> tuple[int | None, str | None]:
    """Best-effort on-disk size of the store's primary backing file.

    Any resolution failure (attribute absent, file missing, permission error)
    yields ``(None, None)``; size is a reporting nicety, not a load-bearing
    read.
    """
    if store_path is None:
        return None, None
    try:
        path = Path(store_path)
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
