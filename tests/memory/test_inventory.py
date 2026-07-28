"""Generated-memory inventory aggregation and filtering."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from daecore.memory import MemoryRecord, MemoryStore, MemoryTier
from daecore.memory.coordinates import Attention, Origin
from daecore.memory.inventory import filter_memory_records, memory_inventory_report

NOW = datetime(2026, 7, 14, tzinfo=UTC)


@pytest.fixture
def store(tmp_path: Path):
    opened = MemoryStore(tmp_path)
    try:
        yield opened
    finally:
        opened.close()


def _record(
    record_id: str,
    *,
    content: str = "content",
    tier: MemoryTier = MemoryTier.LONG,
    content_type: str | None = "trap",
    content_types: list[str] | None = None,
    origin: Origin = Origin.AUTHORED,
    origin_subtype: str | None = "pytest",
    workspace_id: str | None = "ws-daecore",
    attention: Attention = Attention.ESTABLISHED,
    current: bool = True,
    metadata: dict | None = None,
    created_at: datetime = NOW,
) -> MemoryRecord:
    record = MemoryRecord(
        id=record_id,
        content=content,
        tier=tier,
        content_types=content_types or [content_type or "observation"],
        origin=origin,
        origin_subtype=origin_subtype,
        workspace_id=workspace_id,
        attention=attention,
        metadata=metadata or {},
        created_at=created_at,
        updated_at=created_at,
        superseded_by=None if current else "replacement",
        superseded_at=None if current else created_at + timedelta(hours=1),
    )
    return record


class _FakeStore:
    def __init__(self, records: list[MemoryRecord]) -> None:
        self._records = records

    def list_records(self, *, include_inactive: bool = False) -> list[MemoryRecord]:
        return list(self._records)


def test_inventory_aggregates_current_coordinate_axes(store: MemoryStore) -> None:
    store.save_record(
        _record(
            "m1",
            content_type="trap",
            metadata={
                "scanner_flagged": True,
                "content_budget": {"truncated": True},
            },
            created_at=NOW - timedelta(days=1),
        )
    )
    store.save_record(
        _record(
            "m2",
            content_type="decision",
            tier=MemoryTier.SHORT,
            origin=Origin.IMPORTED,
            origin_subtype="claude",
            workspace_id="ws-other",
            created_at=NOW - timedelta(days=10),
        )
    )
    store.save_record(
        _record(
            "m3",
            content_type="trap",
            origin=Origin.DERIVED,
            origin_subtype="coactivation",
            attention=Attention.DORMANT,
            current=False,
            metadata={"scanner_unavailable": True},
            created_at=NOW - timedelta(days=2),
        )
    )

    report = memory_inventory_report(store, now=NOW)

    assert report["totals"] == {
        "total_records": 3,
        "current_records": 2,
        "working_records": 2,
    }
    assert report["by_type"] == {"trap": 2, "decision": 1}
    assert report["by_tier"] == {"long": 2, "short": 1}
    assert report["by_attention"] == {"established": 2, "dormant": 1}
    assert report["by_origin"] == {"authored": 1, "imported": 1, "derived": 1}
    assert report["by_governance"] == {"owned": 2, "mirrored": 1}
    assert report["safety"] == {
        "flagged": 1,
        "unavailable": 1,
        "classification_pending": 3,
        "legacy_content_truncated": 1,
    }
    assert report["temporal"]["created_last_7d"] == 2
    assert report["storage"]["name"] == "store.enc"
    assert report["storage"]["bytes"] > 0


def test_inventory_adds_current_view_without_changing_lifetime_axes() -> None:
    current = _record(
        "current",
        content_types=["mechanism", "trap"],
        tier=MemoryTier.SHORT,
        origin=Origin.IMPORTED,
        origin_subtype="claude",
        attention=Attention.CANDIDATE,
        workspace_id=None,
        metadata={
            "scanner_flagged": True,
            "content_budget": {"truncated": True},
        },
        created_at=NOW - timedelta(days=1),
    )
    retired = _record(
        "retired",
        content_type="decision",
        attention=Attention.DORMANT,
        current=False,
        metadata={"scanner_unavailable": True},
        created_at=NOW - timedelta(days=10),
    )

    report = memory_inventory_report(_FakeStore([current, retired]), now=NOW)

    # Existing JSON fields retain their lifetime semantics.
    assert report["by_type"] == {"mechanism": 1, "trap": 1, "decision": 1}
    assert report["by_attention"] == {"candidate": 1, "dormant": 1}
    assert report["safety"] == {
        "flagged": 1,
        "unavailable": 1,
        "classification_pending": 2,
        "legacy_content_truncated": 1,
    }

    # The additive view is the operational, current-record scope consumed by
    # the human dashboard.
    assert report["current"] == {
        "by_type": {"mechanism": 1, "trap": 1},
        "by_tier": {"short": 1},
        "by_attention": {"candidate": 1},
        "by_origin": {"imported": 1},
        "by_governance": {"mirrored": 1},
        "by_workspace": {"(unattributed)": 1},
        "safety": {
            "flagged": 1,
            "unavailable": 0,
            "classification_pending": 1,
            "legacy_content_truncated": 1,
        },
        "temporal": {
            "oldest_created_at": "2026-07-13T00:00:00Z",
            "newest_created_at": "2026-07-13T00:00:00Z",
            "created_last_7d": 1,
        },
    }


def test_usage_separates_counter_volume_from_record_reach_and_retained_history() -> None:
    current = _record("current")
    current.recall_count = 7
    current.successful_use_count = 2
    current.validated_use_count = 1
    current.conflict_count = 3
    retired = _record("retired", current=False)
    retired.recall_count = 11
    retired.conflict_count = 4

    usage = memory_inventory_report(
        _FakeStore([current, retired]),
        now=NOW,
    )["usage"]

    # The compatibility fields remain record counts. Explicit scopes prevent
    # callers from mistaking record reach for event/counter volume.
    assert usage["recalled"] == 1
    assert usage["current"] == {
        "recalled_records": 1,
        "recall_count_total": 7,
        "successfully_used_records": 1,
        "successful_use_count_total": 2,
        "validated_records": 1,
        "validated_use_count_total": 1,
        "conflicted_records": 1,
        "conflict_count_total": 3,
        "inert_records": 0,
    }
    assert usage["retained"] == {
        "records": 2,
        "recalled_records": 2,
        "recall_count_total": 18,
        "successfully_used_records": 1,
        "successful_use_count_total": 2,
        "validated_records": 1,
        "validated_use_count_total": 1,
        "conflicted_records": 2,
        "conflict_count_total": 7,
    }


def test_classification_pending_excludes_a_completely_stamped_record() -> None:
    # The counter must discriminate, not just count rows: a record carrying a
    # complete attributable stamp is not pending a restamp.
    stamped = _record("m1", content_type="decision")
    stamped.facet_posteriors = {"decision": 0.91}
    stamped.classifier_version = "classifier-current"
    stamped.tau_version = "tau-current"
    stamped.facet_confidence = 0.91
    unstamped = _record("m2", content_type="decision")

    report = memory_inventory_report(_FakeStore([stamped, unstamped]), now=NOW)

    assert report["safety"]["classification_pending"] == 1


def test_inventory_workspace_residual_bucket_degrades_cleanly() -> None:
    report = memory_inventory_report(
        _FakeStore(
            [
                _record("m1", content_type="observation", workspace_id=None),
                _record("m2", content_type="trap"),
            ]
        ),
        now=NOW,
    )
    assert report["by_type"] == {"observation": 1, "trap": 1}
    assert report["by_workspace"] == {"(unattributed)": 1, "ws-daecore": 1}
    assert report["storage"] == {"name": None, "bytes": None}


def test_inventory_counts_and_filters_every_multilabel_facet() -> None:
    records = [
        _record("multi", content_types=["procedure", "trap"]),
        _record("single", content_type="trap"),
    ]

    report = memory_inventory_report(_FakeStore(records), now=NOW)
    procedure_rows = filter_memory_records(records, content_type="procedure")

    assert report["by_type"] == {"procedure": 1, "trap": 2}
    assert [row["id"] for row in procedure_rows] == ["multi"]
    assert procedure_rows[0]["content_types"] == ["procedure", "trap"]
    assert procedure_rows[0]["content_type"] == "trap"


def test_retired_annotations_do_not_hide_untested_current_records() -> None:
    current = _record("current")
    retired = _record(
        "retired",
        current=False,
        metadata={
            "annotations": [
                {"class": "confirmed", "content": "historical evidence"}
            ]
        },
    )

    report = memory_inventory_report(
        _FakeStore([current, retired]),
        now=NOW,
    )

    assert report["annotations"]["annotated_records"] == 1
    assert report["annotations"]["unannotated_current"] == 1


def test_workspace_buckets_use_registry_display_names(tmp_path: Path) -> None:
    from daecore.workspace.registry import WorkspaceEntry, register_workspace

    register_workspace(
        WorkspaceEntry(
            workspace_id="ws-daecore",
            display_name="daecore",
            root_path=str(tmp_path / "daecore"),
        )
    )
    records = [
        _record("m1", workspace_id="ws-daecore"),
        _record("m2", workspace_id="ws-unregistered"),
        _record("m3", workspace_id=None),
    ]
    assert memory_inventory_report(_FakeStore(records), now=NOW)["by_workspace"] == {
        "daecore": 1,
        "ws-unregistered": 1,
        "(unattributed)": 1,
    }
    assert {row["id"] for row in filter_memory_records(records, workspace="daecore")} == {
        "m1"
    }
    assert {
        row["id"] for row in filter_memory_records(records, workspace="(unattributed)")
    } == {"m3"}


def test_filters_and_listing_shape_use_current_axes() -> None:
    records = [
        _record("old", content_type="trap", created_at=NOW - timedelta(days=5)),
        _record("newest", content_type="decision", created_at=NOW),
        _record(
            "mid",
            content="x" * 500,
            content_type="trap",
            attention=Attention.CANDIDATE,
            metadata={"scanner_flagged": True},
            created_at=NOW - timedelta(days=2),
        ),
    ]
    trap_rows = filter_memory_records(records, content_type="trap", limit=2)
    assert [row["id"] for row in trap_rows] == ["mid", "old"]
    assert filter_memory_records(records, attention="candidate", flagged=True)[0][
        "id"
    ] == "mid"
    assert len(trap_rows[0]["summary"]) == 160
