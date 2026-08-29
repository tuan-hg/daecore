"""Generated-memory inventory aggregation and filtering."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from daecore.evidence_identity import EvidenceKind, derive
from daecore.memory import MemoryRecord
from daecore.memory.coordinate_runtime import IMPORTED_SOURCE_UID_KEY
from daecore.memory.coordinates import Origin
from daecore.memory.inventory import filter_memory_records, memory_inventory_report
from daecore.memory.lifecycle import TierMode
from daecore.memory.schema import memory_id
from daecore.memory.store import MemoryStore
from tests._helpers.evidence_ids import evt_ref, imp_ref, mem_ref
from tests._helpers.memory_state import set_exact_record_state

NOW = datetime(2026, 7, 14, tzinfo=UTC)
DORMANT_SINCE = NOW - timedelta(days=1)


@pytest.fixture
def store(tmp_path: Path):
    opened = MemoryStore(tmp_path)
    try:
        yield opened
    finally:
        opened.close()


def _record(
    identity_seed: str,
    *,
    content: str = "content",
    tier_mode: TierMode = TierMode.PINNED_LONG,
    content_type: str | None = "trap",
    content_types: list[str] | None = None,
    origin: Origin = Origin.AUTHORED,
    origin_subtype: str | None = "pytest",
    workspace_id: str | None = "ws-daecore",
    dormant_at: datetime | None = None,
    current: bool = True,
    metadata: dict | None = None,
    created_at: datetime = NOW,
) -> MemoryRecord:
    """One record. ``dormant_at`` in the past makes it read dormant at NOW."""
    resolved_content = f"{content} [{identity_seed}]"
    resolved_metadata = dict(metadata or {})
    if origin is Origin.IMPORTED:
        source_uid = f"test-inventory:{identity_seed}"
        resolved_metadata[IMPORTED_SOURCE_UID_KEY] = source_uid
        record_id = derive(EvidenceKind.IMPORTED, source_uid)
    else:
        record_id = memory_id(resolved_content)
    record = MemoryRecord(
        id=record_id,
        content=resolved_content,
        tier_mode=tier_mode,
        content_types=content_types or [content_type or "observation"],
        origin=origin,
        origin_subtype=origin_subtype,
        workspace_id=workspace_id,
        dormant_at=dormant_at,
        metadata=resolved_metadata,
        created_at=created_at,
        updated_at=created_at,
        superseded_by=None if current else mem_ref("replacement"),
        superseded_at=None if current else created_at + timedelta(hours=1),
    )
    return record

def test_inventory_aggregates_current_coordinate_axes(store: MemoryStore) -> None:
    set_exact_record_state(store, [
        _record(
            mem_ref('m1'),
            content_type="trap",
            metadata={"content_budget": {"truncated": True}},
            created_at=NOW - timedelta(days=1),
        ),
        _record(
            imp_ref('m2'),
            content_type="decision",
            tier_mode=TierMode.AUTO,
            origin=Origin.IMPORTED,
            origin_subtype="claude",
            workspace_id="ws-other",
            created_at=NOW - timedelta(days=10),
        ),
        _record(
            mem_ref('m3'),
            content_type="trap",
            origin=Origin.DERIVED,
            origin_subtype="coactivation",
            dormant_at=DORMANT_SINCE,
            current=False,
            created_at=NOW - timedelta(days=2),
        ),
    ])

    report = memory_inventory_report(
        store.list_records(include_inactive=True),
        now=NOW,
        store_path=store.backend.store_path,
    )

    assert report["totals"] == {
        "total_records": 3,
        "current_records": 2,
        "active_records": 1,
    }
    assert report["by_type"] == {"trap": 2, "decision": 1}
    # The imported record is mirrored: it has no Daecore lifecycle at all, so
    # it contributes to neither tier nor attention.
    assert report["by_tier"] == {"long": 2}
    assert report["by_attention"] == {"active": 1, "dormant": 1}
    assert report["by_tier_mode"] == {"pinned_long": 2}
    assert report["by_origin"] == {"authored": 1, "imported": 1, "derived": 1}
    assert report["by_governance"] == {"owned": 2, "mirrored": 1}
    assert report["safety"] == {
        "classification_pending": 3,
        "legacy_content_truncated": 1,
    }
    assert report["temporal"]["created_last_7d"] == 2
    assert report["storage"]["name"] == "store.enc"
    assert report["storage"]["bytes"] > 0


def test_inventory_adds_current_view_without_changing_lifetime_axes() -> None:
    current = _record(mem_ref("current"),
        content_types=["mechanism", "trap"],
        tier_mode=TierMode.AUTO,
        origin=Origin.AUTHORED,
        origin_subtype="pytest",
        workspace_id=None,
        metadata={"content_budget": {"truncated": True}},
        created_at=NOW - timedelta(days=1),
    )
    retired = _record(mem_ref("retired"),
        content_type="decision",
        dormant_at=DORMANT_SINCE,
        current=False,
        created_at=NOW - timedelta(days=10),
    )

    report = memory_inventory_report([current, retired], now=NOW)

    # Existing JSON fields retain their lifetime semantics.
    assert report["by_type"] == {"mechanism": 1, "trap": 1, "decision": 1}
    assert report["by_attention"] == {"active": 1, "dormant": 1}
    assert report["safety"] == {
        "classification_pending": 2,
        "legacy_content_truncated": 1,
    }

    # The additive view is the operational, current-record scope consumed by
    # the human dashboard.
    assert report["current"] == {
        "by_type": {"mechanism": 1, "trap": 1},
        "by_tier": {"short": 1},
        "by_attention": {"active": 1},
        "by_origin": {"authored": 1},
        "by_governance": {"owned": 1},
        "by_workspace": {"(unattributed)": 1},
        "safety": {
            "classification_pending": 1,
            "legacy_content_truncated": 1,
        },
        "temporal": {
            "oldest_created_at": "2026-07-13T00:00:00Z",
            "newest_created_at": "2026-07-13T00:00:00Z",
            "created_last_7d": 1,
        },
    }


def test_lifecycle_block_reports_modes_and_promotion_not_counters() -> None:
    """The successor reports what policy owns a record, not how often it was hit.

    Retrieval frequency was never evidence of usefulness, so the retired
    reinforcement counters have no successor field. What the operator can act
    on is the tier-mode split (which records an operator has pinned) and the
    auto-promotion count (which the policy raised on delivery evidence).
    """
    pinned = _record(mem_ref("pinned"), tier_mode=TierMode.PINNED_LONG)
    auto = _record(mem_ref("auto"), tier_mode=TierMode.AUTO)
    promoted = _record(mem_ref("promoted"), tier_mode=TierMode.AUTO)
    promoted.auto_long_until = NOW + timedelta(days=300)
    retired = _record(mem_ref("retired"), current=False)

    report = memory_inventory_report(
        [pinned, auto, promoted, retired], now=NOW,
    )

    assert "usage" not in report
    # Current-scope only: the retired revision's own pin is history, not a
    # mode anyone can still act on.
    assert report["lifecycle"]["current_by_tier_mode"] == {
        "pinned_long": 1, "auto": 2,
    }
    assert report["lifecycle"]["auto_promoted_long"] == 1
    assert report["lifecycle"]["retired_revisions"] == 1


def test_a_long_pinned_record_is_not_counted_as_held_long_by_delivery() -> None:
    """`auto_promoted_long` counts delivery-earned promotion, not any long tier.

    A pinned-long record can still carry old promotion evidence, but it is held
    long by the explicit choice rather than by delivery and must be excluded.
    """
    pinned_long = _record(mem_ref("pinned-long"), tier_mode=TierMode.PINNED_LONG)
    pinned_long.auto_long_until = NOW + timedelta(days=300)
    earned = _record(mem_ref("earned"), tier_mode=TierMode.AUTO)
    earned.auto_long_until = NOW + timedelta(days=300)

    report = memory_inventory_report(
        [pinned_long, earned], now=NOW,
    )

    assert report["lifecycle"]["auto_promoted_long"] == 1


def test_annotations_block_counts_records_with_additive_context() -> None:
    annotated = _record(mem_ref("annotated"))
    annotated.metadata = {
        "annotations": [{
            "event_id": evt_ref("inventory annotation"),
            "content": "Still useful with this qualification.",
            "evidence_refs": [],
            "runtime": "test",
            "at": "2026-07-14T00:00:00Z",
        }],
    }
    untested = _record(mem_ref("untested"))

    annotations = memory_inventory_report(
        [annotated, untested], now=NOW,
    )["annotations"]

    assert annotations["annotated_records"] == 1
    assert annotations["unannotated_current"] == 1


def test_classification_pending_excludes_a_completely_stamped_record() -> None:
    # The counter must discriminate, not just count rows: a record carrying a
    # complete attributable stamp is not pending a restamp.
    stamped = _record(mem_ref('m1'), content_type="decision")
    stamped.facet_posteriors = {"decision": 0.91}
    stamped.classifier_version = "classifier-current"
    stamped.tau_version = "tau-current"
    stamped.facet_confidence = 0.91
    unstamped = _record(mem_ref('m2'), content_type="decision")

    report = memory_inventory_report([stamped, unstamped], now=NOW)

    assert report["safety"]["classification_pending"] == 1


def test_inventory_workspace_residual_bucket_degrades_cleanly() -> None:
    report = memory_inventory_report(
        [
            _record(mem_ref('m1'), content_type="observation", workspace_id=None),
            _record(mem_ref('m2'), content_type="trap"),
        ],
        now=NOW,
    )
    assert report["by_type"] == {"observation": 1, "trap": 1}
    assert report["by_workspace"] == {"(unattributed)": 1, "ws-daecore": 1}
    assert report["storage"] == {"name": None, "bytes": None}


def test_inventory_counts_and_filters_every_multilabel_facet() -> None:
    records = [
        _record(mem_ref("multi"), content_types=["procedure", "trap"]),
        _record(mem_ref('single'), content_type="trap"),
    ]

    report = memory_inventory_report(records, now=NOW)
    procedure_rows = filter_memory_records(records, content_type="procedure")

    assert report["by_type"] == {"procedure": 1, "trap": 2}
    assert [row["id"] for row in procedure_rows] == [records[0].id]
    assert procedure_rows[0]["content_types"] == ["procedure", "trap"]
    assert procedure_rows[0]["content_type"] == "trap"


def test_retired_annotations_do_not_hide_untested_current_records() -> None:
    current = _record(mem_ref("current"))
    retired = _record(mem_ref("retired"),
        current=False,
        metadata={
            "annotations": [
                {
                    "event_id": evt_ref("retired annotation"),
                    "content": "historical evidence",
                    "evidence_refs": [],
                    "runtime": "test",
                    "at": "2026-07-14T00:00:00Z",
                }
            ]
        },
    )

    report = memory_inventory_report(
        [current, retired],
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
        _record(mem_ref('m1'), workspace_id="ws-daecore"),
        _record(mem_ref('m2'), workspace_id="ws-unregistered"),
        _record(mem_ref('m3'), workspace_id=None),
    ]
    assert memory_inventory_report(records, now=NOW)["by_workspace"] == {
        "daecore": 1,
        "ws-unregistered": 1,
        "(unattributed)": 1,
    }
    assert {row["id"] for row in filter_memory_records(records, workspace="daecore")} == {
        records[0].id
    }
    assert {
        row["id"] for row in filter_memory_records(records, workspace="(unattributed)")
    } == {records[2].id}


def test_duplicate_workspace_names_get_separate_qualified_buckets(tmp_path: Path) -> None:
    from daecore.workspace.identity import qualified_name
    from daecore.workspace.registry import WorkspaceEntry, register_workspace

    entries = (
        WorkspaceEntry("ws-aaaa1111", "same", str(tmp_path / "one")),
        WorkspaceEntry("ws-bbbb2222", "same", str(tmp_path / "two")),
    )
    for entry in entries:
        register_workspace(entry)
    records = [
        _record(mem_ref('m1'), workspace_id=entries[0].workspace_id),
        _record(mem_ref('m2'), workspace_id=entries[1].workspace_id),
    ]

    report = memory_inventory_report(records, now=NOW)
    expected = {
        qualified_name(entry.display_name, entry.workspace_id): 1
        for entry in entries
    }
    assert report["by_workspace"] == expected
    for label in expected:
        assert len(filter_memory_records(records, workspace=label)) == 1


def test_filters_and_listing_shape_use_current_axes() -> None:
    records = [
        _record(mem_ref("old"), content_type="trap", created_at=NOW - timedelta(days=5)),
        _record(mem_ref('newest'), content_type="decision", created_at=NOW),
        _record(
            mem_ref('mid'),
            content="x" * 500,
            content_type="trap",
            dormant_at=DORMANT_SINCE,
            created_at=NOW - timedelta(days=2),
        ),
    ]
    trap_rows = filter_memory_records(records, content_type="trap", limit=2)
    assert [row["id"] for row in trap_rows] == [records[2].id, records[0].id]
    assert filter_memory_records(records, attention="dormant")[0]["id"] == records[2].id
    assert len(trap_rows[0]["summary"]) == 160
