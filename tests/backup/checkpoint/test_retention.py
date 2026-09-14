from __future__ import annotations

from datetime import UTC, datetime, timedelta


def test_scratch_janitor_removes_only_stale_marked_directories(tmp_path) -> None:
    import json

    from daecore.backup.checkpoint import reap_stale_checkpoint_scratch

    now = datetime(2026, 8, 14, tzinfo=UTC)
    stale = tmp_path / ".checkpoint-scratch-stale"
    stale.mkdir()
    (stale / ".daecore-checkpoint-scratch.json").write_text(
        json.dumps(
            {
                "kind": "daecore_checkpoint_scratch",
                "created_at": "2026-08-12T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    unowned = tmp_path / ".checkpoint-scratch-unowned"
    unowned.mkdir()

    assert reap_stale_checkpoint_scratch(scratch_root=tmp_path, now=now) == 1
    assert not stale.exists()
    assert unowned.is_dir()


def test_retention_is_hard_five_with_recent_weekly_monthly_overlap() -> None:
    from daecore.backup.checkpoint.contracts import (
        CheckpointInventoryEntry,
        retained_checkpoint_ids,
    )

    now = datetime(2026, 8, 14, tzinfo=UTC)
    entries = tuple(
        CheckpointInventoryEntry(
            checkpoint_id=f"cp-{index}",
            path=None,
            created_at=now - timedelta(days=days),
            manifest_digest=f"{index:064x}",
            source_digest=f"{index + 20:064x}",
            expires_at=None,
        )
        for index, days in enumerate((0, 1, 2, 8, 15, 40, 70))
    )

    kept = retained_checkpoint_ids(entries, now=now)

    assert len(kept) <= 5
    assert {"cp-0", "cp-1", "cp-2"}.issubset(kept)
    assert "cp-3" in kept
    assert "cp-5" in kept


def test_privacy_expiry_overrides_retention_anchor() -> None:
    from daecore.backup.checkpoint.contracts import (
        CheckpointInventoryEntry,
        retained_checkpoint_ids,
    )

    now = datetime(2026, 8, 14, tzinfo=UTC)
    expired = CheckpointInventoryEntry(
        checkpoint_id="cp-expired",
        path=None,
        created_at=now - timedelta(days=40),
        manifest_digest="a" * 64,
        source_digest="b" * 64,
        expires_at=now,
    )
    current = CheckpointInventoryEntry(
        checkpoint_id="cp-current",
        path=None,
        created_at=now,
        manifest_digest="c" * 64,
        source_digest="d" * 64,
        expires_at=None,
    )

    assert retained_checkpoint_ids((expired, current), now=now) == {"cp-current"}


def test_repeated_pruning_preserves_candidates_until_anchors_mature() -> None:
    from daecore.backup.checkpoint.contracts import (
        CheckpointInventoryEntry,
        retained_checkpoint_ids,
    )

    started_at = datetime(2026, 1, 1, tzinfo=UTC)
    inventory: tuple[CheckpointInventoryEntry, ...] = ()
    for index in range(40 * 4 + 1):
        now = started_at + timedelta(hours=6 * index)
        entry = CheckpointInventoryEntry(
            checkpoint_id=f"cp-{index:04d}",
            path=None,
            created_at=now,
            manifest_digest=f"{index:064x}",
            source_digest=f"{index + 1000:064x}",
            expires_at=None,
        )
        candidates = (entry, *inventory)
        kept = retained_checkpoint_ids(candidates, now=now)
        inventory = tuple(item for item in candidates if item.checkpoint_id in kept)

    ages = sorted(now - item.created_at for item in inventory)
    assert len(inventory) == 5
    assert ages[:3] == [timedelta(0), timedelta(hours=6), timedelta(hours=12)]
    assert any(age >= timedelta(days=7) for age in ages)
    assert any(age >= timedelta(days=30) for age in ages)


def test_an_inventory_extension_cannot_rescue_an_excluded_checkpoint() -> None:
    """This property permits safe progress when some directories are unreadable."""
    from itertools import combinations

    from daecore.backup.checkpoint.contracts import (
        CheckpointInventoryEntry,
        retained_checkpoint_ids,
    )

    now = datetime(2026, 9, 14, tzinfo=UTC)
    entries = tuple(CheckpointInventoryEntry(
        checkpoint_id=f'cp-{index}', path=None, created_at=now - timedelta(days=age),
        manifest_digest=f'{index:064x}', source_digest=f'{index + 20:064x}', expires_at=None,
    ) for index, age in enumerate((0, 1, 2, 3, 6, 7, 8, 14, 29, 30, 31, 60)))
    for size in range(1, len(entries)):
        for known in combinations(entries, size):
            excluded = {item.checkpoint_id for item in known} - retained_checkpoint_ids(known, now=now)
            for discovered in entries:
                if discovered not in known:
                    assert not excluded & retained_checkpoint_ids((*known, discovered), now=now)
