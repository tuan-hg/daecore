from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest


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


@pytest.mark.usefixtures('artifact_prune_authority')
@pytest.mark.parametrize('evidence', ['active', 'unreadable', 'orphan'])
def test_automatic_snapshots_share_retention_only_after_update_recovery_releases_them(tmp_path, evidence):
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.backup.checkpoint.verify import checkpoint_access
    from daecore.security.key_material import resolve_master
    from tests._helpers.checkpoints import aged_managed_checkpoint

    home = tmp_path / 'home'
    now = datetime.now(UTC)
    # A real pre-mutation producer must keep its earlier snapshots while the
    # update handoff exists, even before its checkpoint reference is sealed.
    home.mkdir()
    active = home / 'runtime-update.json'
    active.write_text('{"schema":1}' if evidence == 'active' else '{')
    snapshots = []
    for age in (70, 40, 8, 2, 1, 0):
        engine = CanonicalCheckpointEngine(home, resolve_master(home=home).key, clock=lambda age=age: now - timedelta(days=age))
        snapshots.append(engine.ensure_pre_mutation())
    managed = aged_managed_checkpoint(home, now - timedelta(days=3))
    explicit = engine.create_explicit(engine.managed_root / 'explicit-backup')
    before = {p: (p / 'manifest.sha256').read_bytes() for p in [*(s.path for s in snapshots), managed, explicit.path]}
    if evidence == 'orphan':
        active.unlink()
        orphan = home / 'recovery' / 'updates' / ('a' * 32)
        orphan.mkdir(parents=True)
        (orphan / 'state.json').write_text('{')
    assert engine._prune_managed(now=now)
    assert all((p / 'manifest.sha256').read_bytes() == body for p, body in before.items())
    if evidence == 'orphan':
        (orphan / 'state.json').unlink()
        orphan.rmdir()
    else:
        active.unlink()
    # A restore reader still protects an otherwise expired ring member.
    with checkpoint_access(snapshots[0].path):
        result = engine._prune_managed(now=now)
        assert any(row.status == 'deferred' for row in result)
        assert snapshots[0].path.is_dir()
    engine._prune_managed(now=now)
    retained = engine.managed_inventory()
    assert {item.path for item in retained} == {s.path for s in snapshots[1:]}
    assert all((p / 'manifest.sha256').read_bytes() == before[p] for p in [*(s.path for s in snapshots[1:]), explicit.path])
    assert not managed.exists() and not snapshots[0].path.exists()
