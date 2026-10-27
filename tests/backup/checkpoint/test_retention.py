from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest


def test_retention_selects_two_recent_and_weekly_monthly_anchors() -> None:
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
            declared_compatible=True,
        )
        for index, days in enumerate((0, 1, 2, 8, 15, 40, 70))
    )

    kept = retained_checkpoint_ids(entries, now=now)

    assert kept == {'cp-0', 'cp-1', 'cp-2', 'cp-3'}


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
        declared_compatible=True,
    )
    current = CheckpointInventoryEntry(
        checkpoint_id="cp-current",
        path=None,
        created_at=now,
        manifest_digest="c" * 64,
        source_digest="d" * 64,
        expires_at=None,
        declared_compatible=True,
    )

    assert retained_checkpoint_ids((expired, current), now=now) == {"cp-current"}


def test_repeated_pruning_rotates_anchors_across_weeks_and_months() -> None:
    from daecore.backup.checkpoint.contracts import (
        CheckpointInventoryEntry,
        retained_checkpoint_ids,
    )

    started_at = datetime(2026, 1, 1, tzinfo=UTC)
    inventory: tuple[CheckpointInventoryEntry, ...] = ()
    for index in range(120 * 4 + 1):
        now = started_at + timedelta(hours=6 * index)
        entry = CheckpointInventoryEntry(
            checkpoint_id=f"cp-{index:04d}",
            path=None,
            created_at=now,
            manifest_digest=f"{index:064x}",
            source_digest=f"{index + 1000:064x}",
            expires_at=None,
            declared_compatible=True,
        )
        candidates = (entry, *inventory)
        kept = retained_checkpoint_ids(candidates, now=now)
        inventory = tuple(item for item in candidates if item.checkpoint_id in kept)
        day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        starts = (day - timedelta(days=day.weekday()), day.replace(day=1))
        expected = {f'cp-{tick:04d}' for tick in (index, max(0, index - 1))}
        expected.update(f'cp-{int((max(started_at, start) - started_at).total_seconds() // 21600):04d}'
                        for start in starts)
        assert kept == expected
        assert len(inventory) <= 4
    assert {item.created_at for item in inventory} == {
        now, now - timedelta(hours=6), datetime(2026, 4, 27, tzinfo=UTC),
    }


def test_idle_time_alone_does_not_rotate_anchors():
    from daecore.backup.checkpoint.contracts import (
        CheckpointInventoryEntry,
        retained_checkpoint_ids,
    )

    captured = datetime(2026, 1, 31, tzinfo=UTC)
    entries = tuple(CheckpointInventoryEntry(f'cp-{age}', None, captured - timedelta(days=age),
                                             'a' * 64, 'b' * 64, None, True) for age in (0, 1, 3, 30))
    assert retained_checkpoint_ids(entries, now=captured) == {'cp-0', 'cp-1', 'cp-3', 'cp-30'}
    assert retained_checkpoint_ids(entries, now=captured + timedelta(days=40)) == {'cp-0', 'cp-1', 'cp-3', 'cp-30'}


def test_period_boundaries_use_utc_capture_dates():
    from datetime import timezone

    from daecore.backup.checkpoint.contracts import (
        CheckpointInventoryEntry,
        retained_checkpoint_ids,
    )

    times = (
        ('new', datetime(2026, 1, 31, 20, tzinfo=timezone(timedelta(hours=-8)))),
        ('recent', datetime(2026, 1, 31, 3, tzinfo=UTC)),
        ('week', datetime(2026, 1, 26, tzinfo=UTC)),
        ('old-month', datetime(2026, 1, 1, tzinfo=UTC)),
    )
    entries = tuple(CheckpointInventoryEntry(f'cp-{name}', None, at, 'a' * 64, 'b' * 64, None, True)
                    for name, at in times)
    assert retained_checkpoint_ids(entries, now=datetime(2026, 2, 1, 5, tzinfo=UTC)) == {
        'cp-new', 'cp-recent', 'cp-week',
    }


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
        manifest_digest=f'{index:064x}', source_digest=f'{index + 20:064x}', expires_at=None, declared_compatible=True,
    ) for index, age in enumerate((0, 1, 2, 3, 6, 7, 8, 14, 29, 30, 31, 60)))
    for size in range(1, len(entries)):
        for known in combinations(entries, size):
            excluded = {item.checkpoint_id for item in known} - retained_checkpoint_ids(known, now=now)
            for discovered in entries:
                if discovered not in known:
                    assert not excluded & retained_checkpoint_ids((*known, discovered), now=now)


def _entry(name, created_at, *, expires_at=None, restorable=True):
    import hashlib

    from daecore.backup.checkpoint.contracts import CheckpointInventoryEntry

    digest = hashlib.sha256(name.encode()).hexdigest()
    return CheckpointInventoryEntry(name, None, created_at, digest, digest[::-1], expires_at, restorable)


def test_expiring_copies_never_displace_durable_anchors() -> None:
    from daecore.backup.checkpoint.contracts import retained_checkpoint_ids

    now = datetime(2026, 8, 20, tzinfo=UTC)  # a Thursday
    entries = (
        _entry('cp-recent', now), _entry('cp-previous', now - timedelta(hours=6)),
        _entry('cp-expiring-month', datetime(2026, 8, 1, tzinfo=UTC), expires_at=now + timedelta(days=3)),
        _entry('cp-durable-month', datetime(2026, 8, 2, tzinfo=UTC)),
        _entry('cp-expiring-week', datetime(2026, 8, 17, tzinfo=UTC), expires_at=now + timedelta(days=3)),
        _entry('cp-durable-week', datetime(2026, 8, 18, tzinfo=UTC)),
    )
    assert retained_checkpoint_ids(entries, now=now) == {
        'cp-recent', 'cp-previous', 'cp-durable-month', 'cp-durable-week'}


def test_expiring_copies_in_a_new_period_keep_the_durable_anchors() -> None:
    from daecore.backup.checkpoint.contracts import retained_checkpoint_ids

    now = datetime(2026, 6, 1, 12, tzinfo=UTC)  # a Monday: a new week and a new month
    entries = (
        _entry('cp-month', datetime(2026, 5, 2, tzinfo=UTC)),
        _entry('cp-week', datetime(2026, 5, 25, tzinfo=UTC)),
        _entry('cp-sunday', datetime(2026, 5, 31, tzinfo=UTC)),
        _entry('cp-expiring-1', datetime(2026, 6, 1, 1, tzinfo=UTC), expires_at=now + timedelta(days=3)),
        _entry('cp-expiring-2', datetime(2026, 6, 1, 2, tzinfo=UTC), expires_at=now + timedelta(days=3)),
    )
    assert retained_checkpoint_ids(entries, now=now) == {'cp-expiring-1', 'cp-expiring-2', 'cp-week', 'cp-month'}


def test_a_schema_change_keeps_one_unrestorable_copy_for_a_week() -> None:
    from daecore.backup.checkpoint.contracts import UNRESTORABLE_COPY_AGE, retained_checkpoint_ids

    now = datetime(2026, 10, 27, 14, tzinfo=UTC)  # a Tuesday, a day after the conversion
    entries = (
        _entry('cp-recent', now), _entry('cp-previous', now - timedelta(hours=6)),
        _entry('cp-first-converted', datetime(2026, 10, 26, 4, tzinfo=UTC)),
        _entry('cp-last-unconverted', datetime(2026, 10, 26, 1, tzinfo=UTC), restorable=False),
        _entry('cp-old-anchor', datetime(2026, 10, 14, tzinfo=UTC), restorable=False),
    )
    assert retained_checkpoint_ids(entries, now=now) == {
        'cp-recent', 'cp-previous', 'cp-first-converted', 'cp-last-unconverted'}
    week_later = datetime(2026, 10, 26, 1, tzinfo=UTC) + UNRESTORABLE_COPY_AGE
    assert retained_checkpoint_ids(entries, now=week_later) == {'cp-recent', 'cp-previous', 'cp-first-converted'}
    # A copy that is one of the two most recent stays whatever its schema.
    newest = (_entry('cp-unconverted-newest', now, restorable=False), *entries[1:])
    assert 'cp-unconverted-newest' in retained_checkpoint_ids(newest, now=now + timedelta(days=30))


def test_extension_with_expiring_and_unrestorable_copies_rescues_nothing() -> None:
    from itertools import combinations

    from daecore.backup.checkpoint.contracts import retained_checkpoint_ids

    now = datetime(2026, 9, 16, tzinfo=UTC)
    entries = tuple(
        _entry(f'cp-{index}', now - timedelta(days=age), restorable=index % 3 != 1,
               expires_at=now + timedelta(days=2) if index % 4 == 2 else None)
        for index, age in enumerate((0, 1, 2, 3, 5, 6, 8, 9, 15, 31)))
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
    now = datetime(2026, 8, 14, tzinfo=UTC)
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
    selected = [snapshots[index].path for index in (2, 4, 5)] + [managed]
    assert {item.path for item in retained} == set(selected)
    assert all((p / 'manifest.sha256').read_bytes() == before[p] for p in [*selected, explicit.path])
    assert all(not snapshots[index].path.exists() for index in (0, 1, 3))
