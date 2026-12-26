from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from tests._helpers.checkpoints import seed_governed_state
from tests._helpers.scanner import only_windows_refuses

MASTER_KEY = b"c" * 32


def test_retention_selects_the_newest_the_first_of_the_week_and_an_older_copy() -> None:
    from daecore.backup.checkpoint.contracts import (
        CheckpointInventoryEntry,
        retained_checkpoint_ids,
    )

    now = datetime(2026, 8, 14, tzinfo=UTC)  # a Friday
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

    assert kept == {'cp-0', 'cp-2', 'cp-3'}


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


def test_repeated_pruning_always_leaves_one_copy_from_an_earlier_week() -> None:
    from daecore.backup.checkpoint.contracts import retained_checkpoint_ids

    def week(at):
        return at.replace(hour=0) - timedelta(days=at.weekday())

    started_at = datetime(2026, 1, 5, tzinfo=UTC)  # a Monday
    inventory = ()
    for index in range(26 * 7 * 4):
        now = started_at + timedelta(hours=6 * index)
        candidates = (_entry(f'cp-{index:04d}', now), *inventory)
        kept = retained_checkpoint_ids(candidates, now=now)
        inventory = tuple(item for item in candidates if item.checkpoint_id in kept)
        assert len(inventory) == min(3, index + 1)
        newest, weekly, older = (item.created_at for item in inventory) if index >= 2 else (now,) * 3
        assert newest == now
        if now < started_at + timedelta(days=14, hours=6):
            continue
        # The copy that opens a week becomes its first copy once a newer one exists.
        assert weekly == week(now - timedelta(hours=6))
        assert older == week(older) and timedelta(days=7) <= weekly - older <= timedelta(days=35)
        # Only the first whole week of a month replaces the older copy.
        assert older.day <= 7
    assert now == datetime(2026, 7, 5, 18, tzinfo=UTC)
    assert {item.created_at for item in inventory} == {
        now, datetime(2026, 6, 29, tzinfo=UTC), datetime(2026, 6, 1, tzinfo=UTC)}


def test_a_copy_that_opens_a_week_and_a_month_keeps_the_older_ones() -> None:
    from daecore.backup.checkpoint.contracts import retained_checkpoint_ids

    monday = datetime(2026, 6, 1, 1, tzinfo=UTC)
    kept = (_entry('cp-sunday', datetime(2026, 5, 31, tzinfo=UTC)),
            _entry('cp-week', datetime(2026, 5, 25, tzinfo=UTC)), _entry('cp-older', datetime(2026, 5, 4, tzinfo=UTC)))
    for hour, expected in ((0, {'cp-0', 'cp-week', 'cp-older'}), (6, {'cp-6', 'cp-0', 'cp-older'}),
                           (12, {'cp-12', 'cp-0', 'cp-older'})):
        now = monday + timedelta(hours=hour)
        candidates = (_entry(f'cp-{hour}', now), *kept)
        assert retained_checkpoint_ids(candidates, now=now) == expected
        kept = tuple(item for item in candidates if item.checkpoint_id in expected)


def test_recent_copies_fill_the_places_no_older_copy_can_take() -> None:
    from daecore.backup.checkpoint.contracts import retained_checkpoint_ids

    now = datetime(2026, 6, 4, tzinfo=UTC)  # a Thursday, in a home's first week
    entries = tuple(_entry(f'cp-{age}', now - timedelta(hours=age)) for age in (0, 6, 12, 18, 24))
    assert retained_checkpoint_ids(entries, now=now) == {'cp-0', 'cp-6', 'cp-24'}


def test_idle_time_alone_removes_no_copy():
    from daecore.backup.checkpoint.contracts import (
        CheckpointInventoryEntry,
        retained_checkpoint_ids,
    )

    captured = datetime(2026, 1, 31, tzinfo=UTC)
    entries = tuple(CheckpointInventoryEntry(f'cp-{age}', None, captured - timedelta(days=age),
                                             'a' * 64, 'b' * 64, None, True) for age in (0, 1, 3, 30))
    assert retained_checkpoint_ids(entries, now=captured) == {'cp-0', 'cp-3', 'cp-30'}
    assert retained_checkpoint_ids(entries, now=captured + timedelta(days=40)) == {'cp-0', 'cp-3', 'cp-30'}


def test_period_boundaries_use_utc_capture_dates():
    from datetime import timezone

    from daecore.backup.checkpoint.contracts import (
        CheckpointInventoryEntry,
        retained_checkpoint_ids,
    )

    pacific = timezone(timedelta(hours=-8))
    times = (
        ('new', datetime(2026, 2, 2, 12, tzinfo=UTC)),
        ('recent', datetime(2026, 2, 2, 6, tzinfo=UTC)),
        ('week', datetime(2026, 2, 1, 16, tzinfo=pacific)),  # Monday in UTC, Sunday where it was taken
        ('sunday', datetime(2026, 2, 1, 15, 59, tzinfo=pacific)),
        ('older', datetime(2026, 1, 25, 16, tzinfo=pacific)),
    )
    entries = tuple(CheckpointInventoryEntry(f'cp-{name}', None, at, 'a' * 64, 'b' * 64, None, True)
                    for name, at in times)
    assert retained_checkpoint_ids(entries, now=datetime(2026, 2, 2, 13, tzinfo=UTC)) == {
        'cp-new', 'cp-week', 'cp-older',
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


def _entry(name, created_at, *, expires_at=None, restorable=True, pre_import=False):
    import hashlib

    from daecore.backup.checkpoint.contracts import CheckpointInventoryEntry

    digest = hashlib.sha256(name.encode()).hexdigest()
    return CheckpointInventoryEntry(name, None, created_at, digest, digest[::-1], expires_at, restorable, pre_import)


def test_expiring_copies_never_take_a_durable_place() -> None:
    from daecore.backup.checkpoint.contracts import retained_checkpoint_ids

    now = datetime(2026, 8, 20, tzinfo=UTC)  # a Thursday
    entries = (
        _entry('cp-recent', now), _entry('cp-previous', now - timedelta(hours=6)),
        _entry('cp-expiring-older', datetime(2026, 8, 3, tzinfo=UTC), expires_at=now + timedelta(days=3)),
        _entry('cp-durable-older', datetime(2026, 8, 4, tzinfo=UTC)),
        _entry('cp-expiring-week', datetime(2026, 8, 17, tzinfo=UTC), expires_at=now + timedelta(days=3)),
        _entry('cp-durable-week', datetime(2026, 8, 18, tzinfo=UTC)),
    )
    assert retained_checkpoint_ids(entries, now=now) == {
        'cp-recent', 'cp-durable-older', 'cp-durable-week'}


def test_expiring_copies_in_a_new_week_keep_the_durable_copies() -> None:
    from daecore.backup.checkpoint.contracts import retained_checkpoint_ids

    now = datetime(2026, 6, 1, 12, tzinfo=UTC)  # a Monday: a new week and a new month
    entries = (
        _entry('cp-older', datetime(2026, 5, 4, tzinfo=UTC)),
        _entry('cp-week', datetime(2026, 5, 25, tzinfo=UTC)),
        _entry('cp-sunday', datetime(2026, 5, 31, tzinfo=UTC)),
        _entry('cp-expiring-1', datetime(2026, 6, 1, 1, tzinfo=UTC), expires_at=now + timedelta(days=3)),
        _entry('cp-expiring-2', datetime(2026, 6, 1, 2, tzinfo=UTC), expires_at=now + timedelta(days=3)),
    )
    assert retained_checkpoint_ids(entries, now=now) == {'cp-expiring-2', 'cp-week', 'cp-older'}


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
    # The newest copy stays whatever its schema.
    newest = (_entry('cp-unconverted-newest', now, restorable=False), *entries[1:])
    assert 'cp-unconverted-newest' in retained_checkpoint_ids(newest, now=now + timedelta(days=30))


def test_the_copy_made_before_the_newest_import_stays_for_a_week() -> None:
    from daecore.backup.checkpoint.contracts import IMPORT_UNDO_AGE, retained_checkpoint_ids

    imported = datetime(2026, 12, 16, 15, tzinfo=UTC)  # a Wednesday, so it opens neither a week nor a month
    older = (_entry('cp-week', datetime(2026, 12, 14, tzinfo=UTC)), _entry('cp-month', datetime(2026, 11, 2, tzinfo=UTC)))
    earlier = _entry('cp-earlier-import', imported - timedelta(hours=1), pre_import=True)
    backup = _entry('cp-import', imported, pre_import=True)
    for later in (timedelta(hours=6), timedelta(days=4), IMPORT_UNDO_AGE - timedelta(seconds=1)):
        now = imported + later
        kept = retained_checkpoint_ids((*older, earlier, backup, _entry('cp-new', now)), now=now)
        assert 'cp-import' in kept and 'cp-earlier-import' not in kept and len(kept) == 4
    now = imported + IMPORT_UNDO_AGE
    assert 'cp-import' not in retained_checkpoint_ids((*older, backup, _entry('cp-new', now)), now=now)


@pytest.mark.usefixtures('canonical_store_authority')
def test_a_later_backup_keeps_the_imports_own_copy(tmp_path):
    from daecore.backup.checkpoint.contracts import IMPORT_UNDO_AGE, CheckpointTrigger
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.backup.checkpoint.manifest import load_manifest

    home, now = tmp_path / 'home', [datetime(2026, 12, 16, tzinfo=UTC)]
    seed_governed_state(home)
    engine = CanonicalCheckpointEngine(home, MASTER_KEY, clock=lambda: now[0])

    def capture(trigger=CheckpointTrigger.PRE_MUTATION, after=timedelta(hours=1)):
        now[0] += after
        return engine.ensure_pre_mutation(trigger=trigger).path

    capture()
    before_import, before_update = capture(CheckpointTrigger.PRE_IMPORT), capture()
    for _ in range(3):
        capture()
    assert load_manifest(before_import)[0]['trigger'] == 'pre-import' and before_import.name.endswith('-i')
    assert before_import.is_dir() and not before_update.exists()
    assert before_import.name in {entry.checkpoint_id for entry in engine.managed_inventory()}
    capture(after=IMPORT_UNDO_AGE)
    assert not before_import.exists()


def test_extension_with_expiring_and_unrestorable_copies_rescues_nothing() -> None:
    from itertools import combinations

    from daecore.backup.checkpoint.contracts import retained_checkpoint_ids

    now = datetime(2026, 9, 16, tzinfo=UTC)
    entries = tuple(
        _entry(f'cp-{index}', now - timedelta(days=age), restorable=index % 3 != 1, pre_import=index % 3 == 2,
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
    selected = [snapshots[index].path for index in (2, 5)] + [managed]
    assert {item.path for item in retained} == set(selected)
    assert all((p / 'manifest.sha256').read_bytes() == before[p] for p in [*selected, explicit.path])
    assert all(not snapshots[index].path.exists() for index in (0, 1, 3, 4))


@only_windows_refuses
def test_a_program_that_reads_the_old_copies_only_delays_their_removal(tmp_path, scanner):
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.security.key_material import resolve_master
    from tests._helpers.checkpoints import aged_managed_checkpoint

    home, now = tmp_path / 'home', datetime(2026, 8, 14, tzinfo=UTC)
    copies = [aged_managed_checkpoint(home, now - timedelta(days=age)) for age in (70, 40, 8, 1)]
    for copy in copies:
        scanner.open(copy / 'manifest.json')
    results = CanonicalCheckpointEngine(home, resolve_master(home=home).key)._prune_managed(now=now)
    assert {row.status for row in results} == {'removed'} and scanner.waited > 0
    assert sum(copy.exists() for copy in copies) == len(copies) - len(results)
