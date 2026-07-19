"""Tests for the artifact janitor (daecore.storage.janitor).

Covers: family retention (keep-3/30d) for reclassify and content-rekey
backups, pre-forget snapshot expiry (manifest-driven and mtime-fallback),
quarantine-body orphan detection, crash-orphan pid-liveness gating, legacy
no-producer artifacts, the hard-exclusion safety net, plan/execute purity,
and execute_prune's partial-failure + audit-trail behavior.
"""
from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from daecore.storage import janitor
from daecore.time_utils import format_time

pytestmark = pytest.mark.usefixtures('artifact_prune_authority')

# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _write(path: Path, content: str = 'data') -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding='utf-8')
    return path


def _age_mtime(path: Path, now: float, age_days: float) -> None:
    target = now - age_days * janitor.SECONDS_PER_DAY
    os.utime(path, (target, target))


def _reclassify_stamp(now: float, age_days: float) -> str:
    dt = datetime.fromtimestamp(now - age_days * janitor.SECONDS_PER_DAY, tz=UTC)
    return dt.strftime('%Y%m%dT%H%M%SZ')


# ---------------------------------------------------------------------------
# Family retention: reclassify-* backups
# ---------------------------------------------------------------------------


def test_reclassify_family_keeps_newest_and_prunes_by_age(tmp_path):
    now = 1_800_000_000.0
    backups = tmp_path / 'backups'
    # 5 sets, newest-first ages: 1d, 10d, 40d, 50d, 60d.
    ages = [1, 10, 40, 50, 60]
    dirs = []
    for age in ages:
        d = backups / f'reclassify-{_reclassify_stamp(now, age)}'
        _write(d / f'pre-migration.{int(now)}.records.jsonl', 'r' * 20)
        dirs.append(d)

    actions = janitor.plan_prune(tmp_path, now=now)
    pruned_paths = {a.path for a in actions}

    assert dirs[0] not in pruned_paths, 'newest set must always survive'
    assert dirs[1] not in pruned_paths, '2nd newest at 10d must survive (<=30d)'
    assert dirs[2] in pruned_paths, '3rd newest at 40d must be pruned (>30d)'
    assert dirs[3] in pruned_paths, '4th newest always pruned'
    assert dirs[4] in pruned_paths, '5th newest always pruned'

    kinds = {a.kind for a in actions if a.path in {dirs[2], dirs[3], dirs[4]}}
    assert kinds == {'reclassify_backup'}
    for a in actions:
        if a.path == dirs[2]:
            assert a.bytes == 20


def test_reclassify_family_all_within_three_survives(tmp_path):
    now = 1_800_000_000.0
    backups = tmp_path / 'backups'
    for age in (1, 5, 10):
        d = backups / f'reclassify-{_reclassify_stamp(now, age)}'
        _write(d / f'pre-migration.{int(now)}.records.jsonl')

    actions = janitor.plan_prune(tmp_path, now=now)
    assert actions == []


# ---------------------------------------------------------------------------
# Family retention: content-rekey (grouped by embedded epoch)
# ---------------------------------------------------------------------------


def test_content_rekey_family_groups_by_epoch_and_prunes_by_age(tmp_path):
    now = 1_800_000_000.0
    ck_dir = tmp_path / 'projects' / 'proj1' / 'backups' / 'content-rekey'
    ages = [1, 10, 40, 50]
    epoch_groups = []
    for age in ages:
        epoch = int(now - age * janitor.SECONDS_PER_DAY)
        files = [
            _write(ck_dir / f'pre-migration.{epoch}.records.jsonl'),
            _write(ck_dir / f'pre-migration.{epoch}.events.jsonl'),
        ]
        epoch_groups.append(files)
    # A stray file that doesn't match the pre-migration.<epoch>. pattern must
    # never be touched by this policy.
    stray = _write(ck_dir / 'README.txt')

    actions = janitor.plan_prune(tmp_path, now=now)
    pruned_paths = {a.path for a in actions}

    assert epoch_groups[0][0] not in pruned_paths
    assert epoch_groups[0][1] not in pruned_paths
    assert epoch_groups[1][0] not in pruned_paths  # 10d, 2nd newest, <=30d
    assert epoch_groups[2][0] in pruned_paths  # 40d, 3rd newest, >30d
    assert epoch_groups[2][1] in pruned_paths
    assert epoch_groups[3][0] in pruned_paths  # 4th newest, always pruned
    assert stray not in pruned_paths

    for a in actions:
        assert a.kind == 'content_rekey_backup'


# ---------------------------------------------------------------------------
# Pre-forget snapshot expiry
# ---------------------------------------------------------------------------


def test_pre_forget_snapshot_kept_inside_recovery_window(tmp_path):
    now = 1_800_000_000.0
    qdir = tmp_path / 'projects' / 'proj1' / 'quarantine'
    snap = qdir / 'pre-forget-20260101T000000Z-abc123'
    future_expiry = format_time(datetime.fromtimestamp(now + 10 * janitor.SECONDS_PER_DAY, tz=UTC))
    _write(snap / 'manifest.json', json.dumps({'expires_at': future_expiry}))
    _write(snap / 'memory' / 'records.jsonl', 'r')

    actions = janitor.plan_prune(tmp_path, now=now)
    assert snap not in {a.path for a in actions}


def test_pre_forget_snapshot_pruned_outside_recovery_window(tmp_path):
    now = 1_800_000_000.0
    qdir = tmp_path / 'projects' / 'proj1' / 'quarantine'
    snap = qdir / 'pre-forget-20200101T000000Z-def456'
    past_expiry = format_time(datetime.fromtimestamp(now - 10 * janitor.SECONDS_PER_DAY, tz=UTC))
    _write(snap / 'manifest.json', json.dumps({'expires_at': past_expiry}))
    _write(snap / 'memory' / 'records.jsonl', 'r')

    actions = janitor.plan_prune(tmp_path, now=now)
    matches = [a for a in actions if a.path == snap]
    assert len(matches) == 1
    assert matches[0].kind == 'pre_forget_snapshot'
    assert 'recovery window ended' in matches[0].reason


def test_pre_forget_snapshot_fallback_uses_mtime_and_env_recovery_days(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_FORGET_RECOVERY_DAYS', '10')
    now = 1_800_000_000.0
    qdir = tmp_path / 'projects' / 'proj1' / 'quarantine'

    within = qdir / 'pre-forget-20260101T000000Z-within'
    _write(within / 'memory' / 'records.jsonl', 'r')
    _age_mtime(within, now, age_days=5)  # inside a 10d fallback window

    outside = qdir / 'pre-forget-20200101T000000Z-outside'
    _write(outside / 'memory' / 'records.jsonl', 'r')
    _age_mtime(outside, now, age_days=15)  # past a 10d fallback window

    actions = janitor.plan_prune(tmp_path, now=now)
    pruned_paths = {a.path for a in actions}
    assert within not in pruned_paths
    assert outside in pruned_paths


# ---------------------------------------------------------------------------
# Quarantine body orphan detection
# ---------------------------------------------------------------------------


def test_quarantine_body_referenced_by_live_tombstone_is_kept(tmp_path):
    now = 1_800_000_000.0
    qdir = tmp_path / 'quarantine'
    live_hash = 'a' * 64
    future = datetime.fromtimestamp(now + 3600, tz=UTC).isoformat()
    tombstones = [{'source_path': None, 'content_hash': live_hash,
                   'quarantined_at': 'x', 'expires_at': future}]
    _write(qdir / 'tombstones.jsonl', '\n'.join(json.dumps(r) for r in tombstones) + '\n')
    body = _write(qdir / f'{live_hash}.md', 'quarantined content')
    _age_mtime(body, now, age_days=30)  # old, but still referenced

    actions = janitor.plan_prune(tmp_path, now=now)
    assert body not in {a.path for a in actions}


def test_quarantine_body_orphaned_past_grace_is_pruned(tmp_path):
    now = 1_800_000_000.0
    qdir = tmp_path / 'quarantine'
    _write(qdir / 'tombstones.jsonl', '')  # no live entries at all
    orphan = _write(qdir / f'{"b" * 64}.md', 'orphan content')
    _age_mtime(orphan, now, age_days=8)  # past the 7d grace

    actions = janitor.plan_prune(tmp_path, now=now)
    matches = [a for a in actions if a.path == orphan]
    assert len(matches) == 1
    assert matches[0].kind == 'quarantine_body'
    assert matches[0].bytes == len('orphan content')


def test_quarantine_body_orphaned_within_grace_is_kept(tmp_path):
    now = 1_800_000_000.0
    qdir = tmp_path / 'quarantine'
    orphan = _write(qdir / f'{"c" * 64}.md', 'orphan content')
    _age_mtime(orphan, now, age_days=2)  # within the 7d grace, no tombstones file at all

    actions = janitor.plan_prune(tmp_path, now=now)
    assert orphan not in {a.path for a in actions}


def test_quarantine_body_and_pre_forget_snapshot_coexist_in_one_dir(tmp_path):
    """The global scanner quarantine dir and a project's pre-forget quarantine
    dir can be the SAME physical directory (default single-project memory
    root) -- both policies must run against it without interfering."""
    now = 1_800_000_000.0
    qdir = tmp_path / 'quarantine'
    orphan = _write(qdir / f'{"d" * 64}.md', 'orphan')
    _age_mtime(orphan, now, age_days=8)

    snap = qdir / 'pre-forget-20200101T000000Z-shared'
    past_expiry = format_time(datetime.fromtimestamp(now - 10 * janitor.SECONDS_PER_DAY, tz=UTC))
    _write(snap / 'manifest.json', json.dumps({'expires_at': past_expiry}))

    actions = janitor.plan_prune(tmp_path, now=now)
    pruned_paths = {a.path for a in actions}
    assert orphan in pruned_paths
    assert snap in pruned_paths


# ---------------------------------------------------------------------------
# Crash orphans
# ---------------------------------------------------------------------------


def test_crash_orphan_dir_alive_pid_is_never_pruned(tmp_path):
    now = 1_800_000_000.0
    live_pid = os.getpid()
    staging = tmp_path / f'.mystore.tmp.{live_pid}.0'
    _write(staging / 'partial-content.jsonl', 'x')
    _age_mtime(staging, now, age_days=2)  # older than the 1d dead-pid threshold

    actions = janitor.plan_prune(tmp_path, now=now)
    assert staging not in {a.path for a in actions}


def test_crash_orphan_dir_dead_pid_pruned_after_one_day(tmp_path, monkeypatch):
    monkeypatch.setattr(janitor, '_pid_alive', lambda pid: False)
    now = 1_800_000_000.0

    old_dead = tmp_path / '.mystore.rollback.999999.0'
    _write(old_dead / 'x.txt', 'x')
    _age_mtime(old_dead, now, age_days=2)

    fresh_dead = tmp_path / '.otherstore.rollback.999998.0'
    _write(fresh_dead / 'x.txt', 'x')
    _age_mtime(fresh_dead, now, age_days=0.1)

    actions = janitor.plan_prune(tmp_path, now=now)
    pruned_paths = {a.path for a in actions}
    assert old_dead in pruned_paths
    assert fresh_dead not in pruned_paths, 'dead pid but under the 1d threshold must survive'
    assert all(a.kind == 'crash_orphan' for a in actions if a.path == old_dead)


def test_crash_orphan_file_tmp_shape_dead_pid_pruned(tmp_path, monkeypatch):
    monkeypatch.setattr(janitor, '_pid_alive', lambda pid: False)
    now = 1_800_000_000.0

    three_part = _write(tmp_path / '.records.jsonl.999999.deadbeef01.tmp', 'x')
    _age_mtime(three_part, now, age_days=2)

    two_part = _write(tmp_path / '.store.enc.999999.tmp', 'x')
    _age_mtime(two_part, now, age_days=2)

    actions = janitor.plan_prune(tmp_path, now=now)
    pruned_paths = {a.path for a in actions}
    assert three_part in pruned_paths
    assert two_part in pruned_paths


def test_crash_orphan_partial_file_no_pid_uses_seven_day_threshold(tmp_path):
    now = 1_800_000_000.0

    old_partial = _write(tmp_path / 'store.enc.partial', 'x')
    _age_mtime(old_partial, now, age_days=8)

    fresh_partial = _write(tmp_path / 'other.enc.partial-wal', 'x')
    _age_mtime(fresh_partial, now, age_days=2)

    actions = janitor.plan_prune(tmp_path, now=now)
    pruned_paths = {a.path for a in actions}
    assert old_partial in pruned_paths
    assert fresh_partial not in pruned_paths
    match = next(a for a in actions if a.path == old_partial)
    assert 'no pid parsed' in match.reason


# ---------------------------------------------------------------------------
# Rejected resumable index candidates
# ---------------------------------------------------------------------------


def _quarantine_stamp(now: float, age_days: float) -> int:
    return int((now - age_days * janitor.SECONDS_PER_DAY) * 1_000_000_000)


def test_quarantined_generation_keeps_newest_complete_set(tmp_path):
    now = 1_800_000_000.0
    older = _quarantine_stamp(now, 10)
    newest = _quarantine_stamp(now, 9)
    old_base = tmp_path / f'index.db.gen-0008.quarantined-{older}'
    old_wal = _write(Path(str(old_base) + '-wal'), 'wal')
    old_shm = _write(Path(str(old_base) + '-shm'), 'shm')
    _write(old_base, 'db')
    newest_base = _write(
        tmp_path / f'index.db.gen-0009.quarantined-{newest}',
        'newest',
    )

    actions = janitor.plan_prune(tmp_path, now=now)
    quarantined = [
        action for action in actions if action.kind == 'quarantined_generation'
    ]

    assert [action.path for action in quarantined] == [old_wal, old_shm, old_base]
    assert newest_base not in {action.path for action in actions}


def test_newest_quarantined_generation_expires_after_diagnostic_window(tmp_path):
    now = 1_800_000_000.0
    stamp = _quarantine_stamp(now, 31)
    base = _write(
        tmp_path / f'index.db.gen-0009.quarantined-{stamp}',
        'newest',
    )
    wal = _write(Path(str(base) + '-wal'), 'wal')

    actions = janitor.plan_prune(tmp_path, now=now)

    quarantined = [
        action for action in actions if action.kind == 'quarantined_generation'
    ]
    assert [action.path for action in quarantined] == [wal, base]
    assert all('30d retention' in action.reason for action in quarantined)


def test_quarantined_generation_observes_grace_period(tmp_path):
    now = 1_800_000_000.0
    older = _quarantine_stamp(now, 2)
    newest = _quarantine_stamp(now, 1)
    old_base = _write(
        tmp_path / f'index.db.gen-0008.quarantined-{older}',
        'old',
    )
    _write(tmp_path / f'index.db.gen-0009.quarantined-{newest}', 'new')

    actions = janitor.plan_prune(tmp_path, now=now)

    assert old_base not in {action.path for action in actions}


def test_orphaned_quarantine_sidecars_expire_without_complete_set(tmp_path):
    now = 1_800_000_000.0
    stamp = _quarantine_stamp(now, 10)
    orphan_wal = _write(
        tmp_path / f'index.db.gen-0008.quarantined-{stamp}-wal',
        'wal',
    )

    actions = janitor.plan_prune(tmp_path, now=now)

    action = next(item for item in actions if item.path == orphan_wal)
    assert action.kind == 'quarantined_generation'
    assert 'orphaned' in action.reason


# ---------------------------------------------------------------------------
# Legacy no-producer artifacts
# ---------------------------------------------------------------------------


def test_legacy_backfill_bak_pruned_after_30_days(tmp_path):
    now = 1_800_000_000.0
    old = _write(tmp_path / 'store.enc.pre-epistemic-backfill-1700000000.bak', 'x')
    _age_mtime(old, now, age_days=31)
    fresh = _write(tmp_path / 'store.enc.pre-epistemic-backfill-1800000000.bak', 'x')
    _age_mtime(fresh, now, age_days=5)

    actions = janitor.plan_prune(tmp_path, now=now)
    pruned_paths = {a.path for a in actions}
    assert old in pruned_paths
    assert fresh not in pruned_paths
    assert next(a for a in actions if a.path == old).kind == 'legacy_artifact'


def test_legacy_bak512_under_models_staged_pruned_after_30_days(tmp_path):
    now = 1_800_000_000.0
    stray = _write(tmp_path / 'models' / 'staged' / 'bundle-x' / 'leftover.bak512', 'x')
    _age_mtime(stray, now, age_days=31)
    bundle_payload = _write(tmp_path / 'models' / 'staged' / 'bundle-x' / 'model.onnx', 'binary')
    _age_mtime(bundle_payload, now, age_days=400)  # ancient but must survive regardless

    actions = janitor.plan_prune(tmp_path, now=now)
    pruned_paths = {a.path for a in actions}
    assert stray in pruned_paths
    assert bundle_payload not in pruned_paths, 'staged bundle payload is never a target'


# ---------------------------------------------------------------------------
# Hard exclusions
# ---------------------------------------------------------------------------


def test_hard_exclusions_survive_a_full_sweep_even_when_old(tmp_path):
    now = 1_800_000_000.0
    protected_names = [
        'queries.jsonl',
        'archon.jsonl',
        'forget_operations.jsonl',
        'adoption-ledger.jsonl',
        'store.enc',
        'store.enc-wal',
        'store.enc-shm',
        '.store.lock',
        'daemon.pid',
        'daemon.lock',
        'update.lock',
        'spawn.lock',
        'config.toml',
        'scheduler_state.json',
        'index.db',
        'reindex_events.jsonl',
        'reindex_events.jsonl.1',
        'daemon_events.jsonl',
        'mcp_events.jsonl',
        'prune_audit.jsonl',
    ]
    protected_paths = []
    for name in protected_names:
        p = _write(tmp_path / name, 'x' * 5)
        _age_mtime(p, now, age_days=400)
        protected_paths.append(p)

    # Also protect the tombstone ledger sitting inside a quarantine dir
    # (defense-in-depth; the quarantine_body policy would never touch a
    # non-.md file anyway, but the exclusion applies at the choke point too).
    tombstones = _write(tmp_path / 'quarantine' / 'tombstones.jsonl', '')
    _age_mtime(tombstones, now, age_days=400)
    protected_paths.append(tombstones)

    actions = janitor.plan_prune(tmp_path, now=now)
    pruned_paths = {a.path for a in actions}
    for p in protected_paths:
        assert p not in pruned_paths, f'{p} must never be planned for deletion'


def test_is_hard_excluded_direct_assertions(tmp_path):
    """Direct unit coverage of the choke-point predicate itself."""
    assert janitor._is_hard_excluded(tmp_path / 'queries.jsonl')
    assert not janitor._is_hard_excluded(tmp_path / 'write_queue.wal.deadletter')
    assert janitor._is_hard_excluded(tmp_path / 'reindex_events.jsonl.2')
    assert janitor._is_hard_excluded(tmp_path / 'models' / 'staged' / 'bundle' / 'model.onnx')
    assert not janitor._is_hard_excluded(
        tmp_path / 'models' / 'staged' / 'bundle' / 'leftover.bak512'
    )
    assert not janitor._is_hard_excluded(tmp_path / 'backups' / 'reclassify-20200101T000000Z')
    assert not janitor._is_hard_excluded(
        tmp_path / 'index.db.gen-0008.quarantined-1700000000000000000'
    )


# ---------------------------------------------------------------------------
# plan_prune purity
# ---------------------------------------------------------------------------


def test_plan_prune_never_deletes_anything(tmp_path):
    now = 1_800_000_000.0
    old = _write(tmp_path / 'store.enc.pre-epistemic-backfill-1700000000.bak', 'x')
    _age_mtime(old, now, age_days=60)
    orphan = _write(tmp_path / 'quarantine' / f'{"e" * 64}.md', 'orphan')
    _age_mtime(orphan, now, age_days=30)

    before = sorted(str(p) for p in tmp_path.rglob('*') if p.is_file())
    actions = janitor.plan_prune(tmp_path, now=now)
    after = sorted(str(p) for p in tmp_path.rglob('*') if p.is_file())

    assert len(actions) >= 2
    assert before == after, 'plan_prune must never mutate the filesystem'


# ---------------------------------------------------------------------------
# execute_prune
# ---------------------------------------------------------------------------


def test_execute_prune_reports_counts_and_reclaims_bytes(tmp_path):
    now = 1_800_000_000.0
    file_a = _write(tmp_path / 'store.enc.pre-epistemic-backfill-1.bak', 'x' * 10)
    _age_mtime(file_a, now, age_days=60)
    file_b = _write(tmp_path / 'store.enc.pre-epistemic-backfill-2.bak', 'y' * 7)
    _age_mtime(file_b, now, age_days=60)

    actions = janitor.plan_prune(tmp_path, now=now)
    action_paths = {act.path for act in actions}
    assert file_a in action_paths and file_b in action_paths

    report = janitor.execute_prune(actions, audit_path=tmp_path / 'audit' / 'prune_audit.jsonl')
    assert report == {'deleted': 2, 'skipped': 0, 'bytes_reclaimed': 17}
    assert not file_a.exists()
    assert not file_b.exists()


def test_execute_prune_skips_on_permission_error_and_continues(tmp_path, monkeypatch):
    now = 1_800_000_000.0
    locked = _write(tmp_path / 'store.enc.pre-epistemic-backfill-locked.bak', 'x' * 4)
    _age_mtime(locked, now, age_days=60)
    normal = _write(tmp_path / 'store.enc.pre-epistemic-backfill-normal.bak', 'y' * 4)
    _age_mtime(normal, now, age_days=60)

    actions = janitor.plan_prune(tmp_path, now=now)
    assert {act.path for act in actions} == {locked, normal}

    original_unlink = Path.unlink

    def _fake_unlink(self, *args, **kwargs):
        if self == locked:
            raise PermissionError('locked by another process')
        return original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'unlink', _fake_unlink)

    audit_path = tmp_path / 'prune_audit.jsonl'
    report = janitor.execute_prune(actions, audit_path=audit_path)

    assert report == {'deleted': 1, 'skipped': 1, 'bytes_reclaimed': 4}
    assert locked.exists(), 'a failed delete must leave the path untouched for retry'
    assert not normal.exists()

    lines = [json.loads(line) for line in audit_path.read_text(encoding='utf-8').splitlines()]
    assert len(lines) == 1
    assert lines[0]['path'] == str(normal)


def test_execute_prune_skips_directory_on_rmtree_error(tmp_path, monkeypatch):
    now = 1_800_000_000.0
    stamp = _reclassify_stamp(now, 60)
    target = tmp_path / 'backups' / f'reclassify-{stamp}'
    _write(target / f'pre-migration.{int(now)}.records.jsonl')
    # Two more newer sets so `target` (oldest, 4th+) is unconditionally pruned.
    for age in (1, 5, 10):
        d = tmp_path / 'backups' / f'reclassify-{_reclassify_stamp(now, age)}'
        _write(d / f'pre-migration.{int(now)}.records.jsonl')

    actions = janitor.plan_prune(tmp_path, now=now)
    assert target in {a.path for a in actions}

    original_rmtree = shutil.rmtree

    def _fake_rmtree(path, *args, **kwargs):
        if Path(path) == target:
            raise PermissionError('directory locked')
        return original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, 'rmtree', _fake_rmtree)

    report = janitor.execute_prune(actions, audit_path=tmp_path / 'prune_audit.jsonl')
    assert report['skipped'] >= 1
    assert target.exists()


def test_execute_prune_writes_one_audit_line_per_deleted_path(tmp_path):
    now = 1_800_000_000.0
    a = _write(tmp_path / 'store.enc.pre-epistemic-backfill-a.bak', 'x' * 3)
    _age_mtime(a, now, age_days=45)
    b = _write(tmp_path / 'models' / 'staged' / 'bundle' / 'stray.bak512', 'y' * 6)
    _age_mtime(b, now, age_days=45)

    actions = janitor.plan_prune(tmp_path, now=now)
    assert {act.path for act in actions} == {a, b}

    audit_path = tmp_path / 'audit.jsonl'
    report = janitor.execute_prune(actions, audit_path=audit_path)
    assert report['deleted'] == 2
    assert report['skipped'] == 0

    lines = [json.loads(line) for line in audit_path.read_text(encoding='utf-8').splitlines()]
    assert len(lines) == 2
    paths_logged = {line['path'] for line in lines}
    assert paths_logged == {str(a), str(b)}
    for line in lines:
        assert set(line.keys()) == {'ts', 'path', 'kind', 'reason', 'bytes'}
        assert line['kind'] in ('legacy_artifact',)
        assert line['bytes'] > 0


def test_execute_prune_default_audit_path_uses_daecore_home(tmp_path, monkeypatch):
    """Omitting audit_path falls back to <DAECORE_HOME>/prune_audit.jsonl."""
    fake_home = tmp_path / 'fake-daecore-home'
    monkeypatch.setattr(janitor, 'default_home', lambda: fake_home)

    target_root = tmp_path / 'target'
    old = _write(target_root / 'store.enc.pre-epistemic-backfill-x.bak', 'z' * 2)
    now = 1_800_000_000.0
    _age_mtime(old, now, age_days=45)

    actions = janitor.plan_prune(target_root, now=now)
    assert actions and actions[0].path == old

    report = janitor.execute_prune(actions)
    assert report['deleted'] == 1
    assert (fake_home / 'prune_audit.jsonl').exists()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
