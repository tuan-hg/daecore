"""Tests for the artifact janitor (daecore.storage.janitor).

Covers: family retention (keep-3/30d) for reclassify backups,
the unowned status of legacy quarantine directories,
the refusal of unowned temporary-looking files, the
hard-exclusion safety net, plan/execute purity, and execute_prune's
partial-failure + audit-trail behavior.
"""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from daecore.memory.canonical.access_lock import store_access
from daecore.storage import janitor

pytestmark = pytest.mark.usefixtures('artifact_prune_authority')


def test_excess_backup_sets_converge_in_bounded_passes(tmp_path, monkeypatch):
    import time

    monkeypatch.setattr(janitor, '_MAX_FAMILY_SETS', 4)
    now = time.time()
    files = []
    for age in range(1, 9):
        files.append(_write(tmp_path / 'backups' / f'reclassify-{_reclassify_stamp(now, age)}' /
                            'pre-restamp.123.store.enc', str(age)))
    saw_pending = False
    for _ in range(8):
        result = janitor.collect_disposable(tmp_path, backup_lease=store_access)
        assert not result['errors']
        saw_pending |= bool(result['deferred'])
        if not result['deleted']:
            break
    assert saw_pending
    assert [path.read_text() for path in files if path.exists()] == ['1', '2', '3']
    assert len(list((tmp_path / 'backups').iterdir())) == 3


def test_large_backup_sets_do_not_escape_retention_or_leave_empty_job_folders(tmp_path, monkeypatch):
    import time

    monkeypatch.setattr(janitor, '_MAX_FAMILY_FILES', 2)
    now = time.time()
    for age in range(1, 4):
        _write(tmp_path / 'backups' / f'reclassify-{_reclassify_stamp(now, age)}' /
               'pre-restamp.123.store.enc', 'keep')
    old = tmp_path / 'backups' / f'reclassify-{_reclassify_stamp(now, 4)}'
    for number in range(7):
        _write(old / f'pre-restamp.{number}.store.enc', 'disposable')
    for _ in range(5):
        result = janitor.collect_disposable(tmp_path, backup_lease=store_access)
        assert not result['errors']
        if not old.exists():
            break
    assert not old.exists()
    assert len(list((tmp_path / 'backups').iterdir())) == 3
    assert not list((tmp_path / 'work').glob('backup-prune-*'))


def test_backup_inspection_failure_does_not_suppress_index_cleanup(tmp_path, monkeypatch):
    backups = tmp_path / 'backups'
    backups.mkdir()
    target = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000', 'released')
    scan = os.scandir

    def unreadable(path):
        if Path(path) == backups:
            raise PermissionError('backup census denied')
        return scan(path)

    monkeypatch.setattr(os, 'scandir', unreadable)
    result = janitor.collect_disposable(tmp_path, backup_lease=store_access)
    assert result['deleted'] == 1
    assert any('backup census denied' in error for error in result['errors'])
    assert not target.exists()


def test_external_collection_failure_preserves_completed_home_cleanup_receipts(tmp_path, monkeypatch):
    from daecore import _atomic_file
    from daecore.work import WorkArea

    with WorkArea(tmp_path).allocate('snapshot', reason='released copy', cleanup_on_exit=False) as group:
        group.payload.write_bytes(b'disposable')

    def refused():
        raise OSError('external publication directory was replaced')

    monkeypatch.setattr(_atomic_file, 'collect_publication_work', refused)
    report = janitor.collect_released_work(tmp_path)
    assert report['deleted'] == 1 and report['bytes_reclaimed'] == len(b'disposable')
    assert report['failed'] == 1
    assert any('external publication directory was replaced' in error for error in report['errors'])
    receipts = [json.loads(line) for line in (tmp_path / 'prune_audit.jsonl').read_text().splitlines()]
    assert len(receipts) == 1 and receipts[0]['path'] == str(group.path)
    assert not group.path.exists()


@pytest.mark.parametrize('boundary', ['member-stat', 'after-census'])
def test_disappearing_backup_member_does_not_abort_other_sets(tmp_path, monkeypatch, boundary):
    import time

    now = time.time()
    snapshots = [_write(tmp_path / 'backups' / f'reclassify-{_reclassify_stamp(now, age)}' /
                        'pre-restamp.123.store.enc', f'backup {age}') for age in range(1, 6)]
    vanished, independent = snapshots[-2:]
    lstat = Path.lstat
    removed = False

    def member_stat(path):
        nonlocal removed
        if path == vanished and not removed:
            removed = True
            info = lstat(path) if boundary == 'after-census' else None
            path.unlink()
            if info is not None:
                return info
        return lstat(path)

    monkeypatch.setattr(Path, 'lstat', member_stat)
    plan = janitor.plan_prune(tmp_path, now=now)
    assert removed
    assert not any(outcome.status == 'failed' for outcome in plan.outcomes)
    assert independent.parent in {action.path for action in plan}
    report = janitor.collect_disposable(tmp_path, backup_lease=store_access)
    assert not report['errors']
    assert not independent.exists()
    assert all(snapshot.exists() for snapshot in snapshots[:3])


def test_partial_index_census_cannot_expire_a_newest_complete_sets_sidecar(tmp_path, monkeypatch):
    import time
    from contextlib import contextmanager

    monkeypatch.setattr(janitor, '_MAX_FAMILY_SETS', 1)
    stamp = int((time.time() - 10 * janitor.SECONDS_PER_DAY) * 1_000_000_000)
    primary = _write(tmp_path / f'index.db.gen-0001.quarantined-{stamp}', 'complete')
    sidecar = _write(primary.with_name(primary.name + '-wal'), 'committed data')
    scan = os.scandir

    @contextmanager
    def sidecar_first(path):
        with scan(path) as entries:
            if Path(path) == tmp_path:
                yield iter(sorted(entries, key=lambda entry: entry.name != sidecar.name))
            else:
                yield entries

    monkeypatch.setattr(os, 'scandir', sidecar_first)
    plan = janitor.plan_prune(tmp_path)
    assert plan == []
    assert any(outcome.status == 'deferred' for outcome in plan.outcomes)
    assert primary.read_text() == 'complete'
    assert sidecar.read_text() == 'committed data'


def test_preview_refuses_an_identical_replacement_file(tmp_path):
    target = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000', 'exact bytes')
    plan = janitor.plan_prune(tmp_path)
    before = target.stat()
    replacement = _write(tmp_path / 'replacement', 'exact bytes')
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    replacement.replace(target)
    assert target.stat().st_ino != before.st_ino
    result = janitor.execute_prune(plan, audit_path=tmp_path / 'prune_audit.jsonl')
    assert result['changed'] == 1 and result['deleted'] == 0
    assert target.read_text() == 'exact bytes'


def test_malformed_work_is_an_incomplete_preview_and_never_a_clean_home(tmp_path, capsys, monkeypatch):
    from types import SimpleNamespace

    from daecore.cli.commands import prune as prune_commands
    from daecore.work import WorkArea

    with WorkArea(tmp_path).allocate('snapshot', state='retained', reason='keep recovery bytes') as group:
        group.payload.write_bytes(b'keep')
    (group.path / 'control.json').write_text('{}', encoding='utf-8')
    plan = janitor.plan_prune(tmp_path)
    assert plan == []
    assert any(outcome.status == 'failed' for outcome in plan.outcomes)
    monkeypatch.setattr(prune_commands, 'home', lambda: tmp_path)
    assert prune_commands.cmd_prune(SimpleNamespace(apply=False)) != 0
    output = capsys.readouterr()
    assert 'nothing to prune' not in output.out
    assert 'inspection pending' in output.err
    assert group.payload.read_bytes() == b'keep'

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


def test_pidfile_publication_lock_is_hard_excluded(tmp_path):
    lock = tmp_path / '.daemon.pid.publish.lock'
    lock.write_text('held', encoding='utf-8')

    assert janitor._is_hard_excluded(lock)
    assert all(action.path != lock for action in janitor.plan_prune(tmp_path))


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
        _write(d / f'pre-restamp.{int(now)}.store.enc', 'r' * 20)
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
        _write(d / f'pre-restamp.{int(now)}.store.enc')

    actions = janitor.plan_prune(tmp_path, now=now)
    assert actions == []


# ---------------------------------------------------------------------------
# Quarantine directory: no prune policy claims its contents
# ---------------------------------------------------------------------------


def test_legacy_pre_forget_snapshot_directories_are_not_janitor_candidates(tmp_path):
    """Final erasure keeps no recovery snapshots, and the retired pre-forget
    snapshot family has no reader left. A directory in that legacy shape is
    unowned operator residue: no policy claims it, so the sweep must leave it
    alone rather than guess at deleting it — exactly the treatment any other
    unrecognized quarantine entry gets."""
    now = 1_800_000_000.0
    qdir = tmp_path / 'quarantine'
    legacy = qdir / 'pre-forget-20200101T000000Z-legacy'
    _write(legacy / 'manifest.json', json.dumps({'expires_at': '2020-02-01T00:00:00Z'}))
    _write(legacy / 'memory' / 'records.jsonl', 'r')
    _age_mtime(legacy, now, age_days=365)
    stray = _write(qdir / f'{"d" * 64}.md', 'stray operator file')
    _age_mtime(stray, now, age_days=90)

    actions = janitor.plan_prune(tmp_path, now=now)
    pruned_paths = {a.path for a in actions}
    assert legacy not in pruned_paths
    assert stray not in pruned_paths


# ---------------------------------------------------------------------------
# Crash orphans
# ---------------------------------------------------------------------------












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
# Hard exclusions
# ---------------------------------------------------------------------------


def test_hard_exclusions_survive_a_full_sweep_even_when_old(tmp_path):
    now = 1_800_000_000.0
    protected_names = [
        'queries.jsonl',
        'audit.jsonl',
        'erasure.enc',
        'erasure.enc-wal',
        'erasure.enc-shm',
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
        'resource-usage.json',
        'tool-usage.sqlite3',
        'tool-usage.sqlite3-journal',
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
    assert janitor._is_hard_excluded(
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
    first = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000', 'first')
    second = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000-wal', 'second')
    _age_mtime(first, now, age_days=30)
    _age_mtime(second, now, age_days=30)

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
    file_a = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000', 'x' * 10)
    _age_mtime(file_a, now, age_days=60)
    file_b = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000-wal', 'y' * 7)
    _age_mtime(file_b, now, age_days=60)

    actions = janitor.plan_prune(tmp_path, now=now)
    action_paths = {act.path for act in actions}
    assert file_a in action_paths and file_b in action_paths

    report = janitor.execute_prune(actions, backup_lease=store_access, audit_path=tmp_path / 'audit' / 'prune_audit.jsonl')
    assert (report['deleted'], report['skipped'], report['bytes_reclaimed']) == (2, 0, 17)
    assert report['failed'] == 0 and report['errors'] == ()
    assert not file_a.exists()
    assert not file_b.exists()


def test_execute_prune_skips_on_permission_error_and_continues(tmp_path, monkeypatch):
    now = 1_800_000_000.0
    locked = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000', 'x' * 4)
    _age_mtime(locked, now, age_days=60)
    normal = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000-wal', 'y' * 4)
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
    report = janitor.execute_prune(actions, backup_lease=store_access, audit_path=audit_path)

    assert (report['deleted'], report['failed'], report['bytes_reclaimed']) == (1, 1, 4)
    assert report['skipped'] == 0
    assert len(report['errors']) == 1
    assert locked.exists(), 'a failed delete must leave the path untouched for retry'
    assert not normal.exists()

    lines = [json.loads(line) for line in audit_path.read_text(encoding='utf-8').splitlines()]
    assert len(lines) == 1
    assert lines[0]['path'] == str(normal)


def test_interrupted_backup_removal_keeps_its_release_record_for_retry(tmp_path, monkeypatch):
    now = 1_800_000_000.0
    stamp = _reclassify_stamp(now, 60)
    target = tmp_path / 'backups' / f'reclassify-{stamp}'
    _write(target / f'pre-restamp.{int(now)}.store.enc')
    # Two more newer sets so `target` (oldest, 4th+) is unconditionally pruned.
    for age in (1, 5, 10):
        d = tmp_path / 'backups' / f'reclassify-{_reclassify_stamp(now, age)}'
        _write(d / f'pre-restamp.{int(now)}.store.enc')

    actions = janitor.plan_prune(tmp_path, now=now)
    assert target in {a.path for a in actions}

    original_unlink = Path.unlink

    def busy(path, *args, **kwargs):
        if path.name.startswith('pre-restamp.') and 'work' in path.parts:
            raise PermissionError('snapshot is locked')
        return original_unlink(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'unlink', busy)
        report = janitor.execute_prune(actions, backup_lease=store_access, audit_path=tmp_path / 'prune_audit.jsonl')

    assert report['failed'] >= 1
    assert report['errors']
    assert not target.exists()
    [released] = (tmp_path / 'work').glob('backup-prune-*')
    assert (released / 'control.json').is_file()
    assert next((released / 'payload').iterdir()).read_text() == 'data'
    assert janitor.collect_released_work(tmp_path)['deleted'] == 1
    assert not released.exists()


def test_execute_prune_writes_one_audit_line_per_deleted_path(tmp_path):
    now = 1_800_000_000.0
    a = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000', 'x' * 3)
    _age_mtime(a, now, age_days=45)
    b = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000-wal', 'y' * 6)
    _age_mtime(b, now, age_days=45)

    actions = janitor.plan_prune(tmp_path, now=now)
    assert {act.path for act in actions} == {a, b}

    audit_path = tmp_path / 'audit.jsonl'
    report = janitor.execute_prune(actions, backup_lease=store_access, audit_path=audit_path)
    assert report['deleted'] == 2
    assert report['skipped'] == 0

    lines = [json.loads(line) for line in audit_path.read_text(encoding='utf-8').splitlines()]
    assert len(lines) == 2
    paths_logged = {line['path'] for line in lines}
    assert paths_logged == {str(a), str(b)}
    for line in lines:
        assert set(line.keys()) == {'receipt_id', 'ts', 'path', 'kind', 'reason', 'bytes'}
        assert line['kind'] == 'quarantined_generation'
        assert line['bytes'] > 0


def test_execute_prune_default_audit_path_uses_daecore_home(tmp_path, monkeypatch):
    """Omitting audit_path falls back to <DAECORE_HOME>/prune_audit.jsonl."""
    fake_home = tmp_path / 'fake-daecore-home'
    monkeypatch.setattr(janitor, 'default_home', lambda: fake_home)

    target_root = tmp_path / 'target'
    old = _write(target_root / 'index.db.gen-0001.quarantined-1700000000000000000', 'z' * 2)
    now = 1_800_000_000.0
    _age_mtime(old, now, age_days=45)

    actions = janitor.plan_prune(target_root, now=now)
    assert actions and actions[0].path == old

    report = janitor.execute_prune(actions, backup_lease=store_access)
    assert report['deleted'] == 1
    assert (fake_home / 'prune_audit.jsonl').exists()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])


def test_a_hash_for_an_unowned_path_does_not_authorize_deletion(tmp_path):
    """A preview a person approved must not delete something else."""
    from daecore.storage.janitor import PruneAction, execute_prune

    victim = tmp_path / "quarantine" / "index.db.gen-0007"
    victim.parent.mkdir(parents=True)
    victim.write_bytes(b"planned bytes")
    action = PruneAction(
        path=victim,
        kind="quarantined_generation",
        reason="quarantined",
        bytes=13,
        preimage=(False, 13, 1),
    )

    report = execute_prune([action])

    assert report['deleted'] == 0
    assert report['skipped'] == 1
    assert victim.exists()


def test_a_candidate_the_planner_could_not_identify_is_skipped(tmp_path):
    from dataclasses import replace

    victim = _write(tmp_path / 'index.db.gen-0008.quarantined-1700000000000000000', 'unidentified')
    action = replace(janitor.plan_prune(tmp_path)[0], preimage=None)
    report = janitor.execute_prune([action], backup_lease=store_access)
    assert (report['deleted'], report['changed']) == (0, 1)
    assert victim.read_text() == 'unidentified'



def test_preimage_detects_same_size_and_timestamp_backup_rewrite(tmp_path):
    now = 1_800_000_000.0
    for age in (1, 2, 3, 90):
        directory = tmp_path / 'backups' / f'reclassify-{_reclassify_stamp(now, age)}'
        _write(directory / 'pre-restamp.123.store.enc', 'planned')
    victim = directory
    nested = victim / 'pre-restamp.123.store.enc'
    action = next(a for a in janitor.plan_prune(tmp_path, now=now) if a.path == victim)
    nested_stat = nested.stat()
    root_stat = victim.stat()
    nested.write_bytes(b'changed')
    os.utime(nested, ns=(nested_stat.st_atime_ns, nested_stat.st_mtime_ns))
    os.utime(victim, ns=(root_stat.st_atime_ns, root_stat.st_mtime_ns))
    report = janitor.execute_prune([action], backup_lease=store_access)
    assert (report['deleted'], report['changed'], report['bytes_reclaimed']) == (0, 1, 0)
    assert report['errors'] == ()
    assert nested.read_bytes() == b'changed'



@pytest.mark.parametrize('relative', [
    'runtime/package/fixture.partial', 'recovery/manual/capture.partial',
    '.mystore.rollback.999999.0/payload.enc', '.records.999999.deadbeef.tmp',
    'store.enc.partial', 'send-' + 'a' * 64 + '-999999-' + 'b' * 16 + '.enc',
    'queries.jsonl.archive/history.partial',
])
def test_a_temporary_looking_name_does_not_establish_ownership(tmp_path, relative):
    target = _write(tmp_path / relative, 'keep')
    _age_mtime(target, 1_800_000_000.0, 1000)
    assert janitor.plan_prune(tmp_path, now=1_800_000_000.0) == []
    assert target.read_text() == 'keep'


def test_empty_failed_backups_cannot_displace_the_only_completed_backup(tmp_path):
    now = 1_800_000_000.0
    completed = tmp_path / 'backups' / f'reclassify-{_reclassify_stamp(now, 60)}'
    payload = _write(completed / 'pre-restamp.123.store.enc', 'encrypted snapshot')
    for age in (1, 2, 3):
        (completed.parent / f'reclassify-{_reclassify_stamp(now, age)}').mkdir()
    assert completed not in {a.path for a in janitor.plan_prune(tmp_path, now=now)}
    assert payload.read_text() == 'encrypted snapshot'
    result = janitor.execute_prune(janitor.plan_prune(tmp_path, now=now), backup_lease=store_access, audit_path=tmp_path / 'prune_audit.jsonl')
    assert result['deleted'] == 3
    assert list(completed.parent.iterdir()) == [completed]
    assert payload.read_text() == 'encrypted snapshot'


def test_unknown_members_do_not_exempt_completed_backup_files_from_retention(tmp_path):
    now = 1_800_000_000.0
    recent = []
    for age in (1, 2, 3):
        directory = tmp_path / 'backups' / f'reclassify-{_reclassify_stamp(now, age)}'
        recent.append(_write(directory / 'pre-restamp.123.store.enc', 'keep snapshot'))
    old = tmp_path / 'backups' / f'reclassify-{_reclassify_stamp(now, 4)}'
    disposable = {
        _write(old / 'pre-restamp.123.store.enc', 'old snapshot'),
        _write(old / 'pre-restamp.124.store.enc', 'another old snapshot'),
    }
    unknown = _write(old / 'notes.txt', 'preserve this unrelated file')
    actions = janitor.plan_prune(tmp_path, now=now)
    assert {action.path for action in actions} == disposable
    result = janitor.execute_prune(actions, backup_lease=store_access)
    assert result['deleted'] == 2
    assert not result['errors']
    assert all(not path.exists() for path in disposable)
    assert all(path.read_text() == 'keep snapshot' for path in recent)
    assert unknown.read_text() == 'preserve this unrelated file'


def test_audit_failure_is_visible_after_successful_removal(tmp_path, monkeypatch):
    target = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000', 'old')
    actions = janitor.plan_prune(tmp_path)
    audit = tmp_path / 'prune_audit.jsonl'
    sync = os.fsync

    def disk_full(descriptor):
        info = os.fstat(descriptor)
        if audit.exists() and info.st_ino == audit.stat().st_ino and info.st_size:
            raise OSError('disk full')
        return sync(descriptor)

    with monkeypatch.context() as fault:
        fault.setattr(os, 'fsync', disk_full)
        result = janitor.execute_prune(actions, backup_lease=store_access, audit_path=audit)
        assert result['deleted'] == 1
        assert not target.exists()
        assert result['errors'] and 'disk full' in result['errors'][0]
        assert len(list((tmp_path / 'work').glob('.prune-audit-*.json'))) == 1
        second = _write(tmp_path / 'index.db.gen-0002.quarantined-1700000000000000000', 'later')
        pending = janitor.execute_prune(janitor.plan_prune(tmp_path), audit_path=audit)
        assert pending['errors'] and pending['deleted'] == 0
        assert second.read_text() == 'later'
        assert len(list((tmp_path / 'work').glob('.prune-audit-*.json'))) == 1
    # A fresh call replays the persisted receipt before admitting new cleanup.
    retried = janitor.execute_prune(janitor.plan_prune(tmp_path), audit_path=audit)
    assert retried['deleted'] == 1 and not retried['errors']
    lines = [json.loads(line) for line in audit.read_text().splitlines()]
    assert len(lines) == len({line['receipt_id'] for line in lines}) == 2
    assert {line['path'] for line in lines} == {str(target), str(second)}
    assert not list((tmp_path / 'work').glob('.prune-audit-*.json'))


def test_an_audit_that_cannot_be_made_durable_prevents_removal(tmp_path, monkeypatch):
    target = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000', 'old')
    audit = tmp_path / 'prune_audit.jsonl'
    sync = os.fsync

    def unavailable(descriptor):
        if audit.exists() and os.fstat(descriptor).st_ino == audit.stat().st_ino:
            raise OSError('audit cannot be made durable')
        return sync(descriptor)

    monkeypatch.setattr(os, 'fsync', unavailable)
    result = janitor.execute_prune(janitor.plan_prune(tmp_path), audit_path=audit)
    assert result['deleted'] == 0
    assert result['errors'] and 'audit cannot be made durable' in result['errors'][0]
    assert target.read_text() == 'old'
    assert not list((tmp_path / 'work').glob('.prune-audit-*.json'))


def test_cleanup_can_release_a_full_work_area_without_another_operation_slot(tmp_path, monkeypatch):
    from daecore import work

    monkeypatch.setattr(work, '_MAX_GROUPS', 3)
    area = work.WorkArea(tmp_path)
    groups = []
    for _ in range(3):
        with area.allocate('snapshot', reason='released copy', cleanup_on_exit=False) as group:
            group.payload.write_bytes(b'old')
        groups.append(group.path)
    result = janitor.collect_released_work(tmp_path)
    assert not result['errors'], result
    assert all(not path.exists() for path in groups)
    events = [json.loads(line) for line in (tmp_path / 'prune_audit.jsonl').read_text().splitlines()]
    assert {event['path'] for event in events} == {str(path) for path in groups}
    assert sum(event['bytes'] for event in events) == 9


def test_other_pending_audit_sinks_cannot_block_current_cleanup(tmp_path, monkeypatch):
    sync = os.fsync
    sink_identity = None

    def unavailable(descriptor):
        info = os.fstat(descriptor)
        if (info.st_dev, info.st_ino) == sink_identity and info.st_size:
            raise OSError('audit sink is unavailable')
        return sync(descriptor)

    with monkeypatch.context() as fault:
        fault.setattr(os, 'fsync', unavailable)
        for number in range(33):
            audit = tmp_path / f'audit-{number}.jsonl'
            audit.touch()
            info = audit.stat()
            sink_identity = info.st_dev, info.st_ino
            _write(tmp_path / f'index.db.gen-{number:04d}.quarantined-1700000000000000000', 'old')
            report = janitor.execute_prune(janitor.plan_prune(tmp_path), audit_path=audit)
            assert report['errors'] and report['deleted'] == 1
    assert len(list((tmp_path / 'work').glob('.prune-audit-*.json'))) == 33
    target = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000', 'old')
    report = janitor.execute_prune(janitor.plan_prune(tmp_path), audit_path=tmp_path / 'prune_audit.jsonl')
    assert not report['errors'], report
    assert report['deleted'] == 1
    assert not target.exists()


@pytest.mark.parametrize('boundary', ['after-delete', 'after-audit-sync'])
def test_audit_work_survives_process_death_without_inventing_or_repeating_receipts(tmp_path, boundary):
    import subprocess
    import sys

    target = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000', 'old')
    audit = tmp_path / 'prune_audit.jsonl'
    code = '''
import os, sys
from pathlib import Path
from daecore.storage.janitor import execute_prune, plan_prune
from daecore.operations.contract import Initiator
from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
root, target, audit = map(Path, sys.argv[1:4])
boundary = sys.argv[4]
unlink, sync = Path.unlink, os.fsync
def die_after_delete(path, *args, **kwargs):
    result = unlink(path, *args, **kwargs)
    if path == target:
        os._exit(79)
    return result
def die_after_sync(descriptor):
    result = sync(descriptor)
    info = os.fstat(descriptor)
    if audit.exists() and info.st_ino == audit.stat().st_ino and info.st_size:
        os._exit(79)
    return result
if boundary == 'after-delete':
    Path.unlink = die_after_delete
else:
    os.fsync = die_after_sync
with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
    execute_prune(plan_prune(root), audit_path=audit)
'''
    child = subprocess.run([sys.executable, '-c', code, str(tmp_path), str(target), str(audit), boundary],
                           env={**os.environ, 'DAECORE_HOME': str(tmp_path)},
                           capture_output=True, text=True, timeout=20)
    assert child.returncode == 79, child.stdout + child.stderr
    assert not target.exists()
    assert list((tmp_path / 'work').glob('.prune-audit-*.json'))
    result = janitor.execute_prune([], audit_path=audit)
    assert not result['errors'] and result['deleted'] == 0
    [receipt] = [json.loads(line) for line in audit.read_text().splitlines()]
    if boundary == 'after-delete':
        assert receipt['kind'] == 'cleanup_interrupted'
        assert receipt['bytes'] == 0
        assert 'unknown' in receipt['reason']
    else:
        assert receipt['path'] == str(target) and receipt['bytes'] == 3
    assert not list((tmp_path / 'work').glob('.prune-audit-*.json'))


def test_backup_cleanup_without_its_owner_lease_preserves_the_artifact(tmp_path):
    empty = tmp_path / 'backups' / 'reclassify-20200101T000000Z'
    empty.mkdir(parents=True)
    result = janitor.execute_prune(janitor.plan_prune(tmp_path))
    assert result['retained'] == 1
    assert empty.is_dir()


@pytest.fixture
def pending_audit(tmp_path, monkeypatch):
    target = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000', 'old')
    audit = tmp_path / 'prune_audit.jsonl'
    sync = os.fsync

    def fail_delivery(descriptor):
        info = os.fstat(descriptor)
        if audit.exists() and info.st_ino == audit.stat().st_ino and info.st_size:
            raise OSError('audit sync failed')
        return sync(descriptor)

    with monkeypatch.context() as fault:
        fault.setattr(os, 'fsync', fail_delivery)
        result = janitor.execute_prune(janitor.plan_prune(tmp_path), audit_path=audit)
    assert result['deleted'] == 1 and result['errors']
    assert not target.exists()
    [group] = list((tmp_path / 'work').glob('.prune-audit-*.json'))
    return audit, group


@pytest.mark.parametrize('matching', [False, True])
def test_audit_retry_repairs_only_its_own_partial_final_record(pending_audit, matching):
    audit, group = pending_audit
    original = audit.read_bytes()
    partial = original[:30] if matching else b'{"unrelated unfinished record"'
    audit.write_bytes(partial)
    result = janitor.execute_prune([], audit_path=audit)
    if matching:
        assert not result['errors']
        assert audit.read_bytes() == original
        assert not group.exists()
    else:
        assert result['errors']
        assert audit.read_bytes() == partial
        assert group.exists()


def test_an_unfinished_audit_job_cannot_claim_a_completed_removal(pending_audit):
    audit, group = pending_audit
    job = json.loads(group.read_bytes())
    job['phase'] = 'prepared'
    group.write_text(json.dumps(job))
    original = audit.read_bytes()
    result = janitor.execute_prune([], audit_path=audit)
    assert result['errors'] and 'unfinished cleanup' in result['errors'][0]
    assert audit.read_bytes() == original
    assert group.exists()


def test_delivered_audit_keeps_pending_bookkeeping_visible(pending_audit, monkeypatch):
    audit, group = pending_audit
    original = audit.read_bytes()
    unlink = Path.unlink

    def blocked(path, *args, **kwargs):
        if path == group:
            raise PermissionError('bookkeeping is still open')
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'unlink', blocked)
        result = janitor.execute_prune([], audit_path=audit)
        assert result['errors'] and group.exists()
    assert audit.read_bytes() == original
    result = janitor.execute_prune([], audit_path=audit)
    assert not result['errors'] and not group.exists()
    assert audit.read_bytes() == original


@pytest.mark.parametrize('legacy', [False, True])
def test_delayed_audit_replay_is_not_limited_to_the_log_tail(pending_audit, legacy):
    audit, pending = pending_audit
    if legacy:
        job = json.loads(pending.read_bytes())
        job['schema'] = 1
        job.pop('delivery', None)
        pending.write_text(json.dumps(job))
    delivered = audit.read_bytes()
    # Model cleanup is another writer of this same log. It can append records
    # while a failed janitor acknowledgement leaves the receipt pending.
    later = (json.dumps({'kind': 'model-cache', 'reason': 'x' * 1024}) + '\n').encode()
    with audit.open('ab') as stream:
        stream.write(later * 1024)
    before = audit.read_bytes()
    report = janitor.execute_prune([], audit_path=audit)
    assert not report['errors']
    assert audit.read_bytes() == before
    assert audit.read_bytes().count(delivered) == 1
    assert not pending.exists()


def test_legacy_audit_search_makes_persisted_progress_in_small_pages(pending_audit, monkeypatch):
    audit, pending = pending_audit
    job = json.loads(pending.read_bytes())
    job['schema'] = 1
    job.pop('delivery', None)
    pending.write_text(json.dumps(job))
    original = audit.read_bytes()
    history = (json.dumps({'kind': 'older-model-cache-entry'}) + '\n').encode() * 12
    audit.write_bytes(history + original)
    monkeypatch.setattr(janitor, '_CENSUS_SECONDS', 0)
    positions = []
    for _ in range(16):
        report = janitor.execute_prune([], audit_path=audit)
        assert not report['errors']
        if not pending.exists():
            break
        positions.append(json.loads(pending.read_bytes())['delivery']['offset'])
        assert report['deferred']
    assert not pending.exists()
    assert positions and all(a < b for a, b in zip(positions, positions[1:], strict=False))
    assert audit.read_bytes() == history + original


@pytest.mark.parametrize('change', ['replace', 'truncate'])
def test_audit_relocation_or_truncation_cannot_strand_independent_cleanup(tmp_path, monkeypatch, change):
    from daecore.work import WorkArea

    audit = tmp_path / 'prune_audit.jsonl'
    history = (json.dumps({'kind': 'earlier', 'reason': 'x' * 1024}) + '\n').encode()
    audit.write_bytes(history)
    target = _write(tmp_path / 'index.db.gen-0001.quarantined-1700000000000000000', 'old')
    sync = os.fsync

    def interrupted_delivery(descriptor):
        info = os.fstat(descriptor)
        if info.st_ino == audit.stat().st_ino and info.st_size > len(history):
            raise OSError('delivery acknowledgement was interrupted')
        return sync(descriptor)

    with monkeypatch.context() as fault:
        fault.setattr(os, 'fsync', interrupted_delivery)
        report = janitor.execute_prune(janitor.plan_prune(tmp_path), audit_path=audit)
    assert report['deleted'] == 1 and report['errors'] and not target.exists()
    old_identity = audit.stat().st_ino
    delivered = audit.read_bytes()[len(history):]
    if change == 'replace':
        copied = tmp_path / 'copied-audit.jsonl'
        copied.write_bytes(audit.read_bytes())
        copied.replace(audit)
        assert audit.stat().st_ino != old_identity
    else:
        audit.write_bytes(delivered)
        assert audit.stat().st_ino == old_identity

    area = WorkArea(tmp_path)
    with area.allocate('snapshot', reason='independent disposable copy', cleanup_on_exit=False) as group:
        group.payload.write_bytes(b'disposable')
    for _ in range(2):
        report = janitor.execute_prune([], audit_path=audit, owner_collections=((area.root, area.collect),))
        assert not report['errors'] and report['deferred'] == 0, report
        assert not group.path.exists(), 'pending audit work blocked the independent owner'
    events = [json.loads(line) for line in audit.read_bytes().splitlines()]
    receipts = [event for event in events if 'receipt_id' in event]
    assert len(receipts) == len({event['receipt_id'] for event in receipts}) == 2
    assert {event['path'] for event in receipts} == {str(target), str(group.path)}
    assert audit.read_bytes().count(delivered) == 1
    assert not list((tmp_path / 'work').glob('.prune-audit-*.json'))


def test_audit_writer_and_reader_accept_the_same_bounded_owner_batch(tmp_path):
    from daecore.work import WorkResult

    count = 4097
    audit = tmp_path / 'prune_audit.jsonl'
    report = janitor.execute_prune([], audit_path=audit, owner_collections=((
        tmp_path,
        lambda: (WorkResult(Path(str(index)), 'removed', 'expired', 1) for index in range(count)),
    ),))
    assert not report['errors'] and report['deleted'] == count, report
    receipts = [json.loads(line) for line in audit.read_bytes().splitlines()]
    assert len(receipts) == len({event['receipt_id'] for event in receipts}) == count
    assert sum(event['bytes'] for event in receipts) == count
    assert not list((tmp_path / 'work').glob('.prune-audit-*.json'))
