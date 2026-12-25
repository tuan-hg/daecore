"""Tests for the artifact janitor (daecore.storage.janitor).

Covers: preservation of backup directories no producer owns,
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

import daecore.storage.janitor._artifacts as artifacts
import daecore.storage.janitor._audit as audit_delivery
from daecore.storage import janitor
from tests._helpers.index_diagnostics import write_diagnostic
from tests._helpers.processes import PROCESS_START

pytestmark = pytest.mark.usefixtures('artifact_prune_authority')


def test_unowned_backup_directories_are_never_collected(tmp_path):
    now = 1_800_000_000.0
    paths = []
    for age in (1, 2, 3, 40, 90, 400):
        directory = tmp_path / 'backups' / f'earlier-{_backup_stamp(now, age)}'
        paths.append(_write(directory / 'before.123.store.enc', str(age)))
        paths.append(_write(directory / 'notes.txt', 'operator notes'))
    empty = tmp_path / 'backups' / 'earlier-20000101T000000Z'
    empty.mkdir()
    before = {path: path.read_bytes() for path in paths}
    assert janitor.plan_prune(tmp_path, now=now) == []
    report = janitor.collect_disposable(tmp_path)
    assert report['deleted'] == 0 and not report['errors']
    assert {path: path.read_bytes() for path in paths} == before
    assert empty.is_dir()


def test_index_inspection_failure_does_not_suppress_other_index_cleanup(tmp_path, monkeypatch):
    bad = tmp_path / 'bad'
    bad.mkdir()
    good = tmp_path / 'good'
    target = write_diagnostic(good / 'index.db', 'released').primary
    scan = os.scandir

    def unreadable(path):
        if Path(path) == bad:
            raise PermissionError('index census denied')
        return scan(path)

    monkeypatch.setattr(os, 'scandir', unreadable)
    result = janitor.collect_disposable(tmp_path, index_paths=(bad / 'index.db', good / 'index.db'))
    assert result['deleted'] == 1
    assert any('index census denied' in error for error in result['errors'])
    assert not target.exists()


def test_external_collection_failure_preserves_completed_home_cleanup_receipts(tmp_path, monkeypatch):
    from daecore import _atomic_file
    from daecore.operation_files.work_area import WorkArea

    with WorkArea(tmp_path).allocate('snapshot', reason='released copy', cleanup_on_exit=False) as group:
        group.payload.write_bytes(b'disposable')

    def refused():
        raise OSError('external publication directory was replaced')

    monkeypatch.setattr(_atomic_file, 'collect_publication_work', refused)
    report = janitor.collect_released_work(tmp_path)
    assert report['deleted'] == 1 and report['bytes_removed'] == len(b'disposable')
    assert report['failed'] == 1
    assert any('external publication directory was replaced' in error for error in report['errors'])
    receipts = [json.loads(line) for line in (tmp_path / 'prune_audit.jsonl').read_text().splitlines()]
    assert len(receipts) == 1 and receipts[0]['path'] == str(group.path)
    assert not group.path.exists()


@pytest.mark.parametrize('boundary', ['member-stat', 'after-census'])
def test_disappearing_index_member_does_not_abort_other_sets(tmp_path, monkeypatch, boundary):
    vanished = write_diagnostic(tmp_path / 'index.db', 'vanishing').primary
    independent = write_diagnostic(tmp_path / 'index.db', 'independent').primary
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
    plan = janitor.plan_prune(tmp_path)
    assert removed
    assert not any(outcome.status == 'failed' for outcome in plan.outcomes)
    assert independent in {action.path for action in plan}
    report = janitor.collect_disposable(tmp_path)
    assert not report['errors']
    assert not independent.exists()


def test_partial_index_census_cannot_expire_a_newest_complete_sets_sidecar(tmp_path, monkeypatch):
    import time
    from contextlib import contextmanager

    monkeypatch.setattr(artifacts, '_MAX_FAMILY_SETS', 1)
    stamp = int((time.time() - 10 * (24 * 60 * 60)) * 1_000_000_000)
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
    target = write_diagnostic(tmp_path / 'index.db', 'exact bytes').primary
    plan = janitor.plan_prune(tmp_path)
    before = target.stat()
    replacement = _write(tmp_path / 'replacement', 'exact bytes')
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    replacement.replace(target)
    assert target.stat().st_ino != before.st_ino
    result = janitor.execute_prune(plan, audit_path=tmp_path / 'prune_audit.jsonl')
    assert result['changed'] == 1 and result['deleted'] == 0
    assert target.read_text() == 'exact bytes'


def test_malformed_work_is_an_incomplete_plan_and_never_a_clean_home(tmp_path):
    from daecore.operation_files.work_area import WorkArea

    with WorkArea(tmp_path).allocate('snapshot', state='retained', reason='keep recovery bytes') as group:
        group.payload.write_bytes(b'keep')
    (group.path / 'control.json').write_text('{}', encoding='utf-8')
    plan = janitor.plan_prune(tmp_path)
    assert plan == []
    assert any(outcome.status == 'failed' for outcome in plan.outcomes)
    assert group.payload.read_bytes() == b'keep'

# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _write(path: Path, content: str = 'data') -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding='utf-8')
    return path


def _age_mtime(path: Path, now: float, age_days: float) -> None:
    target = now - age_days * (24 * 60 * 60)
    os.utime(path, (target, target))


def _backup_stamp(now: float, age_days: float) -> str:
    dt = datetime.fromtimestamp(now - age_days * (24 * 60 * 60), tz=UTC)
    return dt.strftime('%Y%m%dT%H%M%SZ')


def test_pidfile_publication_lock_is_hard_excluded(tmp_path):
    lock = tmp_path / '.daemon.pid.publish.lock'
    lock.write_text('held', encoding='utf-8')

    assert artifacts.protected(lock)
    assert all(action.path != lock for action in janitor.plan_prune(tmp_path))


# ---------------------------------------------------------------------------
# Historical backup preservation
# ---------------------------------------------------------------------------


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


@pytest.mark.parametrize('age_days', [2, 10, 31, 365])
@pytest.mark.parametrize('primary_present', [False, True])
def test_filename_only_quarantine_families_require_local_review(tmp_path, age_days, primary_present):
    now = 1_800_000_000.0
    stamp = int((now - age_days * (24 * 60 * 60)) * 1_000_000_000)
    primary = tmp_path / f'index.db.gen-0008.quarantined-{stamp}'
    if primary_present:
        _write(primary, 'failed index')
    wal = _write(Path(str(primary) + '-wal'), 'failed write log')
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    plan = janitor.plan_prune(tmp_path, now=now)
    assert plan == []
    assert any(result.path == wal and 'local review' in result.reason for result in plan.outcomes)
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


# ---------------------------------------------------------------------------
# Hard exclusions
# ---------------------------------------------------------------------------


def test_hard_exclusions_survive_a_full_sweep_even_when_old(tmp_path):
    now = 1_800_000_000.0
    protected_names = [
        'queries.jsonl',
        'erasure.enc',
        'erasure.enc-wal',
        'erasure.enc-shm',
        'store.enc',
        'store.enc-wal',
        'store.enc-shm',
        '.store.lock',
        '.store.stopped.json',
        'daemon.pid',
        'daemon.lock',
        'update.lock',
        'spawn.lock',
        'workspaces.toml',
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
    assert artifacts.protected(tmp_path / 'queries.jsonl')
    assert not artifacts.protected(tmp_path / 'write_queue.wal.deadletter')
    assert artifacts.protected(tmp_path / 'reindex_events.jsonl.2')
    assert artifacts.protected(tmp_path / 'models' / 'managed' / 'bundle' / 'model.onnx')
    assert artifacts.protected(
        tmp_path / 'models' / 'managed' / 'bundle' / 'leftover.bak512'
    )
    assert not artifacts.protected(tmp_path / 'backups' / 'earlier-20200101T000000Z')
    assert not artifacts.protected(
        tmp_path / 'index.db.gen-0008.quarantined-1700000000000000000'
    )


# ---------------------------------------------------------------------------
# plan_prune purity
# ---------------------------------------------------------------------------


def test_plan_prune_never_deletes_anything(tmp_path):
    now = 1_800_000_000.0
    first = write_diagnostic(tmp_path / 'index.db', 'first', sidecars={'-wal': 'second'}).primary
    second = Path(str(first) + '-wal')

    before = sorted(str(p) for p in tmp_path.rglob('*') if p.is_file())
    actions = janitor.plan_prune(tmp_path, now=now)
    after = sorted(str(p) for p in tmp_path.rglob('*') if p.is_file())

    assert {action.path for action in actions} == {first, second}
    assert before == after, 'plan_prune must never mutate the filesystem'


# ---------------------------------------------------------------------------
# execute_prune
# ---------------------------------------------------------------------------


def test_execute_prune_reports_counts_and_reclaims_bytes(tmp_path):
    now = 1_800_000_000.0
    file_a = write_diagnostic(tmp_path / 'index.db', 'x' * 10, sidecars={'-wal': 'y' * 7}).primary
    file_b = Path(str(file_a) + '-wal')

    actions = janitor.plan_prune(tmp_path, now=now)
    action_paths = {act.path for act in actions}
    assert file_a in action_paths and file_b in action_paths

    report = janitor.execute_prune(actions, audit_path=tmp_path / 'audit' / 'prune_audit.jsonl')
    assert (report['deleted'], report['skipped'], report['bytes_removed']) == (2, 0, 17)
    assert report['failed'] == 0 and report['errors'] == ()
    assert not file_a.exists()
    assert not file_b.exists()


def test_execute_prune_skips_on_permission_error_and_continues(tmp_path, monkeypatch):
    now = 1_800_000_000.0
    locked = write_diagnostic(tmp_path / 'index.db', 'x' * 4).primary
    normal = write_diagnostic(tmp_path / 'index.db', 'y' * 4).primary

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

    assert (report['deleted'], report['failed'], report['bytes_removed']) == (1, 1, 4)
    assert report['skipped'] == 0
    assert len(report['errors']) == 1
    assert locked.exists(), 'a failed delete must leave the path untouched for retry'
    assert not normal.exists()

    lines = [json.loads(line) for line in audit_path.read_text(encoding='utf-8').splitlines()]
    assert len(lines) == 1
    assert lines[0]['path'] == str(normal)


def test_interrupted_work_removal_keeps_its_release_record_for_retry(tmp_path, monkeypatch):
    from daecore.operation_files.work_area import WorkArea

    with WorkArea(tmp_path).allocate('snapshot', reason='released copy', cleanup_on_exit=False) as group:
        group.payload.mkdir()
        _write(group.payload / 'snapshot.enc', 'data')
    actions = janitor.plan_prune(tmp_path)
    assert group.path in {action.path for action in actions}
    original_unlink = Path.unlink

    def busy(path, *args, **kwargs):
        if path.name == 'snapshot.enc':
            raise PermissionError('snapshot is locked')
        return original_unlink(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'unlink', busy)
        report = janitor.execute_prune(actions, audit_path=tmp_path / 'prune_audit.jsonl')
    assert report['failed'] >= 1 and report['errors']
    assert (group.path / 'control.json').is_file()
    assert (group.payload / 'snapshot.enc').read_text() == 'data'
    assert janitor.collect_released_work(tmp_path)['deleted'] == 1
    assert not group.path.exists()


def test_execute_prune_writes_one_audit_line_per_deleted_path(tmp_path):
    now = 1_800_000_000.0
    a = write_diagnostic(tmp_path / 'index.db', 'x' * 3, sidecars={'-wal': 'y' * 6}).primary
    b = Path(str(a) + '-wal')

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
        assert set(line.keys()) == {'receipt_id', 'ts', 'path', 'kind', 'reason', 'bytes'}
        assert line['kind'] == 'quarantined_generation'
        assert line['bytes'] > 0


def test_execute_prune_default_audit_path_uses_daecore_home(tmp_path, monkeypatch):
    """Omitting audit_path falls back to <DAECORE_HOME>/prune_audit.jsonl."""
    fake_home = tmp_path / 'fake-daecore-home'
    monkeypatch.setattr(janitor, 'default_home', lambda: fake_home)

    target_root = tmp_path / 'target'
    old = write_diagnostic(target_root / 'index.db', 'z' * 2).primary
    now = 1_800_000_000.0

    actions = janitor.plan_prune(target_root, now=now)
    assert actions and actions[0].path == old

    report = janitor.execute_prune(actions)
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

    victim = write_diagnostic(tmp_path / 'index.db', 'unidentified').primary
    action = replace(janitor.plan_prune(tmp_path)[0], preimage=None)
    report = janitor.execute_prune([action])
    assert (report['deleted'], report['changed']) == (0, 1)
    assert victim.read_text() == 'unidentified'


def test_preimage_detects_same_size_and_timestamp_index_rewrite(tmp_path):
    victim = write_diagnostic(tmp_path / 'index.db', 'planned').primary
    [action] = janitor.plan_prune(tmp_path)
    before = victim.stat()
    victim.write_bytes(b'changed')
    os.utime(victim, ns=(before.st_atime_ns, before.st_mtime_ns))
    report = janitor.execute_prune([action])
    assert (report['deleted'], report['changed'], report['bytes_removed']) == (0, 1, 0)
    assert report['errors'] == ()
    assert victim.read_bytes() == b'changed'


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


def test_audit_failure_is_visible_after_successful_removal(tmp_path, monkeypatch):
    target = write_diagnostic(tmp_path / 'index.db', 'old').primary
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
        result = janitor.execute_prune(actions, audit_path=audit)
        assert result['deleted'] == 1
        assert not target.exists()
        assert result['errors'] and 'disk full' in result['errors'][0]
        assert len(list((tmp_path / 'work').glob('.prune-audit-*.json'))) == 1
        second = write_diagnostic(tmp_path / 'index.db', 'later').primary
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


def test_a_pending_receipt_from_another_version_is_dropped_instead_of_blocking(tmp_path, monkeypatch):
    write_diagnostic(tmp_path / 'index.db', 'old')
    audit = tmp_path / 'prune_audit.jsonl'
    sync = os.fsync

    def disk_full(descriptor):
        info = os.fstat(descriptor)
        if audit.exists() and info.st_ino == audit.stat().st_ino and info.st_size:
            raise OSError('disk full')
        return sync(descriptor)

    with monkeypatch.context() as fault:
        fault.setattr(os, 'fsync', disk_full)
        janitor.execute_prune(janitor.plan_prune(tmp_path), audit_path=audit)
    [pending] = (tmp_path / 'work').glob('.prune-audit-*.json')
    receipt = json.loads(pending.read_text(encoding='utf-8'))
    pending.write_text(json.dumps({**receipt, 'schema': receipt['schema'] + 1}), encoding='utf-8')
    second = write_diagnostic(tmp_path / 'index.db', 'later').primary

    result = janitor.execute_prune(janitor.plan_prune(tmp_path), audit_path=audit)

    assert result['deleted'] == 1 and not result['errors'] and not second.exists()
    assert not list((tmp_path / 'work').glob('.prune-audit-*.json'))
    assert str(second) in {json.loads(line)['path'] for line in audit.read_text().splitlines()}


def test_an_audit_that_cannot_be_made_durable_prevents_removal(tmp_path, monkeypatch):
    target = write_diagnostic(tmp_path / 'index.db', 'old').primary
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
    from daecore.operation_files import work_area

    monkeypatch.setattr(work_area, 'MAX_GROUPS', 3)
    area = work_area.WorkArea(tmp_path)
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
            write_diagnostic(tmp_path / 'index.db', 'old')
            report = janitor.execute_prune(janitor.plan_prune(tmp_path), audit_path=audit)
            assert report['errors'] and report['deleted'] == 1
    assert len(list((tmp_path / 'work').glob('.prune-audit-*.json'))) == 33
    target = write_diagnostic(tmp_path / 'index.db', 'old').primary
    report = janitor.execute_prune(janitor.plan_prune(tmp_path), audit_path=tmp_path / 'prune_audit.jsonl')
    assert not report['errors'], report
    assert report['deleted'] == 1
    assert not target.exists()


@pytest.mark.parametrize('boundary', ['after-delete', 'after-audit-sync'])
def test_audit_work_survives_process_death_without_inventing_or_repeating_receipts(tmp_path, boundary):
    import subprocess
    import sys

    target = write_diagnostic(tmp_path / 'index.db', 'old').primary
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
    child = subprocess.run([sys.executable, '-c', PROCESS_START + code, str(tmp_path), str(target), str(audit), boundary],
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


def test_an_obsolete_backup_action_cannot_authorize_removal(tmp_path):
    empty = tmp_path / 'backups' / 'earlier-20200101T000000Z'
    empty.mkdir(parents=True)
    action = janitor.PruneAction(empty, 'empty_backup', 'old preview', 0,
                                owner_home=tmp_path)
    result = janitor.execute_prune([action])
    assert result['retained'] == 1
    assert result['outcomes'][0].reason == 'the action has no matching producer ownership'
    assert empty.is_dir()


@pytest.fixture
def pending_audit(tmp_path, monkeypatch):
    target = write_diagnostic(tmp_path / 'index.db', 'old').primary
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


@pytest.mark.parametrize(('field', 'invalid'), [
    ('schema', True), ('audit_file', '../other.jsonl'),
    ('run_id', 'unbound'), ('phase', 'unknown'), ('events', {}),
    ('events.0.receipt_id', 'other-run:0'), ('events.0.ts', float('nan')),
    ('events.0.bytes', True), ('events.0.bytes', -1), ('events.0.path', None),
    ('delivery.file', [True, 0]), ('delivery.offset', -1), ('delivery.offset', True),
    ('delivery.seen', [1]), ('delivery.seen', [0, 0]),
])
def test_malformed_pending_receipts_preserve_evidence_and_block_new_deletion(pending_audit, field, invalid):
    audit, pending = pending_audit
    job = json.loads(pending.read_bytes())
    owner = job
    *parents, name = field.split('.')
    for part in parents:
        owner = owner[int(part) if isinstance(owner, list) else part]
    owner[name] = invalid
    damaged = json.dumps(job).encode()
    pending.write_bytes(damaged)
    previous = audit.read_bytes()
    target = write_diagnostic(audit.parent / 'index.db', 'later').primary

    report = janitor.execute_prune(janitor.plan_prune(audit.parent), audit_path=audit)

    assert report['deleted'] == 0 and report['errors']
    assert 'preserved cleanup receipt requires review' in report['errors'][0]
    assert target.read_text() == 'later'
    assert pending.read_bytes() == damaged
    assert audit.read_bytes() == previous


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


def test_delayed_audit_replay_is_not_limited_to_the_log_tail(pending_audit):
    audit, pending = pending_audit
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


def test_a_replaced_audit_log_is_searched_with_persisted_progress_in_small_pages(pending_audit, monkeypatch):
    audit, pending = pending_audit
    job = json.loads(pending.read_bytes())
    job['delivery'] = {'file': [0, 0], 'offset': 0, 'seen': []}  # the log this job saw was replaced
    pending.write_text(json.dumps(job))
    original = audit.read_bytes()
    history = (json.dumps({'kind': 'older-model-cache-entry'}) + '\n').encode() * 12
    audit.write_bytes(history + original)
    monkeypatch.setattr(audit_delivery, '_CENSUS_SECONDS', 0)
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
    from daecore.operation_files import collection
    from daecore.operation_files.work_area import WorkArea

    audit = tmp_path / 'prune_audit.jsonl'
    history = (json.dumps({'kind': 'earlier', 'reason': 'x' * 1024}) + '\n').encode()
    audit.write_bytes(history)
    target = write_diagnostic(tmp_path / 'index.db', 'old').primary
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
        report = janitor.execute_prune([], audit_path=audit, owner_collections=((area.root, lambda: collection.collect_area(area)),))
        assert not report['errors'] and report['deferred'] == 0, report
        assert not group.path.exists(), 'pending audit work blocked the independent owner'
    events = [json.loads(line) for line in audit.read_bytes().splitlines()]
    receipts = [event for event in events if 'receipt_id' in event]
    assert len(receipts) == len({event['receipt_id'] for event in receipts}) == 2
    assert {event['path'] for event in receipts} == {str(target), str(group.path)}
    assert audit.read_bytes().count(delivered) == 1
    assert not list((tmp_path / 'work').glob('.prune-audit-*.json'))


def test_audit_writer_and_reader_accept_the_same_bounded_owner_batch(tmp_path):
    from daecore.operation_files.results import WorkResult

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
