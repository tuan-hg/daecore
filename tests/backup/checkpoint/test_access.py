"""Checkpoint reads, deletion exclusion, and required verification cleanup."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from daecore.backup.checkpoint.contracts import CheckpointError, CheckpointScratchUnavailable
from daecore.backup.checkpoint.verify import (
    checkpoint_access,
    collect_verification_scratch,
    load_manifest,
    verify_checkpoint,
)
from daecore.filesystem_walk import logical_path
from tests._helpers.checkpoints import MASTER_KEY, write_empty_managed_checkpoint


def test_checkpoint_access_preserves_errors_from_the_caller(tmp_path):
    failure = FileExistsError('the caller destination was already claimed')
    with pytest.raises(FileExistsError) as caught:
        with checkpoint_access(tmp_path / 'checkpoint'):
            raise failure
    assert caught.value is failure


def test_checkpoint_creation_reports_work_contention_through_its_error_contract(tmp_path, monkeypatch):
    from daecore._exclusive_lock import LockHeldError
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.operation_files import WorkArea

    def busy(*_args, **_kwargs):
        raise LockHeldError('checkpoint work is busy')

    monkeypatch.setattr(WorkArea, 'allocate', busy)
    target = tmp_path / 'checkpoint'
    with pytest.raises(CheckpointError, match='checkpoint work is busy'):
        CanonicalCheckpointEngine(tmp_path / 'home', MASTER_KEY).create_explicit(target)
    assert not target.exists()


def test_a_remover_excludes_a_new_process_reader(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    checkpoint = tmp_path / 'checkpoint'
    write_empty_managed_checkpoint(checkpoint, 'cp-test', datetime.now(UTC), 'a' * 64)
    code = '''
import sys
from daecore.backup.checkpoint.verify import CheckpointInUse, checkpoint_access
try:
    with checkpoint_access(sys.argv[1]):
        raise AssertionError('reader entered during removal')
except CheckpointInUse:
    pass
'''
    with checkpoint_access(checkpoint, removing=True):
        child = subprocess.run(
            [sys.executable, '-c', code, str(checkpoint)],
            env={**os.environ, 'TEMP': str(tmp_path), 'TMP': str(tmp_path), 'TMPDIR': str(tmp_path)},
            capture_output=True, text=True, timeout=15,
        )
        assert child.returncode == 0, child.stdout + child.stderr
    with checkpoint_access(checkpoint):
        assert load_manifest(checkpoint)[0]['checkpoint_id'] == 'cp-test'


def test_verification_blocks_removal_only_of_its_own_checkpoint(tmp_path, monkeypatch):
    from daecore._exclusive_lock import acquire_exclusive
    from daecore.backup.checkpoint.verify import CheckpointInUse

    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    parent = tmp_path / ('daecore-checkpoint-verification' +
                         (f'-{os.getuid()}' if hasattr(os, 'getuid') else ''))
    first, second = tmp_path / 'first', tmp_path / 'second'
    with checkpoint_access(first), acquire_exclusive(parent / '.verify.lock'):
        with pytest.raises(CheckpointInUse):
            with checkpoint_access(first, removing=True):
                pytest.fail('the active checkpoint reader was not protected')
        with checkpoint_access(second, removing=True):
            pass


def test_manifest_inspection_does_not_create_work_or_take_a_reader_pin(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'checkpoint'
    write_empty_managed_checkpoint(checkpoint, 'cp-test', datetime.now(UTC), 'a' * 64)
    before = {path.name: path.read_bytes() for path in checkpoint.iterdir()}

    def no_directories(*_args, **_kwargs):
        raise AssertionError('structural inspection tried to create reader state')

    monkeypatch.setattr(Path, 'mkdir', no_directories)
    assert load_manifest(checkpoint)[0]['checkpoint_id'] == 'cp-test'
    assert before == {path.name: path.read_bytes() for path in checkpoint.iterdir()}


def test_verification_reports_failed_scratch_removal_and_the_collector_retries(tmp_path, monkeypatch):
    checkpoint, scratch = tmp_path / 'checkpoint', tmp_path / 'scratch'
    write_empty_managed_checkpoint(checkpoint, 'cp-test', datetime.now(UTC), 'a' * 64)
    remove = Path.rmdir

    def held(path):
        if path.name == 'payload' and logical_path(path).is_relative_to(scratch):
            raise PermissionError('scratch handle is still open')
        return remove(path)

    with monkeypatch.context() as busy:
        busy.setattr(Path, 'rmdir', held)
        # The checkpoint verified; leftover scratch must not read as a failed checkpoint.
        with pytest.raises(CheckpointScratchUnavailable, match='scratch cleanup remains pending'):
            verify_checkpoint(checkpoint, master_key=MASTER_KEY, scratch_root=scratch)
    assert list((scratch / 'work').glob('checkpoint-verify-*'))
    outcomes = collect_verification_scratch(scratch_root=scratch)
    assert [item.status for item in outcomes] == ['removed']
    assert not list((scratch / 'work').glob('checkpoint-verify-*'))


@pytest.mark.parametrize('location', ['explicit', 'default'])
def test_an_occupied_scratch_path_is_unavailable_scratch_not_a_failed_checkpoint(tmp_path, monkeypatch, location):
    """Scratch that cannot be prepared says nothing about the checkpoint itself."""
    checkpoint = tmp_path / 'checkpoint'
    write_empty_managed_checkpoint(checkpoint, 'cp-test', datetime.now(UTC), 'a' * 64)
    if location == 'explicit':
        scratch = tmp_path / 'scratch'
    else:
        monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path / 'temp'))
        (tmp_path / 'temp').mkdir()
        name = 'daecore-checkpoint-verification'
        scratch = tmp_path / 'temp' / (name if not hasattr(os, 'getuid') else f'{name}-{os.getuid()}')
    scratch.write_bytes(b'a file where the scratch directory belongs')

    with pytest.raises(CheckpointScratchUnavailable):
        verify_checkpoint(checkpoint, master_key=MASTER_KEY, scratch_root=scratch if location == 'explicit' else None)


def test_scratch_that_runs_out_of_space_mid_copy_is_unavailable_scratch(tmp_path, monkeypatch):
    """Every declared file was just read and hashed, so a failing scratch copy says nothing about the checkpoint."""
    import errno
    import shutil

    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from tests.backup.checkpoint._restore_fixtures import MASTER_KEY as SEEDED_KEY
    from tests.backup.checkpoint._restore_fixtures import _canonical_mutation, _seed_project

    home, checkpoint = tmp_path / 'home', tmp_path / 'checkpoint'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    with _canonical_mutation():
        _seed_project(home, 'first', 'backed up memory')
        CanonicalCheckpointEngine(home, SEEDED_KEY).create_explicit(checkpoint)

    def _disk_full(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, 'No space left on device')

    monkeypatch.setattr(shutil, 'copy2', _disk_full)
    with pytest.raises(CheckpointScratchUnavailable, match='No space left'):
        verify_checkpoint(checkpoint, master_key=SEEDED_KEY, scratch_root=tmp_path / 'scratch')


@pytest.mark.parametrize('payload', [b'', b'x'])
def test_verification_finishes_scratch_larger_than_a_background_cleanup_page(tmp_path, monkeypatch, payload):
    checkpoint, scratch = tmp_path / 'checkpoint', tmp_path / 'scratch'
    write_empty_managed_checkpoint(checkpoint, 'cp-test', datetime.now(UTC), 'a' * 64)
    make_directory = Path.mkdir

    def large_scratch(path, *args, **kwargs):
        result = make_directory(path, *args, **kwargs)
        if path.name == 'payload' and path.is_relative_to(scratch):
            for index in range(4200):
                (path / f'scratch-{index}').write_bytes(payload)
        return result

    monkeypatch.setattr(Path, 'mkdir', large_scratch)
    assert verify_checkpoint(checkpoint, master_key=MASTER_KEY, scratch_root=scratch).scratch_removed
    assert not list((scratch / 'work').glob('checkpoint-verify-*'))


@pytest.mark.skipif(os.name != 'nt', reason='Windows directory junctions')
@pytest.mark.usefixtures('artifact_prune_authority')
def test_managed_cleanup_refuses_a_linked_recovery_parent(tmp_path):
    from daecore.backup.checkpoint.engine import (
        CanonicalCheckpointEngine,
        collect_checkpoint_artifacts,
    )

    home, outside = tmp_path / 'home', tmp_path / 'outside'
    home.mkdir()
    outside.mkdir()
    checkpoint = outside / 'checkpoints' / 'cp-test'
    write_empty_managed_checkpoint(checkpoint, 'cp-test', datetime.now(UTC), 'a' * 64)
    original = (checkpoint / 'manifest.json').read_bytes()
    link = home / 'recovery'
    def quote(path):
        return "'" + str(path).replace("'", "''") + "'"
    child = subprocess.run([
        'powershell', '-NoProfile', '-NonInteractive', '-Command',
        f'New-Item -ItemType Junction -Path {quote(link)} -Target {quote(outside)} | Out-Null',
    ], capture_output=True, text=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW)
    assert child.returncode == 0, child.stderr
    try:
        with pytest.raises(CheckpointError, match='boundary is linked'):
            CanonicalCheckpointEngine(home, None).managed_inventory()
        results = collect_checkpoint_artifacts(home)
        assert any(item.status == 'failed' and 'boundary is linked' in item.reason for item in results)
        assert (checkpoint / 'manifest.json').read_bytes() == original
    finally:
        link.rmdir()


@pytest.mark.usefixtures('artifact_prune_authority')
def test_an_open_breach_keeps_every_checkpoint_until_it_ends(tmp_path):
    from daecore.assurance.integrity.breach import BreachWatcher
    from daecore.backup.checkpoint import engine as checkpoint_engine
    from daecore.security.key_material import resolve_master

    owner = tmp_path / 'home'
    engine = checkpoint_engine.CanonicalCheckpointEngine(owner, resolve_master(home=owner).key)
    now = datetime(2026, 10, 28, tzinfo=UTC)
    for index in range(8):
        write_empty_managed_checkpoint(engine.managed_root / f'cp-{index}', f'cp-{index}',
                                       now - timedelta(hours=index), f'{index + 1:064x}', master_key=engine.master_key)
    watcher = BreachWatcher(owner)
    watcher.record_page_integrity_failure('storage_breach_detected')

    # Only a checkpoint older than the breach can clear it, and retention cannot tell them apart.
    results = checkpoint_engine.collect_checkpoint_artifacts(owner)
    assert not any(item.status == 'removed' for item in results)
    assert len(list(engine.managed_root.glob('cp-*'))) == 8

    watcher.clear_verified_recovery()
    results = checkpoint_engine.collect_checkpoint_artifacts(owner)
    assert any(item.status == 'removed' for item in results)
    assert len(list(engine.managed_root.glob('cp-*'))) < 8


@pytest.mark.usefixtures('artifact_prune_authority')
def test_incomplete_inventory_keeps_known_and_unseen_recovery_choices(tmp_path, monkeypatch):
    from daecore.backup.checkpoint import engine as checkpoint_engine
    from daecore.security.key_material import resolve_master

    owner = tmp_path / 'home'
    engine = checkpoint_engine.CanonicalCheckpointEngine(owner, resolve_master(home=owner).key)
    # Keep any observed triple in one week and month: two recent copies
    # and the earliest anchor survive regardless of directory order.
    now = datetime(2026, 10, 28, tzinfo=UTC)
    for index in range(8):
        write_empty_managed_checkpoint(engine.managed_root / f'cp-{index}', f'cp-{index}',
                                       now - timedelta(hours=index), f'{index + 1:064x}', master_key=engine.master_key)
    monkeypatch.setattr(checkpoint_engine, '_MAX_CHECKPOINT_CENSUS', 3)
    results = checkpoint_engine.collect_checkpoint_artifacts(engine.home)
    assert any(item.status == 'deferred' for item in results)
    assert not any(item.status == 'removed' for item in results)
    assert len(list(engine.managed_root.glob('cp-*'))) == 8


@pytest.mark.usefixtures('artifact_prune_authority')
@pytest.mark.parametrize('fault', ['census-limit', 'invalid-manifest'])
def test_uncertain_checkpoint_does_not_block_proven_excess_removal(tmp_path, monkeypatch, fault):
    from daecore.backup.checkpoint import engine as checkpoint_engine
    from daecore.backup.checkpoint.contracts import retained_checkpoint_ids
    from daecore.security.key_material import resolve_master

    owner = tmp_path / 'home'
    engine = checkpoint_engine.CanonicalCheckpointEngine(owner, resolve_master(home=owner).key)
    now = datetime.now(UTC)
    for index in range(8):
        write_empty_managed_checkpoint(engine.managed_root / f'cp-{index}', f'cp-{index}',
                                       now - timedelta(days=index * 10), f'{index + 1:064x}', master_key=engine.master_key)
    complete = engine.managed_inventory()
    protected = retained_checkpoint_ids(complete, now=now)
    before = {entry.path: (entry.path / 'manifest.json').read_bytes() for entry in complete
              if entry.checkpoint_id in protected}
    if fault == 'census-limit':
        monkeypatch.setattr(checkpoint_engine, '_MAX_CHECKPOINT_CENSUS', 7)
    else:
        broken = engine.managed_root / 'cp-broken'
        write_empty_managed_checkpoint(broken, 'cp-broken', now, 'f' * 64, master_key=engine.master_key)
        (broken / 'manifest.json').write_bytes(b'not a checkpoint manifest')
    results = checkpoint_engine.collect_checkpoint_artifacts(engine.home)
    assert any(item.status == ('deferred' if fault == 'census-limit' else 'failed') for item in results)
    assert any(item.status == 'removed' for item in results)
    assert all((path / 'manifest.json').read_bytes() == original for path, original in before.items())
    if fault == 'invalid-manifest':
        assert (broken / 'manifest.json').read_bytes() == b'not a checkpoint manifest'


@pytest.mark.usefixtures('artifact_prune_authority')
def test_census_keeps_readable_checkpoints_beside_a_damaged_manifest(tmp_path):
    from daecore.backup.checkpoint import engine as checkpoint_engine
    from daecore.security.key_material import resolve_master

    owner = tmp_path / 'home'
    engine = checkpoint_engine.CanonicalCheckpointEngine(owner, resolve_master(home=owner).key)
    now = datetime.now(UTC)
    write_empty_managed_checkpoint(engine.managed_root / 'cp-good', 'cp-good', now, 'a' * 64,
                                   master_key=engine.master_key)
    broken = engine.managed_root / 'cp-broken'
    write_empty_managed_checkpoint(broken, 'cp-broken', now, 'f' * 64, master_key=engine.master_key)
    (broken / 'manifest.json').write_bytes(b'not a checkpoint manifest')

    census = engine.artifact_census()

    assert [entry.checkpoint_id for entry in census.entries] == ['cp-good']
    assert {Path(item.path).name for item in census.artifacts} == {'cp-good', 'cp-broken'}
    assert len(census.outcomes) == 1 and census.outcomes[0].path.name == 'cp-broken'
    assert [entry.checkpoint_id for entry in engine.managed_inventory()] == ['cp-good']


@pytest.mark.skipif(os.name == 'nt', reason='native POSIX owner and mode checks')
@pytest.mark.parametrize('existing', [False, True])
def test_default_checkpoint_controls_use_a_private_user_directory(tmp_path, monkeypatch, existing):
    import stat

    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    expected = tmp_path / f'daecore-checkpoint-verification-{os.getuid()}'
    if existing:
        expected.mkdir(mode=0o755)
    with checkpoint_access(tmp_path / 'checkpoint'):
        assert expected.is_dir()
        assert stat.S_IMODE(expected.stat().st_mode) == 0o700
    assert not list((expected / 'work').glob('checkpoint-read-*'))


@pytest.mark.skipif(os.name != 'nt', reason='native Windows directory junctions')
def test_default_checkpoint_controls_refuse_a_linked_temporary_parent(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'untouched').write_bytes(b'keep')
    link = tmp_path / 'daecore-checkpoint-verification'
    def quote(path):
        return "'" + str(path).replace("'", "''") + "'"
    child = subprocess.run([
        'powershell', '-NoProfile', '-NonInteractive', '-Command',
        f'New-Item -ItemType Junction -Path {quote(link)} -Target {quote(outside)} | Out-Null',
    ], capture_output=True, text=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW)
    assert child.returncode == 0, child.stderr
    try:
        with pytest.raises(CheckpointError, match='owned and protected'):
            with checkpoint_access(tmp_path / 'checkpoint'):
                pytest.fail('linked control parent was accepted')
        assert sorted(path.name for path in outside.iterdir()) == ['untouched']
    finally:
        link.rmdir()
