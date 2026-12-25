"""Actual checkpoint publication leaves only owned, restartable scratch."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import pytest

from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.backup.checkpoint.verify import verify_checkpoint
from daecore.operation_files import collection
from daecore.testing.crashpoints import CRASH_EXIT_CODE
from tests._helpers.processes import PROCESS_START


@pytest.mark.parametrize('boundary', [
    'checkpoint-verified-pre-publish', 'checkpoint-published-pre-event',
])
def test_checkpoint_crash_cleanup_preserves_published_artifacts(tmp_path, boundary):
    home = tmp_path / 'home'
    first = tmp_path / 'first'
    target = tmp_path / 'second'
    CanonicalCheckpointEngine(home, b'c' * 32).create_explicit(first)
    before = {p.relative_to(first): hashlib.sha256(p.read_bytes()).digest()
              for p in first.rglob('*') if p.is_file()}
    child = subprocess.run(
        [sys.executable, '-c',
         PROCESS_START + 'import sys; from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine; '
         'CanonicalCheckpointEngine(sys.argv[1], b"c" * 32).create_explicit(sys.argv[2])',
         str(home), str(target)],
        env={**os.environ, 'DAECORE_HOME': str(home),
             'LOCALAPPDATA': str(tmp_path / 'child-control'),
             'XDG_STATE_HOME': str(tmp_path / 'child-control'),
             'DAECORE_CRASHPOINT': f'drill:{boundary}'},
        capture_output=True, text=True, timeout=30,
    )
    assert child.returncode == CRASH_EXIT_CODE, child.stdout + child.stderr
    groups = [p for p in (home / 'work').iterdir() if p.is_dir()]
    assert len(groups) == 2
    results = collection.collect(home)
    assert [result.status for result in results] == ['removed', 'removed']
    assert all(not group.exists() for group in groups)
    assert before == {p.relative_to(first): hashlib.sha256(p.read_bytes()).digest()
                      for p in first.rglob('*') if p.is_file()}
    assert verify_checkpoint(first, master_key=b'c' * 32).scratch_removed
    assert target.exists() == (boundary == 'checkpoint-published-pre-event')


def test_verification_process_death_leaves_only_disposable_encrypted_scratch(tmp_path):
    from daecore.backup.checkpoint.verify import collect_verification_scratch
    from tests.backup.checkpoint._restore_fixtures import (
        MASTER_KEY,
        _canonical_mutation,
        _seed_project,
    )

    home, target, scratch = tmp_path / 'home', tmp_path / 'checkpoint', tmp_path / 'verification'
    with _canonical_mutation():
        _seed_project(home, 'record', 'checkpoint scratch remains encrypted')
    CanonicalCheckpointEngine(home, MASTER_KEY).create_explicit(target)
    before = {p.relative_to(target): p.read_bytes() for p in target.rglob('*') if p.is_file()}
    code = '''
import os, sys
from daecore.backup.checkpoint import verify
copy = verify._copy_to_scratch
def stop(root, scratch, manifest):
    copy(root, scratch, manifest)
    os._exit(77)
verify._copy_to_scratch = stop
verify.verify_checkpoint(sys.argv[1], master_key=b'r' * 32, scratch_root=sys.argv[2])
'''
    child = subprocess.run([sys.executable, '-c', PROCESS_START + code, str(target), str(scratch)], capture_output=True, text=True, timeout=30)
    assert child.returncode == 77, child.stdout + child.stderr
    encrypted = list(scratch.glob('work/checkpoint-verify-*/payload/canonical/projects/*/store.enc'))
    assert encrypted
    assert all(b'checkpoint scratch remains encrypted' not in p.read_bytes() for p in encrypted)
    assert [r.status for r in collect_verification_scratch(scratch_root=scratch)] == ['removed']
    assert before == {p.relative_to(target): p.read_bytes() for p in target.rglob('*') if p.is_file()}
    assert verify_checkpoint(target, master_key=MASTER_KEY, scratch_root=scratch).scratch_removed


def test_prune_process_death_converges_without_creating_another_checkpoint(tmp_path):
    from tests._helpers.checkpoints import aged_managed_checkpoint

    home = tmp_path / 'home'
    from daecore.security.key_material import resolve_master

    engine = CanonicalCheckpointEngine(home, resolve_master(home=home).key)
    now = datetime.now(UTC)
    for age in (0, 1, 2, 8, 40, 70):
        aged_managed_checkpoint(home, now - timedelta(days=age))
    before = {item.checkpoint_id: item.manifest_digest for item in engine.managed_inventory()}
    code = '''
import sys
from daecore.backup.checkpoint.engine import collect_checkpoint_artifacts
from daecore.operations.contract import Initiator
from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
    collect_checkpoint_artifacts(sys.argv[1])
'''
    child = subprocess.run([sys.executable, '-c', PROCESS_START + code, str(home)], env={
        **os.environ, 'DAECORE_HOME': str(home),
        'DAECORE_CRASHPOINT': 'drill:checkpoint-prune-detached',
    }, capture_output=True, text=True, timeout=30)
    assert child.returncode == CRASH_EXIT_CODE, child.stdout + child.stderr
    assert list((home / 'work').glob('checkpoint-prune-*'))
    assert [r.status for r in collection.collect(home)] == ['removed']
    retained = engine.managed_inventory()
    assert retained and len(retained) < len(before)
    assert all(item.manifest_digest == before[item.checkpoint_id] for item in retained)
