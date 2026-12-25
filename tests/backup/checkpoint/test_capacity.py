"""Real checkpoint copies refuse or reclaim before allocating their payload."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import disk_capacity
from daecore.backup.checkpoint.contracts import CheckpointError, CheckpointScratchUnavailable
from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.backup.checkpoint.verify import verify_checkpoint
from daecore.operation_files.work_area import WorkArea
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from daecore.security.key_material import resolve_master
from tests._helpers.checkpoints import MASTER_KEY, seed_governed_state

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.mark.parametrize('phase', ['source', 'publication'])
@pytest.mark.parametrize('space', ['reclaimable', 'still-short', 'unknown'])
def test_checkpoint_capacity_keeps_recovery_floor_and_remeasures(tmp_path, monkeypatch, phase, space):
    home, target = tmp_path / 'home', tmp_path / 'export' / 'checkpoint'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    key = bytes(resolve_master(home=home).key)
    seed_governed_state(home, master_key=key)
    engine = CanonicalCheckpointEngine(home, key)
    retained = engine.ensure_pre_mutation()
    retained_files = {path.relative_to(retained.path): path.read_bytes()
                      for path in retained.path.rglob('*') if path.is_file()}
    with WorkArea(home).allocate('capacity-proof', reason='finished copy', cleanup_on_exit=False) as work:
        work.payload.write_bytes(b'eligible disposable bytes')
    pressured = home if phase == 'source' else target.parent
    probes = []

    def free(path):
        if path != pressured:
            return SimpleNamespace(free=1 << 40)
        probes.append(path)
        if space == 'unknown':
            raise OSError('volume unavailable')
        return SimpleNamespace(free=1 << 40 if space == 'reclaimable' and not work.path.exists() else 0)

    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', free)
    with operation_scope(INTERNAL_OPERATION_TYPES['recovery-checkpoint-create'], initiator=Initiator.INTERNAL):
        if space == 'reclaimable':
            result = engine.create_explicit(target)
            assert result.meta_included and result.path == target
        else:
            with pytest.raises(CheckpointError, match='capacity cannot be measured|additional bytes'):
                engine.create_explicit(target)
            assert not target.exists()
    assert len(probes) == (1 if space == 'unknown' else 2)
    assert work.path.exists() is (space == 'unknown')
    assert retained_files == {path.relative_to(retained.path): path.read_bytes()
                              for path in retained.path.rglob('*') if path.is_file()}


def test_independent_verification_does_not_delete_home_artifacts_on_pressure(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    seed_governed_state(home)
    checkpoint = CanonicalCheckpointEngine(home, MASTER_KEY).create_explicit(tmp_path / 'checkpoint')
    with WorkArea(home).allocate('capacity-proof', reason='finished copy', cleanup_on_exit=False) as work:
        work.payload.write_bytes(b'readonly verification cannot remove this')
    before = work.payload.read_bytes()
    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', lambda path: SimpleNamespace(free=0))
    with operation_scope(INTERNAL_OPERATION_TYPES['recovery-checkpoint-verify'], initiator=Initiator.INTERNAL):
        with pytest.raises(CheckpointScratchUnavailable, match='insufficient space'):
            verify_checkpoint(checkpoint.path, master_key=MASTER_KEY, scratch_root=tmp_path / 'scratch')
    assert work.payload.read_bytes() == before
    assert not (home / 'prune_audit.jsonl').exists()


def test_copy_measurement_does_not_hide_an_unreadable_optional_sidecar(tmp_path, monkeypatch):
    sidecar = tmp_path / 'store.enc-wal'
    stat = Path.stat

    def unreadable(path, *args, **kwargs):
        if path == sidecar:
            raise PermissionError('sidecar cannot be inspected')
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', unreadable)
    with pytest.raises(PermissionError, match='sidecar cannot be inspected'):
        disk_capacity.logical_file_bytes((tmp_path / 'absent.enc', sidecar))
