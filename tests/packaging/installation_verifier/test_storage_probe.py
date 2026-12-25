"""Physical evidence must not mistake renamed or unreadable bytes for deletion."""
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from installation_verifier import storage_probe

from daecore.backup.checkpoint.contracts import UnsupportedCheckpointFormat
from daecore.backup.checkpoint.inventory import read_managed
from daecore.backup.checkpoint.verify import load_manifest
from tests._helpers.checkpoints import MASTER_KEY, write_empty_managed_checkpoint


def test_unsupported_fixture_uses_real_refusal_and_disclosure_contracts(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    checkpoint = tmp_path / 'backup'
    write_empty_managed_checkpoint(checkpoint, 'cp-test', datetime.now(UTC), 'a' * 64)
    result = storage_probe.probe('unsupported', root=str(tmp_path), home=str(home), checkpoint=str(checkpoint))
    path = Path(result['path'])
    with pytest.raises(UnsupportedCheckpointFormat, match="cannot read the backup's format"):
        load_manifest(path)
    observed = read_managed(home / 'recovery' / 'checkpoints', MASTER_KEY, home=home)
    item, = observed.artifacts
    assert item.compatibility == 'unsupported' and item.cleanup == 'protected'
    assert storage_probe.checkpoint_digest(path) == result['digest']
    (path / 'manifest.sha256').write_text('changed')
    assert storage_probe.checkpoint_digest(path) != result['digest']


def test_probe_refuses_another_home_or_an_escaping_fixture(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    another = tmp_path / 'another'
    another.mkdir()
    with pytest.raises(ValueError, match='different home'):
        storage_probe.probe('due', root=str(tmp_path), home=str(another))
    with pytest.raises(ValueError, match='escaped'):
        storage_probe.probe('unsupported', root=str(tmp_path), home=str(home),
                            checkpoint=str(tmp_path.parent / 'outside'))
    with pytest.raises(ValueError, match='escaped'):
        storage_probe.probe('unsupported', root=str(tmp_path), home=str(home),
                            checkpoint=str(home / '..' / '..' / 'outside'))


def test_due_fixture_only_removes_saved_scheduler_and_resource_observations(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    for name in ('scheduler_state.json', 'resource-usage.json', 'canonical.db'):
        (home / name).write_bytes(b'kept')
    storage_probe.probe('due', root=str(tmp_path), home=str(home))
    assert [path.name for path in home.iterdir()] == ['canonical.db']
    assert (home / 'canonical.db').read_bytes() == b'kept'


def test_renamed_runtime_is_still_reported_until_physically_removed(tmp_path, artifact_prune_authority):
    from daecore.operation_files.work_area import WorkArea

    home = tmp_path / 'home'
    original = home / 'runtime' / 'daecore-old'
    original.mkdir(parents=True)
    body = original / 'body'
    body.write_bytes(b'old package')
    info = original.stat()
    identity = (info.st_dev, info.st_ino)
    with WorkArea(home).allocate('runtime-prune', reason='test retirement observation') as group:
        group.payload.mkdir()
        destination = group.payload / original.name
        original.rename(destination)
        group.retain('resumable', reason='test retained runtime')
    result = storage_probe.inspect_retirement(home, tmp_path, original, identity)
    assert result == {'locations': [str(destination)], 'physically_absent': False}
    (destination / 'body').unlink()
    destination.rmdir()
    assert storage_probe.inspect_retirement(home, tmp_path, original, identity)['physically_absent']


def test_unreadable_disposal_is_not_a_physical_removal_pass(tmp_path, monkeypatch):
    from daecore.operation_files.work_area import WorkArea

    home = tmp_path / 'home'
    home.mkdir()

    def unreadable(_self):
        raise PermissionError('unreadable publication registry')

    monkeypatch.setattr(WorkArea, 'external_areas', unreadable)
    with pytest.raises(PermissionError):
        storage_probe.inspect_retirement(home, tmp_path, home / 'runtime' / 'old', (1, 2))


def test_checkpoint_digest_refuses_unreadable_descendants(tmp_path, monkeypatch):
    blocked = tmp_path / 'unreadable'
    blocked.mkdir()
    (tmp_path / 'readable').write_bytes(b'not the complete backup')
    scandir = storage_probe.os.scandir

    def read(path):
        if Path(path) == blocked:
            raise PermissionError('cannot read part of the backup')
        return scandir(path)

    monkeypatch.setattr(storage_probe.os, 'scandir', read)
    with pytest.raises(PermissionError):
        storage_probe.checkpoint_digest(tmp_path)


def test_holder_does_not_invent_a_startup_pin(tmp_path, monkeypatch):
    import sys

    monkeypatch.delattr(sys, '_daecore_runtime_pin', raising=False)
    # The predecessor predates the named resource schema constant.
    monkeypatch.delattr('daecore.resources.RESOURCE_SCHEMA_VERSION')
    (tmp_path / 'release').touch()
    storage_probe.hold(str(tmp_path))
    assert json.loads((tmp_path / 'ready.json').read_text())['startup_pin'] is False
    assert json.loads((tmp_path / 'done.json').read_text())['late_import'] is True
