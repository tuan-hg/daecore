"""Configuration retirement is exact, replayable, and owned by normal update."""
import hashlib
import tomllib

import pytest

from daecore.config import update
from daecore.config.authority import authority_config_path
from daecore.config.schema import ConfigError


def test_retirement_preserves_current_values_and_comments():
    original = b'''# Keep the operator's notes.
schema_version = 2
[fusion]
mode = "tm2c2"
alpha = 0.3
rrf_k = 12
[recall.cross_workspace]
default = "all"
[ignore] # Keep this comment too.
patterns = ["scratch/"]
[[workspace."ws-a".sources]]
name = "notes"
path = "docs"
reconstitute = true
'''
    current = update._retire_settings(original)
    data = tomllib.loads(current.decode())
    assert 'fusion' not in data and 'recall' not in data
    assert data['workspace']['ws-a']['sources'] == [{'name': 'notes', 'path': 'docs'}]
    assert data['ignore'] == {'patterns': ['scratch/']}
    assert b"# Keep the operator's notes." in current
    assert b'# Keep this comment too.' in current
    assert update._retire_settings(current) == current


@pytest.mark.parametrize('invalid', [
    '[fusion', '[fusion]\nmode = ["rrf"]', '[fusion]\nmode = "misspelled"',
    '[fusion]\nalpha = true', '[fusion]\nalpha = nan', '[fusion]\nalpha = 2',
    '[fusion]\nrrf_k = 0', '[fusion]\nrrf_k = true', '[fusion]\nunknown = 1',
    '[recall.cross_workspace]\ndefault = ["all"]',
    '[recall.cross_workspace]\ndefault = "misspelled"',
    '[recall]\nunknown = true', '[unknown]\nvalue = 1',
    '[[workspace."ws-a".sources]]\nname="notes"\npath="docs"\nreconstitute="yes"',
])
def test_retirement_cannot_hide_invalid_configuration(invalid):
    with pytest.raises(ConfigError):
        update._retire_settings(('schema_version = 2\n' + invalid + '\n').encode())


@pytest.fixture
def captured(tmp_path, request):
    active = authority_config_path()
    recovery = active.with_name('daecore.toml.last-valid')
    original = b'# Active comments\nschema_version = 2\n[fusion]\nmode="rrf"\n'
    previous = b'# Previous valid save\nschema_version = 2\n' if getattr(request, 'param', True) else None
    active.write_bytes(original)
    if previous is not None:
        recovery.write_bytes(previous)
    preimage = tmp_path / 'preimage'
    preimage.mkdir()
    update.snapshot_configuration(preimage, expected_active_sha256=hashlib.sha256(original).hexdigest())
    return preimage, active, recovery, original, previous


@pytest.mark.usefixtures('configuration_authority')
@pytest.mark.parametrize('captured', [True, False], indirect=True, ids=['previous-save', 'no-previous-save'])
def test_interrupted_pair_can_resume_or_restore_exact_preimage(captured, monkeypatch):
    preimage, active, recovery, original, previous = captured
    write = update.atomic_write_bytes
    writes = []

    def fail_second(path, payload):
        writes.append(path)
        return False if len(writes) == 2 else write(path, payload)

    monkeypatch.setattr(update, 'atomic_write_bytes', fail_second)
    with pytest.raises(OSError, match='could not write'):
        update.apply_configuration(preimage)
    assert active.read_bytes() != original
    assert not recovery.exists()
    claim = preimage.parent / 'configuration-claims' / recovery.name
    assert (claim.read_bytes() if claim.exists() else None) == previous
    update.apply_configuration(preimage)
    assert active.read_bytes() == recovery.read_bytes() == update._retire_settings(original)
    update.apply_configuration(preimage, rollback=True)
    assert active.read_bytes() == original
    assert (recovery.read_bytes() if recovery.exists() else None) == previous


@pytest.mark.usefixtures('configuration_authority')
def test_update_preserves_an_unrelated_operator_save(captured):
    preimage, active, recovery, _original, previous = captured
    authored = b'# Saved while update was running\nschema_version=2\n'
    active.write_bytes(authored)
    for rollback in (False, True):
        with pytest.raises(ConfigError, match='outside the update'):
            update.apply_configuration(preimage, rollback=rollback)
        assert active.read_bytes() == authored
        assert recovery.read_bytes() == previous


def test_snapshot_refuses_a_save_after_fence_identity_was_captured(tmp_path):
    active = authority_config_path()
    active.write_bytes(b'schema_version=2\n')
    preimage = tmp_path / 'preimage'
    preimage.mkdir()
    with pytest.raises(ConfigError, match='after update fencing'):
        update.snapshot_configuration(preimage, expected_active_sha256='0' * 64)
    assert active.read_bytes() == b'schema_version=2\n'


def test_snapshot_cannot_seal_an_unflushed_configuration(tmp_path, monkeypatch):
    active = authority_config_path()
    original = b'schema_version=2\n[fusion]\nmode="rrf"\n'
    active.write_bytes(original)
    preimage = tmp_path / 'preimage'
    preimage.mkdir()
    monkeypatch.setattr(update, 'atomic_write_bytes', lambda *a: False)
    with pytest.raises(OSError, match='could not seal'):
        update.snapshot_configuration(preimage, expected_active_sha256=hashlib.sha256(original).hexdigest())
    assert active.read_bytes() == original


def test_update_config_preparation_is_read_only(captured):
    _preimage, active, recovery, original, previous = captured
    config = update.prepare_configuration().config
    assert config.config_path == active
    assert active.read_bytes() == original
    assert recovery.read_bytes() == previous


@pytest.mark.usefixtures('configuration_authority')
def test_recovery_copy_conversion_is_not_skipped_when_active_is_current(captured):
    preimage, active, recovery, original, _previous = captured
    current = update._retire_settings(original)
    active.write_bytes(current)
    recovery.write_bytes(original)
    assert update.prepare_configuration().requires_conversion
    # Capture a new transaction with the current active bytes.
    preimage = preimage.parent / 'next-preimage'
    preimage.mkdir()
    update.snapshot_configuration(preimage, expected_active_sha256=hashlib.sha256(current).hexdigest())
    update.apply_configuration(preimage)
    assert active.read_bytes() == recovery.read_bytes() == current
    assert not update.prepare_configuration().requires_conversion
    update.apply_configuration(preimage, rollback=True)
    assert active.read_bytes() == current and recovery.read_bytes() == original


def test_different_current_recovery_copy_does_not_request_an_offline_migration():
    active = authority_config_path()
    recovery = active.with_name('daecore.toml.last-valid')
    active.write_bytes(b'# Authored after the last successful load\nschema_version=2\n')
    recovery.write_bytes(b'# Prior current configuration\nschema_version=2\n')
    assert not update.prepare_configuration().requires_conversion
    assert recovery.read_bytes() != active.read_bytes()


@pytest.mark.usefixtures('configuration_authority')
@pytest.mark.parametrize('moment', ['before-claim', 'before-publication'])
def test_editor_save_during_publication_is_preserved(captured, monkeypatch, moment):
    from pathlib import Path

    preimage, active, _recovery, _original, _previous = captured
    authored = b'# Saved during publication\nschema_version=2\n'
    saved = []
    if moment == 'before-claim':
        rename = Path.rename

        def save_before_claim(path, destination):
            if path == active and not saved:
                active.write_bytes(authored)
                saved.append(True)
            return rename(path, destination)

        monkeypatch.setattr(Path, 'rename', save_before_claim)
    else:
        write = update.atomic_write_bytes

        def save_before_publication(path, payload):
            if path.name == active.name + '.next' and not saved:
                active.write_bytes(authored)
                saved.append(True)
            return write(path, payload)

        monkeypatch.setattr(update, 'atomic_write_bytes', save_before_publication)
    with pytest.raises(ConfigError, match='changed'):
        update.apply_configuration(preimage)
    assert saved and active.read_bytes() == authored
    with pytest.raises(ConfigError, match='changed'):
        update.apply_configuration(preimage, rollback=True)
    assert active.read_bytes() == authored


@pytest.mark.usefixtures('configuration_authority')
@pytest.mark.parametrize('phase', ['claim', 'fsynced-pending'])
@pytest.mark.parametrize('rollback', [False, True])
def test_process_death_uses_sealed_config_and_replays(captured, phase, rollback):
    import subprocess
    import sys

    preimage, active, recovery, original, previous = captured
    child = '''
import os
import sys
from pathlib import Path
from daecore.config import update
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
preimage, active, phase = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
rename, write = Path.rename, update.atomic_write_bytes
def interrupt_rename(path, destination):
    result = rename(path, destination)
    if phase == 'claim' and path == active:
        os._exit(73)
    return result
def interrupt_write(path, payload):
    result = write(path, payload)
    if phase == 'fsynced-pending' and path.name == active.name + '.next':
        os._exit(73)
    return result
Path.rename = interrupt_rename
update.atomic_write_bytes = interrupt_write
with operation_scope(INTERNAL_OPERATION_TYPES['configuration-mutation'], initiator=Initiator.INTERNAL):
    update.apply_configuration(preimage)
'''
    result = subprocess.run(
        [sys.executable, '-c', child, str(preimage), str(active), phase],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 73, result.stderr
    assert not active.exists()
    prepared = update.prepare_configuration(preimage=preimage)
    assert prepared.active_sha256 == hashlib.sha256(original).hexdigest()
    assert prepared.config.config_path == active
    update.apply_configuration(preimage, rollback=rollback)
    assert active.read_bytes() == (original if rollback else update._retire_settings(original))
    assert recovery.read_bytes() == (previous if rollback else active.read_bytes())
    update.cleanup_configuration(preimage)
    assert not (preimage.parent / 'configuration-claims').exists()


@pytest.mark.usefixtures('configuration_authority')
def test_two_editor_saves_survive_refused_rollback_and_cleanup(captured, monkeypatch):
    from pathlib import Path

    preimage, active, _recovery, _original, _previous = captured
    first = b'schema_version=2\n# First save\n'
    second = b'schema_version=2\n# Second save\n'
    rename = Path.rename

    def concurrent_saves(path, destination):
        if path == active:
            active.write_bytes(first)
            result = rename(path, destination)
            active.write_bytes(second)
            return result
        return rename(path, destination)

    monkeypatch.setattr(Path, 'rename', concurrent_saves)
    with pytest.raises(ConfigError, match='changed'):
        update.apply_configuration(preimage)
    with pytest.raises(ConfigError, match='changed'):
        update.apply_configuration(preimage, rollback=True)
    with pytest.raises(ConfigError, match='changed'):
        update.cleanup_configuration(preimage)
    assert active.read_bytes() == second
    assert (preimage.parent / 'configuration-claims' / active.name).read_bytes() == first
