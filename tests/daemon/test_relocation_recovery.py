"""An undone move leaves the original as it was, and never discards a copy that holds more than it."""
from __future__ import annotations

import json
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore import home_pointer
from daecore.daemon.relocation.coordinator import move_home_payload
from daecore.daemon.relocation.copy import read_source_backup, relocation_record_path
from daecore.daemon.relocation.planning import plan_relocate_home
from daecore.daemon.relocation.recovery import HOME_RELOCATION_RECOVERY_ADAPTER as ADAPTER
from daecore.daemon.relocation.state import relocation_staging_path
from daecore.operations.recovery_contracts import OperationRecoveryError, OperationRecoveryRequest
from daecore.relay_support.startup_files import SET_ASIDE_MARKER_NAME
from daecore.storage.database import probe_path_safety

# These tests are about the copy; on one drive a move renames the folder unless told otherwise.
pytestmark = pytest.mark.usefixtures('moves_copy')

_JOURNAL_ID = 'a1b2c3d4e5f60718293a4b5c6d7e8f90'


@pytest.fixture
def relocate_authority():
    from daecore.operations.admission import admit_operation
    from daecore.operations.context import activate_operation_context
    from daecore.operations.contract import Initiator
    from daecore.operations.lease import acquire_operation_admission_lease

    context = admit_operation('daecore.cli.store.relocate.apply', initiator=Initiator.CLI)
    lease = acquire_operation_admission_lease(exclusive=True)
    assert lease is not None
    context.bind_admission_lease(lease)
    context._set_offline_phase('rollback')
    try:
        with activate_operation_context(context):
            yield context
    finally:
        context.close()


def _request(source):
    from daecore.daemon.maintenance.identity import capture_installation_identity
    from daecore.daemon.maintenance.verification import installation_identity_sha256

    config = SimpleNamespace(repo_root=source, memory_root=source / 'memory', index_path=source / 'index.db')
    return config, OperationRecoveryRequest(
        operation_type='daecore.cli.store.relocate.apply', journal_kind='home-relocation-v2',
        journal_id=_JOURNAL_ID, manifest_hash='a' * 64, manifest_phase='cutover',
        frozen_identity_sha256=installation_identity_sha256(capture_installation_identity(config)),
    )


@pytest.fixture
def interrupted_move(tmp_path, monkeypatch):
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    (source / 'memory').mkdir()
    (source / 'memory' / 'records.jsonl').write_bytes(b'{"id":"r1"}\n')
    (source / 'operator-note').write_bytes(b'original')
    (source / 'empty-state').mkdir()
    home_pointer.record_home(source)
    config, request = _request(source)
    moved = move_home_payload(plan_relocate_home(source, target), journal_id=_JOURNAL_ID)
    assert moved.moved, moved.detail
    return config, source, target, request


def _recover(config, request, context):
    plan = ADAPTER.inspect(config, request)
    ADAPTER.apply(config, plan, operation_context=context)
    assert ADAPTER.inspect(config, request).evidence_sha256 == plan.evidence_sha256
    ADAPTER.finalize(config, plan, operation_context=context)
    return plan


def test_rollback_leaves_the_original_untouched_and_sets_the_copy_aside(interrupted_move, relocate_authority):
    config, source, target, request = interrupted_move
    original = source / 'memory/records.jsonl'
    identity, body = original.stat().st_ino, original.read_bytes()
    target_identity = target.stat().st_ino
    # The source was never marked: it stayed the home for the whole interrupted move.
    assert probe_path_safety(source).status == 'safe'
    assert not (source / SET_ASIDE_MARKER_NAME).exists()
    _recover(config, request, relocate_authority)
    assert original.stat().st_ino == identity and original.read_bytes() == body
    assert probe_path_safety(source).status == 'safe'
    assert not (source / SET_ASIDE_MARKER_NAME).exists()
    assert probe_path_safety(target).rule == 'retired-marker'
    assert target.stat().st_ino == target_identity
    assert (target / 'memory/records.jsonl').read_bytes() == body
    record = read_source_backup(source, journal_id=request.journal_id)
    assert record['phase'] == 'rolled-back'
    assert record['retained_target']['disposition'] == 'redundant'
    _recover(config, request, relocate_authority)
    assert original.stat().st_ino == identity


@pytest.mark.parametrize('change', ['extra', 'divergent', 'corrupt-receipt', 'unsealed-receipt', 'corrupt-marker'])
def test_rollback_preserves_every_changed_target_in_place(interrupted_move, relocate_authority, change):
    config, source, target, request = interrupted_move
    path, body = {
        'extra': ('extra.txt', b'accepted later data'),
        'divergent': ('operator-note', b'new note'),
        'corrupt-receipt': ('relocation.json', b'{'),
        'unsealed-receipt': ('relocation.json', b'{"target":"unsealed"}'),
        'corrupt-marker': (SET_ASIDE_MARKER_NAME, b'broken marker'),
    }[change]
    (target / path).write_bytes(body)
    identity = target.stat().st_ino
    _recover(config, request, relocate_authority)
    assert target.stat().st_ino == identity
    assert (target / path).read_bytes() == body
    assert probe_path_safety(target).rule == 'retired-marker'
    assert (source / 'operator-note').read_bytes() == b'original'
    record = read_source_backup(source, journal_id=request.journal_id)
    if change in {'extra', 'divergent'}:
        assert record['retained_target']['disposition'] == 'preserved'


@pytest.mark.parametrize('change', ['bytes', 'missing', 'empty-directory'])
def test_a_source_that_changed_stays_the_home_and_the_copy_that_differs_is_kept(
    interrupted_move, relocate_authority, change,
):
    """The source is the live home throughout, so recovery never overwrites it or judges it.

    The copy no longer holds only what its source holds, so it is kept for review, not discarded.
    """
    config, source, target, request = interrupted_move
    if change == 'bytes':
        (source / 'operator-note').write_bytes(b'later source data')
    elif change == 'missing':
        (source / 'operator-note').unlink()
    else:
        (source / 'empty-state').rmdir()

    def payload(root):
        return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob('*')
                if path.is_file() and path.name != SET_ASIDE_MARKER_NAME}

    before = payload(source), payload(target)
    _recover(config, request, relocate_authority)
    assert (payload(source), payload(target)) == before
    assert probe_path_safety(source).status == 'safe'
    assert probe_path_safety(target).rule == 'retired-marker'
    record = read_source_backup(source, journal_id=request.journal_id)
    assert record['retained_target']['disposition'] == 'preserved'


def test_a_marker_someone_placed_in_the_source_stops_recovery_without_changing_either_copy(
    interrupted_move, relocate_authority,
):
    config, source, target, request = interrupted_move
    plan = ADAPTER.inspect(config, request)
    (source / SET_ASIDE_MARKER_NAME).write_bytes(b'{')
    before = {str(path): path.read_bytes() for root in (source, target) for path in root.rglob('*') if path.is_file()}
    with pytest.raises(OperationRecoveryError):
        ADAPTER.apply(config, plan, operation_context=relocate_authority)
    assert {str(path): path.read_bytes() for root in (source, target) for path in root.rglob('*') if path.is_file()} == before


def test_changed_target_after_adjudication_requires_a_new_plan(interrupted_move, relocate_authority):
    config, source, target, request = interrupted_move
    plan = ADAPTER.inspect(config, request)
    (target / 'operator-note').write_bytes(b'later')
    with pytest.raises(OperationRecoveryError, match='changed after adjudication'):
        ADAPTER.apply(config, plan, operation_context=relocate_authority)
    assert probe_path_safety(source).status == 'safe'
    _recover(config, request, relocate_authority)
    assert (target / 'operator-note').read_bytes() == b'later'


def test_foreign_target_is_never_modified(interrupted_move, relocate_authority):
    config, source, target, request = interrupted_move
    saved = target.with_name('saved-copy')
    target.rename(saved)
    target.mkdir()
    (target / 'foreign').write_bytes(b'belongs to someone else')
    _recover(config, request, relocate_authority)
    assert list(target.iterdir()) == [target / 'foreign']
    assert (target / 'foreign').read_bytes() == b'belongs to someone else'
    assert (saved / 'operator-note').read_bytes() == b'original'
    assert read_source_backup(source, journal_id=request.journal_id)['retained_target']['disposition'] == 'foreign'


def test_interrupted_copy_keeps_complete_source_and_partial_staging(tmp_path, monkeypatch, relocate_authority):
    from daecore.daemon.relocation import state as relocation_state

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    (source / 'note').write_bytes(b'complete original')
    home_pointer.record_home(source)
    config, request = _request(source)

    def fail_copy(_source, staging, **_kwargs):
        (staging / 'note').write_bytes(b'partial')
        raise OSError('interrupted copy')

    monkeypatch.setattr(relocation_state, 'copy_relocation_payload', fail_copy)
    with pytest.raises(OSError, match='interrupted copy'):
        move_home_payload(plan_relocate_home(source, target), journal_id=_JOURNAL_ID)
    staging = relocation_staging_path(target)
    identity = staging.stat().st_ino
    _recover(config, request, relocate_authority)
    assert (source / 'note').read_bytes() == b'complete original'
    assert staging.stat().st_ino == identity
    assert (staging / 'note').read_bytes() == b'partial'
    assert probe_path_safety(staging).rule == 'retired-marker'
    assert not target.exists()


def test_recovery_diagnostics_can_change_without_modifying_data_authority(interrupted_move, relocate_authority, monkeypatch):
    from daecore.operations.trace import emit_operation_event

    config, source, _target, request = interrupted_move
    home_pointer.record_home(source)
    before = ADAPTER.inspect(config, request)
    emit_operation_event('operation.started', relocate_authority)
    names = ('daemon.lock', 'daemon_events.jsonl', 'daemon_events.jsonl.1',
             'command-history.jsonl', 'command-history.jsonl.1', 'runtime-verified.json')
    for name in names:
        (source / name).write_bytes(b'current recovery diagnostics')
    assert ADAPTER.inspect(config, request).artifact_sha256 == before.artifact_sha256
    _recover(config, request, relocate_authority)
    assert all((source / name).read_bytes() == b'current recovery diagnostics' for name in names)


@pytest.mark.parametrize('damage', ['size', 'depth', 'integer', 'missing'])
def test_unreadable_external_evidence_has_bounded_typed_refusal(interrupted_move, damage):
    from daecore.daemon.relocation.state import RELOCATION_METADATA_MAX_BYTES

    config, source, target, request = interrupted_move
    payload = relocation_record_path(request.journal_id) / 'payload'
    if damage == 'missing':
        payload.unlink()
    elif damage == 'size':
        with payload.open('wb') as stream:
            stream.truncate(RELOCATION_METADATA_MAX_BYTES + 1)
    elif damage == 'depth':
        payload.write_bytes(b'[' * 50000 + b']' * 50000)
    else:
        payload.write_bytes(b'{"n":' + b'9' * 5000 + b'}')
    with pytest.raises(OperationRecoveryError):
        ADAPTER.inspect(config, request)
    assert (source / 'operator-note').read_bytes() == (target / 'operator-note').read_bytes() == b'original'


def test_another_journal_and_neighboring_copy_never_grant_recovery(interrupted_move):
    config, source, target, request = interrupted_move
    neighbor = source.with_name('source.backup-unowned')
    neighbor.mkdir()
    (neighbor / SET_ASIDE_MARKER_NAME).write_bytes((target / 'relocation.json').read_bytes())
    with pytest.raises(OperationRecoveryError):
        ADAPTER.inspect(config, replace(request, journal_id='f' * 32))
    assert ADAPTER.inspect(config, request).disposition == 'roll_back'
    assert target.is_dir()


@pytest.mark.parametrize('redirect', ['root', 'child'])
def test_source_directory_redirection_refuses_recovery(interrupted_move, relocate_authority, redirect):
    config, source, _target, request = interrupted_move
    plan = ADAPTER.inspect(config, request)
    path = source if redirect == 'root' else source / 'memory'
    saved = path.with_name(path.name + '-saved')
    path.rename(saved)
    if os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(str(saved), str(path))
    else:
        path.symlink_to(saved, target_is_directory=True)
    with pytest.raises(OperationRecoveryError):
        ADAPTER.apply(config, plan, operation_context=relocate_authority)
    assert (saved / 'records.jsonl' if redirect == 'child' else saved / 'memory/records.jsonl').read_bytes() == b'{"id":"r1"}\n'


def test_recovery_uses_external_record_even_when_target_metadata_is_damaged(interrupted_move, monkeypatch):
    from daecore.operations.recovery import operation_recovery_config

    _config, source, target, request = interrupted_move
    (target / 'relocation.json').write_bytes(b'unreadable')
    monkeypatch.setenv('DAECORE_HOME', str(target))
    config = operation_recovery_config(operation_type=request.operation_type, journal_kind=request.journal_kind,
                                       journal_id=request.journal_id)
    assert config.repo_root == source
    assert os.environ['DAECORE_HOME'] == str(source)


def test_recovery_rejects_invalid_record_before_rebinding_process(interrupted_move, monkeypatch):
    _config, source, target, request = interrupted_move
    payload = relocation_record_path(request.journal_id) / 'payload'
    raw = json.loads(payload.read_bytes())
    raw['source'] = str(source.with_name('unrelated'))
    payload.write_text(json.dumps(raw), encoding='utf-8')
    monkeypatch.setenv('DAECORE_HOME', str(target))
    with pytest.raises(OperationRecoveryError):
        ADAPTER.recovery_config(request.journal_id)
    assert os.environ['DAECORE_HOME'] == str(target)


def test_frozen_identity_and_runtime_identity_are_both_required(interrupted_move, monkeypatch):
    from daecore.daemon import identity

    config, _source, _target, request = interrupted_move
    with pytest.raises(OperationRecoveryError, match='frozen installation identity'):
        ADAPTER.inspect(config, replace(request, frozen_identity_sha256='f' * 64))
    monkeypatch.setattr(identity, 'runtime_fingerprint', lambda: 'e' * 32)
    with pytest.raises(OperationRecoveryError, match='original runtime'):
        ADAPTER.inspect(config, request)
