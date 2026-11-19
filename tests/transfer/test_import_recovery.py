"""Crash a real destination interpreter at each publication and cleanup boundary."""
import json

import pytest

from daecore.testing.crashpoints import CRASH_EXIT_CODE
from daecore.transfer.completion import result_path
from tests.transfer._harness import DESTINATION_USER


@pytest.mark.parametrize('crash_at', [
    'import-validated-pre-publish', 'transfer-before-snapshot', 'transfer-published-pre-index',
    'transfer-indexed-pre-verify', 'transfer-verified-pre-seal', 'transfer-sealed-pre-reopen',
    'maintenance-selected-before-reopen', 'maintenance-completed-before-work-release', 'maintenance-reopened',
    'import-reopened-pre-result', 'transfer-reopened-pre-consume', 'import-released-pre-cleanup',
])
def test_interrupted_publication_recovers_at_every_boundary(homes, crash_at) -> None:
    seeded = homes.seed_source()
    homes.retire_on_source(seeded['owned_ids'][0])
    homes.prepare_destination()

    exported, code = homes.export()
    assert exported.ok
    child = homes.import_child(exported.path, code, crash_at=crash_at)
    assert child.returncode == CRASH_EXIT_CODE, child.stderr
    status = homes.maintenance_status()
    if crash_at in {
        'import-validated-pre-publish', 'maintenance-completed-before-work-release', 'maintenance-reopened',
        'import-reopened-pre-result', 'transfer-reopened-pre-consume', 'import-released-pre-cleanup',
    }:
        assert not status.active
    else:
        assert status.active and status.recovery_required
    retry = homes.import_file(exported.path, code)
    if crash_at == 'import-released-pre-cleanup':
        assert retry.refusal_code == 'destination_not_empty'
    else:
        assert retry.verified, retry.to_dict()
    assert not homes.maintenance_status().active
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert sorted(destination['records']) == homes.destination_record_ids(seeded)
    current = {rid for rid, record in destination['records'].items() if record.is_current}
    arrivals = [event for event in destination['event_list'] if event.event_type.value == 'arrived']
    assert len(current) == len(destination['records']) - 1
    assert {event.record_id for event in arrivals} == set(destination['records'])
    assert len(arrivals) == len(destination['records'])
    # One creation per identity, the authored reinforcement, the retirement and arrivals.
    assert destination['events'] == len(seeded['record_ids']) + 2 + len(arrivals)
    (assertion,) = [event for event in destination['event_list'] if event.event_type.value == 'reinforced']
    assert assertion.metadata['lifecycle_credit'] is False
    assert homes.index_memory_ids(homes.destination, DESTINATION_USER) == current
    assert homes.pending_imports() == []
    assert exported.path.is_file()
    record = json.loads(result_path(homes.destination, exported.export_id).read_bytes())
    assert record['verified'] is True and record['export_id'] == exported.export_id

    assert not list((homes.destination / 'work').glob('transfer-rollback-*'))


def test_a_failed_rollback_preserves_the_journal_until_repair(homes) -> None:
    from daecore.transfer import publish as publish_module

    seeded = homes.seed_source()
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()
    ledger_before = homes.ledger_bytes(homes.destination)
    assert ledger_before is not None

    exported, code = homes.export()

    def _explode(*_args, **_kwargs):
        raise RuntimeError('index rebuild exploded')

    def _explode_rollback(*_args, **_kwargs):
        raise RuntimeError('rollback exploded')

    # A scoped patch context, never ``monkeypatch.undo()``: undo would also
    # strip the suite's control-plane isolation and point the second run at
    # the operator's real maintenance state.
    with pytest.MonkeyPatch.context() as patches:
        patches.setattr('daecore.retrieval.rebuild.rebuild_index', _explode)
        patches.setattr(publish_module, 'restore_publication_targets', _explode_rollback)
        outcome = homes.import_file(exported.path, code)

    assert outcome.refusal_code == 'recovery_required'
    status = homes.maintenance_status()
    assert status.active is True and status.recovery_required is True
    assert list((homes.destination / 'work').glob('transfer-rollback-*'))
    assert homes.read_store(homes.destination, DESTINATION_USER)['records']

    resumed = homes.import_file(exported.path, code)

    assert resumed.ok is True, resumed.to_dict()
    assert homes.maintenance_status().active is False
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)
    assert homes.ledger_bytes(homes.destination) == ledger_before
    assert homes.pending_imports() == []


def test_a_failed_operation_lock_at_publication_is_the_operators_error(homes) -> None:
    import errno

    from daecore._exclusive_lock import OperationAdmissionLockError, lock_fault
    from daecore.operations import context as context_module
    from daecore.transfer.contracts import TransferRefusal

    homes.seed_source()
    homes.prepare_destination()
    fault = OperationAdmissionLockError.from_fault('operation admission lock', OSError(errno.EACCES, 'denied'))

    def denied(*, exclusive, timeout_sec):
        raise fault

    exported, code = homes.export()
    def approve(_):
        patches.setattr(context_module, 'acquire_operation_admission_lease', denied)
        return True
    with pytest.MonkeyPatch.context() as patches, pytest.raises(TransferRefusal) as raised:
        homes.import_file(exported.path, code, approve=approve)
    assert lock_fault(raised.value) is fault
    assert homes.maintenance_status().active is False


def test_publication_admission_failures_keep_their_shape_under_cli_dispatch(homes) -> None:
    """A fence refusal stays typed and an interrupt stays an interrupt, even when
    the yielded CLI admission cannot resume afterwards."""
    from daecore.daemon import fence as fence_module
    from daecore.operations import runtime as runtime_module

    seeded = homes.seed_source()
    homes.prepare_destination()
    exported, code = homes.export()

    def _no_resume(*_args, **_kwargs):
        raise RuntimeError('parent admission refused')

    def _barrier(*_args, **_kwargs):
        raise fence_module.MaintenanceFenceError('another maintenance owner holds the barrier')

    with pytest.MonkeyPatch.context() as patches:
        patches.setattr(runtime_module, 'resume_operation_admission', _no_resume)
        patches.setattr(fence_module, 'enter_offline_maintenance', _barrier)
        refused = homes.import_file(exported.path, code)
    assert refused.refusal_code == 'publication_refused', refused.to_dict()
    assert 'barrier' in refused.detail
    assert not homes.pending_imports()

    def _interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as patches:
        patches.setattr(runtime_module, 'resume_operation_admission', _no_resume)
        patches.setattr(fence_module, 'enter_offline_maintenance', _interrupt)
        with pytest.raises(KeyboardInterrupt):
            homes.import_file(exported.path, code)
    assert not homes.pending_imports()

    resumed = homes.import_file(exported.path, code)

    assert resumed.ok is True, resumed.to_dict()
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)


@pytest.mark.usefixtures('offline_store_replacement_authority')
@pytest.mark.parametrize('linked_control', [False, True])
def test_publication_rollback_restores_the_exact_generation_set(tmp_path, linked_control) -> None:
    from types import SimpleNamespace

    from daecore.storage.index.pointer import (
        generation_activation_marker,
        generation_path,
        pointer_path,
    )
    from daecore.transfer.recovery import (
        ROLLBACK_FAMILY,
        restore_publication_targets,
        snapshot_publication_targets,
    )

    home = tmp_path / 'home'
    home.mkdir()
    base = tmp_path / 'external-index' / 'index.db'
    base.parent.mkdir()
    first = generation_path(base, 1)
    second = generation_path(base, 2)
    first.write_bytes(b'first-generation')
    second.write_bytes(b'second-generation')
    pointer_path(base).write_text('pointer-before', encoding='utf-8')
    generation_activation_marker(base).write_text('activation-before', encoding='utf-8')
    config = SimpleNamespace(index_path=str(base))
    journal_id = 'a' * 32
    rollback = ROLLBACK_FAMILY.rollback_dir_path(home, journal_id)
    snapshot_publication_targets(
        config,
        home,
        rollback,
        journal_id=journal_id,
        export_id='b' * 32, manifest_digest='c' * 64, operation_id='d' * 32,
    )

    first.unlink()
    third = generation_path(base, 3)
    third.write_bytes(b'new-generation')
    pointer_path(base).write_text('pointer-after', encoding='utf-8')
    generation_activation_marker(base).write_text('activation-after', encoding='utf-8')

    protected = tmp_path / 'private'
    protected.write_bytes(b'protected original')
    if linked_control:
        for control in (pointer_path(base), generation_activation_marker(base)):
            control.unlink()
            control.hardlink_to(protected)

    restore_publication_targets(home, rollback, journal_id=journal_id)

    assert first.read_bytes() == b'first-generation'
    assert second.read_bytes() == b'second-generation'
    assert not third.exists()
    assert pointer_path(base).read_text(encoding='utf-8') == 'pointer-before'
    assert generation_activation_marker(base).read_text(encoding='utf-8') == 'activation-before'
    assert protected.read_bytes() == b'protected original'


def test_a_destination_that_gains_memory_after_approval_refuses_under_the_fence(homes):
    homes.seed_source()
    homes.prepare_destination()
    exported, code = homes.export()
    planted = []
    def approve(_):
        planted.append(homes.seed_destination_record())
        return True
    outcome = homes.import_file(exported.path, code, approve=approve)
    assert outcome.refusal_code == 'destination_not_empty'
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == planted
    assert not homes.pending_imports() and not homes.maintenance_status().active


def test_a_reopen_failure_after_the_seal_rolls_forward_on_the_next_run(homes) -> None:
    from daecore.daemon import fence as fence_module

    seeded = homes.seed_source()
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()
    ledger_before = homes.ledger_bytes(homes.destination)
    assert ledger_before is not None

    def _explode(self, *_args, **_kwargs):
        raise fence_module.MaintenanceFenceError('reopen exploded')

    exported, code = homes.export()
    with pytest.MonkeyPatch.context() as patches:
        patches.setattr(fence_module.OfflineMaintenanceFence, 'verify_current_and_reopen', _explode)
        outcome = homes.import_file(exported.path, code)

    assert outcome.refusal_code == 'reopen_failed', outcome.to_dict()
    assert 'exploded' in outcome.detail
    status = homes.maintenance_status()
    assert status.active is True and status.recovery_required is True
    assert len(homes.pending_imports()) == 1
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)

    resumed = homes.import_file(exported.path, code)

    assert resumed.ok is True, resumed.to_dict()
    assert resumed.verified is True
    assert homes.maintenance_status().active is False
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)
    assert homes.ledger_bytes(homes.destination) == ledger_before
    assert homes.pending_imports() == []
    assert exported.path.is_file()

def test_recovery_republishes_after_verification_requires_a_rollback(homes, monkeypatch):
    from daecore.transfer import verification

    seeded = homes.seed_source()
    homes.prepare_destination()
    exported, code = homes.export()
    child = homes.import_child(exported.path, code, crash_at='transfer-sealed-pre-reopen')
    assert child.returncode == CRASH_EXIT_CODE, child.stderr
    original = verification.verify_in_fresh_process
    observations = []
    approved = []

    def verify(*args, **kwargs):
        observations.append(kwargs['expected'])
        if not approved:
            raise RuntimeError('verification interrupted')
        return original(*args, **kwargs)

    monkeypatch.setattr(verification, 'verify_in_fresh_process', verify)
    result = homes.import_file(exported.path, code, approve=lambda preview: approved.append(preview) or True)
    assert result.verified, result.to_dict()
    assert len(approved) == 1 and len(observations) >= 2
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)
    assert not homes.pending_imports()
