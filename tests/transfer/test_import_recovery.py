"""Crash a real destination interpreter at each publication and cleanup boundary."""
import json

import pytest

from daecore.testing.crashpoints import CRASH_EXIT_CODE
from daecore.transfer.completion import result_path
from tests.transfer._harness import DESTINATION_USER


@pytest.mark.parametrize('crash_at', [
    'import-validated-pre-publish', 'transfer-before-snapshot', 'import-checkpoint-pinned', 'transfer-published-pre-index',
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
    if crash_at == 'import-checkpoint-pinned':
        import time

        from daecore.backup.checkpoint.contracts import checkpoint_reference
        from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
        from daecore.operation_files.work_area import WorkArea

        with homes.as_destination():
            engine = CanonicalCheckpointEngine(homes.destination, homes.destination_master())
            pins = WorkArea(homes.destination).retained_references('transfer-rollback', deadline=time.monotonic() + 5)
            assert len(pins) == 1
            assert any(checkpoint_reference(entry.checkpoint_id, entry.manifest_digest) in pins
                       for entry in engine.managed_inventory())
        assert not homes.read_store(homes.destination, DESTINATION_USER)['records']
    status = homes.maintenance_status()
    if crash_at in {
        'import-validated-pre-publish', 'maintenance-completed-before-work-release', 'maintenance-reopened',
        'import-reopened-pre-result', 'transfer-reopened-pre-consume', 'import-released-pre-cleanup',
    }:
        assert not status.active
    else:
        assert status.active and status.recovery_required
    retry = homes.import_file(exported.path, code)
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
    assert [event.event_type.value for event in destination['event_list']].count('reinforced') == 1
    assert homes.index_memory_ids(homes.destination, DESTINATION_USER) == current
    assert homes.pending_imports() == []
    assert exported.path.is_file()
    record = json.loads(result_path(homes.destination, exported.export_id).read_bytes())
    assert record['verified'] is True and record['export_id'] == exported.export_id

    assert not list((homes.destination / 'work').glob('transfer-rollback-*'))


@pytest.mark.parametrize('serving_index', [False, True])
def test_recovery_reads_only_immutable_rollback_evidence(homes, monkeypatch, serving_index):
    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery
    from daecore.storage import database
    from daecore.transfer import journal

    homes.seed_source(owned=1, imported=False)
    homes.prepare_destination()
    if serving_index:
        from daecore.operations.contract import Initiator
        from daecore.operations.runtime import operation_scope
        from daecore.retrieval.rebuild import rebuild_index
        from daecore.workspace.registry import load_registry

        with homes.receiving() as config, operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
            rebuild_index(config, load_registry(), cold=True, persist_workspace_availability=False)
    exported, code = homes.export()
    assert exported.ok, exported.to_dict()
    child = homes.import_child(exported.path, code, crash_at='import-index-descriptor-committed')
    assert child.returncode == CRASH_EXIT_CODE, child.stderr
    group, = (homes.destination / 'work').glob('transfer-rollback-*')
    evidence = group / 'payload'
    opens = []
    opening = database.open_encrypted_db

    def observe_open(path, key, **options):
        if path.is_relative_to(evidence):
            opens.append(path)
            assert options.get('mode') == 'snapshot-ro'
        return opening(path, key, **options)

    restore = journal.restore_publication_targets
    before = journal.ROLLBACK_FAMILY.snapshot_sha256(evidence)
    observed = []

    def observe_restore(home, directory, *, journal_id):
        assert directory == evidence
        restore(home, directory, journal_id=journal_id)
        observed.append(journal.ROLLBACK_FAMILY.snapshot_sha256(directory))

    monkeypatch.setattr(database, 'open_encrypted_db', observe_open)
    monkeypatch.setattr(journal, 'restore_publication_targets', observe_restore)
    with homes.receiving() as config:
        result = attempt_automatic_maintenance_recovery(config_override=config, restart_daemon=False)
    assert result.recovered, result
    assert opens and observed == [before]
    assert not homes.maintenance_status().active


@pytest.fixture
def sealed_import(homes, monkeypatch):
    from daecore.transfer import verification

    homes.seed_source(owned=1, imported=False)
    homes.prepare_destination()
    exported, code = homes.export()
    assert exported.ok
    child = homes.import_child(exported.path, code, crash_at='transfer-sealed-pre-reopen')
    assert child.returncode == CRASH_EXIT_CODE, child.stderr

    entries = []
    verify = verification.verify_in_fresh_process

    def counted(home, **kwargs):
        entries.append(home)
        return verify(home, **kwargs)

    monkeypatch.setattr(verification, 'verify_in_fresh_process', counted)
    return exported, entries


def test_sealed_recovery_verifies_once_before_reopen(homes, sealed_import):
    from daecore.daemon.automatic_recovery import (
        AutomaticRecoveryState,
        attempt_automatic_maintenance_recovery,
    )
    from daecore.daemon.maintenance.completion import collect_completed_operation_work
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    exported, entries = sealed_import
    with homes.receiving() as config:
        first = attempt_automatic_maintenance_recovery(config_override=config, restart_daemon=False)
        assert first.recovered, first
        assert entries == [homes.destination]
        with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
            assert all(item.status in {'absent', 'removed'} for item in collect_completed_operation_work(homes.destination))
        result = result_path(homes.destination, exported.export_id)
        saved = result.read_bytes(), result.stat().st_mtime_ns
        second = attempt_automatic_maintenance_recovery(config_override=config, restart_daemon=False)
        assert second.state is AutomaticRecoveryState.NOT_NEEDED
        assert entries == [homes.destination]
        assert (result.read_bytes(), result.stat().st_mtime_ns) == saved


def _change_result(homes, counter):
    from contextlib import closing

    from daecore.paths import import_state_paths
    from daecore.security.key_material import derive_transfer_key
    from daecore.storage.database import open_encrypted_db

    state, = import_state_paths(homes.destination)
    with closing(open_encrypted_db(state, derive_transfer_key(homes.destination_master()))) as db:
        result = json.loads(db.execute('SELECT result FROM job WHERE id=1').fetchone()[0])
        result[counter] += 1
        db.execute('UPDATE job SET result=? WHERE id=1', (json.dumps(result),))
        db.commit()


@pytest.mark.parametrize(('change', 'refusal', 'checks'), [
    ('unbound', None, 2),
    ('journal', 'journal differs', 1),
    ('seal', 'evidence changed after adjudication', 2),
    ('counts', 'saved import counts disagree with the export or index', 1),
])
def test_sealed_recovery_verifies_again_without_an_exact_binding(homes, sealed_import, change, refusal, checks):
    from dataclasses import fields

    from daecore.daemon.recovery import recover_offline_maintenance
    from daecore.operations.recovery import apply_operation_recovery
    from daecore.operations.recovery_contracts import OperationRecoveryError, OperationRecoveryPlan
    from daecore.operations.runtime import recovery_operation_scope
    from daecore.transfer.journal import ROLLBACK_FAMILY
    from daecore.transfer.recovery import TRANSFER_PUBLICATION_RECOVERY_ADAPTER

    _, entries = sealed_import
    with homes.receiving() as config:
        decision = recover_offline_maintenance(config, apply=False, restart_daemon=False)
        plan = decision.operation_plan
        assert plan.disposition == 'roll_forward' and entries == [homes.destination]
        if change == 'unbound':
            unbound = OperationRecoveryPlan(**{f.name: getattr(plan, f.name) for f in fields(OperationRecoveryPlan)})
            checked = TRANSFER_PUBLICATION_RECOVERY_ADAPTER.reinspect(config, unbound)
            assert checked.evidence_sha256 == plan.evidence_sha256
        else:
            if change == 'journal':
                journal = ROLLBACK_FAMILY.rollback_dir_path(homes.destination, plan.request.journal_id)
                (journal / 'additional-evidence').write_bytes(b'changed after adjudication')
            else:
                # A valid summary change reaches re-verification. An impossible index count fails earlier.
                _change_result(homes, 'removed_links' if change == 'seal' else 'index_chunk_count')
            with recovery_operation_scope(
                decision.operation_type, expected_correlation_id=decision.expected_correlation_id,
            ) as operation, pytest.raises(OperationRecoveryError, match=refusal):
                apply_operation_recovery(config, plan, operation_context=operation, recovery_fence=None)
            assert homes.maintenance_status().active and homes.pending_imports()
        assert entries == [homes.destination] * checks
        if change == 'journal':
            from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery
            population = homes.read_store(homes.destination, DESTINATION_USER)
            result = attempt_automatic_maintenance_recovery(config_override=config, restart_daemon=False)
            assert not result.recovered and 'journal differs' in result.reason
            assert homes.maintenance_status().active and homes.pending_imports()
            assert homes.read_store(homes.destination, DESTINATION_USER) == population
            assert not list((homes.destination / 'imports').glob('*.json'))


def test_a_failed_rollback_preserves_the_journal_until_repair(homes) -> None:
    from daecore.transfer import journal

    seeded = homes.seed_source()
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()
    ledger_before = homes.ledger_bytes(homes.destination)
    assert ledger_before is not None

    exported, code = homes.export()

    def _explode(*_args, **_kwargs):
        raise RuntimeError('search projection interrupted')

    def _explode_rollback(*_args, **_kwargs):
        raise RuntimeError('rollback exploded')

    # A scoped patch context, never ``monkeypatch.undo()``: undo would also
    # strip the suite's control-plane isolation and point the second run at
    # the operator's real maintenance state.
    with pytest.MonkeyPatch.context() as patches:
        patches.setattr('daecore.transfer.index_additions.project_additions', _explode)
        patches.setattr(journal, 'restore_publication_targets', _explode_rollback)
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


def test_changed_decisions_require_new_approval_outside_the_fence(homes):
    from tests.transfer._harness import OWNED_CONTENTS

    homes.seed_source(owned=2, imported=False)
    homes.prepare_destination()
    exported, code = homes.export()
    previews = []
    planted = []

    def approve(preview):
        assert not homes.maintenance_status().active
        previews.append((preview.new_records, preview.already_here))
        if len(previews) == 1:
            planted.append(homes.seed_destination_record(OWNED_CONTENTS[0]))
            return True
        return False

    outcome = homes.import_file(exported.path, code, approve=approve)
    assert previews == [(2, 0), (1, 1)]
    assert outcome.refusal_code == 'declined'
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == planted
    assert not homes.pending_imports() and not homes.maintenance_status().active


def test_interrupt_after_seal_commit_leaves_cutover_and_recovers_once(homes, monkeypatch):
    from daecore.transfer import verification
    from daecore.transfer.import_job import ImportJob

    homes.seed_source(owned=1, imported=False)
    homes.prepare_destination()
    exported, code = homes.export()
    record = ImportJob.record_verified

    def interrupted(job, **kwargs):
        record(job, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(ImportJob, 'record_verified', interrupted)
        with pytest.raises(KeyboardInterrupt):
            homes.import_file(exported.path, code)
    assert homes.maintenance_status().active
    entries = []
    verify = verification.verify_in_fresh_process
    def counted(home, **kwargs):
        entries.append(home)
        return verify(home, **kwargs)

    monkeypatch.setattr(verification, 'verify_in_fresh_process', counted)
    result = homes.import_file(exported.path, code, approve=lambda _: pytest.fail('sealed publication re-approved'))
    assert result.verified and result.path.is_file(), result.to_dict()
    assert entries == [homes.destination]
    state = homes.read_store(homes.destination, DESTINATION_USER)
    assert sum(event.event_type.value == 'arrived' for event in state['event_list']) == 1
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

def test_sealed_publication_waits_for_successful_verification(homes, monkeypatch):
    from daecore.transfer import verification

    homes.seed_source()
    homes.prepare_destination()
    exported, code = homes.export()
    child = homes.import_child(exported.path, code, crash_at='transfer-sealed-pre-reopen')
    assert child.returncode == CRASH_EXIT_CODE, child.stderr
    population = homes.read_store(homes.destination, DESTINATION_USER)
    def fail(*args, **kwargs):
        raise RuntimeError('verification interrupted')

    with monkeypatch.context() as patch:
        patch.setattr(verification, 'verify_in_fresh_process', fail)
        from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery
        with homes.receiving() as config:
            result = attempt_automatic_maintenance_recovery(config_override=config, restart_daemon=False)
        assert not result.recovered and 'verification interrupted' in result.reason
        assert 'daecore doctor' in result.reason
        assert homes.maintenance_status().active and homes.pending_imports()
        assert homes.read_store(homes.destination, DESTINATION_USER) == population
    assert homes.import_file(exported.path, code, approve=lambda _: pytest.fail('unexpected approval')).verified
    assert not homes.pending_imports()


def test_checkpoint_space_failure_refuses_before_canonical_publication(homes, monkeypatch):
    import errno

    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    homes.seed_source(owned=1, imported=False)
    homes.prepare_destination()
    exported, code = homes.export()
    before = homes.read_store(homes.destination, DESTINATION_USER)

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, 'no space for the recovery copy')

    monkeypatch.setattr(CanonicalCheckpointEngine, 'ensure_pre_mutation', full)
    refused = homes.import_file(exported.path, code)
    assert refused.refusal_code == 'checkpoint_unavailable', refused.to_dict()
    assert homes.read_store(homes.destination, DESTINATION_USER) == before
    assert not homes.maintenance_status().active
    assert not result_path(homes.destination, exported.export_id).exists()
