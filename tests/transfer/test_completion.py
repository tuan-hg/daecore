"""Terminal transfer proof survives later writes and interrupted input cleanup."""
from __future__ import annotations

import json
import os
from contextlib import closing, contextmanager

import pytest

from daecore.daemon.maintenance.completion import open_completed_work
from daecore.daemon.recovery import collect_completed_operation_work
from daecore.operations.contract import Initiator
from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from daecore.security.key_material import derive_transfer_key
from daecore.testing.crashpoints import CRASH_EXIT_CODE
from daecore.transfer import completion
from daecore.transfer.cleanup import collect_transfer_artifacts
from daecore.transfer.contracts import TRANSFER_STATE_SCHEMA, TransferRefusal
from daecore.transfer.request import ReceiveRequestState, receipt_path
from tests.transfer._harness import DESTINATION_USER


def _published(homes, *, crash_at='transfer-reopened-pre-consume'):
    homes.seed_source()
    homes.prepare_destination()
    receiver = homes.start_receiver_process(crash_at=crash_at)
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    stdout, stderr = receiver.communicate(timeout=300)
    homes.finish_sender(sender)
    assert receiver.returncode == CRASH_EXIT_CODE, stdout.decode(errors='replace') + stderr.decode(errors='replace')
    [request_id] = homes.pending_requests()
    key = derive_transfer_key(homes.destination_master())
    with homes.as_destination(), ReceiveRequestState.open(homes.destination, key, request_id, read_only=True) as state:
        document, _receipt = completion.recorded_receipt(state)
        operation_id, journal_id = state.published_operation()
        with open_completed_work(homes.destination, operation_id=operation_id, journal_id=journal_id) as (group, _proof):
            proof_path = group.payload
        state_path = state.path
    return request_id, key, document, state_path, proof_path


def _collect(homes):
    with homes.as_destination(), operation_scope(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER,
    ):
        # These are the two production owners, in artifact_cleanup's order.
        return (*collect_completed_operation_work(homes.destination), *collect_transfer_artifacts(homes.destination))


def _population(homes):
    current = homes.read_store(homes.destination, DESTINATION_USER)
    return ({key: value.to_dict() for key, value in current['records'].items()},
            [event.to_dict() for event in current['event_list']])


@pytest.mark.parametrize('crash_at', ['transfer-reopened-pre-receipt', 'transfer-reopened-pre-consume'])
def test_background_completion_releases_staging_after_later_writes(homes, crash_at):
    request_id, _key, document, state_path, _proof = _published(homes, crash_at=crash_at)
    later = homes.seed_destination_record('Accepted after reopening; cleanup must preserve this record and its event.')
    before = _population(homes)
    assert later in before[0]
    staged_bytes = state_path.stat().st_size

    outcomes = _collect(homes)

    assert outcomes and all(item.status in {'removed', 'absent'} for item in outcomes), outcomes
    assert sum(item.bytes_removed for item in outcomes) >= staged_bytes
    assert _population(homes) == before
    assert json.loads(receipt_path(homes.destination, request_id).read_text(encoding='utf-8')) == document
    assert homes.pending_requests() == [] and not homes.receive_file.exists()
    assert not list((homes.destination / 'work').glob('transfer-rollback-*'))
    assert not list((homes.destination / 'work').glob('maintenance-release-*'))


@pytest.mark.parametrize('damage', ['missing', 'unsupported', 'changed-journal', 'changed-request-binding'])
def test_missing_or_changed_completion_cannot_consume_a_published_request(homes, damage):
    request_id, key, document, state_path, proof = _published(homes)
    if damage == 'missing':
        proof.unlink()
    elif damage in {'unsupported', 'changed-journal'}:
        value = json.loads(proof.read_text(encoding='utf-8'))
        if damage == 'unsupported':
            value['schema_version'] += 1
        else:
            value['operation_journal_id'] = 'e' * 32
        proof.write_text(json.dumps(value), encoding='utf-8')
    else:
        with homes.as_destination(), ReceiveRequestState.open(homes.destination, key, request_id) as state:
            _operation_id, journal_id = state.published_operation()
            state.mark_published(
                publication_identity_sha256=state.published_identity_sha256(), receipt=document,
                operation_id='e' * 32, journal_id=journal_id,
            )
    before = state_path.read_bytes()
    later = homes.seed_destination_record('This write cannot repair missing historical completion proof.')
    population = _population(homes)

    outcome, _unused = homes.receive(start_sender=False)

    assert not outcome.ok and outcome.refusal_code == 'completion_missing', outcome.to_dict()
    assert state_path.read_bytes() == before
    assert homes.pending_requests() == [request_id]
    assert later in population[0] and _population(homes) == population


def test_a_result_that_cannot_be_read_back_preserves_staging(homes, monkeypatch):
    request_id, _key, _document, state_path, _proof = _published(homes, crash_at='transfer-reopened-pre-receipt')
    homes.seed_destination_record('Keep later accepted data when result persistence fails.')
    before = _population(homes)
    staged = state_path.read_bytes()
    with monkeypatch.context() as fault:
        fault.setattr(completion, 'write_receipt_file', lambda *_args, **_kwargs: None)
        outcome, _unused = homes.receive(start_sender=False)
    assert not outcome.ok and outcome.refusal_code == 'receipt_unsealed', outcome.to_dict()
    assert homes.pending_requests() == [request_id] and state_path.read_bytes() == staged
    assert _population(homes) == before
    assert all(item.status in {'removed', 'absent'} for item in _collect(homes))
    assert not state_path.exists() and _population(homes) == before


def test_a_real_staging_reader_defers_removal_but_keeps_the_typed_result(homes):
    request_id, key, document, state_path, _proof = _published(homes)
    homes.seed_destination_record('Keep this later write while the staging reader outlives cleanup.')
    before = _population(homes)
    with homes.as_destination(), ReceiveRequestState.open(homes.destination, key, request_id, read_only=True) as reader:
        chunks = list(reader.iter_chunks())
        assert chunks
        outcomes = _collect(homes)
        assert any(item.status == 'deferred' for item in outcomes), outcomes
        assert state_path.exists() and list(reader.iter_chunks()) == chunks
        assert json.loads(receipt_path(homes.destination, request_id).read_text(encoding='utf-8')) == document
    assert all(item.status in {'removed', 'absent'} for item in _collect(homes))
    assert not state_path.exists() and _population(homes) == before


@pytest.mark.parametrize('version', [TRANSFER_STATE_SCHEMA - 1, TRANSFER_STATE_SCHEMA + 1])
def test_other_request_state_versions_refuse_without_conversion(homes, version):
    from daecore.storage.database import open_encrypted_db

    request_id, key, _document, state_path, _proof = _published(homes)
    with closing(open_encrypted_db(state_path, key, mode='active')) as writer:
        writer.execute("UPDATE transfer_meta SET value=? WHERE key='schema_version'", (str(version),))
        writer.commit()
    before = state_path.read_bytes()
    with homes.as_destination(), pytest.raises(TransferRefusal) as refused:
        ReceiveRequestState.open(homes.destination, key, request_id, read_only=True)
    assert refused.value.code == 'request_state_version_unsupported'
    assert state_path.read_bytes() == before
    outcome, _unused = homes.receive(start_sender=False)
    assert not outcome.ok and outcome.refusal_code == 'request_state_version_unsupported', outcome.to_dict()
    assert state_path.read_bytes() == before and homes.pending_requests() == [request_id]


def test_unverified_publication_is_rolled_back_before_cleanup_and_keeps_staging(homes):
    homes.seed_source()
    homes.prepare_destination()
    receiver = homes.start_receiver_process(crash_at='transfer-verified-pre-seal')
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    receiver.communicate(timeout=300)
    homes.finish_sender(sender)
    assert receiver.returncode == CRASH_EXIT_CODE
    [request_id] = homes.pending_requests()
    before = {path: path.read_bytes() for path in (homes.destination / 'work').rglob('state.enc')}
    # Public admission first recovers the interrupted operation. That rollback
    # releases its preimage, while unconsumed received input stays resumable.
    _collect(homes)
    assert homes.pending_requests() == [request_id]
    assert {path: path.read_bytes() for path in before} == before
    assert not homes.maintenance_status().active
    assert not homes.read_store(homes.destination, DESTINATION_USER)['records']


def test_missing_preimage_cannot_discard_a_pending_requests_terminal_proof(homes):
    from daecore.transfer.recovery import ROLLBACK_FAMILY

    request_id, key, _document, state_path, proof = _published(homes)
    with homes.as_destination(), ReceiveRequestState.open(homes.destination, key, request_id, read_only=True) as state:
        _operation_id, journal_id = state.published_operation()
    # Fault injection through the actual file owner: simulate premature loss
    # of the preimage while the independently proved publication stays intact.
    with homes.as_destination(), operation_scope(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER,
    ):
        assert ROLLBACK_FAMILY.release(homes.destination, journal_id).status == 'removed'
    outcomes = _collect(homes)
    assert any(item.status == 'retained' for item in outcomes), outcomes
    assert state_path.exists() and proof.exists()
    outcome, _unused = homes.receive(start_sender=False)
    assert outcome.ok and outcome.request_consumed, outcome.to_dict()
    assert not state_path.exists() and not proof.exists()


def test_death_after_consumption_retires_the_remaining_preimage_without_replay(homes):
    homes.seed_source()
    homes.prepare_destination()
    receiver = homes.start_receiver_process(crash_at='transfer-consumed-pre-cleanup')
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    receiver.communicate(timeout=300)
    homes.finish_sender(sender)
    assert receiver.returncode == CRASH_EXIT_CODE
    assert homes.pending_requests() == []
    receipts = list((homes.destination / 'transfer' / 'receipts').glob('*.json'))
    assert len(receipts) == 1
    receipt = receipts[0].read_bytes()
    homes.seed_destination_record('Accepted after the request was consumed and its process died.')
    before = _population(homes)
    outcomes = _collect(homes)
    assert outcomes and all(item.status in {'removed', 'absent'} for item in outcomes), outcomes
    assert _population(homes) == before and receipts[0].read_bytes() == receipt
    assert not list((homes.destination / 'work').glob('transfer-rollback-*'))


def test_a_shared_receipt_cannot_authorize_private_input_removal(homes):
    request_id, _key, _document, state_path, _proof = _published(homes)
    receipt = receipt_path(homes.destination, request_id)
    alias = homes.destination.parent / 'shared-receipt.json'
    os.link(receipt, alias)
    before = state_path.read_bytes(), alias.read_bytes()
    outcome, _unused = homes.receive(start_sender=False)
    assert not outcome.ok and outcome.refusal_code == 'receipt_unsealed', outcome.to_dict()
    assert (state_path.read_bytes(), alias.read_bytes()) == before
    assert homes.pending_requests() == [request_id]


@contextmanager
def _deny_delete(path):
    import win32con
    import win32file

    handle = win32file.CreateFile(
        str(path), win32con.GENERIC_READ, win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE,
        None, win32con.OPEN_EXISTING, win32con.FILE_ATTRIBUTE_NORMAL, None,
    )
    try:
        yield
    finally:
        handle.Close()


@pytest.mark.skipif(os.name != 'nt', reason='Windows delete-sharing boundary')
def test_locked_invitation_retries_from_small_owned_metadata_after_staging_is_gone(homes):
    _request_id, _key, _document, state_path, proof = _published(homes)
    staged_size = state_path.stat().st_size
    homes.seed_destination_record('Later accepted data survives the compact invitation retry.')
    before = _population(homes)
    with _deny_delete(homes.receive_file):
        outcome, _unused = homes.receive(start_sender=False)
    assert outcome.ok and outcome.request_consumed, outcome.to_dict()
    assert str(homes.receive_file) in outcome.cleanup_incomplete
    assert not state_path.exists() and not proof.exists()
    [job] = (homes.destination / 'work').glob('transfer-invitation-*/payload')
    assert job.stat().st_size < min(staged_size, 2048)
    assert b'PRIVATE KEY' not in job.read_bytes()
    assert _population(homes) == before
    outcomes = _collect(homes)
    assert outcomes and all(item.status in {'removed', 'absent'} for item in outcomes), outcomes
    assert not homes.receive_file.exists() and not job.exists()
    assert _population(homes) == before


@pytest.mark.skipif(os.name != 'nt', reason='Windows delete-sharing boundary')
def test_completion_proof_removal_failure_is_reported_after_its_context_closes(homes):
    _request_id, _key, _document, state_path, proof = _published(homes)
    with _deny_delete(proof):
        outcome, _unused = homes.receive(start_sender=False)
    assert outcome.ok and outcome.request_consumed, outcome.to_dict()
    assert not state_path.exists() and proof.exists()
    assert str(proof.parent) in outcome.cleanup_incomplete
    assert all(item.status in {'removed', 'absent'} for item in _collect(homes))
    assert not proof.exists()


@pytest.mark.skipif(os.name != 'nt', reason='Windows delete-sharing boundary')
@pytest.mark.parametrize('change', ['replacement-file', 'other-version-job'])
def test_invitation_retry_preserves_changed_files_and_unknown_ownership(homes, change):
    _published(homes)
    with _deny_delete(homes.receive_file):
        outcome, _unused = homes.receive(start_sender=False)
    assert outcome.ok and outcome.request_consumed, outcome.to_dict()
    [job] = (homes.destination / 'work').glob('transfer-invitation-*/payload')
    if change == 'replacement-file':
        homes.receive_file.write_bytes(b'a new unrelated operator file')
    else:
        value = json.loads(job.read_bytes())
        value['schema'] += 1
        job.write_text(json.dumps(value), encoding='utf-8')
    before = homes.receive_file.read_bytes()
    outcomes = _collect(homes)
    assert homes.receive_file.read_bytes() == before
    if change == 'replacement-file':
        assert any(item.status == 'changed' and item.path == homes.receive_file for item in outcomes)
        assert not job.exists()
    else:
        # Another version's record proves no ownership: it is released and the file stays.
        assert any(item.status == 'changed' and 'another Daecore version' in item.reason for item in outcomes)
        assert not job.exists()


def test_unrecordable_invitation_retry_keeps_the_large_input_and_historical_success(homes):
    from daecore.operation_files import WorkArea

    request_id, _key, _document, state_path, proof = _published(homes)
    with WorkArea(homes.destination).allocate(
        'transfer-invitation', work_id=request_id, reason='test an unreadable existing cleanup owner',
    ) as group:
        group.payload.write_bytes(b'unsupported ownership')
        group.retain('resumable', reason='an unknown cleanup record must be reviewed')
    before = state_path.read_bytes(), group.payload.read_bytes()
    outcome, _unused = homes.receive(start_sender=False)
    assert outcome.ok and outcome.verified and not outcome.request_consumed, outcome.to_dict()
    assert outcome.cleanup_incomplete and proof.exists() and homes.receive_file.exists()
    assert (state_path.read_bytes(), group.payload.read_bytes()) == before
