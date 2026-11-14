"""Interruption, misbehaviour, races, and crashes around one transfer."""
from __future__ import annotations

import shutil
import threading
import time
from datetime import timedelta

import pytest

from daecore.testing.crashpoints import CRASH_EXIT_CODE
from tests.transfer._harness import (
    DESTINATION_USER,
    ProtocolClient,
)


def test_out_of_order_tampered_and_truncated_chunks_are_refused_then_a_resume_completes(homes) -> None:
    seeded = homes.seed_source(bulk_records=12, bulk_bytes=200_000)
    homes.prepare_destination()
    log: list[str] = []
    approvals: list[str] = []
    failures: list[BaseException] = []

    def _rogue(request):
        manifest, bodies = homes.capture_snapshot(request)
        assert manifest.chunk_count >= 3, manifest.chunk_count
        client = ProtocolClient(request, manifest, bodies)

        def _open():
            assert client.connect()['type'] == 'welcome'
            assert client.send_manifest()['type'] == 'accept'

        # 1. Chunk 1 before chunk 0.
        _open()
        client.send_chunk(1)
        refused = client.read({'ack', 'refuse'})
        log.append(refused['code'])
        client.close()
        # 2. A body that does not match its announced digest.
        _open()
        from daecore.transfer.contracts import sha256_hex

        client.send_raw_chunk_frame(0, bodies[0][:-1] + b'!', sha256_hex(bodies[0]))
        refused = client.read({'ack', 'refuse'})
        log.append(refused['code'])
        client.close()
        # 3. Chunk 0 for real, then vanish mid-way through chunk 1.
        _open()
        client.send_chunk(0)
        assert client.read({'ack', 'refuse'})['type'] == 'ack'
        from daecore.transfer.wire import write_all, write_frame

        write_frame(client.tls, 'chunk', request.request_id, index=1, bytes=len(bodies[1]), sha256=sha256_hex(bodies[1]))
        write_all(client.tls, bodies[1][: len(bodies[1]) // 2])
        client.close()
        log.append('truncated')
        # 4. The real sender resumes from chunk 1.
        homes._resume_sender = homes.start_sender(homes.receive_file)

    def _launch(request, _path, _resumed):
        def run():
            try:
                _rogue(request)
            except BaseException as exc:  # noqa: BLE001 - the thread hands its failure to the test, which re-raises it
                failures.append(exc)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        homes._rogue_thread = thread

    def _check_sender():
        if failures:
            raise failures[0]
        process = getattr(homes, '_resume_sender', None)
        if process is not None and process.poll() is not None:
            raise AssertionError(f'resuming sender exited before publication: {homes.finish_sender(process)}')

    outcome, _unused = homes.receive(
        on_ready=_launch,
        on_approval=lambda presentation: approvals.append(presentation.manifest_digest),
        on_wait=_check_sender,
        start_sender=False,
    )
    homes._rogue_thread.join(timeout=60)
    sent = homes.finish_sender(homes._resume_sender)

    assert log == ['chunk_digest_mismatch', 'chunk_digest_mismatch', 'truncated']
    assert sent['ok'] is True, sent
    assert 'resuming at chunk 1' in sent['_stderr']
    assert outcome.ok is True, outcome.to_dict()
    assert outcome.chunk_count >= 3
    assert len(approvals) == 4
    assert len(set(approvals)) == 1
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)


def test_missing_public_receive_file_is_rebuilt_from_private_state(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    receiver = homes.start_receiver_process()
    homes.wait_for_receive_file()
    homes.wait_for_listening()
    homes.kill_receiver(receiver)
    homes.receive_file.unlink()
    resumed: list[bool] = []

    outcome, sent = homes.receive(
        on_ready=lambda _request, _path, was_resumed: resumed.append(was_resumed),
    )

    assert resumed == [True]
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True, sent
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)
    assert not homes.receive_file.exists()


def test_a_listening_request_requires_the_same_listen_address_to_resume(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    receiver = homes.start_receiver_process()
    homes.wait_for_receive_file()
    homes.wait_for_listening()
    # The destination dies while still listening: nothing has been received.
    homes.kill_receiver(receiver)
    assert len(homes.pending_requests()) == 1

    mismatched, _unused = homes.receive(start_sender=False, listen_host='127.0.0.2')

    assert mismatched.refusal_code == 'endpoint_mismatch', mismatched.to_dict()
    assert '127.0.0.1' in mismatched.detail
    assert len(homes.pending_requests()) == 1

    resumed, sent = homes.receive()

    assert sent['ok'] is True, sent
    assert resumed.ok is True, resumed.to_dict()
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)


def test_a_complete_payload_is_published_after_expiry_on_any_listen_address(homes, monkeypatch) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    receiver = homes.start_receiver_process(crash_at='transfer-received-pre-publish')
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    receiver.communicate(timeout=300)
    homes.finish_sender(sender)
    assert receiver.returncode == CRASH_EXIT_CODE
    monkeypatch.setattr('daecore.transfer.contracts.ReceiveRequest.is_expired', lambda self, now=None: True)

    resumed, _unused = homes.receive(start_sender=False, listen_host='127.0.0.2')

    assert resumed.ok is True, resumed.to_dict()
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)
    assert homes.pending_requests() == []


def test_a_transfer_that_connected_in_time_finishes_after_its_request_expires(homes, monkeypatch) -> None:
    """The request's lifetime bounds only the start: a sender that connected in time, held at the
    destination's approval until the request expired, still streams, publishes and finishes."""
    monkeypatch.setattr('daecore.transfer.request.REQUEST_LIFETIME', timedelta(seconds=20))
    seeded = homes.seed_source()
    homes.prepare_destination()
    held = {}

    def _note_request(request, _path, _resumed):
        held['request'] = request

    def _approve_once_expired(_presentation):
        while not held['request'].is_expired():
            time.sleep(0.2)

    outcome, sent = homes.receive(on_ready=_note_request, on_approval=_approve_once_expired)

    assert held['request'].is_expired()
    assert sent['ok'] is True, sent
    assert outcome.ok is True, outcome.to_dict()
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)


def test_a_welcome_sent_after_expiry_still_starts_a_transfer_verified_in_time(homes, monkeypatch) -> None:
    """The destination alone decides when a transfer started: a sender whose hello it verified in
    time waits for a welcome that leaves only after the request expired, and the transfer finishes."""
    from daecore.transfer import receiver

    monkeypatch.setattr('daecore.transfer.request.REQUEST_LIFETIME', timedelta(seconds=20))
    seeded = homes.seed_source()
    homes.prepare_destination()
    held = {}
    write = receiver.write_frame

    def late_welcome(tls, frame_type, *args, **fields):
        if frame_type == 'welcome':
            while not held['request'].is_expired():
                time.sleep(0.2)
        return write(tls, frame_type, *args, **fields)

    monkeypatch.setattr(receiver, 'write_frame', late_welcome)
    outcome, sent = homes.receive(on_ready=lambda request, _path, _resumed: held.update(request=request))

    assert sent['ok'] is True, sent
    assert outcome.ok is True, outcome.to_dict()
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)


def test_a_hello_verified_after_expiry_starts_nothing(homes, monkeypatch) -> None:
    """Decoding a large hello can outlast the request's expiry; that sender is refused, not welcomed."""
    from daecore.transfer import receiver

    monkeypatch.setattr('daecore.transfer.request.REQUEST_LIFETIME', timedelta(seconds=20))
    homes.seed_source()
    homes.prepare_destination()
    held = {}
    read = receiver.read_frame

    def slow_hello(*args, allowed, **options):
        frame = read(*args, allowed=allowed, **options)
        if 'hello' in allowed:
            while not held['request'].is_expired():
                time.sleep(0.2)
        return frame

    monkeypatch.setattr(receiver, 'read_frame', slow_hello)
    outcome, sent = homes.receive(on_ready=lambda request, _path, _resumed: held.update(request=request))

    assert sent['refusal_code'] == 'request_expired', sent
    assert outcome.refusal_code == 'request_expired', outcome.to_dict()
    assert homes.read_store(homes.destination, DESTINATION_USER)['provisioned'] is False


def test_unknown_request_state_version_is_preserved_and_named(homes) -> None:
    import hashlib

    from daecore.security.key_material import derive_transfer_key
    from daecore.transfer.request import ReceiveRequestState

    homes.seed_source()
    homes.prepare_destination()
    receiver = homes.start_receiver_process()
    homes.wait_for_receive_file()
    request_id = homes.wait_for_listening()
    homes.kill_receiver(receiver)
    assert homes.pending_requests() == [request_id]
    key = derive_transfer_key(homes.destination_master())
    state = ReceiveRequestState.open(homes.destination, key, request_id)
    state._set_many({'schema_version': '999'})
    state_path = state.path
    state.close()
    durable_paths = (state_path, state_path.with_name(state_path.name + '-wal'))
    before = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in durable_paths
        if path.exists()
    }

    outcome, _unused = homes.receive(start_sender=False)

    assert outcome.refusal_code == 'request_state_version_unsupported', outcome.to_dict()
    assert 'left unchanged' in outcome.detail
    assert homes.pending_requests() == [request_id]
    assert hashlib.sha256(state_path.read_bytes()).hexdigest() == before[state_path.name]
    wal = durable_paths[1]
    if wal.name in before:
        assert hashlib.sha256(wal.read_bytes()).hexdigest() == before[wal.name]
    elif wal.exists():
        # SQLCipher may materialize an empty WAL when opening a WAL-mode
        # database read-only; no durable state was appended.
        assert wal.stat().st_size == 0


def test_interrupted_unstamped_request_state_is_removed_as_incomplete(homes) -> None:
    from daecore.security.key_material import derive_transfer_key
    from daecore.transfer.request import ReceiveRequestState

    homes.seed_source()
    homes.prepare_destination()
    receiver = homes.start_receiver_process()
    homes.wait_for_receive_file()
    request_id = homes.wait_for_listening()
    homes.kill_receiver(receiver)

    key = derive_transfer_key(homes.destination_master())
    state = ReceiveRequestState.open(homes.destination, key, request_id)
    state._conn.execute("DELETE FROM transfer_meta WHERE key = 'schema_version'")
    state._conn.commit()
    state.close()

    outcome, _unused = homes.receive(start_sender=False)

    assert outcome.refusal_code == 'request_state_invalid', outcome.to_dict()
    assert 'incomplete' in outcome.detail
    assert homes.pending_requests() == []
    assert homes.receive_file.exists()


def test_a_later_record_hold_does_not_revoke_completed_transfer_cleanup(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    receiver = homes.start_receiver_process(crash_at='transfer-reopened-pre-consume')
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    receiver.communicate(timeout=300)
    homes.finish_sender(sender)
    assert receiver.returncode == CRASH_EXIT_CODE
    homes.hold_destination_record(seeded['owned_ids'][0])
    held_store = homes.store_sha256(homes.destination)

    outcome, _unused = homes.receive(start_sender=False)

    assert outcome.ok and outcome.request_consumed, outcome.to_dict()
    assert homes.pending_requests() == []
    assert homes.store_sha256(homes.destination) == held_store


@pytest.mark.parametrize('crash_at', ['transfer-reopened-pre-receipt', 'transfer-reopened-pre-consume'])
def test_completed_transfer_cleanup_preserves_later_accepted_writes(homes, crash_at) -> None:
    homes.seed_source()
    homes.prepare_destination()
    receiver = homes.start_receiver_process(crash_at=crash_at)
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    receiver.communicate(timeout=300)
    homes.finish_sender(sender)
    assert receiver.returncode == CRASH_EXIT_CODE
    (request_id,) = homes.pending_requests()
    later = homes.seed_destination_record('Written by the daemon after publication.')
    before = homes.read_store(homes.destination, DESTINATION_USER)
    before_records = {key: record.to_dict() for key, record in before['records'].items()}
    before_events = [event.to_dict() for event in before['event_list']]

    outcome, _unused = homes.receive(start_sender=False)

    assert outcome.ok and outcome.request_consumed and outcome.request_id == request_id, outcome.to_dict()
    after = homes.read_store(homes.destination, DESTINATION_USER)
    assert later in after['records']
    assert {key: record.to_dict() for key, record in after['records'].items()} == before_records
    assert [event.to_dict() for event in after['event_list']] == before_events
    assert homes.pending_requests() == []


@pytest.mark.parametrize('surface', ['event', 'served-index'])
def test_historical_completion_does_not_rewrite_later_store_or_index_changes(homes, surface) -> None:
    import json
    from pathlib import Path

    homes.seed_source()
    homes.prepare_destination()
    receiver = homes.start_receiver_process(crash_at='transfer-reopened-pre-consume')
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    receiver.communicate(timeout=300)
    homes.finish_sender(sender)
    assert receiver.returncode == CRASH_EXIT_CODE

    if surface == 'event':
        from daecore.config import load_config
        from daecore.memory.store import MemoryStore

        with homes.as_destination():
            store = MemoryStore(load_config())
            try:
                conn = store.database._connection()
                row = conn.execute('SELECT rowid, payload FROM events ORDER BY rowid LIMIT 1').fetchone()
                payload = json.loads(row['payload'])
                payload['reason'] = 'changed after publication'
                conn.execute(
                    'UPDATE events SET reason = ?, payload = ? WHERE rowid = ?',
                    (payload['reason'], json.dumps(payload, sort_keys=True), row['rowid']),
                )
                conn.commit()
            finally:
                store.close()
    else:
        from daecore.config import load_config
        from daecore.security.key_material import derive_index_key, resolve_master
        from daecore.storage.index.connections import open_db
        from daecore.storage.index.pointer import resolve_index_path

        with homes.as_destination():
            config = load_config()
            master = resolve_master(config=config, home=homes.destination)
            conn = open_db(
                resolve_index_path(Path(config.index_path)),
                encryption_key=derive_index_key(bytes(master.key)),
            )
            try:
                conn.execute(
                    'DELETE FROM chunks WHERE rowid = ('
                    'SELECT rowid FROM chunks WHERE memory_id IS NOT NULL LIMIT 1)'
                )
                conn.commit()
            finally:
                conn.close()

    before = {path: path.read_bytes() for pattern in ('projects/**/store.enc', 'index.db.gen-*')
              for path in homes.destination.glob(pattern) if path.is_file()}
    outcome, _unused = homes.receive(start_sender=False)

    assert outcome.ok and outcome.request_consumed, outcome.to_dict()
    assert homes.pending_requests() == []
    assert {path: path.read_bytes() for path in before} == before


def test_a_socket_that_never_handshakes_is_dropped_and_the_real_source_still_completes(homes, monkeypatch) -> None:
    import socket
    import time

    monkeypatch.setattr('daecore.transfer.receiver.HANDSHAKE_TIMEOUT_SECONDS', 2.0)
    seeded = homes.seed_source()
    homes.prepare_destination()
    observed: dict[str, object] = {}

    def _occupy(request, path):
        raw = socket.create_connection((request.endpoint.host, request.endpoint.port))
        started = time.monotonic()
        homes._real_sender = homes.start_sender(path)
        raw.settimeout(30)
        try:
            data = raw.recv(1)
        except OSError:
            data = b''
        observed['closed_after'] = time.monotonic() - started
        observed['data'] = data
        raw.close()

    threads: list[threading.Thread] = []

    def _launch(request, path, _resumed):
        thread = threading.Thread(target=_occupy, args=(request, path), daemon=True)
        threads.append(thread)
        thread.start()

    outcome, _unused = homes.receive(on_ready=_launch, start_sender=False)
    sent = homes.finish_sender(homes._real_sender)
    for thread in threads:
        thread.join(timeout=30)

    assert observed['data'] == b''
    assert 1.5 <= observed['closed_after'] < 20, observed
    assert sent['ok'] is True, sent
    assert outcome.ok is True, outcome.to_dict()
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)


def test_an_unapproved_peer_cannot_abandon_the_receive_request(homes) -> None:
    from daecore.transfer.wire import write_frame

    seeded = homes.seed_source()
    homes.prepare_destination()

    def _refuse_then_real(request):
        manifest, bodies = homes.capture_snapshot(request)
        for code in ('approval_declined', 'source_erasure_pending'):
            client = ProtocolClient(request, manifest, bodies)
            assert client.connect()['type'] == 'welcome'
            write_frame(
                client.tls,
                'refuse',
                request.request_id,
                code=code,
                reason='an unapproved peer tried to end the receive request',
            )
            client.close()
        homes._real_sender = homes.start_sender(homes.receive_file)

    def _launch(request, _path, _resumed):
        threading.Thread(target=_refuse_then_real, args=(request,), daemon=True).start()

    outcome, _unused = homes.receive(on_ready=_launch, start_sender=False)
    sent = homes.finish_sender(homes._real_sender)

    assert sent['ok'] is True, sent
    assert outcome.ok is True, outcome.to_dict()
    assert homes.pending_requests() == []
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)


def test_a_manifest_from_another_payload_schema_is_refused_before_binding(homes) -> None:
    import dataclasses

    seeded = homes.seed_source()
    homes.prepare_destination()
    log: list[str] = []

    def _foreign_then_real(request):
        manifest, bodies = homes.capture_snapshot(request)
        foreign = dataclasses.replace(manifest, memory_schema_version=manifest.memory_schema_version + 1)
        client = ProtocolClient(request, foreign, bodies)
        assert client.connect()['type'] == 'welcome'
        refused = client.send_manifest(foreign)
        log.append((refused['type'], refused.get('code')))
        client.close()
        homes._real_sender = homes.start_sender(homes.receive_file)

    def _launch(request, _path, _resumed):
        threading.Thread(target=_foreign_then_real, args=(request,), daemon=True).start()

    outcome, _unused = homes.receive(on_ready=_launch, start_sender=False)
    sent = homes.finish_sender(homes._real_sender)

    assert log == [('refuse', 'payload_schema_mismatch')]
    assert sent['ok'] is True, sent
    assert outcome.ok is True, outcome.to_dict()
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)


def test_a_source_that_changed_after_binding_is_refused_and_the_request_expires(homes, monkeypatch) -> None:
    monkeypatch.setattr('daecore.transfer.request.REQUEST_LIFETIME', timedelta(seconds=15))
    homes.seed_source()
    homes.prepare_destination()

    def _bind_then_drop(request):
        manifest, bodies = homes.capture_snapshot(request)
        client = ProtocolClient(request, manifest, bodies)
        assert client.connect()['type'] == 'welcome'
        assert client.send_manifest()['type'] == 'accept'
        client.send_chunk(0)
        assert client.read({'ack', 'refuse'})['type'] == 'ack'
        client.close()
        homes.mutate_source()
        homes._late_sender = homes.start_sender(homes.receive_file)

    def _launch(request, _path, _resumed):
        threading.Thread(target=_bind_then_drop, args=(request,), daemon=True).start()

    outcome, _unused = homes.receive(on_ready=_launch, start_sender=False)
    late = homes.finish_sender(homes._late_sender)

    assert late['refusal_code'] == 'manifest_already_bound'
    assert outcome.refusal_code == 'request_expired'
    assert homes.read_store(homes.destination, DESTINATION_USER)['provisioned'] is False
    assert homes.pending_requests() == []


def test_a_destination_that_gains_memory_after_approval_refuses_under_the_fence_and_resumes_later(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    planted: list[str] = []

    outcome, sent = homes.receive(on_approval=lambda _p: planted.append(homes.seed_destination_record()))

    assert outcome.refusal_code == 'destination_not_empty'
    assert sent['refusal_code'] == 'destination_not_empty'
    assert homes.maintenance_status().active is False
    pending = homes.pending_requests()
    assert len(pending) == 1
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == planted

    shutil.rmtree(homes.destination / 'projects')
    resumed, later = homes.receive(start_sender=False)

    assert later is None
    assert resumed.ok is True, resumed.to_dict()
    assert resumed.request_id == pending[0]
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)
    assert homes.pending_requests() == []
    assert not homes.receive_file.exists()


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

    # A scoped patch context: undo would strip the suite's control-plane isolation.
    with pytest.MonkeyPatch.context() as patches:
        patches.setattr(context_module, 'acquire_operation_admission_lease', denied)
        # Rerunning cannot cure it, so the refusal reaches the command boundary instead of an outcome.
        with pytest.raises(TransferRefusal) as raised:
            homes.receive()
    assert lock_fault(raised.value) is fault
    assert homes.maintenance_status().active is False


def test_a_failed_rollback_leaves_journaled_recovery_that_the_next_run_repairs(homes) -> None:
    from daecore.transfer import publish as publish_module

    seeded = homes.seed_source()
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()
    ledger_before = homes.ledger_bytes(homes.destination)
    assert ledger_before is not None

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
        outcome, sent = homes.receive()

    assert outcome.refusal_code == 'recovery_required'
    assert sent['refusal_code'] == 'publication_failed'
    status = homes.maintenance_status()
    assert status.active is True and status.recovery_required is True
    assert len(homes.pending_requests()) == 1
    assert homes.read_store(homes.destination, DESTINATION_USER)['records']

    resumed, later = homes.receive(start_sender=False)

    assert later is None
    assert resumed.ok is True, resumed.to_dict()
    assert homes.maintenance_status().active is False
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)
    assert homes.ledger_bytes(homes.destination) == ledger_before
    assert homes.pending_requests() == []


@pytest.mark.parametrize(
    'crash_at',
    [
        'transfer-received-pre-publish',
        'transfer-before-snapshot',
        'transfer-published-pre-index',
        'transfer-indexed-pre-verify',
        'transfer-verified-pre-seal',
        'transfer-sealed-pre-reopen',
        'maintenance-selected-before-reopen',
        'maintenance-completed-before-work-release',
        'maintenance-reopened',
        'transfer-reopened-pre-receipt',
        'transfer-reopened-pre-consume',
        'transfer-invitation-retained-pre-input-release',
    ],
)
def test_a_destination_that_dies_mid_publication_recovers_and_finishes_on_the_next_run(homes, crash_at) -> None:
    seeded = homes.seed_source()
    homes.retire_on_source(seeded['owned_ids'][0])
    homes.prepare_destination()

    receiver = homes.start_receiver_process(crash_at=crash_at)
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    stdout, stderr = receiver.communicate(timeout=300)
    sent = homes.finish_sender(sender)

    assert receiver.returncode == CRASH_EXIT_CODE, (
        stdout.decode(errors='replace') + stderr.decode(errors='replace')
    )
    assert sent['ok'] is False and sent['refusal_code'] == 'network_error'
    assert len(homes.pending_requests()) == 1
    status = homes.maintenance_status()
    if crash_at in {
        'transfer-received-pre-publish', 'maintenance-completed-before-work-release', 'maintenance-reopened',
        'transfer-reopened-pre-receipt', 'transfer-reopened-pre-consume',
        'transfer-invitation-retained-pre-input-release',
    }:
        assert status.active is False
    else:
        assert status.active is True and status.recovery_required is True

    resumed, later = homes.receive(start_sender=False)

    assert later is None
    assert resumed.ok is True, resumed.to_dict()
    assert resumed.verified is True
    assert homes.maintenance_status().active is False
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
    assert homes.pending_requests() == []
    assert not homes.receive_file.exists()

    assert not list((homes.destination / 'work').glob('transfer-rollback-*'))


def test_a_reopen_failure_after_the_seal_rolls_forward_on_the_next_run(homes) -> None:
    from daecore.daemon import fence as fence_module

    seeded = homes.seed_source()
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()
    ledger_before = homes.ledger_bytes(homes.destination)
    assert ledger_before is not None

    def _explode(self, *_args, **_kwargs):
        raise fence_module.MaintenanceFenceError('reopen exploded')

    with pytest.MonkeyPatch.context() as patches:
        patches.setattr(fence_module.OfflineMaintenanceFence, 'verify_current_and_reopen', _explode)
        outcome, sent = homes.receive()

    assert outcome.refusal_code == 'reopen_failed', outcome.to_dict()
    assert 'exploded' in outcome.detail
    assert sent['refusal_code'] == 'reopen_failed'
    assert 'exploded' not in sent['detail']
    status = homes.maintenance_status()
    assert status.active is True and status.recovery_required is True
    assert len(homes.pending_requests()) == 1
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)

    resumed, later = homes.receive(start_sender=False)

    assert later is None
    assert resumed.ok is True, resumed.to_dict()
    assert resumed.verified is True
    assert homes.maintenance_status().active is False
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)
    assert homes.ledger_bytes(homes.destination) == ledger_before
    assert homes.pending_requests() == []
    assert not homes.receive_file.exists()


def test_publication_admission_failures_keep_their_shape_under_cli_dispatch(homes) -> None:
    """A fence refusal stays typed and an interrupt stays an interrupt, even when
    the yielded CLI admission cannot resume afterwards."""
    from daecore.daemon import fence as fence_module
    from daecore.operations import runtime as runtime_module

    seeded = homes.seed_source()
    homes.prepare_destination()
    receiver = homes.start_receiver_process(crash_at='transfer-received-pre-publish')
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    receiver.communicate(timeout=300)
    homes.finish_sender(sender)
    assert receiver.returncode == CRASH_EXIT_CODE
    assert len(homes.pending_requests()) == 1

    def _no_resume(*_args, **_kwargs):
        raise RuntimeError('parent admission refused')

    def _barrier(*_args, **_kwargs):
        raise fence_module.MaintenanceFenceError('another maintenance owner holds the barrier')

    with pytest.MonkeyPatch.context() as patches:
        patches.setattr(runtime_module, 'resume_operation_admission', _no_resume)
        patches.setattr(fence_module, 'enter_offline_maintenance', _barrier)
        refused, _unused = homes.receive(start_sender=False)
    assert refused.refusal_code == 'publication_refused', refused.to_dict()
    assert 'barrier' in refused.detail
    assert len(homes.pending_requests()) == 1

    def _interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as patches:
        patches.setattr(runtime_module, 'resume_operation_admission', _no_resume)
        patches.setattr(fence_module, 'enter_offline_maintenance', _interrupt)
        with pytest.raises(KeyboardInterrupt):
            homes.receive(start_sender=False)
    assert len(homes.pending_requests()) == 1

    resumed, _unused = homes.receive(start_sender=False)

    assert resumed.ok is True, resumed.to_dict()
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)


def test_a_sealed_publication_finishes_even_after_its_request_expired(homes, monkeypatch) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    receiver = homes.start_receiver_process(crash_at='transfer-reopened-pre-consume')
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    receiver.communicate(timeout=300)
    homes.finish_sender(sender)
    assert receiver.returncode == CRASH_EXIT_CODE
    assert len(homes.pending_requests()) == 1

    # The operator only returns after the request's lifetime has passed, on a
    # machine whose address has changed: only cleanup remains, so neither
    # expiry nor the recorded endpoint stands in the way.
    monkeypatch.setattr('daecore.transfer.contracts.ReceiveRequest.is_expired', lambda self, now=None: True)

    resumed, later = homes.receive(start_sender=False, listen_host='127.0.0.2')

    assert later is None
    assert resumed.ok is True, resumed.to_dict()
    assert resumed.verified is True
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)
    assert homes.pending_requests() == []
    assert not homes.receive_file.exists()


def test_a_rewritten_sealed_receipt_is_restored_from_the_request_state(homes) -> None:
    import json

    from daecore.transfer.request import receipt_path

    seeded = homes.seed_source()
    homes.prepare_destination()
    receiver = homes.start_receiver_process(crash_at='transfer-reopened-pre-consume')
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    receiver.communicate(timeout=300)
    homes.finish_sender(sender)
    assert receiver.returncode == CRASH_EXIT_CODE
    (request_id,) = homes.pending_requests()
    receipt = receipt_path(homes.destination, request_id)
    sealed = json.loads(receipt.read_text(encoding='utf-8'))
    genuine = sealed['publication_identity']['record_ids_sha256']
    sealed['publication_identity']['record_ids_sha256'] = 'f' * 64
    receipt.write_text(json.dumps(sealed), encoding='utf-8')

    outcome, _unused = homes.receive(start_sender=False)

    assert outcome.ok is True, outcome.to_dict()
    assert (
        json.loads(receipt.read_text(encoding='utf-8'))
        ['publication_identity']['record_ids_sha256']
        == genuine
    )
    assert homes.pending_requests() == []
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)


def test_a_recorded_publication_rolled_back_by_recovery_is_published_again(homes, monkeypatch) -> None:
    """Recovery that cannot read the request state restores the snapshot; the
    next run notices the record outlived the store and republishes from staging."""
    seeded = homes.seed_source()
    homes.prepare_destination()
    receiver = homes.start_receiver_process(crash_at='transfer-sealed-pre-reopen')
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    receiver.communicate(timeout=300)
    homes.finish_sender(sender)
    assert receiver.returncode == CRASH_EXIT_CODE
    status = homes.maintenance_status()
    assert status.active is True and status.recovery_required is True

    # Recovery cannot read the request state (a key-provider failure, say):
    # it restores the snapshot, emptying a store that was published.
    monkeypatch.setattr('daecore.transfer.recovery._publication_recorded', lambda *_a, **_k: False)

    resumed, later = homes.receive(start_sender=False)

    assert later is None
    assert resumed.ok is True, resumed.to_dict()
    assert resumed.verified is True
    assert homes.maintenance_status().active is False
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert sorted(destination['records']) == homes.destination_record_ids(seeded)
    assert homes.pending_requests() == []
    assert not homes.receive_file.exists()


def test_a_receipt_that_cannot_be_written_keeps_the_request_for_the_next_run(homes) -> None:
    import json

    from daecore.transfer.request import receipt_path

    seeded = homes.seed_source()
    homes.prepare_destination()

    def _disk_full(*_args, **_kwargs):
        raise OSError('disk full')

    with pytest.MonkeyPatch.context() as patches:
        patches.setattr('daecore.transfer.completion.write_receipt_file', _disk_full)
        outcome, sent = homes.receive()

    assert outcome.refusal_code == 'receipt_unsealed', outcome.to_dict()
    assert sent['refusal_code'] == 'receipt_unsealed'
    assert str(homes.destination) not in sent['detail']
    (request_id,) = homes.pending_requests()
    assert homes.maintenance_status().active is False
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)

    resumed, _unused = homes.receive(start_sender=False)

    assert resumed.ok is True, resumed.to_dict()
    sealed = json.loads(receipt_path(homes.destination, request_id).read_text(encoding='utf-8'))
    assert sealed['request_id'] == request_id
    assert sealed['verified'] is True
    assert homes.pending_requests() == []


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
        request_id='b' * 64,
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
