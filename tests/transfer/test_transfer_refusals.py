"""Refusals on both terminals, each leaving nothing behind."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
from datetime import timedelta
from pathlib import Path

import pytest

from tests.transfer._harness import (
    DESTINATION_USER,
    SOURCE_USER,
    TransferHomes,
    free_port,
)


def test_sender_crash_reports_stderr_without_waiting_for_receive_expiry(homes, monkeypatch):
    homes.prepare_destination()

    def crash(_receive_file, *, decision):
        return subprocess.Popen(
            [sys.executable, '-c', "raise RuntimeError('sender failed before connecting')"],
            env=homes.env_for(homes.source, SOURCE_USER),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    monkeypatch.setattr(homes, 'start_sender', crash)
    with pytest.raises(AssertionError, match='sender failed before connecting'):
        homes.receive()


@pytest.fixture
def short_lifetime(monkeypatch):
    monkeypatch.setattr('daecore.transfer.request.REQUEST_LIFETIME', timedelta(seconds=12))


def test_destination_with_memory_refuses_before_publishing_any_request(homes) -> None:
    homes.prepare_destination()
    homes.seed_destination_record()

    outcome, sent = homes.receive(start_sender=False)

    assert sent is None
    assert outcome.ok is False
    assert outcome.refusal_code == 'destination_not_empty'
    assert not homes.receive_file.exists()
    assert homes.pending_requests() == []


def test_destination_with_only_retrieval_history_still_counts_as_empty(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    homes.seed_destination_corpus_delivery()

    outcome, sent = homes.receive()

    assert sent['ok'] is True, sent
    assert outcome.ok is True, outcome.to_dict()
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)


def test_labels_never_travel_and_a_destination_holding_only_labels_counts_as_empty(homes) -> None:
    from contextlib import closing

    from daecore.classifier_inputs import input_digest, memory_input
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore
    from tests._helpers.labels import CONTRACT, label, put_label
    from tests.transfer._harness import canonical_mutation

    def labeled(digests, role):
        with closing(MemoryStore(load_config())) as store, canonical_mutation():
            for digest in digests:
                put_label(store, digest, label(role))

    seeded = homes.seed_source(imported=False)
    sent = [input_digest(memory_input(record.content)) for record in seeded['records']]
    with homes.as_source():
        labeled(sent, 'decision')
    homes.prepare_destination()
    with homes.as_destination():
        # Labels of the destination's own document sections hold no memory.
        labeled([input_digest(memory_input('A destination corpus section.'))], 'procedure')

    outcome, sender = homes.receive()

    assert sender['ok'] is True, sender
    assert outcome.ok is True, outcome.to_dict()
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)
    with homes.as_destination(), closing(MemoryStore(load_config(), create=False, recovery_ro=True)) as store:
        # The received text is owed and labeled again here.
        assert store.facet_labels(sent, contract=CONTRACT) == {}


def test_a_disk_refusal_keeps_the_destination_path_off_the_wire(homes, monkeypatch) -> None:
    from types import SimpleNamespace

    homes.seed_source()
    homes.prepare_destination()
    monkeypatch.setattr(
        'daecore.disk_capacity.shutil.disk_usage',
        lambda _path: SimpleNamespace(total=1, used=1, free=0),
    )

    outcome, sent = homes.receive()

    assert outcome.refusal_code == 'insufficient_space'
    assert str(homes.destination) in outcome.detail
    assert sent['refusal_code'] == 'insufficient_space'
    assert str(homes.destination) not in sent['detail']
    assert 'free' not in sent['detail']
    assert len(homes.pending_requests()) == 1


def test_an_unmeasurable_disk_refuses_instead_of_assuming_space(homes, monkeypatch) -> None:
    homes.seed_source()
    homes.prepare_destination()

    def _unmeasurable(_path):
        raise OSError('disk usage unavailable')

    monkeypatch.setattr('daecore.disk_capacity.shutil.disk_usage', _unmeasurable)

    outcome, sent = homes.receive()

    assert outcome.refusal_code == 'destination_not_ready'
    assert outcome.recovery_command == 'daecore doctor --verbose'
    assert sent['refusal_code'] == 'destination_not_ready'
    assert str(homes.destination) not in sent['detail']
    assert len(homes.pending_requests()) == 1


def test_destination_without_a_workspace_refuses(homes) -> None:
    outcome, _sent = homes.receive(start_sender=False)

    assert outcome.refusal_code == 'workspace_required'
    assert outcome.recovery_command == 'daecore add <repository>'
    assert not homes.receive_file.exists()


def test_sender_decline_reads_nothing_and_the_request_expires(homes, short_lifetime) -> None:
    homes.seed_source()
    homes.prepare_destination()

    outcome, sent = homes.receive(decision='decline')

    assert sent['ok'] is False and sent['refusal_code'] == 'approval_declined'
    assert '[snapshot]' not in sent['_stderr']
    assert (not homes.source_staging_paths())
    assert outcome.refusal_code == 'request_expired'
    assert not homes.receive_file.exists()
    assert homes.pending_requests() == []
    assert homes.read_store(homes.destination, DESTINATION_USER)['provisioned'] is False


def test_destination_decline_ends_the_run_and_the_request_can_resume(homes, short_lifetime) -> None:
    homes.seed_source()
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()
    ledger_before = homes.ledger_bytes(homes.destination)
    assert ledger_before is not None

    outcome, sent = homes.receive(approve=False)

    assert sent['ok'] is False and sent['refusal_code'] == 'approval_declined'
    assert sent['transfer_fingerprint']
    assert outcome.refusal_code == 'approval_declined'
    assert homes.read_store(homes.destination, DESTINATION_USER)['records'] == {}
    assert homes.ledger_bytes(homes.destination) == ledger_before
    assert homes.receive_file.exists()
    assert len(homes.pending_requests()) == 1

    resumed, later = homes.receive()
    assert resumed.ok is True, resumed.to_dict()
    assert later['ok'] is True, later
    assert homes.ledger_bytes(homes.destination) == ledger_before
    assert homes.pending_requests() == []


def test_modified_receive_file_is_refused_without_reading_the_source(homes, short_lifetime) -> None:
    homes.seed_source()
    homes.prepare_destination()

    def _tamper(_request, path: Path, _resumed):
        document = json.loads(path.read_text(encoding='utf-8'))
        document['endpoint']['port'] += 1
        path.write_text(json.dumps(document), encoding='utf-8')

    outcome, sent = homes.receive(on_ready=_tamper)

    assert sent['refusal_code'] == 'receive_file_modified'
    assert '[validated]' not in sent['_stderr']
    assert (not homes.source_staging_paths())
    assert outcome.refusal_code == 'request_expired'
    # The edited file is no longer the product-owned one, so it stays.
    assert homes.receive_file.exists()


def test_consumed_request_cannot_be_replayed(homes, tmp_path, short_lifetime, monkeypatch) -> None:
    homes.seed_source()
    homes.prepare_destination()
    copy = tmp_path / 'stolen-receive.json'
    port = free_port()

    def _copy(_request, path: Path, _resumed):
        copy.write_bytes(path.read_bytes())

    # The stolen request outlives the test, so its replay can only be refused
    # for the pinned certificate; the second destination's request still expires.
    monkeypatch.setattr('daecore.transfer.request.REQUEST_LIFETIME', timedelta(minutes=10))
    outcome, sent = homes.receive(on_ready=_copy, listen_port=port)
    monkeypatch.setattr('daecore.transfer.request.REQUEST_LIFETIME', timedelta(seconds=12))
    assert outcome.ok is True and sent['ok'] is True

    source_before = homes.store_sha256(homes.source)
    replay = homes.finish_sender(homes.start_sender(copy))
    assert replay['refusal_code'] == 'endpoint_unreachable'
    assert '[snapshot]' in replay['_stderr']
    assert homes.store_sha256(homes.source) == source_before
    assert (not homes.source_staging_paths())

    # A fresh destination listening on the same port holds a different
    # request key: the stale file pins the old certificate and never
    # completes a handshake.
    second = TransferHomes(tmp_path / 'second')
    second.source = homes.source
    second.source_codex_root = homes.source_codex_root
    second.prepare_destination()

    def _replay(_request, _path, _resumed):
        second._replay = homes.start_sender(copy)

    late, _unused = second.receive(listen_port=port, on_ready=_replay, start_sender=False)
    replayed = homes.finish_sender(second._replay)
    assert replayed['refusal_code'] == 'recipient_mismatch'
    assert '[snapshot]' in replayed['_stderr']
    assert (not homes.source_staging_paths())
    assert late.refusal_code == 'request_expired'


def test_receive_file_naming_a_foreign_listener_is_refused_before_any_read(homes) -> None:
    from daecore.transfer.contracts import Endpoint
    from daecore.transfer.request import new_receive_request, publish_receive_file
    from daecore.transfer.sender import send_continuity
    from tests.transfer._harness import cli_operation

    homes.seed_source()
    listener = socket.create_server(('127.0.0.1', 0))
    port = listener.getsockname()[1]

    def _accept_and_drop():
        listener.settimeout(20)
        try:
            conn, _ = listener.accept()
            conn.close()
        except OSError:
            pass

    thread = threading.Thread(target=_accept_and_drop, daemon=True)
    thread.start()
    request, _key = new_receive_request(endpoint=Endpoint('127.0.0.1', port))
    publish_receive_file(homes.receive_file, request)
    asked: list[str] = []
    try:
        with homes.as_source(), cli_operation('memory send'):
            from daecore.config import load_config

            outcome = send_continuity(
                load_config(),
                receive_file=homes.receive_file,
                approve_recipient=lambda r: asked.append(r.recipient_fingerprint) or True,
            )
    finally:
        listener.close()
        thread.join(timeout=5)

    assert asked == [request.recipient_fingerprint]
    assert outcome.refusal_code in {'recipient_mismatch', 'endpoint_unreachable'}
    assert (not homes.source_staging_paths())


def test_source_staging_io_failure_is_a_typed_refusal(homes, monkeypatch) -> None:
    from daecore.transfer.contracts import Endpoint
    from daecore.transfer.request import new_receive_request, publish_receive_file
    from daecore.transfer.sender import send_continuity
    from tests.transfer._harness import cli_operation

    homes.seed_source()
    request, _key = new_receive_request(endpoint=Endpoint('127.0.0.1', free_port()))
    publish_receive_file(homes.receive_file, request)

    def _disk_full(_self, _kind, **_fields):
        raise OSError('simulated staging write failure')

    monkeypatch.setattr(
        'daecore.transfer.snapshot.SenderStaging.append_member',
        _disk_full,
    )
    with homes.as_source(), cli_operation('memory send'):
        from daecore.config import load_config

        outcome = send_continuity(
            load_config(),
            receive_file=homes.receive_file,
            approve_recipient=lambda _request: True,
        )

    assert outcome.ok is False
    assert outcome.refusal_code == 'source_not_ready'
    assert '(system error)' in outcome.detail
    assert outcome.recovery_command == 'daecore doctor --verbose'
    assert (not homes.source_staging_paths())


def test_request_close_failure_still_releases_the_receiver_lock(homes, monkeypatch):
    from daecore.held_lock import acquire_held_lock
    from daecore.transfer.receiver import receive_continuity
    from daecore.transfer.request import ReceiveRequestState
    from tests.transfer._harness import cli_operation

    homes.prepare_destination()
    original = ReceiveRequestState.close

    def close_failure(state):
        original(state)
        raise OSError('request connection close failed')

    def stop_after_publication(*_args):
        monkeypatch.setattr(ReceiveRequestState, 'close', close_failure)
        raise KeyboardInterrupt()

    with homes.as_destination(), cli_operation('memory receive'):
        from daecore.config import load_config

        with pytest.raises(OSError, match='request connection close failed'):
            receive_continuity(
                load_config(), receive_file=homes.receive_file,
                listen_host='127.0.0.1', listen_port=None,
                approve_transfer=lambda _: True, on_request_ready=stop_after_publication,
            )
        lease = acquire_held_lock(homes.destination / 'transfer' / 'receive.lock')
        assert lease is not None, 'request teardown left the receiver locked'
        lease.release()


def _interrupted_receiver(homes: TransferHomes) -> None:
    """Leave one pending request behind, as Ctrl-C would."""
    process = homes.start_receiver_process()
    homes.wait_for_receive_file()
    homes.wait_for_listening()
    process.kill()
    process.communicate(timeout=30)


def test_pending_request_resumes_only_through_its_own_path(homes, tmp_path) -> None:
    homes.seed_source()
    homes.prepare_destination()
    _interrupted_receiver(homes)
    pending = homes.pending_requests()
    assert len(pending) == 1

    original = homes.receive_file
    homes.receive_file = tmp_path / 'exchange' / 'other.json'
    outcome, _sent = homes.receive(start_sender=False)
    assert outcome.refusal_code == 'request_in_progress'
    assert str(original) in outcome.detail
    assert homes.pending_requests() == pending

    homes.receive_file = original
    resumed: list[bool] = []
    outcome, sent = homes.receive(on_ready=lambda _r, _p, r: resumed.append(r))
    assert resumed == [True]
    assert outcome.ok is True and sent['ok'] is True
    assert outcome.request_id == pending[0]
    assert homes.pending_requests() == []


def test_only_one_receiver_can_own_an_installation(homes) -> None:
    homes.seed_source()
    homes.prepare_destination()
    first = homes.start_receiver_process()
    homes.wait_for_receive_file()
    homes.wait_for_listening()

    second, sent = homes.receive(start_sender=False)

    assert sent is None
    assert second.refusal_code == 'destination_busy'
    assert len(homes.pending_requests()) == 1
    assert first.poll() is None

    first.terminate()
    first.communicate(timeout=60)
    resumed, sent = homes.receive()
    assert resumed.ok is True, resumed.to_dict()
    assert sent['ok'] is True, sent
    assert homes.pending_requests() == []


def test_resume_refuses_when_the_recorded_port_is_busy(homes) -> None:
    homes.seed_source()
    homes.prepare_destination()
    _interrupted_receiver(homes)
    document = json.loads(homes.receive_file.read_text(encoding='utf-8'))
    blocker = socket.create_server(('127.0.0.1', int(document['endpoint']['port'])))
    try:
        outcome, _sent = homes.receive(start_sender=False)
    finally:
        blocker.close()
    assert outcome.refusal_code == 'endpoint_busy'
    assert len(homes.pending_requests()) == 1


def test_two_pending_requests_are_ambiguous(homes) -> None:
    from daecore.config import load_config
    from daecore.security.key_material import bootstrap_master, derive_transfer_key
    from daecore.transfer.contracts import Endpoint
    from daecore.transfer.request import ReceiveRequestState, new_receive_request

    homes.seed_source()
    homes.prepare_destination()
    with homes.as_destination():
        master = bootstrap_master(config=load_config(), home=homes.destination)
        key = derive_transfer_key(bytes(master.key))
        for index in range(2):
            request, pem = new_receive_request(endpoint=Endpoint('127.0.0.1', 4000 + index))
            ReceiveRequestState.create(
                homes.destination, key,
                request=request, private_key_pem=pem,
                receive_file=homes.receive_file, receive_file_sha256='0' * 64,
            ).close()

    outcome, _sent = homes.receive(start_sender=False)

    assert outcome.refusal_code == 'request_ambiguous'
    assert len(homes.pending_requests()) == 2


def test_source_user_and_destination_user_hold_different_masters(homes) -> None:
    from daecore.security.key_material import _machine

    with homes.as_source():
        source_key = _machine.derive()
    with homes.as_destination():
        destination_key = _machine.derive()
    assert source_key != destination_key
    assert os.environ.get('USERNAME') not in {SOURCE_USER, DESTINATION_USER}
