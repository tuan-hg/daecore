"""Adversarial protocol inputs and elapsed I/O budgets."""
import json
import struct

import pytest

from daecore.transfer import wire
from daecore.transfer.contracts import TRANSFER_WIRE_VERSION, TransferRefusal
from daecore.transfer.members import decode_member


@pytest.mark.parametrize('kind', [[], {}, None, 1])
def test_malformed_member_kind_is_a_payload_refusal(kind):
    with pytest.raises(TransferRefusal) as caught:
        decode_member(json.dumps({'member': kind}).encode())
    assert caught.value.code == 'payload_invalid'


def test_refusal_only_names_the_request_after_this_connection_proves_it(homes):
    import socket
    import threading

    from daecore.transfer.request import certificate_pem

    homes.seed_source(imported=False)
    homes.prepare_destination()
    failures, observed, threads = [], [], []
    sender = {}

    def exercise(request):
        try:
            # Prove one connection first, then ensure later peers gain nothing.
            for opening in ('valid', 'empty', 'json', 'version', 'type', 'request-id'):
                rid = request.request_id
                hello = dict(v=TRANSFER_WIRE_VERSION, type='hello', request_id=rid,
                             session_tag='c' * 64, recipient_fingerprint=request.recipient_fingerprint)
                if opening == 'version':
                    hello['v'] = -1
                elif opening == 'type':
                    hello['type'] = 'unknown'
                elif opening == 'request-id':
                    hello['request_id'] = 'd' * 64
                body = b'' if opening == 'empty' else b'{' if opening == 'json' else json.dumps(hello).encode()
                packet = struct.pack('>I', len(body)) + body
                if opening == 'valid':
                    packet += struct.pack('>I', 0)  # Malformed manifest after a valid hello.
                context = wire.client_context(certificate_pem(request.certificate_der))
                with socket.create_connection((request.endpoint.host, request.endpoint.port), timeout=5) as raw:
                    with context.wrap_socket(raw, server_hostname=None) as tls:
                        tls.sendall(packet)
                        if opening == 'valid':
                            wire.read_frame(tls, request_id=rid, allowed=frozenset({'welcome'}))
                        reply = wire.read_frame(tls, request_id=rid if opening == 'valid' else '0' * 64,
                                                allowed=frozenset({'refuse'}))
                        observed.append((opening, reply['code']))
            sender['process'] = homes.start_sender(homes.receive_file)
        except BaseException as exc:  # noqa: BLE001 - the thread hands its failure to the test
            failures.append(exc)

    def launch(request, _path, _resumed):
        thread = threading.Thread(target=exercise, args=(request,), daemon=True)
        threads.append(thread)
        thread.start()

    def check_peer():
        if failures:
            raise failures[0]
        process = sender.get('process')
        if process is not None and process.poll() not in {None, 0}:
            raise AssertionError(homes.finish_sender(process))

    def approve_peer(_presentation):
        assert len(observed) == 6, 'an invalid offer reached approval'

    try:
        outcome, _ = homes.receive(start_sender=False, on_ready=launch, on_wait=check_peer,
                                   on_approval=approve_peer)
        threads[0].join(timeout=10)
        assert not threads[0].is_alive() and not failures
        assert outcome.ok and homes.finish_sender(sender['process'])['ok']
    finally:
        for thread in threads:
            thread.join(timeout=10)
        process = sender.get('process')
        if process is not None and process.poll() is None:
            process.kill()
            process.communicate(timeout=10)
        assert all(not thread.is_alive() for thread in threads)
    assert observed == [('valid', 'frame_oversized'), ('empty', 'frame_oversized'),
                        ('json', 'frame_invalid'), ('version', 'protocol_version_unsupported'),
                        ('type', 'frame_invalid'), ('request-id', 'request_mismatch')]


class FragmentedSocket:
    def __init__(self, body, clock, delay):
        self.body, self.clock, self.delay = bytearray(body), clock, delay
        self.timeout = 1.0

    def gettimeout(self):
        return self.timeout

    def settimeout(self, timeout):
        self.timeout = timeout

    def recv(self, length):
        if self.timeout < self.delay:
            self.clock[0] += self.timeout
            raise TimeoutError()
        self.clock[0] += self.delay
        part = self.body[:1]
        del self.body[:1]
        return bytes(part)


@pytest.mark.parametrize('delay,refused', [(0.01, False), (0.4, True)])
def test_partial_progress_does_not_restart_the_frame_deadline(monkeypatch, delay, refused):
    import time

    now = [0.0]
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    body = json.dumps(dict(v=TRANSFER_WIRE_VERSION, type='ack', request_id='a'*64, index=0)).encode()
    sock = FragmentedSocket(struct.pack('>I', len(body)) + body, now, delay)
    sock.timeout = 5.0
    if refused:
        with pytest.raises(TransferRefusal) as caught:
            wire.read_frame(sock, request_id='a'*64, allowed=frozenset({'ack'}))
        assert caught.value.code == 'network_error'
        assert now[0] <= 5.0
    else:
        assert wire.read_frame(sock, request_id='a'*64, allowed=frozenset({'ack'}))['index'] == 0
    assert sock.timeout == 5.0


def test_disk_preflight_waits_for_source_approval(homes, monkeypatch):
    from types import SimpleNamespace

    homes.seed_source()
    homes.prepare_destination()
    approved = []
    def disk_usage(_path):
        assert approved, 'an unapproved offer reached terminal disk preflight'
        return SimpleNamespace(total=1, used=1, free=0)
    monkeypatch.setattr('daecore.transfer.receiver.shutil.disk_usage', disk_usage)
    outcome, sent = homes.receive(on_approval=lambda presentation: approved.append(presentation))
    assert outcome.refusal_code == sent['refusal_code'] == 'insufficient_space'


def test_the_full_erasure_proof_repeats_only_after_the_ledger_changes(monkeypatch):
    from daecore.transfer import snapshot as module

    stamps = iter([1, 1, 1, 2, 2, 3])
    monkeypatch.setattr('daecore.memory.forget.erasure_ledger_stamp', lambda _config: next(stamps))
    proofs = []

    def prove(*_args, **_kwargs):
        proofs.append(len(proofs))
        if len(proofs) == 3:
            raise TransferRefusal('source_erasure_pending', 'erasure advanced')

    monkeypatch.setattr(module, 'refuse_erasure_after_snapshot', prove)
    check = module.erasure_guard(object(), object(), master_key=b'k' * 32)
    for _ in range(5):
        check()
    assert len(proofs) == 2  # one store proof per ledger state, not one per chunk
    with pytest.raises(TransferRefusal):
        check()


def test_erasure_after_an_ack_stops_the_next_send_window(homes, monkeypatch):
    from daecore.transfer import receiver

    seeded = homes.seed_source(imported=False, bulk_records=16, bulk_bytes=96000)
    target = seeded['records'][0]
    homes.prepare_destination()
    acknowledged = []
    original = receiver.write_frame

    def acknowledge(sock, kind, request_id, **fields):
        if kind == 'ack':
            acknowledged.append(fields['index'])
            if len(acknowledged) == 1:
                homes.seal_source_erasure(target.id, target.incarnation_id)
        return original(sock, kind, request_id, **fields)

    monkeypatch.setattr(receiver, 'write_frame', acknowledge)
    outcome, sent = homes.receive(decision='approve-window-one')
    assert not outcome.ok
    assert sent['refusal_code'] == 'source_erasure_pending'
    assert acknowledged == [0]


def test_completed_erasure_of_native_identity_revokes_a_captured_snapshot(homes, monkeypatch):
    from daecore.config import load_config
    from daecore.security.key_material import resolve_master
    from daecore.transfer import snapshot as module
    from daecore.transfer.contracts import Endpoint
    from daecore.transfer.request import new_receive_request

    homes.seed_source()
    captured = []
    original = module.capture_source_snapshot
    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        captured.append(result)
        return result
    monkeypatch.setattr(module, 'capture_source_snapshot', capture)
    request, _key = new_receive_request(endpoint=Endpoint('127.0.0.1', 12345))
    homes.capture_snapshot(request)
    snapshot, = captured
    assert snapshot.native_identities
    identity = next(iter(snapshot.native_identities))
    homes.seal_source_erasure(identity, 'f' * 64)
    homes.converge_source_erasure()
    with homes.as_source():
        config = load_config()
        with pytest.raises(TransferRefusal) as caught:
            module.refuse_erasure_after_snapshot(config, snapshot, master_key=resolve_master(config=config).key)
        assert caught.value.code == 'source_erasure_pending'
