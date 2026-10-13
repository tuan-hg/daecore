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


@pytest.mark.parametrize('opening', ['empty', 'json', 'version', 'type', 'request-id', 'valid'])
def test_refusal_only_names_the_request_after_this_connection_proves_it(tmp_path, opening):
    import socket
    import time
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    from daecore.transfer import receiver

    rid = 'a' * 64
    request = SimpleNamespace(request_id=rid, recipient_fingerprint='b' * 64,
                              expires_at=datetime.now(UTC) + timedelta(minutes=1))
    session = receiver._Session(
        config=None, home=tmp_path, master_key=b'', transfer_key=b'',
        receive_file=tmp_path / 'receive.json', report=lambda *_: None,
        approve_transfer=lambda *_: pytest.fail('invalid offer reached approval'),
        started=time.perf_counter(), request=request,
        state=SimpleNamespace(next_chunk_index=lambda: 0),
    )
    # A preceding connection must not grant a new peer permission to learn it.
    session.hello_verified = True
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
        packet += struct.pack('>I', 0)  # A proven peer then sends a malformed manifest.
    server, peer = socket.socketpair()
    with server, peer:
        peer.settimeout(2)
        peer.sendall(packet)
        # TLS proves the server, not this peer's knowledge of the invitation.
        context = SimpleNamespace(wrap_socket=lambda conn, **_kwargs: conn)
        assert receiver._serve_connection(session, server, context) is None
        if opening == 'valid':
            wire.read_frame(peer, request_id=rid, allowed=frozenset({'welcome'}))
        reply = wire.read_frame(peer, request_id=rid if opening == 'valid' else '0' * 64,
                                allowed=frozenset({'refuse'}))
    assert reply['code'] in {'frame_oversized', 'frame_invalid', 'protocol_version_unsupported', 'request_mismatch'}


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
