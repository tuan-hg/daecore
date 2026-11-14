"""The receive request: a content-free public file and encrypted private state."""
from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.transfer.contracts import (
    MAX_CHUNK_BYTES,
    MAX_FRAME_BYTES,
    MAX_MEMBER_BYTES,
    Endpoint,
    TransferManifest,
    TransferRefusal,
)
from daecore.transfer.request import (
    ReceiveRequestState,
    new_receive_request,
    parse_receive_request,
    publish_receive_file,
    read_receive_file,
    receive_file_bytes,
)

NOW = datetime(2026, 8, 31, 12, 0, tzinfo=UTC)


def _request(port: int = 4711, now: datetime = NOW):
    return new_receive_request(endpoint=Endpoint('192.0.2.10', port), now=now)


def test_deep_receive_file_is_refused_before_approval_or_source_reads(tmp_path, monkeypatch):
    from daecore.transfer import sender
    from daecore.transfer.request import remove_receive_file_if_owned

    path = tmp_path / 'receive.json'
    payload = b'[' * 5000 + b']' * 5000
    path.write_bytes(payload)
    monkeypatch.setattr(sender, 'capture_source_snapshot', lambda *_a, **_k: pytest.fail('invalid request reached source access'))
    outcome = sender.send_continuity(
        None, receive_file=path,
        approve_recipient=lambda *_: pytest.fail('invalid request reached approval'),
    )
    assert not outcome.ok and outcome.refusal_code == 'receive_file_invalid'
    assert remove_receive_file_if_owned(path, 'a' * 64).status == 'changed'
    assert path.read_bytes() == payload


@pytest.mark.parametrize('scope', ['\x1b[2J', '\x1b]52;c;Zm9v\x07', '\x9b2J',
                                  'eth0\nrecipient fingerprint: forged', '\u202eevil', 'eth 0'])
def test_receive_endpoint_refuses_display_controls_even_with_valid_fingerprint(scope):
    request, _key = new_receive_request(endpoint=Endpoint('fe80::1%' + scope, 7700), now=NOW)
    with pytest.raises(TransferRefusal) as refusal:
        parse_receive_request(receive_file_bytes(request))
    assert refusal.value.code == 'receive_file_invalid'


@pytest.mark.parametrize('host', ['192.0.2.10', 'fd00::10', 'fe80::1%12', 'fe80::1%eth0'])
def test_receive_endpoint_keeps_plain_ip_and_scope_identifiers(host):
    request, _key = new_receive_request(endpoint=Endpoint(host, 7700), now=NOW)
    assert parse_receive_request(receive_file_bytes(request)) == request


def test_receive_cleanup_keeps_parent_authority_after_verification(tmp_path, monkeypatch):
    from daecore.transfer import request as owner
    from tests.core.test_rooted_file_read import _alias

    parent, outside, moved = tmp_path / 'exchange', tmp_path / 'private', tmp_path / 'moved'
    parent.mkdir()
    outside.mkdir()
    target = parent / 'receive.json'
    protected = outside / target.name
    protected.write_bytes(b'protected original')
    digest = publish_receive_file(target, _request()[0])
    parse = owner.parse_receive_request

    def substitute(raw):
        result = parse(raw)
        try:
            parent.rename(moved)
        except OSError:
            pass  # Windows custody can prevent replacement altogether.
        else:
            _alias(parent, outside)
        return result

    monkeypatch.setattr(owner, 'parse_receive_request', substitute)
    assert owner.remove_receive_file_if_owned(target, digest).status == 'removed'
    assert protected.read_bytes() == b'protected original'
    assert not ((moved if moved.exists() else parent) / target.name).exists()


def test_a_request_made_under_another_lifetime_keeps_its_creation_time(monkeypatch) -> None:
    """The source dates converted memory at the request's creation, which its signed certificate
    records, so a request made before the lifetime changed is still dated correctly."""
    monkeypatch.setattr('daecore.transfer.request.REQUEST_LIFETIME', timedelta(hours=24))
    made_earlier, _private_key = _request()
    monkeypatch.undo()

    assert made_earlier.expires_at == NOW + timedelta(hours=24)
    assert made_earlier.created_at == NOW
    assert _request()[0].created_at == NOW


def test_receive_file_is_content_free_atomic_and_never_replaces_a_file(tmp_path) -> None:
    request, private_key = _request()
    target = tmp_path / 'exchange' / 'receive.json'
    target.parent.mkdir()

    digest = publish_receive_file(target, request)

    document = json.loads(target.read_text(encoding='utf-8'))
    assert set(document) == {
        'format', 'version', 'request_id', 'expires_at', 'endpoint',
        'certificate', 'certificate_sha256', 'recipient_fingerprint',
    }
    assert b'PRIVATE KEY' not in target.read_bytes()
    assert private_key.startswith(b'-----BEGIN PRIVATE KEY-----')
    parsed, observed = read_receive_file(target)
    assert observed == digest
    assert parsed == request
    assert parsed.expires_at == NOW + timedelta(hours=1)
    assert [child.name for child in target.parent.iterdir()] == ['receive.json']

    with pytest.raises(TransferRefusal) as refused:
        publish_receive_file(target, _request()[0])
    assert refused.value.code == 'receive_file_exists'
    assert read_receive_file(target)[0] == request

    with pytest.raises(TransferRefusal) as refused:
        publish_receive_file(tmp_path / 'missing' / 'receive.json', request)
    assert refused.value.code == 'receive_file_location_invalid'


def test_receive_file_reader_refuses_nonregular_and_oversized_inputs(tmp_path) -> None:
    oversized = tmp_path / 'oversized.json'
    oversized.write_bytes(b'x' * (16 * 1024 + 1))
    with pytest.raises(TransferRefusal) as refused:
        read_receive_file(oversized)
    assert refused.value.code == 'receive_file_invalid'

    directory = tmp_path / 'directory'
    directory.mkdir()
    with pytest.raises(TransferRefusal) as refused:
        read_receive_file(directory)
    assert refused.value.code == 'receive_file_invalid'

    request, _key = _request()
    target = tmp_path / 'receive.json'
    publish_receive_file(target, request)
    link = tmp_path / 'receive-link.json'
    try:
        link.symlink_to(target)
    except OSError:
        return
    with pytest.raises(TransferRefusal) as refused:
        read_receive_file(link)
    assert refused.value.code == 'receive_file_invalid'


@pytest.mark.parametrize(
    ('mutate', 'code'),
    [
        (lambda d: d.update(endpoint={'host': d['endpoint']['host'], 'port': d['endpoint']['port'] + 1}), 'receive_file_modified'),
        (lambda d: d.update(expires_at='2030-01-01T00:00:00Z'), 'receive_file_modified'),
        (lambda d: d.update(recipient_fingerprint='0' * 64), 'receive_file_modified'),
        (lambda d: d.update(certificate_sha256='1' * 64), 'receive_file_modified'),
        (lambda d: d.update(version=2), 'protocol_version_unsupported'),
        (lambda d: d.update(format='daecore.backup'), 'receive_file_invalid'),
        (lambda d: d.update(note='hello'), 'receive_file_invalid'),
        (lambda d: d.pop('certificate'), 'receive_file_invalid'),
        (lambda d: d.update(request_id='xyz'), 'receive_file_invalid'),
    ],
)
def test_any_edit_to_the_receive_file_is_refused(mutate, code) -> None:
    request, _key = _request()
    document = json.loads(
        __import__('daecore.transfer.request', fromlist=['receive_file_bytes'])
        .receive_file_bytes(request)
    )
    mutate(document)
    with pytest.raises(TransferRefusal) as refused:
        parse_receive_request(json.dumps(document).encode('utf-8'))
    assert refused.value.code == code


def test_a_certificate_from_another_request_is_refused() -> None:
    from daecore.transfer.request import receive_file_bytes

    request, _key = _request()
    other, _other_key = _request()
    document = json.loads(receive_file_bytes(request))
    document['certificate'] = base64.b64encode(other.certificate_der).decode('ascii')
    document['certificate_sha256'] = other.certificate_sha256
    with pytest.raises(TransferRefusal) as refused:
        parse_receive_request(json.dumps(document).encode('utf-8'))
    assert refused.value.code == 'receive_file_modified'


def test_receive_file_endpoint_must_be_a_unicast_ip_literal() -> None:
    request, _key = _request()
    document = json.loads(receive_file_bytes(request))
    document['endpoint']['host'] = '\x1b[2Jforged-terminal-output'

    with pytest.raises(TransferRefusal) as refused:
        parse_receive_request(json.dumps(document).encode('utf-8'))

    assert refused.value.code == 'receive_file_invalid'
    assert 'forged' not in refused.value.reason


def test_expired_request_is_refused_before_the_operator_is_asked(tmp_path) -> None:
    from daecore.transfer.sender import send_continuity

    request, _key = _request(now=NOW - timedelta(days=3))
    target = tmp_path / 'receive.json'
    publish_receive_file(target, request)
    asked: list[object] = []

    outcome = send_continuity(
        SimpleNamespace(),
        receive_file=target,
        approve_recipient=lambda r: asked.append(r) or True,
    )

    assert outcome.ok is False
    assert outcome.refusal_code == 'request_expired'
    assert asked == []


def test_source_finishes_snapshot_before_opening_the_network(monkeypatch, tmp_path) -> None:
    from daecore.transfer.contracts import sha256_hex
    from daecore.transfer.sender import send_continuity
    from daecore.transfer.snapshot import SourceSnapshot

    request, _key = _request(now=datetime.now(tz=UTC))
    target = tmp_path / 'receive.json'
    publish_receive_file(target, request)
    home = tmp_path / 'home'
    order: list[str] = []

    class _Staging:
        def close(self):
            pass

    manifest = TransferManifest(
        request_id=request.request_id,
        recipient_fingerprint=request.recipient_fingerprint,
        memory_schema_version=1,
        encrypted_schema_version=1,
        counts={
            'records': 0, 'preserved_records': 0,
            'converted_native_records': 0, 'combined_native_duplicates': 0,
            'events': 0,
            'exclusion_families': 0, 'exclusion_markers': 0, 'cancellations': 0,
        },
        chunks=(),
        payload_sha256=sha256_hex(b''),
    )

    def _snapshot(*_args, **_kwargs):
        order.append('snapshot')
        return SourceSnapshot(
            manifest=manifest,
            digest=manifest.digest(),
            staging=_Staging(),
            incarnations={},
            withheld_native_records=0,
        )

    def _connect(_request):
        order.append('connect')
        raise TransferRefusal('endpoint_unreachable', 'test endpoint is closed')

    monkeypatch.setattr(
        'daecore.memory.canonical.location.resolve_memory_store_location',
        lambda _config: SimpleNamespace(home=home),
    )
    monkeypatch.setattr(
        'daecore.security.key_material.resolve_master',
        lambda **_kwargs: SimpleNamespace(key=b'k' * 32),
    )
    monkeypatch.setattr('daecore.transfer.sender.capture_source_snapshot', _snapshot)
    monkeypatch.setattr(
        'daecore.transfer.sender.refuse_erasure_after_snapshot',
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr('daecore.transfer.sender._connect', _connect)

    outcome = send_continuity(
        SimpleNamespace(),
        receive_file=target,
        approve_recipient=lambda _request: True,
    )

    assert outcome.refusal_code == 'endpoint_unreachable'
    assert order == ['snapshot', 'connect']


def test_manifest_limits_are_enforced_before_any_chunk_is_read(monkeypatch) -> None:
    from daecore.transfer.contracts import TRANSFER_WIRE_VERSION, sha256_hex

    monkeypatch.setattr('daecore.transfer.contracts.MAX_CHUNKS', 4)
    base = {
        'wire_version': TRANSFER_WIRE_VERSION,
        'request_id': 'a' * 64,
        'recipient_fingerprint': 'b' * 64,
        'memory_schema_version': 1,
        'encrypted_schema_version': 1,
        'counts': {
            'records': 0, 'preserved_records': 0,
            'converted_native_records': 0, 'combined_native_duplicates': 0,
            'events': 0,
            'exclusion_families': 0, 'exclusion_markers': 0, 'cancellations': 0,
        },
        'chunks': [],
        'payload_sha256': sha256_hex(b''),
    }
    with pytest.raises(TransferRefusal) as refused:
        TransferManifest.from_dict({**base, 'wire_version': 99})
    assert refused.value.code == 'protocol_version_unsupported'

    oversized = {
        **base,
        'chunk_count': 1,
        'total_bytes': MAX_CHUNK_BYTES + 1,
        'chunks': [{'index': 0, 'bytes': MAX_CHUNK_BYTES + 1, 'sha256': 'c' * 64}],
    }
    with pytest.raises(TransferRefusal) as refused:
        TransferManifest.from_dict(oversized)
    assert refused.value.code == 'limit_exceeded'

    too_many = {
        **base,
        'chunk_count': 5,
        'total_bytes': 5,
        'chunks': [{'index': i, 'bytes': 1, 'sha256': 'c' * 64} for i in range(5)],
    }
    with pytest.raises(TransferRefusal) as refused:
        TransferManifest.from_dict(too_many)
    assert refused.value.code == 'limit_exceeded'

    misnumbered = {
        **base,
        'chunk_count': 1,
        'total_bytes': 1,
        'chunks': [{'index': 1, 'bytes': 1, 'sha256': 'c' * 64}],
    }
    with pytest.raises(TransferRefusal) as refused:
        TransferManifest.from_dict(misnumbered)
    assert refused.value.code == 'manifest_invalid'

    with pytest.raises(TransferRefusal) as refused:
        TransferManifest.from_dict({**base, 'chunks': [{'index': 0, 'bytes': 1, 'sha256': 'c' * 64}]})
    assert refused.value.code == 'manifest_invalid'

    inconsistent = {
        **base,
        'counts': {**base['counts'], 'records': 1},
        'chunk_count': 0,
        'total_bytes': 0,
    }
    with pytest.raises(TransferRefusal) as refused:
        TransferManifest.from_dict(inconsistent)
    assert refused.value.code == 'manifest_invalid'


def test_a_manifest_must_name_this_runtime_payload_and_store_schemas() -> None:
    import dataclasses

    from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
    from daecore.schema_versions import MEMORY_SCHEMA_VERSION
    from daecore.transfer.contracts import sha256_hex
    from daecore.transfer.publication import payload_schema_refusal

    manifest = TransferManifest(
        request_id='a' * 64,
        recipient_fingerprint='b' * 64,
        memory_schema_version=MEMORY_SCHEMA_VERSION,
        encrypted_schema_version=ENCRYPTED_SCHEMA_VERSION,
        counts={
            'records': 0, 'preserved_records': 0,
            'converted_native_records': 0, 'combined_native_duplicates': 0,
            'events': 0,
            'exclusion_families': 0, 'exclusion_markers': 0, 'cancellations': 0,
        },
        chunks=(),
        payload_sha256=sha256_hex(b''),
    )
    assert payload_schema_refusal(manifest) is None
    for variant in (
        dataclasses.replace(manifest, memory_schema_version=MEMORY_SCHEMA_VERSION + 1),
        dataclasses.replace(manifest, memory_schema_version=MEMORY_SCHEMA_VERSION - 1),
        dataclasses.replace(manifest, encrypted_schema_version=ENCRYPTED_SCHEMA_VERSION + 1),
    ):
        refusal = payload_schema_refusal(variant)
        assert refusal is not None and refusal.code == 'payload_schema_mismatch'
        assert str(MEMORY_SCHEMA_VERSION) in refusal.reason


def test_sockets_open_only_under_an_admitted_transfer_operation() -> None:
    from daecore.operations.errors import OperationAuthorityError
    from daecore.transfer.contracts import Endpoint
    from daecore.transfer.receiver import _bind
    from daecore.transfer.sender import _connect
    from tests.transfer._harness import cli_operation, free_port

    unreachable = SimpleNamespace(endpoint=Endpoint('127.0.0.1', free_port()), certificate_der=b'',
                                  expires_at=datetime.now(UTC) + timedelta(minutes=1))
    with pytest.raises(OperationAuthorityError):
        _bind('127.0.0.1', 0)
    with pytest.raises(OperationAuthorityError):
        _connect(unreachable)

    with cli_operation('memory receive'):
        listener = _bind('127.0.0.1', 0)
        listener.close()
        # A wildcard or a name with multiple address answers would publish an
        # ambiguous endpoint. The operator must choose one numeric address.
        with pytest.raises(TransferRefusal, match='exactly one unicast'):
            _bind('0.0.0.0', 0)
    with cli_operation('memory send'), pytest.raises(TransferRefusal) as refused:
        _connect(unreachable)
    assert refused.value.code == 'endpoint_unreachable'


def test_only_protocol_fact_refusals_cross_the_wire_verbatim() -> None:
    from daecore.transfer.contracts import TransferRefusal
    from daecore.transfer.receiver import _WIRE_REASON_CODES, _wire_refusal
    from daecore.transfer.wire import refusal_from_frame

    local = TransferRefusal(
        'destination_not_empty',
        'this installation already holds native memory sources: claude:workspace@a1b2',
        repair='daecore sources',
    )
    public = _wire_refusal(local)
    assert public.code == 'destination_not_empty'
    assert 'claude:' not in public.reason and 'workspace' not in public.reason
    assert public.repair is None

    verbatim = TransferRefusal('payload_invalid', 'duplicate record identity')
    assert _wire_refusal(verbatim) is verbatim
    assert 'destination_not_empty' not in _WIRE_REASON_CODES
    assert 'insufficient_space' not in _WIRE_REASON_CODES

    hostile = refusal_from_frame({
        'code': 'approval_declined',
        'reason': '\x1b[2Jforged terminal output',
    })
    assert hostile.code == 'frame_invalid'
    assert 'forged' not in hostile.reason


def test_engine_state_faults_become_typed_outcomes(monkeypatch, tmp_path) -> None:
    """A private-state invariant violation still renders a --json result."""
    from daecore.transfer.contracts import TransferError, TransferRecoveryRequired
    from daecore.transfer.receiver import receive_continuity
    from daecore.transfer.sender import send_continuity

    def _broken(*_args, **_kwargs):
        raise TransferError('staged chunks are not contiguous')

    # Preflight's first step is the automatic maintenance recovery.
    monkeypatch.setattr('daecore.daemon.automatic_recovery.attempt_automatic_maintenance_recovery', _broken)
    monkeypatch.setattr('daecore.transfer.sender.read_receive_file', _broken)
    received = receive_continuity(
        None, receive_file=tmp_path / 'r.json', listen_host='127.0.0.1', listen_port=None,
        approve_transfer=lambda _presentation: False,
    )
    sent = send_continuity(None, receive_file=tmp_path / 'r.json', approve_recipient=lambda _r: False)
    for outcome in (received, sent):
        assert outcome.ok is False
        assert outcome.refusal_code == 'request_state_invalid'
        assert 'not contiguous' in outcome.detail
        assert outcome.to_dict()['refusal_code'] == 'request_state_invalid'

    def _unrecoverable(*_args, **_kwargs):
        raise TransferRecoveryRequired('rollback preserved')

    monkeypatch.setattr(
        'daecore.daemon.automatic_recovery.attempt_automatic_maintenance_recovery', _unrecoverable,
    )
    with pytest.raises(TransferRecoveryRequired):
        receive_continuity(
            None, receive_file=tmp_path / 'r.json', listen_host='127.0.0.1', listen_port=None,
            approve_transfer=lambda _presentation: False,
        )


def test_frame_and_member_limits_are_enforced() -> None:
    from daecore.transfer.members import ChunkPacker, decode_member, encode_member
    from daecore.transfer.wire import read_frame, write_frame

    left, right = socket.socketpair()
    try:
        left.sendall(struct.pack('>I', MAX_FRAME_BYTES + 1))
        with pytest.raises(TransferRefusal) as refused:
            read_frame(right, request_id='a' * 64, allowed=frozenset({'hello'}))
        assert refused.value.code == 'frame_oversized'
    finally:
        left.close()
        right.close()

    left, right = socket.socketpair()
    try:
        write_frame(
            left,
            'hello',
            'a' * 64,
            session_tag='b' * 64,
            recipient_fingerprint='c' * 64,
            extra='not part of the protocol',
        )
        with pytest.raises(TransferRefusal) as refused:
            read_frame(right, request_id='a' * 64, allowed=frozenset({'hello'}))
        assert refused.value.code == 'frame_invalid'
    finally:
        left.close()
        right.close()

    left, right = socket.socketpair()
    try:
        nested_frame = (
            b'{"v":1,"type":"hello","request_id":"'
            + b'a' * 64
            + b'","extra":'
            + b'[' * 2000
            + b'0'
            + b']' * 2000
            + b'}'
        )
        left.sendall(struct.pack('>I', len(nested_frame)) + nested_frame)
        with pytest.raises(TransferRefusal) as refused:
            read_frame(right, request_id='a' * 64, allowed=frozenset({'hello'}))
        assert refused.value.code == 'frame_invalid'
        assert 'nested too deeply' in refused.value.reason
    finally:
        left.close()
        right.close()

    with pytest.raises(TransferRefusal) as refused:
        encode_member('record', {'content': 'x' * (MAX_MEMBER_BYTES + 1)})
    assert refused.value.code == 'limit_exceeded'

    packer = ChunkPacker()
    line = b'x' * (MAX_CHUNK_BYTES // 2 + 1)
    assert packer.add(line) is None
    emitted = packer.add(line)
    assert emitted == line
    assert packer.flush() == line
    assert packer.flush() is None

    nested = (
        b'{"member":"record","record":{"metadata":'
        + b'[' * 2000
        + b'0'
        + b']' * 2000
        + b'}}\n'
    )
    with pytest.raises(TransferRefusal) as refused:
        decode_member(nested)
    assert refused.value.code == 'payload_invalid'


def test_private_request_state_never_stores_the_key_in_the_clear(tmp_path) -> None:
    request, private_key = _request()
    target = tmp_path / 'receive.json'
    digest = publish_receive_file(target, request)
    key = b'k' * 32
    private_chunk = b'private-transfer-chunk-fd96d761ec444a3dba4b9f29993d63ac'
    home = tmp_path / 'home'
    home.mkdir()

    state = ReceiveRequestState.create(
        home, key,
        request=request,
        private_key_pem=private_key,
        receive_file=target,
        receive_file_sha256=digest,
    )
    try:
        assert state.request() == request
        assert state.private_key_pem() == private_key
        assert state.phase == 'listening'
        assert state.next_chunk_index() == 0
        state.store_chunk(0, 'c' * 64, private_chunk)
        assert state.next_chunk_index() == 1
    finally:
        state.close()

    for path in home.rglob('*'):
        if path.is_file():
            assert b'PRIVATE KEY' not in path.read_bytes(), path
            assert private_chunk not in path.read_bytes(), path

    from daecore.storage.database import EncryptedDbUnavailable

    with pytest.raises(EncryptedDbUnavailable):
        ReceiveRequestState.open(home, b'w' * 32, request.request_id)
    reopened = ReceiveRequestState.open(home, key, request.request_id)
    try:
        assert reopened.chunk_count() == 1
    finally:
        reopened.close()


def test_a_failed_state_creation_closes_its_database_before_cleanup(tmp_path, monkeypatch) -> None:
    from daecore.operation_files import WorkArea
    from daecore.paths import TRANSFER_WORK_KIND
    from daecore.storage import database
    from daecore.transfer import request as request_module

    request, private_key = _request()
    target = tmp_path / 'receive.json'
    digest = publish_receive_file(target, request)
    home = tmp_path / 'home'
    home.mkdir()
    opened = []
    real_open = database.open_encrypted_db

    def recording_open(*args, **kwargs):
        opened.append(real_open(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(database, 'open_encrypted_db', recording_open)
    monkeypatch.setattr(request_module, '_STATE_DDL', (*request_module._STATE_DDL, 'CREATE TABLE broken ('))

    with pytest.raises(Exception, match='incomplete input'):
        ReceiveRequestState.create(
            home, b'k' * 32, request=request, private_key_pem=private_key,
            receive_file=target, receive_file_sha256=digest,
        )

    assert len(opened) == 1
    with pytest.raises(Exception, match='closed'):
        opened[0].execute('SELECT 1')
    # Nothing holds the database open, so the incomplete work is removed.
    assert not list(WorkArea(home).root.glob(f'{TRANSFER_WORK_KIND}-*'))


def test_tls_private_temp_cleanup_failure_aborts_then_self_heals(monkeypatch, tmp_path) -> None:
    from daecore.transfer.request import certificate_pem
    from daecore.transfer.wire import server_context

    request, private_key = _request()
    private_dir = tmp_path / 'private'
    original_unlink = Path.unlink

    def _refuse_key_unlink(path: Path, *args, **kwargs):
        if path.name == 'key.pem':
            raise PermissionError('held by scanner')
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'unlink', _refuse_key_unlink)
    with pytest.raises(TransferRefusal) as refused:
        server_context(
            certificate_pem(request.certificate_der),
            private_key,
            home=private_dir, request_id=request.request_id,
        )
    assert refused.value.code == 'destination_not_ready'
    assert list(private_dir.glob('work/transfer-tls-*/payload/key.pem'))

    monkeypatch.setattr(Path, 'unlink', original_unlink)
    server_context(
        certificate_pem(request.certificate_der),
        private_key,
        home=private_dir, request_id=request.request_id,
    )
    assert not list(private_dir.glob('work/transfer-tls-*'))
    assert not list(private_dir.rglob('*.pem'))


def test_wire_receipt_requires_exact_verified_publication_identity() -> None:
    from daecore.transfer.contracts import PUBLICATION_RECEIPT_SCHEMA_VERSION
    from daecore.transfer.receipt import parse_wire_receipt

    counts = {
        'records': 1,
        'converted_records': 0,
        'events': 1,
    }
    identity = {
        'schema_version': PUBLICATION_RECEIPT_SCHEMA_VERSION,
        'counts': counts,
        'current_count': 1,
        'record_ids_sha256': 'a' * 64,
        'current_ids_sha256': 'b' * 64,
        'record_payloads_sha256': 'c' * 64,
        'event_payloads_sha256': 'd' * 64,
        'index_memory_count': 1,
        'index_memory_ids_sha256': 'b' * 64,
        'exclusion_authority': {'families': 0, 'markers': 0, 'cancellations': 0, 'sha256': '5276f0450b22c360c01458627b271d2c821695ffe222699a32949755d23d7c99'},
        'cancellation_recovery': {'events': 0, 'event_ids_sha256': hashlib.sha256(b'').hexdigest()},
        'accepted_exclusions': {'families': 0, 'markers': 0, 'cancellations': 0, 'sha256': '5276f0450b22c360c01458627b271d2c821695ffe222699a32949755d23d7c99'},
    }
    document = {
        'schema_version': PUBLICATION_RECEIPT_SCHEMA_VERSION,
        'request_id': '1' * 64,
        'manifest_digest': '2' * 64,
        'publication_identity': identity,
        'erasure_withheld': 0,
        'index_chunk_count': 1,
        'verified': True,
        'withheld_record_bitmap': '',
        'request_consumed': True,
        'cleanup_incomplete': [],
    }
    parsed = parse_wire_receipt(
        document,
        request_id='1' * 64,
        manifest_digest='2' * 64,
    )
    assert parsed.receipt.counts == counts
    assert parsed.withheld_record_bitmap == b''

    for changed in (
        {**document, 'verified': False},
        {**document, 'request_id': '3' * 64},
        {
            **document,
            'publication_identity': {
                **identity,
                'counts': {**counts, 'converted_records': 2},
            },
        },
        {**document, 'index_chunk_count': -1},
        {**document, 'withheld_record_bitmap': 'AQ=='},
    ):
        with pytest.raises(TransferRefusal):
            parse_wire_receipt(
                changed,
                request_id='1' * 64,
                manifest_digest='2' * 64,
            )


def test_retired_relationship_member_is_refused_on_read_and_write() -> None:
    from daecore.transfer.contracts import TransferRefusal
    from daecore.transfer.members import decode_member, encode_member

    with pytest.raises(TransferRefusal, match='unknown member kind'):
        encode_member('edge', {})
    with pytest.raises(TransferRefusal, match='unknown member kind'):
        decode_member(b'{"member":"edge","edge":{}}\n')


def test_source_rejects_a_receipt_that_underpublishes_after_erasure(monkeypatch) -> None:
    """One withheld record cannot excuse missing unrelated events."""

    from daecore.transfer.contracts import TransferRefusal
    from daecore.transfer.receipt import identity_sha256
    from daecore.transfer.sender import _require_exact_publication
    from tests._helpers.evidence_ids import mem_ref

    survivor = mem_ref('published on destination')
    expected = {
        'records': 1,
        'converted_records': 1,
        'events': 3,
    }
    monkeypatch.setattr(
        'daecore.transfer.sender.expected_publication_after_withholding',
        lambda _snapshot, _bitmap, _count: (expected, [survivor]),
    )
    summary = SimpleNamespace(
        withheld_record_bitmap=b'\x01',
        receipt=SimpleNamespace(
            erasure_withheld=1,
            counts={**expected, 'events': 0},
            publication_identity={
                'record_ids_sha256': identity_sha256([survivor]),
                'cancellation_recovery': {'events': 0, 'event_ids_sha256': identity_sha256([])},
            },
        ),
    )

    with pytest.raises(TransferRefusal, match='published counts'):
        _require_exact_publication(SimpleNamespace(), summary)


def test_erasure_bitmap_exists_only_on_the_live_wire_receipt() -> None:
    from daecore.transfer.contracts import PUBLICATION_RECEIPT_SCHEMA_VERSION
    from daecore.transfer.receipt import (
        PublicationReceipt,
        receipt_document,
        wire_receipt_document,
    )

    identity = {
        'schema_version': PUBLICATION_RECEIPT_SCHEMA_VERSION,
        'counts': {
            'records': 0,
            'converted_records': 0,
            'events': 0,
        },
        'current_count': 0,
        'record_ids_sha256': 'a' * 64,
        'current_ids_sha256': 'b' * 64,
        'record_payloads_sha256': 'c' * 64,
        'event_payloads_sha256': 'd' * 64,
        'index_memory_count': 0,
        'index_memory_ids_sha256': 'b' * 64,
        'exclusion_authority': {'families': 0, 'markers': 0, 'cancellations': 0, 'sha256': '5276f0450b22c360c01458627b271d2c821695ffe222699a32949755d23d7c99'},
        'cancellation_recovery': {'events': 0, 'event_ids_sha256': hashlib.sha256(b'').hexdigest()},
        'accepted_exclusions': {'families': 0, 'markers': 0, 'cancellations': 0, 'sha256': '5276f0450b22c360c01458627b271d2c821695ffe222699a32949755d23d7c99'},
    }
    receipt = PublicationReceipt(
        request_id='1' * 64,
        manifest_digest='2' * 64,
        publication_identity=identity,
        erasure_withheld=1,
        index_chunk_count=0,
        verified=True,
        timings_ms={},
        wire_withheld_bitmap='AQ==',
    )

    durable = receipt_document(receipt)
    assert 'withheld_record_bitmap' not in durable
    wire = wire_receipt_document(
        durable,
        withheld_record_bitmap=receipt.wire_withheld_bitmap,
        request_consumed=True,
        cleanup_incomplete=(),
    )
    assert wire['withheld_record_bitmap'] == 'AQ=='
