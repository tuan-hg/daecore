"""TLS contexts and framing for the transfer wire.

The wire is TLS 1.3 pinned to the request certificate. Inside it, every
message is a length-prefixed JSON frame that names the wire version and the
request; a ``chunk`` frame is followed by exactly ``bytes`` raw bytes. Frame
and chunk sizes are bounded before any allocation.
"""
from __future__ import annotations

import os
import re
import secrets
import socket
import ssl
import struct
from pathlib import Path
from typing import Any

from daecore.transfer.contracts import (
    MAX_CHUNK_BYTES,
    MAX_FRAME_BYTES,
    TRANSFER_WIRE_VERSION,
    TransferRefusal,
    bounded_json_loads,
    canonical_json,
    is_hex64,
    sha256_hex,
)

FRAME_TYPES_FROM_SOURCE = frozenset({'hello', 'manifest', 'chunk', 'complete', 'refuse'})
FRAME_TYPES_FROM_DESTINATION = frozenset({'welcome', 'accept', 'ack', 'receipt', 'refuse'})
_FRAME_FIELDS = {
    'hello': frozenset({'v', 'type', 'request_id', 'session_tag', 'recipient_fingerprint'}),
    'manifest': frozenset({'v', 'type', 'request_id', 'manifest'}),
    'chunk': frozenset({'v', 'type', 'request_id', 'index', 'bytes', 'sha256'}),
    'complete': frozenset({
        'v', 'type', 'request_id', 'chunk_count', 'total_bytes',
        'payload_sha256', 'manifest_digest',
    }),
    'welcome': frozenset({'v', 'type', 'request_id', 'next_chunk'}),
    'accept': frozenset({'v', 'type', 'request_id', 'next_chunk'}),
    'ack': frozenset({'v', 'type', 'request_id', 'index'}),
    'receipt': frozenset({'v', 'type', 'request_id', 'summary'}),
    'refuse': frozenset({'v', 'type', 'request_id', 'code', 'reason'}),
}
_LENGTH = struct.Struct('>I')
_IO_CHUNK = 64 * 1024
_PRIVATE_TEMP = re.compile(r'^\.request-(?:key|cert)-[0-9a-f]{16}\.pem$')
_REFUSAL_CODE = re.compile(r'^[a-z][a-z0-9_]{0,63}$')
_MAX_REFUSAL_REASON_CHARS = 512
_MAX_REFUSAL_REPAIR_CHARS = 256


class WireClosed(TransferRefusal):
    """The peer closed the connection before the protocol finished."""

    def __init__(self, reason: str = 'the connection closed before the transfer finished') -> None:
        super().__init__('network_error', reason)


class PeerRefusal(TransferRefusal):
    """A refusal received from the unauthenticated transfer peer."""


# ---------------------------------------------------------------------------
# TLS contexts
# ---------------------------------------------------------------------------


def server_context(certificate_pem: bytes, private_key_pem: bytes, *, private_dir: Path) -> ssl.SSLContext:
    """Build the destination's TLS 1.3 server context.

    Python's TLS server context can load a private key only from a file, so
    the key is materialized under ``private_dir`` with owner-only permissions
    for the duration of one ``load_cert_chain`` call and unlinked immediately
    afterwards. The durable copy stays inside the encrypted request state.
    The mode bits are advisory on Windows, where the file relies on the access
    control the Daecore home inherits from the user profile.
    """
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.verify_mode = ssl.CERT_NONE
    private_dir = Path(private_dir)
    private_dir.mkdir(parents=True, exist_ok=True)
    _remove_private_temp_residue(private_dir)
    suffix = secrets.token_hex(8)
    key_path = private_dir / f'.request-key-{suffix}.pem'
    cert_path = private_dir / f'.request-cert-{suffix}.pem'
    cleanup_failures: list[Path] = []
    load_failure: BaseException | None = None
    try:
        _write_private_file(key_path, private_key_pem)
        _write_private_file(cert_path, certificate_pem)
        context.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    except (OSError, ssl.SSLError, ValueError) as exc:
        load_failure = exc
    finally:
        for path in (key_path, cert_path):
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            except OSError:
                cleanup_failures.append(path)
    if cleanup_failures:
        raise TransferRefusal(
            'destination_not_ready',
            'the temporary TLS private material could not be removed; '
            'the listener was not started'
        )
    if load_failure is not None:
        raise TransferRefusal(
            'destination_not_ready',
            f'the request certificate could not be loaded ({type(load_failure).__name__}); '
            'the listener was not started',
        ) from load_failure
    return context


def _remove_private_temp_residue(private_dir: Path) -> None:
    """Remove only exact product-owned TLS temp names left by a dead process."""
    failures: list[Path] = []
    try:
        candidates = list(Path(private_dir).iterdir())
    except OSError as exc:
        raise TransferRefusal(
            'destination_not_ready',
            'the request directory cannot be checked for TLS key residue',
        ) from exc
    for path in candidates:
        if not _PRIVATE_TEMP.fullmatch(path.name):
            continue
        try:
            if path.is_symlink() or not path.is_file():
                failures.append(path)
                continue
            path.unlink()
        except OSError:
            failures.append(path)
    if failures:
        raise TransferRefusal(
            'destination_not_ready',
            'a temporary TLS private-key file could not be removed; '
            'the listener was not started'
        )


def _write_private_file(path: Path, payload: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def client_context(certificate_pem: bytes) -> ssl.SSLContext:
    """Build the source's TLS 1.3 client context pinned to one certificate."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.check_hostname = False
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_verify_locations(cadata=certificate_pem.decode('ascii'))
    return context


def peer_certificate_sha256(tls_socket: ssl.SSLSocket) -> str:
    der = tls_socket.getpeercert(binary_form=True)
    if not der:
        raise TransferRefusal('recipient_mismatch', 'the peer presented no certificate')
    return sha256_hex(der)


# ---------------------------------------------------------------------------
# Framing
# ---------------------------------------------------------------------------


def read_exact(sock: socket.socket, length: int) -> bytes:
    if length < 0:
        raise TransferRefusal('frame_invalid', 'negative frame length')
    chunks: list[bytes] = []
    remaining = length
    while remaining:
        try:
            piece = sock.recv(min(remaining, _IO_CHUNK))
        except TimeoutError as exc:
            raise TransferRefusal('network_error', 'the peer stopped responding') from exc
        except (ssl.SSLError, OSError) as exc:
            raise TransferRefusal('network_error', f'connection failed: {type(exc).__name__}') from exc
        if not piece:
            raise WireClosed()
        chunks.append(piece)
        remaining -= len(piece)
    return b''.join(chunks)


def write_all(sock: socket.socket, payload: bytes) -> None:
    try:
        sock.sendall(payload)
    except TimeoutError as exc:
        raise TransferRefusal('network_error', 'the peer stopped reading') from exc
    except (ssl.SSLError, OSError) as exc:
        raise TransferRefusal('network_error', f'connection failed: {type(exc).__name__}') from exc


def write_frame(sock: socket.socket, frame_type: str, request_id: str, **fields: Any) -> None:
    body = {'v': TRANSFER_WIRE_VERSION, 'type': frame_type, 'request_id': request_id, **fields}
    encoded = canonical_json(body)
    if len(encoded) > MAX_FRAME_BYTES:
        raise TransferRefusal('frame_oversized', f'{frame_type} frame exceeds the frame limit')
    write_all(sock, _LENGTH.pack(len(encoded)) + encoded)


def read_frame(
    sock: socket.socket,
    *,
    request_id: str,
    allowed: frozenset[str],
) -> dict[str, Any]:
    """Read one frame, enforcing version, request binding, and type."""
    header = read_exact(sock, _LENGTH.size)
    (length,) = _LENGTH.unpack(header)
    if length == 0 or length > MAX_FRAME_BYTES:
        raise TransferRefusal('frame_oversized', 'frame length is outside the contract')
    raw = read_exact(sock, length)
    frame = bounded_json_loads(raw, code='frame_invalid', subject='frame')
    if not isinstance(frame, dict):
        raise TransferRefusal('frame_invalid', 'frame is not an object')
    if frame.get('v') != TRANSFER_WIRE_VERSION:
        raise TransferRefusal(
            'protocol_version_unsupported',
            f'transfer wire version {frame.get("v")!r} is not supported',
        )
    frame_type = frame.get('type')
    if not isinstance(frame_type, str) or frame_type not in allowed:
        raise TransferRefusal('frame_invalid', f'unexpected frame {frame_type!r}')
    if frame.get('request_id') != request_id:
        raise TransferRefusal('request_mismatch', 'frame names another receive request')
    expected_fields = _FRAME_FIELDS[frame_type]
    actual_fields = frozenset(frame)
    if frame_type == 'refuse' and 'repair' in actual_fields:
        actual_fields = actual_fields - {'repair'}
        repair = frame.get('repair')
        if not isinstance(repair, str) or not repair:
            raise TransferRefusal('frame_invalid', 'refusal repair is invalid')
    if actual_fields != expected_fields:
        raise TransferRefusal('frame_invalid', f'{frame_type} frame fields do not match the contract')
    return frame


def read_chunk_body(sock: socket.socket, frame: dict[str, Any]) -> tuple[int, bytes]:
    """Read the body announced by one ``chunk`` frame and check its digest."""
    index = frame.get('index')
    length = frame.get('bytes')
    digest = frame.get('sha256')
    if type(index) is not int or index < 0:
        raise TransferRefusal('frame_invalid', 'chunk index is invalid')
    if type(length) is not int or not 0 < length <= MAX_CHUNK_BYTES:
        raise TransferRefusal('frame_oversized', 'chunk length is outside the contract')
    if not is_hex64(digest):
        raise TransferRefusal('frame_invalid', 'chunk digest is malformed')
    body = read_exact(sock, length)
    if sha256_hex(body) != digest:
        raise TransferRefusal('chunk_digest_mismatch', f'chunk {index} did not match its digest')
    return index, body


def write_chunk(sock: socket.socket, request_id: str, index: int, body: bytes) -> None:
    write_frame(sock, 'chunk', request_id, index=index, bytes=len(body), sha256=sha256_hex(body))
    write_all(sock, body)


def refusal_frame_fields(refusal: TransferRefusal) -> dict[str, Any]:
    fields: dict[str, Any] = {'code': refusal.code, 'reason': refusal.reason}
    if refusal.repair:
        fields['repair'] = refusal.repair
    return fields


def refusal_from_frame(frame: dict[str, Any]) -> TransferRefusal:
    code = frame.get('code')
    reason = frame.get('reason')
    repair = frame.get('repair')
    if (
        not isinstance(code, str)
        or _REFUSAL_CODE.fullmatch(code) is None
        or not isinstance(reason, str)
        or not reason
        or len(reason) > _MAX_REFUSAL_REASON_CHARS
        or not reason.isprintable()
        or (
            repair is not None
            and (
                not isinstance(repair, str)
                or not repair
                or len(repair) > _MAX_REFUSAL_REPAIR_CHARS
                or not repair.isprintable()
            )
        )
    ):
        return PeerRefusal('frame_invalid', 'the peer sent an invalid refusal frame')
    return PeerRefusal(
        code,
        reason,
        repair=repair if isinstance(repair, str) and repair else None,
    )


__all__ = [
    'FRAME_TYPES_FROM_DESTINATION',
    'FRAME_TYPES_FROM_SOURCE',
    'PeerRefusal',
    'WireClosed',
    'client_context',
    'peer_certificate_sha256',
    'read_chunk_body',
    'read_exact',
    'read_frame',
    'refusal_frame_fields',
    'refusal_from_frame',
    'server_context',
    'write_all',
    'write_chunk',
    'write_frame',
]
