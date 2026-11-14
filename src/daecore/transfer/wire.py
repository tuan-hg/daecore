"""TLS contexts and framing for the transfer wire.

The wire is TLS 1.3 pinned to the request certificate. Inside it, every
message is a length-prefixed JSON frame that names the wire version and the
request; a ``chunk`` frame is followed by exactly ``bytes`` raw bytes. Frame
and chunk sizes are bounded before any allocation.
"""
from __future__ import annotations

import re
import socket
import ssl
import struct
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore._exclusive_lock import LockHeldError
from daecore.digests import is_sha256
from daecore.operation_files import WorkError
from daecore.transfer.contracts import (
    MAX_CHUNK_BYTES,
    MAX_FRAME_BYTES,
    TRANSFER_WIRE_VERSION,
    TransferRefusal,
    bounded_json_loads,
    canonical_json,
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


def server_context(
    certificate_pem: bytes, private_key_pem: bytes, *, home: Path, request_id: str,
) -> ssl.SSLContext:
    """Load TLS 1.3 credentials under the request's separate scratch lifetime."""
    from daecore.transfer.cleanup import temporary_tls_files

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.verify_mode = ssl.CERT_NONE
    try:
        with temporary_tls_files(home, request_id, certificate_pem, private_key_pem) as (cert_path, key_path):
            context.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    except (OSError, ValueError, WorkError, LockHeldError) as exc:
        raise TransferRefusal(
            'destination_not_ready',
            f'the request certificate could not be loaded ({exception_text.error_kind(exc)}); '
            'the listener was not started',
        ) from exc
    return context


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


def require_unexpired(expires_at: datetime) -> float:
    """Seconds left before a request expires; it can start a transfer only before then."""
    remaining = (expires_at - datetime.now(UTC)).total_seconds()
    if remaining <= 0:
        raise TransferRefusal('request_expired', 'the receive request expired before the transfer started')
    return remaining


def io_deadline(sock: socket.socket, expires_at: datetime | None = None) -> float:
    """One finite elapsed budget; successful fragments never renew it."""
    seconds = sock.gettimeout()
    seconds = 60.0 if seconds is None else seconds
    if expires_at is not None:
        seconds = min(seconds, require_unexpired(expires_at))
    return time.monotonic() + seconds


def _remaining_timeout(timeout: float | None, deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TransferRefusal('network_error', 'the peer exceeded the total I/O deadline')
    return remaining if timeout is None else min(timeout, remaining)


def read_exact(sock: socket.socket, length: int, *, deadline: float | None = None) -> bytes:
    if length < 0:
        raise TransferRefusal('frame_invalid', 'negative frame length')
    chunks: list[bytes] = []
    remaining = length
    deadline = io_deadline(sock) if deadline is None else deadline
    timeout = sock.gettimeout()
    try:
        while remaining:
            sock.settimeout(_remaining_timeout(timeout, deadline))
            piece = sock.recv(min(remaining, _IO_CHUNK))
            if not piece:
                raise WireClosed()
            chunks.append(piece)
            remaining -= len(piece)
    except TimeoutError as exc:
        raise TransferRefusal('network_error', 'the peer stopped responding') from exc
    except (ssl.SSLError, OSError) as exc:
        raise TransferRefusal('network_error', f'connection failed: {exception_text.error_kind(exc)}') from exc
    finally:
        sock.settimeout(timeout)
    return b''.join(chunks)


def write_all(sock: socket.socket, payload: bytes, *, deadline: float | None = None) -> None:
    deadline = io_deadline(sock) if deadline is None else deadline
    timeout = sock.gettimeout()
    try:
        sock.settimeout(_remaining_timeout(timeout, deadline))
        sock.sendall(payload)
    except TimeoutError as exc:
        raise TransferRefusal('network_error', 'the peer stopped reading') from exc
    except (ssl.SSLError, OSError) as exc:
        raise TransferRefusal('network_error', f'connection failed: {exception_text.error_kind(exc)}') from exc
    finally:
        sock.settimeout(timeout)


def write_frame(sock: socket.socket, frame_type: str, request_id: str, *, deadline: float | None = None, **fields: Any) -> None:
    body = {'v': TRANSFER_WIRE_VERSION, 'type': frame_type, 'request_id': request_id, **fields}
    encoded = canonical_json(body)
    if len(encoded) > MAX_FRAME_BYTES:
        raise TransferRefusal('frame_oversized', f'{frame_type} frame exceeds the frame limit')
    write_all(sock, _LENGTH.pack(len(encoded)) + encoded, deadline=deadline)


def read_frame(
    sock: socket.socket,
    *,
    request_id: str,
    allowed: frozenset[str],
    deadline: float | None = None,
) -> dict[str, Any]:
    """Read one frame, enforcing version, request binding, and type."""
    deadline = io_deadline(sock) if deadline is None else deadline
    header = read_exact(sock, _LENGTH.size, deadline=deadline)
    (length,) = _LENGTH.unpack(header)
    if length == 0 or length > MAX_FRAME_BYTES:
        raise TransferRefusal('frame_oversized', 'frame length is outside the contract')
    raw = read_exact(sock, length, deadline=deadline)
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


def read_chunk_body(sock: socket.socket, frame: dict[str, Any], *, deadline: float | None = None) -> tuple[int, bytes]:
    """Read the body announced by one ``chunk`` frame and check its digest."""
    index = frame.get('index')
    length = frame.get('bytes')
    digest = frame.get('sha256')
    if type(index) is not int or index < 0:
        raise TransferRefusal('frame_invalid', 'chunk index is invalid')
    if type(length) is not int or not 0 < length <= MAX_CHUNK_BYTES:
        raise TransferRefusal('frame_oversized', 'chunk length is outside the contract')
    if not is_sha256(digest):
        raise TransferRefusal('frame_invalid', 'chunk digest is malformed')
    body = read_exact(sock, length, deadline=deadline)
    if sha256_hex(body) != digest:
        raise TransferRefusal('chunk_digest_mismatch', f'chunk {index} did not match its digest')
    return index, body


def write_chunk(sock: socket.socket, request_id: str, index: int, body: bytes, *, deadline: float | None = None) -> None:
    deadline = io_deadline(sock) if deadline is None else deadline
    write_frame(sock, 'chunk', request_id, index=index, bytes=len(body), sha256=sha256_hex(body), deadline=deadline)
    write_all(sock, body, deadline=deadline)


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
    'io_deadline',
    'peer_certificate_sha256',
    'read_chunk_body',
    'read_exact',
    'read_frame',
    'refusal_frame_fields',
    'refusal_from_frame',
    'require_unexpired',
    'server_context',
    'write_all',
    'write_chunk',
    'write_frame',
]
