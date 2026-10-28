"""The source side of continuity transfer.

Validate the receive file, let the operator confirm the recipient fingerprint
before any memory is read, capture one coherent encrypted snapshot, connect to
the pinned destination, and stream it with a bounded window. The source store is
opened read-only and is never mutated; the only local writes are bounded
encrypted staging that is removed afterwards.
"""
from __future__ import annotations

import secrets
import socket
import ssl
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore import term
from daecore._exclusive_lock import LockHeldError
from daecore.operation_files import WorkError
from daecore.transfer.contracts import (
    SEND_WINDOW,
    ReceiveRequest,
    TransferError,
    TransferManifest,
    TransferOutcome,
    TransferRefusal,
    transfer_fingerprint,
)
from daecore.transfer.receipt import identity_sha256, parse_wire_receipt
from daecore.transfer.request import certificate_pem, read_receive_file
from daecore.transfer.snapshot import (
    capture_source_snapshot,
    erasure_guard,
    expected_publication_after_withholding,
    refuse_erasure_after_snapshot,
)
from daecore.transfer.wire import (
    FRAME_TYPES_FROM_DESTINATION,
    client_context,
    io_deadline,
    peer_certificate_sha256,
    read_frame,
    refusal_frame_fields,
    refusal_from_frame,
    write_chunk,
    write_frame,
)

Progress = Callable[[str, str], None]

CONNECT_TIMEOUT_SECONDS = 15.0
FRAME_TIMEOUT_SECONDS = 60.0
APPROVAL_WAIT_SECONDS = 30 * 60.0
RECEIPT_WAIT_SECONDS = 6 * 60 * 60.0


def _silent(_stage: str, _detail: str) -> None:
    return None


def send_continuity(
    config: Any,
    *,
    receive_file: Path,
    approve_recipient: Callable[[ReceiveRequest], bool],
    progress: Progress | None = None,
) -> TransferOutcome:
    """Run one send attempt and return its typed outcome (never raises for refusals)."""
    report = progress or _silent
    started = time.perf_counter()
    timings: dict[str, float] = {}
    session: dict[str, Any] = {}
    request: ReceiveRequest | None = None
    try:
        request, _digest = read_receive_file(Path(receive_file))
        if request.is_expired():
            raise TransferRefusal(
                'request_expired',
                'the receive request has expired; create a new one on the destination',
            )
        report('validated', f'receive request {request.request_id[:16]} for {request.endpoint}')
        if not approve_recipient(request):
            raise TransferRefusal(
                'approval_declined',
                'the recipient fingerprint was not confirmed; nothing was read or sent',
            )
        return _send_approved(
            config, request,
            receive_file=Path(receive_file),
            report=report,
            timings=timings,
            started=started,
            session=session,
        )
    except (TransferRefusal, TransferError, OSError, WorkError, LockHeldError) as failure:
        if isinstance(failure, TransferRefusal):
            refusal = failure
        elif isinstance(failure, OSError | WorkError | LockHeldError):
            refusal = TransferRefusal(
                'source_not_ready',
                f'the source could not prepare encrypted transfer state '
                f'({term.error_kind(failure)})',
                repair='daecore doctor',
            )
        else:
            refusal = TransferRefusal(
                'request_state_invalid',
                f'the receive request cannot be used ({failure}); '
                'ask the destination for a new one',
            )
        timings['total'] = _elapsed(started)
        return TransferOutcome(
            ok=False,
            role='source',
            detail=refusal.reason,
            request_id=request.request_id if request else None,
            refusal_code=refusal.code,
            endpoint=str(request.endpoint) if request else None,
            receive_file=str(receive_file),
            recipient_fingerprint=request.recipient_fingerprint if request else None,
            transfer_fingerprint=session.get('transfer_fingerprint'),
            manifest_digest=session.get('manifest_digest'),
            timings_ms=timings,
            recovery_command=refusal.repair,
            cleanup_incomplete=tuple(session.get('cleanup_incomplete') or ()),
        )


def _elapsed(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def _require_exact_publication(snapshot: Any, summary: Any) -> dict[str, int]:
    """Prove the destination published exactly the subset its erasure named."""

    published_counts = summary.receipt.counts
    withheld = summary.receipt.erasure_withheld
    expected_counts, expected_record_ids = expected_publication_after_withholding(
        snapshot,
        summary.withheld_record_bitmap,
        withheld,
    )
    expected_counts['events'] += summary.receipt.publication_identity['cancellation_recovery']['events']
    if not (
        published_counts == expected_counts
        and summary.receipt.publication_identity['record_ids_sha256']
        == identity_sha256(expected_record_ids)
        and summary.receipt.publication_identity['accepted_exclusions'] == snapshot.exclusion_inventory
    ):
        raise TransferRefusal(
            'frame_invalid', 'published counts do not match the offered snapshot',
        )
    return published_counts


def _send_approved(
    config: Any,
    request: ReceiveRequest,
    *,
    receive_file: Path,
    report: Progress,
    timings: dict[str, float],
    started: float,
    session: dict[str, Any],
) -> TransferOutcome:
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.security.key_material import (
        KeyMaterialUnavailableError,
        derive_transfer_key,
        resolve_master,
    )
    from daecore.transfer.cleanup import sender_work

    home = resolve_memory_store_location(config).home
    try:
        master = resolve_master(config=config, home=home)
    except KeyMaterialUnavailableError as exc:
        raise TransferRefusal(
            'key_material_unavailable',
            f'the source installation key is unavailable: {exc}',
            repair='daecore doctor',
        ) from exc
    transfer_key = derive_transfer_key(bytes(master.key))
    group = None
    outcome = None
    try:
        with sender_work(home, request.request_id) as group:
            outcome = _send_snapshot(
                config, request, receive_file=receive_file, report=report,
                timings=timings, started=started, session=session,
                staging_path=group.payload / 'snapshot.enc',
                transfer_key=transfer_key, master_key=bytes(master.key),
            )
    finally:
        if group is not None and group.cleanup is not None and group.cleanup.status not in {'removed', 'absent'}:
            session['cleanup_incomplete'] = (str(group.path),)
    assert outcome is not None
    return replace(
        outcome,
        cleanup_incomplete=outcome.cleanup_incomplete + tuple(session.get('cleanup_incomplete') or ()),
    )


def _send_snapshot(
    config: Any, request: ReceiveRequest, *, receive_file: Path, report: Progress,
    timings: dict[str, float], started: float, session: dict[str, Any],
    staging_path: Path, transfer_key: bytes, master_key: bytes,
) -> TransferOutcome:
    tls: ssl.SSLSocket | None = None
    snapshot = None
    try:
        snapshot_started = time.perf_counter()
        snapshot = capture_source_snapshot(
            config,
            request=request,
            staging_path=staging_path,
            transfer_key=transfer_key,
            master_key=master_key,
        )
        timings['snapshot'] = _elapsed(snapshot_started)
        if request.is_expired():
            raise TransferRefusal(
                'request_expired',
                'the receive request expired while the source snapshot was prepared; create a new one',
            )
        manifest = snapshot.manifest
        withheld_natives = snapshot.withheld_native_records
        report(
            'snapshot',
            f'{term.count(manifest.counts["records"], "record")} '
            f'({manifest.counts["converted_native_records"]:,} converted from native memory), '
            f'{term.count(manifest.counts["events"], "event")} '
            f'in {term.count(manifest.chunk_count, "chunk")}'
            + (
                f'; {term.count(withheld_natives, "native record")} withheld as forgotten memory'
                if withheld_natives else ''
            ),
        )

        connect_started = time.perf_counter()
        tls = _connect(request)
        timings['handshake'] = _elapsed(connect_started)
        tls.settimeout(FRAME_TIMEOUT_SECONDS)
        session_tag = secrets.token_hex(32)
        write_frame(
            tls, 'hello', request.request_id,
            session_tag=session_tag,
            recipient_fingerprint=request.recipient_fingerprint,
            deadline=io_deadline(tls, request.expires_at),
        )
        welcome = _read(tls, request, {'welcome', 'refuse'})
        next_chunk = welcome.get('next_chunk')
        if type(next_chunk) is not int or next_chunk < 0:
            raise TransferRefusal('frame_invalid', 'welcome frame is invalid')
        report('connected', f'destination proved the request key; resuming at chunk {next_chunk}')

        fingerprint = transfer_fingerprint(request.request_id, session_tag, snapshot.digest)
        session['transfer_fingerprint'] = fingerprint
        session['manifest_digest'] = snapshot.digest
        write_frame(tls, 'manifest', request.request_id, manifest=manifest.as_dict(), deadline=io_deadline(tls, request.expires_at))
        report('transfer_fingerprint', fingerprint)
        tls.settimeout(min(APPROVAL_WAIT_SECONDS, _seconds_until(request.expires_at)))
        accept = _read(tls, request, {'accept', 'refuse'})
        resume_from = accept.get('next_chunk')
        if type(resume_from) is not int or not 0 <= resume_from <= manifest.chunk_count:
            raise TransferRefusal('frame_invalid', 'accept frame is invalid')
        erasure_unchanged = erasure_guard(config, snapshot, master_key=master_key)
        erasure_unchanged()
        tls.settimeout(FRAME_TIMEOUT_SECONDS)
        first_frame = time.perf_counter()
        _stream_chunks(tls, request, manifest, snapshot, resume_from, report,
                       before_send=erasure_unchanged)
        timings['stream'] = _elapsed(first_frame)
        from daecore.memory.publication import checked_handoff

        with checked_handoff(lambda: refuse_erasure_after_snapshot(config, snapshot, master_key=master_key)):
            write_frame(
                tls, 'complete', request.request_id,
                chunk_count=manifest.chunk_count,
                total_bytes=manifest.total_bytes,
                payload_sha256=manifest.payload_sha256,
                manifest_digest=str(session['manifest_digest']),
                deadline=io_deadline(tls, request.expires_at),
            )
        report('complete', 'waiting for the destination to publish and verify')
        # Once the destination has the complete payload, publication is an
        # offline operation. The invitation expiry no longer cancels it.
        tls.settimeout(RECEIPT_WAIT_SECONDS)
        receipt = _read(tls, request, {'receipt', 'refuse'}, after_publication=True)
        timings['total'] = _elapsed(started)
        summary = parse_wire_receipt(
            receipt.get('summary'),
            request_id=request.request_id,
            manifest_digest=str(session['manifest_digest']),
        )
        published_counts = _require_exact_publication(snapshot, summary)
        combined_cleanup = tuple(
            f'destination:{item}' for item in summary.cleanup_incomplete
        )
        return TransferOutcome(
            ok=True,
            role='source',
            detail='the destination received, published, and verified this continuity',
            request_id=request.request_id,
            endpoint=str(request.endpoint),
            receive_file=str(receive_file),
            recipient_fingerprint=request.recipient_fingerprint,
            transfer_fingerprint=fingerprint,
            manifest_digest=str(session['manifest_digest']),
            offered_counts=dict(manifest.counts),
            counts=published_counts,
            chunk_count=manifest.chunk_count,
            total_bytes=manifest.total_bytes,
            erasure_withheld=summary.receipt.erasure_withheld,
            withheld_native_records=withheld_natives,
            index_chunk_count=summary.receipt.index_chunk_count,
            verified=summary.receipt.verified,
            request_consumed=summary.request_consumed,
            cleanup_incomplete=combined_cleanup,
            timings_ms=timings,
        )
    except TransferRefusal as refusal:
        if tls is not None and refusal.code in {
            'source_erasure_pending',
            'source_state_inconsistent',
            'payload_invalid',
        }:
            public = (
                refusal
                if refusal.code in {'source_erasure_pending', 'payload_invalid'}
                else TransferRefusal(
                    refusal.code,
                    f'the source refused this transfer '
                    f'({refusal.code.replace("_", " ")}); its operator has the detail',
                )
            )
            try:
                write_frame(
                    tls,
                    'refuse',
                    request.request_id,
                    **refusal_frame_fields(public),
                )
            except (TransferRefusal, OSError):
                pass
        raise
    finally:
        if tls is not None:
            try:
                tls.close()
            except OSError:
                pass
        if snapshot is not None:
            snapshot.staging.close()



def _seconds_until(expires_at: datetime) -> float:
    remaining = (expires_at - datetime.now(tz=UTC)).total_seconds()
    return max(1.0, remaining)


def _connect(request: ReceiveRequest) -> ssl.SSLSocket:
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    # Transmitting canonical content is the source's network mutation; only an
    # admitted `memory send` operation may open the connection.
    require_operation_authority(Authority.NETWORK, Effect.MUTATE)
    seconds = (request.expires_at - datetime.now(UTC)).total_seconds()
    if seconds <= 0:
        raise TransferRefusal('request_expired', 'the receive request expired before connecting')
    deadline = time.monotonic() + min(CONNECT_TIMEOUT_SECONDS, seconds)
    try:
        raw = socket.create_connection(
            (request.endpoint.host, request.endpoint.port),
            timeout=max(0.001, deadline - time.monotonic()),
        )
    except OSError as exc:
        raise TransferRefusal(
            'endpoint_unreachable',
            f'no destination is listening at {request.endpoint}: {term.error_kind(exc)}',
        ) from exc
    context = client_context(certificate_pem(request.certificate_der))
    try:
        raw.settimeout(max(0.001, deadline - time.monotonic()))
        tls = context.wrap_socket(raw, server_hostname=None)
    except ssl.SSLError as exc:
        raw.close()
        raise TransferRefusal(
            'recipient_mismatch',
            'the listener did not prove the request certificate named in the receive file',
        ) from exc
    except OSError as exc:
        raw.close()
        raise TransferRefusal(
            'endpoint_unreachable',
            f'the destination closed the connection: {term.error_kind(exc)}',
        ) from exc
    try:
        if peer_certificate_sha256(tls) != request.certificate_sha256:
            raise TransferRefusal(
                'recipient_mismatch',
                'the listener presented a certificate other than the pinned request certificate',
            )
    except BaseException:
        tls.close()
        raise
    return tls


def _read(tls: ssl.SSLSocket, request: ReceiveRequest, allowed: set[str], *, after_publication: bool = False) -> dict[str, Any]:
    frame = read_frame(
        tls,
        request_id=request.request_id,
        allowed=FRAME_TYPES_FROM_DESTINATION & frozenset(allowed),
        deadline=io_deadline(tls, None if after_publication else request.expires_at),
    )
    if frame['type'] == 'refuse':
        raise refusal_from_frame(frame)
    return frame


def _stream_chunks(
    tls: ssl.SSLSocket,
    request: ReceiveRequest,
    manifest: TransferManifest,
    snapshot: Any,
    resume_from: int,
    report: Progress,
    *,
    before_send: Callable[[], None],
) -> None:
    from daecore.memory.publication import checked_handoff

    total = manifest.chunk_count
    in_flight: list[int] = []
    next_index = resume_from
    chunk_source = snapshot.staging.iter_chunks(resume_from)
    sent = 0
    while next_index < total or in_flight:
        while next_index < total and len(in_flight) < SEND_WINDOW:
            index, body = next(chunk_source)
            if index != next_index:
                raise TransferRefusal('payload_invalid', 'staged chunks are not contiguous')
            with checked_handoff(before_send):
                write_chunk(tls, request.request_id, index, body, deadline=io_deadline(tls, request.expires_at))
            in_flight.append(index)
            next_index += 1
            sent += 1
        ack = _read(tls, request, {'ack', 'refuse'})
        expected = in_flight.pop(0)
        if ack.get('index') != expected:
            raise TransferRefusal('frame_invalid', 'acknowledgement is out of order')
        if sent and sent % 64 == 0:
            report('streaming', f'{next_index:,} of {term.count(total, "chunk")} acknowledged')


__all__ = ['send_continuity']
