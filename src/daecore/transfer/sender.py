"""The source side of continuity transfer.

Validate the receive file, let the operator confirm the recipient fingerprint
before any memory is read, capture one coherent encrypted snapshot, connect to
the pinned destination, and stream it with a bounded window. The source store is
opened read-only and is never mutated; the only local writes are bounded
encrypted staging that is removed afterwards.
"""
from __future__ import annotations

import os
import secrets
import socket
import ssl
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore.transfer.contracts import (
    SEND_WINDOW,
    ReceiveRequest,
    TransferError,
    TransferManifest,
    TransferOutcome,
    TransferRefusal,
    transfer_fingerprint,
)
from daecore.transfer.receipt import parse_wire_receipt
from daecore.transfer.request import certificate_pem, read_receive_file, transfer_root
from daecore.transfer.snapshot import capture_source_snapshot, refuse_erasure_after_snapshot
from daecore.transfer.wire import (
    FRAME_TYPES_FROM_DESTINATION,
    client_context,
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
    except (TransferRefusal, TransferError, OSError) as failure:
        if isinstance(failure, TransferRefusal):
            refusal = failure
        elif isinstance(failure, OSError):
            refusal = TransferRefusal(
                'source_not_ready',
                f'the source could not prepare encrypted transfer state '
                f'({type(failure).__name__})',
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
    from daecore.daemon.filelock import acquire_held_lock
    from daecore.memory.location import resolve_memory_store_location
    from daecore.security.key_material import (
        KeyMaterialUnavailableError,
        derive_transfer_key,
        resolve_master,
    )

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
    root = transfer_root(home)
    root.mkdir(parents=True, exist_ok=True)
    send_lock = acquire_held_lock(root / 'source-send.lock')
    if send_lock is None:
        raise TransferRefusal(
            'source_busy',
            'another continuity export is already reading this installation',
        )
    staging_path = root / (
        f'send-{request.request_id}-{os.getpid()}-{secrets.token_hex(8)}.enc'
    )

    tls: ssl.SSLSocket | None = None
    snapshot = None
    try:
        _remove_sender_staging_residue(root)
        snapshot_started = time.perf_counter()
        snapshot = capture_source_snapshot(
            config,
            request=request,
            staging_path=staging_path,
            transfer_key=transfer_key,
            master_key=bytes(master.key),
        )
        timings['snapshot'] = _elapsed(snapshot_started)
        if request.is_expired():
            raise TransferRefusal(
                'request_expired',
                'the receive request expired while the source snapshot was prepared; create a new one',
            )
        manifest = snapshot.manifest
        withheld_natives = snapshot.withheld_native_records
        converted_offered = snapshot.converted_records
        report(
            'snapshot',
            f'{manifest.counts["records"]} record(s) '
            f'({manifest.counts["converted_native_records"]} native memory converted), '
            f'{manifest.counts["events"]} event(s), {manifest.counts["edges"]} edge(s) '
            f'in {manifest.chunk_count} chunk(s)'
            + (
                f'; {withheld_natives} native record(s) withheld as forgotten memory'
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
        )
        welcome = _read(tls, request, {'welcome', 'refuse'})
        next_chunk = welcome.get('next_chunk')
        if type(next_chunk) is not int or next_chunk < 0:
            raise TransferRefusal('frame_invalid', 'welcome frame is invalid')
        report('connected', f'destination proved the request key; resuming at chunk {next_chunk}')

        fingerprint = transfer_fingerprint(request.request_id, session_tag, snapshot.digest)
        session['transfer_fingerprint'] = fingerprint
        session['manifest_digest'] = snapshot.digest
        write_frame(tls, 'manifest', request.request_id, manifest=manifest.as_dict())
        report('transfer_fingerprint', fingerprint)
        tls.settimeout(min(APPROVAL_WAIT_SECONDS, _seconds_until(request.expires_at)))
        accept = _read(tls, request, {'accept', 'refuse'})
        resume_from = accept.get('next_chunk')
        if type(resume_from) is not int or not 0 <= resume_from <= manifest.chunk_count:
            raise TransferRefusal('frame_invalid', 'accept frame is invalid')
        refuse_erasure_after_snapshot(
            config,
            snapshot,
            master_key=bytes(master.key),
        )
        tls.settimeout(FRAME_TIMEOUT_SECONDS)
        first_frame = time.perf_counter()
        _stream_chunks(tls, request, manifest, snapshot, resume_from, report)
        timings['stream'] = _elapsed(first_frame)
        refuse_erasure_after_snapshot(
            config,
            snapshot,
            master_key=bytes(master.key),
        )
        write_frame(
            tls, 'complete', request.request_id,
            chunk_count=manifest.chunk_count,
            total_bytes=manifest.total_bytes,
            payload_sha256=manifest.payload_sha256,
            manifest_digest=str(session['manifest_digest']),
        )
        report('complete', 'waiting for the destination to publish and verify')
        # Once the destination has the complete payload, publication is an
        # offline operation. The invitation expiry no longer cancels it.
        tls.settimeout(RECEIPT_WAIT_SECONDS)
        receipt = _read(tls, request, {'receipt', 'refuse'})
        timings['total'] = _elapsed(started)
        summary = parse_wire_receipt(
            receipt.get('summary'),
            request_id=request.request_id,
            manifest_digest=str(session['manifest_digest']),
        )
        published_counts = summary.receipt.counts
        withheld = summary.receipt.erasure_withheld
        # The destination may withhold any published record its own permanent
        # erasure refuses, and the source cannot predict which. Every count
        # is therefore bounded by that number, and exact once it is zero.
        consistent = (
            published_counts['records'] == manifest.counts['records'] - withheld
            and converted_offered - withheld
            <= published_counts['converted_records']
            <= converted_offered
            and published_counts['events'] <= manifest.counts['events']
            and published_counts['edges'] <= manifest.counts['edges']
        )
        if consistent and withheld == 0:
            consistent = (
                published_counts['converted_records'] == converted_offered
                and published_counts['events'] == manifest.counts['events']
                and published_counts['edges'] == manifest.counts['edges']
            )
        if not consistent:
            raise TransferRefusal(
                'frame_invalid', 'published counts do not match the offered snapshot',
            )
        cleanup = snapshot.staging.remove()
        snapshot = None
        if cleanup:
            session['cleanup_incomplete'] = cleanup
        combined_cleanup = tuple(cleanup) + tuple(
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
        cleanup: tuple[str, ...]
        if snapshot is not None:
            cleanup = snapshot.staging.remove()
        else:
            failures: list[str] = []
            for candidate in (staging_path, Path(str(staging_path) + '-wal'), Path(str(staging_path) + '-shm')):
                try:
                    candidate.unlink()
                except FileNotFoundError:
                    pass
                except OSError:
                    failures.append(str(candidate))
            cleanup = tuple(failures)
        if cleanup:
            session['cleanup_incomplete'] = cleanup
        send_lock.release()


def _remove_sender_staging_residue(root: Path) -> None:
    """Reclaim only encrypted staging names while the one-source lock is held."""
    failures: list[str] = []
    for candidate in root.glob('send-*.enc*'):
        name = candidate.name
        base = name.removesuffix('-wal').removesuffix('-shm')
        parts = base.removesuffix('.enc').split('-')
        if (
            len(parts) != 4
            or parts[0] != 'send'
            or len(parts[1]) != 64
            or not parts[2].isdigit()
            or len(parts[3]) != 16
            or any(ch not in '0123456789abcdef' for ch in parts[1] + parts[3])
        ):
            continue
        try:
            if candidate.is_symlink() or not candidate.is_file():
                failures.append(str(candidate))
            else:
                candidate.unlink()
        except OSError:
            failures.append(str(candidate))
    if failures:
        raise TransferRefusal(
            'source_not_ready',
            'encrypted staging from an earlier export could not be removed',
            repair='daecore doctor',
        )


def _seconds_until(expires_at: datetime) -> float:
    remaining = (expires_at - datetime.now(tz=UTC)).total_seconds()
    return max(1.0, remaining)


def _connect(request: ReceiveRequest) -> ssl.SSLSocket:
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    # Transmitting canonical content is the source's network mutation; only an
    # admitted `store export` operation may open the connection.
    require_operation_authority(Authority.NETWORK, Effect.MUTATE)
    try:
        raw = socket.create_connection(
            (request.endpoint.host, request.endpoint.port),
            timeout=CONNECT_TIMEOUT_SECONDS,
        )
    except OSError as exc:
        raise TransferRefusal(
            'endpoint_unreachable',
            f'no destination is listening at {request.endpoint}: {type(exc).__name__}',
        ) from exc
    context = client_context(certificate_pem(request.certificate_der))
    try:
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
            f'the destination closed the connection: {type(exc).__name__}',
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


def _read(tls: ssl.SSLSocket, request: ReceiveRequest, allowed: set[str]) -> dict[str, Any]:
    frame = read_frame(
        tls,
        request_id=request.request_id,
        allowed=FRAME_TYPES_FROM_DESTINATION & frozenset(allowed),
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
) -> None:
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
            write_chunk(tls, request.request_id, index, body)
            in_flight.append(index)
            next_index += 1
            sent += 1
        ack = _read(tls, request, {'ack', 'refuse'})
        expected = in_flight.pop(0)
        if ack.get('index') != expected:
            raise TransferRefusal('frame_invalid', 'acknowledgement is out of order')
        if sent and sent % 64 == 0:
            report('streaming', f'{next_index}/{total} chunk(s) acknowledged')


__all__ = ['send_continuity']
