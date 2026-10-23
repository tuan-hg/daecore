"""The destination side of continuity transfer.

Create (or resume) one receive request on an empty destination, listen on the
operator-supplied endpoint, stage the authenticated payload into encrypted
private state, and hand a complete, validated payload to publication. The
receiver is single-threaded and blocking: one connection at a time, bounded
frames, bounded staging, and a hard expiry after which the request is gone.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import shutil
import socket
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe, term
from daecore._exclusive_lock import lock_fault
from daecore.memory.canonical.access_lock import shown_message
from daecore.time_utils import format_time
from daecore.transfer import verification
from daecore.transfer.contracts import (
    DISK_SAFETY_MARGIN_BYTES,
    Endpoint,
    ReceiveRequest,
    TransferError,
    TransferManifest,
    TransferOutcome,
    TransferRecoveryRequired,
    TransferRefusal,
    is_hex64,
    transfer_fingerprint,
)
from daecore.transfer.publish import (
    REPAIR_DOCTOR,
    SourceClockSkewRefusal,
    destination_emptiness_refusal,
    payload_schema_refusal,
    publish_received_transfer,
    validate_staged_payload,
    workspace_refusal,
    write_receipt_file,
)
from daecore.transfer.receipt import (
    PublicationReceipt,
    parse_receipt_document,
    publication_identity_sha256,
    receipt_document,
    wire_receipt_document,
)
from daecore.transfer.recovery import rollback_footprint_parts
from daecore.transfer.request import (
    PHASE_PUBLISHED,
    PHASE_RECEIVED,
    ReceiveRequestState,
    certificate_pem,
    find_request_states,
    new_receive_request,
    publish_receive_file,
    read_receive_file,
    receipt_path,
    receive_file_bytes,
    remove_receive_file_if_owned,
    remove_request_state,
    request_dir,
    transfer_root,
)
from daecore.transfer.wire import (
    FRAME_TYPES_FROM_SOURCE,
    PeerRefusal,
    io_deadline,
    read_chunk_body,
    read_frame,
    refusal_frame_fields,
    refusal_from_frame,
    server_context,
    write_frame,
)

Progress = Callable[[str, str], None]

ACCEPT_POLL_SECONDS = 1.0
HANDSHAKE_TIMEOUT_SECONDS = 10.0
FRAME_TIMEOUT_SECONDS = 60.0

# Refusals after which the bound request can never complete; the request is
# abandoned so the next run starts a fresh one once the source is repaired.
_ABANDON_CODES = frozenset({
    'payload_invalid',
    'source_erasure_pending',
    'source_state_inconsistent',
    'count_mismatch',
})
# Refusals that end this run but keep the request for a later resume.
_STOP_CODES = frozenset({'approval_declined', 'insufficient_space', 'destination_not_ready'})
# Phases whose remaining work never touches the network: neither the
# request's expiry nor its recorded endpoint constrains them.
_OFF_THE_WIRE_PHASES = frozenset({PHASE_RECEIVED, PHASE_PUBLISHED})


@dataclass(frozen=True)
class TransferPresentation:
    """What the destination operator confirms before accepting a transfer."""

    transfer_fingerprint: str
    manifest_digest: str
    counts: dict[str, int]
    chunk_count: int
    total_bytes: int


@dataclass
class _Session:
    config: Any
    home: Path
    master_key: bytes
    transfer_key: bytes
    receive_file: Path
    report: Progress
    approve_transfer: Callable[[TransferPresentation], bool]
    started: float
    show_time: Callable[[datetime], str] | None = None
    timings: dict[str, float] = field(default_factory=dict)
    request: ReceiveRequest | None = None
    state: ReceiveRequestState | None = None
    receive_file_sha256: str | None = None
    session_fingerprint: str | None = None
    receive_lock: Any | None = None
    cleanup_incomplete: list[str] = field(default_factory=list)
    hello_verified: bool = False
    sender_approved: bool = False


def _silent(_stage: str, _detail: str) -> None:
    return None


def _elapsed(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def receive_continuity(
    config: Any,
    *,
    receive_file: Path,
    listen_host: str,
    listen_port: int | None,
    approve_transfer: Callable[[TransferPresentation], bool],
    on_request_ready: Callable[[ReceiveRequest, Path, bool], None] | None = None,
    progress: Progress | None = None,
    show_time: Callable[[datetime], str] | None = None,
) -> TransferOutcome:
    """Run until publication, expiry, or refusal; ``show_time`` renders operator text only."""
    report = progress or _silent
    started = time.perf_counter()
    session: _Session | None = None
    try:
        session = _preflight(
            config,
            receive_file=Path(receive_file),
            approve_transfer=approve_transfer,
            report=report,
            started=started,
        )
        session.show_time = show_time
        from daecore.held_lock import acquire_held_lock

        lock_path = transfer_root(session.home) / 'receive.lock'
        session.receive_lock = acquire_held_lock(lock_path)
        if session.receive_lock is None:
            raise TransferRefusal(
                'destination_busy',
                'another continuity receive command is already active for this installation',
            )
        return _run(session, listen_host=listen_host, listen_port=listen_port, on_request_ready=on_request_ready)
    except TransferRecoveryRequired:
        raise
    except (TransferRefusal, TransferError) as failure:
        if lock_fault(failure) is not None:
            raise  # A lock fault is the operator's to repair; the command boundary reports it.
        if isinstance(failure, TransferRefusal):
            refusal = failure
        else:
            # Private request state that violates its own invariants can never
            # resume; remove it so the next run starts a fresh request.
            if session is not None:
                _abandon(session)
            refusal = TransferRefusal(
                'request_state_invalid',
                f'the pending request state is unusable and was removed ({failure}); '
                'delete the old receive file if it still exists, then run store '
                'import again to create a new request',
            )
        request = session.request if session is not None else None
        timings = dict(session.timings) if session is not None else {}
        timings['total'] = _elapsed(started)
        return TransferOutcome(
            ok=False,
            role='destination',
            # The wire and a peer's message keep their text; a busy store's holder here shows locally.
            detail=(refusal.describe(show_time) if isinstance(refusal, SourceClockSkewRefusal)
                    else shown_message(refusal, show_time or format_time)),
            request_id=request.request_id if request else None,
            refusal_code=refusal.code,
            endpoint=str(request.endpoint) if request else None,
            receive_file=str(receive_file),
            recipient_fingerprint=request.recipient_fingerprint if request else None,
            transfer_fingerprint=session.session_fingerprint if session is not None else None,
            timings_ms=timings,
            recovery_command=refusal.repair,
            cleanup_incomplete=tuple(session.cleanup_incomplete) if session is not None else (),
        )
    finally:
        try:
            if session is not None and session.state is not None:
                session.state.close()
        finally:
            if session is not None and session.receive_lock is not None:
                session.receive_lock.release()


# ---------------------------------------------------------------------------
# Preflight and request lifecycle
# ---------------------------------------------------------------------------


def _preflight(
    config: Any,
    *,
    receive_file: Path,
    approve_transfer: Callable[[TransferPresentation], bool],
    report: Progress,
    started: float,
) -> _Session:
    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.security.key_material import (
        KeyMaterialUnavailableError,
        bootstrap_master,
        derive_transfer_key,
    )
    from daecore.storage.database import (
        StoreFsUnsafeError,
        ensure_active_store_fs,
        read_virtualization_ack,
    )

    # Admission of the command already attempted this; the engine repeats it
    # so a resumed publication whose predecessor died mid-cutover is judged
    # against the recovered baseline, not against the half-published one.
    attempt_automatic_maintenance_recovery()
    home = resolve_memory_store_location(config).home
    try:
        ensure_active_store_fs(
            home,
            ack_present=read_virtualization_ack(daecore_home=home) is not None,
        )
    except StoreFsUnsafeError as exc:
        raise TransferRefusal('destination_not_ready', str(exc), repair=REPAIR_DOCTOR) from exc
    refusal = workspace_refusal() or destination_emptiness_refusal(config)
    if refusal is not None and not _published_request_pending(config, home, receive_file):
        raise refusal
    try:
        master = bootstrap_master(config=config, home=home)
    except KeyMaterialUnavailableError as exc:
        raise TransferRefusal(
            'key_material_unavailable',
            f'this installation cannot establish its key custody: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc
    master_key = bytes(master.key)
    return _Session(
        config=config,
        home=home,
        master_key=master_key,
        transfer_key=derive_transfer_key(master_key),
        receive_file=receive_file,
        report=report,
        approve_transfer=approve_transfer,
        started=started,
    )


def _published_request_pending(config: Any, home: Path, receive_file: Path) -> bool:
    """A published-but-unconsumed request explains a populated destination.

    Publication records itself in the encrypted request state inside the
    fence; if the run died before consuming the request, the store already
    holds exactly the transfer and the next run must finish cleanup instead
    of refusing the population.
    """
    from daecore.security.key_material import (
        KeyMaterialUnavailableError,
        derive_transfer_key,
        resolve_master,
    )

    try:
        master = resolve_master(config=config, home=home)
    except KeyMaterialUnavailableError:
        return False
    key = derive_transfer_key(bytes(master.key))
    target = receive_file.resolve(strict=False)
    for request_id in find_request_states(home):
        try:
            state = ReceiveRequestState.open(home, key, request_id, read_only=True)
        except Exception:  # noqa: BLE001 - unreadable state cannot explain the population
            continue
        try:
            recorded_path, _sha = state.receive_file_record()
            if state.phase == PHASE_PUBLISHED and recorded_path == target:
                return True
        finally:
            state.close()
    return False


def _resolve_request(session: _Session) -> bool:
    """Open a resumable request or leave the session empty. Returns resumed."""
    home = session.home
    existing = find_request_states(home)
    if len(existing) > 1:
        raise TransferRefusal(
            'request_ambiguous',
            f'{len(existing)} receive requests are pending under {home / "transfer"}; '
            'remove the ones you no longer want before receiving again',
        )
    if not existing:
        return False
    try:
        state = ReceiveRequestState.open(home, session.transfer_key, existing[0])
    except TransferRefusal:
        raise
    except TransferError:
        # The private state violates its own contract (schema or identity);
        # it can never resume, so remove it before reporting.
        remove_request_state(home, existing[0])
        raise
    except Exception as exc:  # noqa: BLE001 - key custody or the encrypted file is unavailable
        raise TransferRefusal(
            'destination_not_ready',
            f'the pending request state cannot be opened ({term.error_kind(exc)}); '
            'repair key custody and run memory receive again',
            repair=REPAIR_DOCTOR,
        ) from exc
    request = state.request()
    recorded_path, recorded_sha = state.receive_file_record()
    session.state = state
    session.request = request
    session.receive_file_sha256 = recorded_sha
    # Expiry ends the listener, not the work already done: a complete,
    # validated payload is published and a recorded publication is finished
    # regardless of the clock.
    if request.is_expired() and state.phase not in _OFF_THE_WIRE_PHASES:
        _abandon(session)
        if session.cleanup_incomplete:
            raise TransferRefusal(
                'cleanup_incomplete',
                'the expired request could not be removed completely; run the same '
                'memory receive command again to finish cleanup',
            )
        session.report('expired', f'discarded expired request {request.request_id[:16]}')
        return False
    if recorded_path != session.receive_file.resolve(strict=False):
        state.close()
        session.request = request
        raise TransferRefusal(
            'request_in_progress',
            f'a receive request is already pending for {recorded_path}; run '
            'memory receive with that path to resume it, or wait for it to expire',
        )
    try:
        on_disk, actual_sha = read_receive_file(recorded_path)
    except TransferRefusal as exc:
        if exc.code != 'receive_file_missing':
            state.close()
            session.state = None
            raise
        actual_sha = publish_receive_file(recorded_path, request)
        on_disk = request
        session.report('resumed', 'rebuilt the missing receive file from encrypted request state')
    if actual_sha != recorded_sha or on_disk != request:
        state.close()
        session.state = None
        raise TransferRefusal(
            'receive_file_modified',
            'the receive file does not match the encrypted request state and was left unchanged',
        )
    return True


def _create_request(session: _Session, *, listen_host: str, listen_port: int | None) -> socket.socket:
    host = str(listen_host).strip()
    if not host or any(ch.isspace() for ch in host):
        raise TransferRefusal('endpoint_invalid', 'the listen address must be one host or IP address')
    if listen_port is not None and not 1 <= int(listen_port) <= 65535:
        raise TransferRefusal('endpoint_invalid', 'the listen port must be between 1 and 65535')
    creation = time.perf_counter()
    listener = _bind(host, listen_port or 0)
    try:
        bound_host = str(listener.getsockname()[0])
        port = int(listener.getsockname()[1])
        request, private_key_pem = new_receive_request(
            endpoint=Endpoint(bound_host, port), now=datetime.now(tz=UTC),
        )
        sha = hashlib.sha256(receive_file_bytes(request)).hexdigest()
        try:
            session.state = ReceiveRequestState.create(
                session.home,
                session.transfer_key,
                request=request,
                private_key_pem=private_key_pem,
                receive_file=session.receive_file,
                receive_file_sha256=sha,
            )
            published_sha = publish_receive_file(session.receive_file, request)
            if published_sha != sha:
                raise TransferError('published receive file digest changed unexpectedly')
        except BaseException as failure:
            if session.state is not None:
                session.state.close()
                session.state = None
            try:
                remove_request_state(session.home, request.request_id)
            except FileNotFoundError:
                pass
            except (OSError, TransferRefusal) as cleanup_failure:
                failure.add_note(f'receive creation cleanup remains pending ({term.error_kind(cleanup_failure)})')
            raise
    except BaseException:
        listener.close()
        raise
    session.request = request
    session.receive_file_sha256 = sha
    session.timings['request'] = _elapsed(creation)
    return listener


def _bind(host: str, port: int) -> socket.socket:
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    # Listening is the destination's network mutation; only an admitted
    # `memory receive` operation may open the port.
    require_operation_authority(Authority.NETWORK, Effect.MUTATE)
    try:
        infos = socket.getaddrinfo(
            host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE,
        )
    except OSError as exc:
        raise TransferRefusal(
            'endpoint_unavailable',
            f'cannot resolve {host!r} to a local address: {term.error_kind(exc)}',
        ) from exc
    candidates: dict[tuple[int, str], tuple[int, tuple[Any, ...]]] = {}
    for family, _socktype, _proto, _canonname, sockaddr in infos:
        address = str(sockaddr[0])
        try:
            parsed = ipaddress.ip_address(address.split('%', 1)[0])
        except ValueError:
            continue
        if parsed.is_unspecified or parsed.is_multicast:
            continue
        candidates[(family, address)] = (family, sockaddr)
    if len(candidates) != 1:
        raise TransferRefusal(
            'endpoint_invalid',
            f'{host!r} must resolve to exactly one unicast local address; use a specific IP address',
        )
    family, sockaddr = next(iter(candidates.values()))
    address = str(sockaddr[0])
    try:
        listener = socket.create_server((address, port), family=family, backlog=4)
    except OSError as exc:
        code = 'endpoint_busy' if port else 'endpoint_unavailable'
        raise TransferRefusal(
            code,
            f'cannot listen on {Endpoint(host, port)}: {exc.strerror or exception_text.error_kind(exc)}',
        ) from exc
    return listener


def _run(
    session: _Session,
    *,
    listen_host: str,
    listen_port: int | None,
    on_request_ready: Callable[[ReceiveRequest, Path, bool], None] | None,
) -> TransferOutcome:
    resumed = _resolve_request(session)
    listener: socket.socket | None = None
    if not resumed:
        listener = _create_request(session, listen_host=listen_host, listen_port=listen_port)
    state = session.state
    request = session.request
    assert state is not None and request is not None
    # A complete payload or a recorded publication finishes without binding,
    # so it takes any address.
    if resumed and state.phase not in _OFF_THE_WIRE_PHASES:
        recorded = request.endpoint
        if listen_host != recorded.host or (listen_port is not None and listen_port != recorded.port):
            raise TransferRefusal(
                'endpoint_mismatch',
                f'the pending request listens on {recorded}; run memory receive with '
                f'--listen {recorded} to resume it, or wait for it to expire',
            )
    try:
        if state.phase == PHASE_PUBLISHED:
            return _finish_published(session)
        if state.phase == PHASE_RECEIVED:
            session.report('resumed', 'the complete payload is already staged; publishing')
            return _publish_and_consume(session, tls=None)
        if listener is None:
            listener = _bind(request.endpoint.host, request.endpoint.port)
        if on_request_ready is not None:
            on_request_ready(request, session.receive_file, resumed)
        session.report(
            'listening',
            f'{request.endpoint} until '
            + (session.show_time(request.expires_at) if session.show_time is not None
               else request.expires_at.isoformat(timespec='seconds')),
        )
        return _listen(session, listener)
    finally:
        if listener is not None:
            listener.close()


# ---------------------------------------------------------------------------
# Listening and the per-connection protocol
# ---------------------------------------------------------------------------


def _listen(session: _Session, listener: socket.socket) -> TransferOutcome:
    state = session.state
    request = session.request
    assert state is not None and request is not None
    context = server_context(
        certificate_pem(request.certificate_der),
        state.private_key_pem(),
        home=session.home,
        request_id=request.request_id,
    )
    listener.settimeout(ACCEPT_POLL_SECONDS)
    listener_faults = 0
    while True:
        if request.is_expired():
            _abandon(session)
            raise TransferRefusal(
                'request_expired',
                'the receive request expired before a transfer completed; run '
                'memory receive again to create a new one',
            )
        try:
            conn, _peer = listener.accept()
        except TimeoutError:
            continue
        except OSError as exc:
            listener_faults += 1
            session.report('rejected', f'the listener could not accept a connection ({term.error_kind(exc)})')
            if listener_faults >= 5:
                raise TransferRefusal(
                    'endpoint_unavailable',
                    f'the listener on {request.endpoint} keeps failing: {term.error_kind(exc)}',
                ) from exc
            continue
        listener_faults = 0
        outcome = _serve_connection(session, conn, context)
        if outcome is not None:
            return outcome


def _serve_connection(
    session: _Session,
    conn: socket.socket,
    context: ssl.SSLContext,
) -> TransferOutcome | None:
    """Serve one sender. Returns an outcome when this run is finished."""
    state = session.state
    request = session.request
    assert state is not None and request is not None
    rid = request.request_id
    # Anyone who can reach the endpoint can open a socket; only a completed
    # handshake earns the longer per-frame patience.
    conn.settimeout(HANDSHAKE_TIMEOUT_SECONDS)
    try:
        conn.settimeout(max(0.001, io_deadline(conn, request.expires_at) - time.monotonic()))
        tls = context.wrap_socket(conn, server_side=True)
    except (ssl.SSLError, OSError, TransferRefusal) as exc:
        conn.close()
        session.report('rejected', f'a connection did not complete the TLS handshake ({term.error_kind(exc)})')
        return None
    tls.settimeout(FRAME_TIMEOUT_SECONDS)
    session.hello_verified = False
    session.sender_approved = False
    try:
        try:
            _exchange(session, tls)
        except TransferRefusal as refusal:
            _send_refusal(tls, rid if session.hello_verified else '0' * 64, refusal)
            if refusal.code in _ABANDON_CODES and session.sender_approved:
                _abandon(session)
                raise
            if refusal.code in _STOP_CODES and not isinstance(refusal, PeerRefusal):
                raise
            detail = (
                f'unapproved peer refusal: {refusal.code}'
                if isinstance(refusal, PeerRefusal) and not session.sender_approved
                else f'{refusal.code}: {refusal.reason}'
            )
            session.report('rejected', detail)
            return None
        return _publish_and_consume(session, tls=tls)
    finally:
        try:
            tls.close()
        except OSError:
            pass


def _exchange(session: _Session, tls: ssl.SSLSocket) -> None:
    """Run hello → manifest → approval → chunks → complete on one connection."""
    from daecore.testing.crashpoints import crashpoint

    state = session.state
    request = session.request
    assert state is not None and request is not None
    rid = request.request_id

    hello = _read(tls, request, {'hello'})
    session_tag = hello.get('session_tag')
    if not is_hex64(session_tag):
        raise TransferRefusal('frame_invalid', 'hello frame is invalid')
    if hello.get('recipient_fingerprint') != request.recipient_fingerprint:
        raise TransferRefusal('request_mismatch', 'the sender holds a different receive request')
    session.hello_verified = True
    write_frame(tls, 'welcome', rid, next_chunk=state.next_chunk_index(), deadline=io_deadline(tls, request.expires_at))
    session.report('connected', 'a sender proved it holds this receive request')

    manifest_frame = _read(tls, request, {'manifest'})
    manifest = TransferManifest.from_dict(manifest_frame.get('manifest'))
    if manifest.request_id != rid or manifest.recipient_fingerprint != request.recipient_fingerprint:
        raise TransferRefusal('request_mismatch', 'the manifest names another receive request')
    schema_refusal = payload_schema_refusal(manifest)
    if schema_refusal is not None:
        raise schema_refusal
    _require_unexpired(request)
    digest = manifest.digest()
    bound, bound_digest = state.bound_manifest()
    if bound is not None and bound_digest != digest:
        raise TransferRefusal(
            'manifest_already_bound',
            'this request is bound to a different snapshot; create a new receive '
            'request for a changed source',
        )
    fingerprint = transfer_fingerprint(rid, session_tag, digest)
    session.session_fingerprint = fingerprint
    session.report(
        'manifest',
        f'{term.count(manifest.counts["records"], "record")}, '
        f'{term.count(manifest.counts["events"], "event")} '
        f'in {term.count(manifest.chunk_count, "chunk")}, '
        f'{term.format_bytes(manifest.total_bytes)}',
    )
    approved = session.approve_transfer(
        TransferPresentation(
            transfer_fingerprint=fingerprint,
            manifest_digest=digest,
            counts=dict(manifest.counts),
            chunk_count=manifest.chunk_count,
            total_bytes=manifest.total_bytes,
        )
    )
    if not approved:
        raise TransferRefusal(
            'approval_declined',
            'the destination operator did not confirm this transfer',
        )
    session.sender_approved = True
    _require_unexpired(request)
    _check_disk(session, manifest)
    if bound is None:
        state.bind_manifest(manifest)
    next_chunk = state.next_chunk_index()
    write_frame(tls, 'accept', rid, next_chunk=next_chunk, deadline=io_deadline(tls, request.expires_at))

    stream_started = time.perf_counter()
    first_frame: float | None = None
    for index in range(next_chunk, manifest.chunk_count):
        _require_unexpired(request)
        deadline = io_deadline(tls, request.expires_at)
        frame = _read(tls, request, {'chunk'}, deadline=deadline)
        if first_frame is None:
            first_frame = _elapsed(stream_started)
        got_index, body = read_chunk_body(tls, frame, deadline=deadline)
        entry = manifest.chunks[index]
        if got_index != index or frame.get('sha256') != entry.sha256 or len(body) != entry.bytes:
            raise TransferRefusal(
                'chunk_digest_mismatch',
                f'chunk {got_index} is not chunk {index} of the bound manifest',
            )
        state.store_chunk(index, entry.sha256, body)
        write_frame(tls, 'ack', rid, index=index, deadline=io_deadline(tls, request.expires_at))
        if (index + 1) % 64 == 0:
            session.report('streaming', f'{index + 1:,} of {term.count(manifest.chunk_count, "chunk")} staged')
    if first_frame is not None:
        session.timings['first_frame'] = first_frame
    session.timings['stream'] = _elapsed(stream_started)

    _require_unexpired(request)
    complete = _read(tls, request, {'complete'})
    _require_unexpired(request)
    if (
        complete.get('chunk_count') != manifest.chunk_count
        or complete.get('total_bytes') != manifest.total_bytes
        or complete.get('payload_sha256') != manifest.payload_sha256
        or complete.get('manifest_digest') != digest
    ):
        raise TransferRefusal('payload_invalid', 'the completion frame does not match the bound manifest')
    validate_started = time.perf_counter()
    validate_staged_payload(state, manifest)
    session.timings['validate'] = _elapsed(validate_started)
    state.mark_received()
    session.report('received', 'the complete payload is staged and validated')
    crashpoint('transfer-received-pre-publish')


def _read(tls: ssl.SSLSocket, request: ReceiveRequest, allowed: set[str], *, deadline: float | None = None) -> dict[str, Any]:
    frame = read_frame(
        tls,
        request_id=request.request_id,
        allowed=FRAME_TYPES_FROM_SOURCE & (frozenset(allowed) | {'refuse'}),
        deadline=io_deadline(tls, request.expires_at) if deadline is None else deadline,
    )
    if frame['type'] == 'refuse':
        raise refusal_from_frame(frame)
    return frame


def _require_unexpired(request: ReceiveRequest) -> None:
    """A connection cannot carry a request past its expiry."""
    if request.is_expired():
        raise TransferRefusal(
            'request_expired',
            'the receive request expired during the transfer; create a new one',
        )


# Refusals whose reasons are built only from protocol facts (codes, counts,
# digests, schema numbers, member positions, clock instants) and may travel verbatim. Every
# other reason stays on the destination's terminal: it can name a host path,
# an exception message, or a native source reference (`destination_not_empty`
# names the live native families that make the destination non-empty).
_WIRE_REASON_CODES = frozenset({
    'approval_declined', 'chunk_digest_mismatch', 'count_mismatch', 'frame_invalid',
    'limit_exceeded', 'manifest_already_bound', 'manifest_invalid', 'payload_invalid',
    'payload_schema_mismatch', 'protocol_version_unsupported', 'request_expired',
    'request_mismatch', 'source_clock_skew',
})


def _wire_refusal(refusal: TransferRefusal) -> TransferRefusal:
    if refusal.code in _WIRE_REASON_CODES:
        return refusal
    return TransferRefusal(
        refusal.code,
        f'the destination refused this transfer ({refusal.code.replace("_", " ")}); '
        'its operator has the detail',
    )


def _send_refusal(tls: ssl.SSLSocket, rid: str, refusal: TransferRefusal) -> None:
    try:
        write_frame(tls, 'refuse', rid, **refusal_frame_fields(_wire_refusal(refusal)))
    except (TransferRefusal, OSError):
        pass


def _check_disk(session: _Session, manifest: TransferManifest) -> None:
    home = session.home
    home_rollback, index_rollback, index_probe = rollback_footprint_parts(
        session.config,
        home,
    )
    requirements = [
        (home, manifest.total_bytes + home_rollback + DISK_SAFETY_MARGIN_BYTES),
    ]
    if index_probe is not None:
        requirements.append((
            index_probe,
            manifest.total_bytes + index_rollback + DISK_SAFETY_MARGIN_BYTES,
        ))
    by_device: dict[int, tuple[Path, int]] = {}
    for probe, needed in requirements:
        try:
            device = probe.stat().st_dev
        except OSError as exc:
            raise TransferRefusal(
                'destination_not_ready',
                f'the free disk under {probe} cannot be measured ({term.error_kind(exc)})',
                repair=REPAIR_DOCTOR,
            ) from exc
        prior = by_device.get(device)
        by_device[device] = (probe, needed + (prior[1] if prior else 0))
    for probe, needed in by_device.values():
        try:
            free = shutil.disk_usage(probe).free
        except OSError as exc:
            raise TransferRefusal(
                'destination_not_ready',
                f'the free disk under {probe} cannot be measured ({term.error_kind(exc)})',
                repair=REPAIR_DOCTOR,
            ) from exc
        if free < needed:
            raise TransferRefusal(
                'insufficient_space',
                f'{term.format_bytes(needed)} is needed on the volume containing {probe} and '
                f'{term.format_bytes(free)} is free',
            )


# ---------------------------------------------------------------------------
# Publication, consumption, and terminal cleanup
# ---------------------------------------------------------------------------


def _publish_and_consume(session: _Session, *, tls: ssl.SSLSocket | None) -> TransferOutcome:
    from daecore.testing.crashpoints import crashpoint

    state = session.state
    request = session.request
    assert state is not None and request is not None
    rid = request.request_id
    try:
        receipt = publish_received_transfer(
            session.config,
            state=state,
            master_key=session.master_key,
            progress=session.report,
        )
    except TransferRefusal as refusal:
        if tls is not None:
            _send_refusal(tls, rid, refusal)
        raise
    except TransferRecoveryRequired as exc:
        if tls is not None:
            _send_refusal(
                tls, rid,
                TransferRefusal('publication_failed', 'the destination needs recovery before it can reopen'),
            )
        raise TransferRefusal(
            'recovery_required',
            str(exc),
            repair='daecore status',
        ) from exc
    crashpoint('transfer-reopened-pre-receipt')
    try:
        _ensure_receipt_file(session, state)
    except TransferRefusal as refusal:
        if tls is not None:
            _send_refusal(tls, rid, refusal)
        raise
    crashpoint('transfer-reopened-pre-consume')
    outcome = _consume(session, receipt)
    if tls is not None:
        try:
            wire_cleanup: list[str] = []
            if not outcome.request_consumed:
                wire_cleanup.append('private_request_state')
            if str(session.receive_file) in outcome.cleanup_incomplete:
                wire_cleanup.append('receive_file')
            write_frame(
                tls, 'receipt', rid,
                summary=wire_receipt_document(
                    receipt_document(receipt),
                    withheld_record_bitmap=receipt.wire_withheld_bitmap,
                    request_consumed=outcome.request_consumed,
                    cleanup_incomplete=tuple(wire_cleanup),
                ),
            )
        except (TransferRefusal, OSError):
            session.report('receipt', 'the sender disconnected before reading the receipt')
    return outcome


def _finish_published(session: _Session) -> TransferOutcome:
    state = session.state
    request = session.request
    assert state is not None and request is not None
    # The encrypted request state is the authority for the publication and
    # its typed result; the plaintext receipt is derived from it, so a
    # missing or rewritten file is restored rather than trusted.
    document, receipt = _recorded_receipt(state)
    manifest, _digest = state.bound_manifest()
    assert manifest is not None
    if _destination_population_empty(session.config):
        session.report(
            'resumed',
            'the recorded publication is no longer in the store; publishing the staged payload again',
        )
        state.mark_received()
        return _publish_and_consume(session, tls=None)
    try:
        verification.verify_in_fresh_process(
            session.home,
            expected=receipt.publication_identity,
            payload_bytes=manifest.total_bytes,
        )
    except TransferError as exc:
        raise TransferRefusal(
            'publication_mismatch',
            'the store or served index no longer matches the '
            'recorded publication, so this '
            'request can neither finish nor retry; to transfer again, empty this '
            f'installation, delete {request_dir(session.home, request.request_id)} '
            'and the receive file, and start a new request',
            repair=REPAIR_DOCTOR,
        ) from exc
    _ensure_receipt_file(session, state)
    session.report('resumed', 'publication already completed; finishing cleanup')
    return _consume(session, receipt)


def _recorded_receipt(state: ReceiveRequestState) -> tuple[dict[str, Any], PublicationReceipt]:
    try:
        document = state.published_receipt()
        if document is None:
            raise KeyError('published_receipt')
        request = state.request()
        _manifest, manifest_digest = state.bound_manifest()
        if manifest_digest is None:
            raise KeyError('bound_manifest_digest')
        receipt = parse_receipt_document(
            document,
            request_id=request.request_id,
            manifest_digest=manifest_digest,
        )
    except (TransferError, TransferRefusal, ValueError, KeyError, TypeError) as exc:
        raise TransferRefusal(
            'receipt_missing',
            f'the request state records a publication without a usable typed '
            f'result: {term.error_kind(exc)}',
            repair=REPAIR_DOCTOR,
        ) from exc
    if (
        publication_identity_sha256(receipt.publication_identity)
        != state.published_identity_sha256()
    ):
        raise TransferRefusal(
            'receipt_missing',
            'the request state records inconsistent publication identities',
            repair=REPAIR_DOCTOR,
        )
    return document, receipt


def _destination_population_empty(config: Any) -> bool:
    """Whether the canonical store is absent or has no transfer population."""
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.store import (
        EcsRequiredButUnavailableError,
        MemoryStore,
        StoreNotProvisionedError,
    )

    try:
        store = MemoryStore(config, create=False, recovery_ro=True)
    except StoreNotProvisionedError:
        return True
    except EcsRequiredButUnavailableError as exc:
        raise TransferRefusal(
            'destination_not_ready',
            f'the destination memory store cannot be opened: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc
    try:
        return store.backend.transfer_population_is_empty()
    except MemoryStoreIntegrityError as exc:
        raise TransferRefusal(
            'destination_not_ready',
            f'the destination memory store cannot be read completely: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc
    finally:
        store.close()


def _ensure_receipt_file(session: _Session, state: ReceiveRequestState) -> None:
    """Seal (or re-seal) the plaintext receipt from the request state.

    The file is the durable typed result that outlives the request, so a
    failure to write it keeps the request for the next run instead of
    consuming a result nobody can read back.
    """
    request = state.request()
    document, _receipt = _recorded_receipt(state)
    path = receipt_path(session.home, request.request_id)
    try:
        on_disk = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        on_disk = None
    if on_disk == document:
        return
    try:
        write_receipt_file(session.home, request.request_id, document)
    except (TransferError, OSError) as exc:
        raise TransferRefusal(
            'receipt_unsealed',
            f'the typed result could not be written under {path.parent} '
            f'({term.error_kind(exc)}); run memory receive again to finish',
            repair=REPAIR_DOCTOR,
        ) from exc
    if on_disk is not None:
        session.report('receipt', 'the sealed receipt was rewritten from the request state')


def _consume(session: _Session, receipt: PublicationReceipt) -> TransferOutcome:
    state = session.state
    request = session.request
    assert state is not None and request is not None
    manifest, digest = state.bound_manifest()
    state.close()
    session.state = None
    incomplete: list[str] = []
    try:
        remove_request_state(session.home, request.request_id)
    except OSError:
        incomplete.append(str(request_dir(session.home, request.request_id)))
    request_consumed = not file_probe.path_exists(request_dir(session.home, request.request_id))
    if request_consumed:
        if not remove_receive_file_if_owned(session.receive_file, str(session.receive_file_sha256)):
            incomplete.append(str(session.receive_file))
    else:
        incomplete.append(str(session.receive_file))
    timings = dict(session.timings)
    timings.update(receipt.timings_ms)
    timings['total'] = _elapsed(session.started)
    if request_consumed:
        session.report(
            'consumed',
            'the private request key and staging are gone'
            + ('; public receive-file cleanup is incomplete' if incomplete else ''),
        )
    else:
        session.report('failed', 'publication succeeded, but private request cleanup is incomplete')
    return TransferOutcome(
        ok=True,
        role='destination',
        detail='continuity was received, published, and verified',
        request_id=request.request_id,
        endpoint=str(request.endpoint),
        receive_file=str(session.receive_file),
        recipient_fingerprint=request.recipient_fingerprint,
        transfer_fingerprint=session.session_fingerprint,
        manifest_digest=digest,
        offered_counts=dict(manifest.counts) if manifest else None,
        counts=dict(receipt.counts),
        chunk_count=manifest.chunk_count if manifest else None,
        total_bytes=manifest.total_bytes if manifest else None,
        erasure_withheld=receipt.erasure_withheld,
        index_chunk_count=receipt.index_chunk_count,
        verified=receipt.verified,
        request_consumed=request_consumed,
        cleanup_incomplete=tuple(incomplete),
        timings_ms=timings,
    )


def _abandon(session: _Session) -> None:
    """Remove a request that can never complete, so the next run starts fresh."""
    state = session.state
    request = session.request
    if state is None or request is None:
        return
    state.close()
    session.state = None
    try:
        remove_request_state(session.home, request.request_id)
    except FileNotFoundError:
        pass
    except OSError:
        session.cleanup_incomplete.append(str(request_dir(session.home, request.request_id)))
    if file_probe.path_exists(request_dir(session.home, request.request_id)):
        session.cleanup_incomplete.append(str(session.receive_file))
    elif not remove_receive_file_if_owned(
        session.receive_file,
        str(session.receive_file_sha256),
    ):
        session.cleanup_incomplete.append(str(session.receive_file))


__all__ = ['TransferPresentation', 'receive_continuity']
