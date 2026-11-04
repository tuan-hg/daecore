"""Transfer scratch lifetimes and bounded cleanup under their producer locks."""
from __future__ import annotations

import os
import stat
import time
from contextlib import contextmanager
from pathlib import Path

from daecore import exception_text, file_probe
from daecore.digests import is_sha256
from daecore.operation_files import WorkArea, WorkResult
from daecore.transfer.contracts import TransferRefusal
from daecore.transfer.request import (
    PHASE_BOUND,
    PHASE_LISTENING,
    ReceiveRequestState,
    RequestCleanupPending,
    find_request_states,
    parse_receive_request,
    receipt_path,
    receive_file_bytes,
    remove_request_state,
    request_dir,
    transfer_root,
)


@contextmanager
def sender_work(home: Path, request_id: str):
    """Serialize source capture and own its encrypted files until the final read."""
    root = transfer_root(home)
    try:
        with _producer_lock(root / 'source-send.lock'):
            with WorkArea(home).allocate(
                'transfer-send', reason='sender snapshot is no longer in use', reference=request_id,
            ) as group:
                group.payload.mkdir(mode=0o700)
                yield group
    except _ProducerBusy as exc:
        raise TransferRefusal('source_busy', 'another continuity export is already reading this installation') from exc


@contextmanager
def temporary_tls_files(home: Path, request_id: str, certificate: bytes, private_key: bytes):
    """Own plaintext TLS files only while the receiver loads its certificate.

    The receiver already holds receive.lock. The files have an independent
    ready lifetime, never the request's longer resumable lifetime. A failed
    removal refuses listener startup.
    """
    if not is_sha256(request_id):
        raise ValueError('transfer request id is invalid')
    group = None
    try:
        with WorkArea(home).allocate(
            'transfer-tls', work_id=request_id, replace_released=True,
            reason='TLS context has loaded the temporary key',
        ) as group:
            group.payload.mkdir(mode=0o700)
            key_path, cert_path = group.payload / 'key.pem', group.payload / 'cert.pem'
            _write_private_file(key_path, private_key)
            _write_private_file(cert_path, certificate)
            yield cert_path, key_path
    finally:
        if group is not None and (group.cleanup is None or group.cleanup.status not in {'removed', 'absent'}):
            raise TransferRefusal(
                'destination_not_ready',
                'the temporary TLS private material could not be removed; the listener was not started',
            )


def _write_private_file(path: Path, payload: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        handle = os.fdopen(fd, 'wb')
    except BaseException:
        os.close(fd)
        raise
    with handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def receive_lock(home: Path):
    """Use the same producer exclusion for receiving and terminal cleanup."""
    try:
        return _producer_lock(transfer_root(home) / 'receive.lock')
    except _ProducerBusy as exc:
        raise TransferRefusal(
            'destination_busy', 'another continuity receive command is already active for this installation',
        ) from exc


def collect_transfer_artifacts(home: Path, *, seconds: float = 2.0) -> tuple[WorkResult, ...]:
    """Retire expired input and retry invitations owned by completed transfers.

    Completed-operation proof owns received/published input. Small invitation
    jobs keep exact public-file authority after that input is gone. One cursor
    provides fairness across both namespaces without granting deletion rights.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.transfer.invitation_cleanup import (
        collect_invitation_cleanup,
        invitation_cleanup_ids,
    )

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    home = Path(home).resolve()
    results: list[WorkResult] = []
    try:
        root = transfer_root(home)
        requests = find_request_states(home, on_error=lambda path, reason: results.append(
            WorkResult(path, 'failed', f'transfer inventory: {reason}'),
        ))
        invitations = invitation_cleanup_ids(home, on_error=lambda path, reason: results.append(
            WorkResult(path, 'retained', f'invitation cleanup inventory: {reason}'),
        ))
    except (OSError, RuntimeError) as exc:
        return (*results, WorkResult(home / 'transfer', 'failed', f'transfer inventory: {exc}'))
    identities = sorted(set(requests) | set(invitations))
    if not identities:
        return tuple(results)
    try:
        with receive_lock(home):
            from daecore._atomic_file import publish_bytes
            from daecore.daemon.maintenance.manifest import read_maintenance_manifest
            from daecore.security.key_material import derive_transfer_key, resolve_master

            if read_maintenance_manifest() is not None:
                return (*results, WorkResult(root, 'retained', 'maintenance recovery is unfinished'))
            cursor = root / '.cleanup-cursor'
            after = ''
            try:
                info = cursor.lstat()
                if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 65
                        or getattr(info, 'st_file_attributes', 0) & 0x400):
                    raise OSError('transfer cleanup cursor was linked or replaced')
                after = cursor.read_text(encoding='ascii').strip()
                if not is_sha256(after):
                    after = ''
            except FileNotFoundError:
                pass
            except (OSError, UnicodeError) as exc:
                # A damaged fairness hint cannot block independent cleanup.
                results.append(WorkResult(cursor, 'failed', str(exc)))
            ordered = [item for item in identities if item > after] + [item for item in identities if item <= after]
            key = None
            key_failure = None
            deadline = time.monotonic() + max(0.0, seconds)
            last = ''
            for request_id in ordered:
                if last and time.monotonic() >= deadline:
                    results.append(WorkResult(root, 'deferred', 'receive cleanup budget exhausted'))
                    break
                last = request_id
                directory = root
                try:
                    if request_id in invitations:
                        results.extend(collect_invitation_cleanup(home, request_id))
                    if request_id not in requests:
                        continue
                    directory = request_dir(home, request_id)
                    if key is None and key_failure is None:
                        try:
                            key = derive_transfer_key(bytes(resolve_master(home=home).key))
                        except Exception as exc:  # noqa: BLE001 - an unavailable key retains receive state
                            key_failure = f'key unavailable; receive state retained ({exception_text.error_kind(exc)})'
                    if key is None:
                        results.append(WorkResult(directory, 'retained', key_failure or 'key unavailable'))
                        continue
                    with ReceiveRequestState.open(home, key, request_id, read_only=True, timeout=0.0) as state:
                        request = parse_receive_request(receive_file_bytes(state.request()))
                        disposable = (
                            request.is_expired()
                            and state.phase in {PHASE_LISTENING, PHASE_BOUND}
                            and state.published_receipt() is None
                            and not file_probe.path_exists(receipt_path(home, request_id))
                        )
                    if disposable:
                        removed = remove_request_state(home, request_id, timeout=0.0)
                        results.append(WorkResult(directory, removed.status, 'unfinished receive invitation expired', removed.bytes_removed))
                    else:
                        results.append(WorkResult(directory, 'retained', 'receive state is resumable or publication is unfinished'))
                except RequestCleanupPending as exc:
                    results.append(exc.outcome)
                except (OSError, RuntimeError, ValueError, TransferRefusal) as exc:
                    status = 'deferred' if isinstance(exc, TransferRefusal) and exc.code == 'destination_busy' else 'failed'
                    results.append(WorkResult(directory, status, f'receive cleanup: {exc}'))
            if last:
                try:
                    publish_bytes(cursor, last.encode('ascii'), owner_home=home)
                except OSError as exc:
                    results.append(WorkResult(cursor, 'failed', f'transfer cleanup cursor: {exc}'))
    except TransferRefusal as exc:
        results.append(WorkResult(root, 'deferred' if exc.code == 'destination_busy' else 'failed', str(exc)))
    except (OSError, RuntimeError) as exc:
        results.append(WorkResult(root, 'failed', f'transfer owner: {exc}'))
    return tuple(results)


class _ProducerBusy(RuntimeError):
    pass


def _producer_lock(path: Path):
    from daecore.held_lock import acquire_held_lock

    try:
        info = path.lstat()
    except FileNotFoundError:
        pass
    else:
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or getattr(info, 'st_file_attributes', 0) & 0x400):
            raise OSError('transfer producer lock was linked or replaced')
    lease = acquire_held_lock(path)
    if lease is None:
        raise _ProducerBusy()
    return lease
