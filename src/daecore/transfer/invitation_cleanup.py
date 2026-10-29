"""Compact ownership for invitation cleanup after large input has retired."""
from __future__ import annotations

import json
import os
from pathlib import Path

from daecore import file_probe
from daecore._exclusive_lock import LockHeldError
from daecore.file_read import read_bounded_regular
from daecore.operation_files import WorkArea, WorkError, WorkResult
from daecore.private_files import control_directory
from daecore.relay_support.protocol import is_lower_hex
from daecore.transfer.request import remove_receive_file_if_owned

SCHEMA = 1
_KIND = 'transfer-invitation'
_MAX_BYTES = 16 * 1024


def _path(area: WorkArea, request_id: str) -> Path:
    if not is_lower_hex(request_id, 64):
        raise WorkError('invitation cleanup request identity is invalid')
    return area.root / f'{_KIND}-{request_id}'


def _validate(value, *, request_id: str, reference: str | None):
    if (not isinstance(value, dict) or set(value) != {
        'schema', 'request_id', 'operation_id', 'journal_id', 'receive_file', 'receive_file_sha256',
    } or type(value['schema']) is not int or value['schema'] != SCHEMA
            or value['request_id'] != request_id
            or not is_lower_hex(value['operation_id'], 32)
            or not is_lower_hex(value['journal_id'], 32) or value['journal_id'] != reference
            or not is_lower_hex(value['receive_file_sha256'], 64)
            or not isinstance(value['receive_file'], str) or '\x00' in value['receive_file']
            or not Path(value['receive_file']).is_absolute()):
        raise WorkError('invitation cleanup ownership is invalid or unsupported')
    return value


def _read(group, request_id: str):
    with control_directory(group.path, trusted=True):
        if group.payload.lstat().st_nlink != 1:
            raise WorkError('invitation cleanup metadata is shared with another file')
        raw = read_bounded_regular(group.payload, max_bytes=_MAX_BYTES, root=group.path)
    try:
        value = json.loads(raw)
        if isinstance(value, dict) and type(value.get('schema')) is int and value['schema'] != SCHEMA:
            return None  # Another version's record proves no ownership of the receive file.
        return _validate(value, request_id=request_id, reference=group.reference)
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        raise WorkError('invitation cleanup ownership is unreadable') from exc


def retain_invitation_cleanup(
    home: Path, *, request_id: str, operation_id: str, journal_id: str,
    receive_file: Path, receive_file_sha256: str,
) -> Path:
    """Save retry authority before its encrypted source metadata disappears."""
    value = _validate({
        'schema': SCHEMA, 'request_id': request_id, 'operation_id': operation_id,
        'journal_id': journal_id, 'receive_file': str(receive_file.absolute()),
        'receive_file_sha256': receive_file_sha256,
    }, request_id=request_id, reference=journal_id)
    raw = json.dumps(value, sort_keys=True).encode('utf-8')
    if len(raw) > _MAX_BYTES:
        raise WorkError('invitation cleanup metadata exceeds its bounded format')
    area = WorkArea(home)
    path = _path(area, request_id)
    existing = file_probe.path_exists(path, follow_symlinks=False)
    resume = existing and area.retention(path) != 'ready'
    context = area.open(path, timeout=0) if resume else area.allocate(
        _KIND, work_id=request_id, replace_released=True, reference=journal_id,
        reason='invitation cleanup ownership is being recorded', timeout=0,
    )
    with context as group:
        if resume:
            if _read(group, request_id) != value:
                raise WorkError('invitation cleanup already belongs to a different publication')
        else:
            # The group remains disposable until the complete, flushed payload
            # is made resumable by its durable control record.
            with group.payload.open('xb') as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            group.retain('resumable', reason='a completed transfer invitation awaits exact-file cleanup',
                         reference=journal_id)
    if group.cleanup is not None and group.cleanup.status == 'failed':
        raise WorkError(f'invitation retry ownership could not be retained: {group.cleanup.reason}')
    return path


def invitation_cleanup_ids(home: Path, *, on_error) -> list[str]:
    """List only this owner's bounded namespace; work validates every group."""
    area = WorkArea(home)
    found = []
    try:
        with control_directory(area.root, trusted=True), os.scandir(area.root) as entries:
            for entry in entries:
                if not entry.name.startswith(_KIND + '-'):
                    continue
                request_id = entry.name.removeprefix(_KIND + '-')
                if not is_lower_hex(request_id, 64):
                    continue
                if len(found) >= 4096:
                    raise WorkError('invitation cleanup inventory exceeds its bounded census')
                found.append(request_id)
    except FileNotFoundError:
        pass
    except (OSError, WorkError) as exc:
        on_error(area.root, str(exc))
    return sorted(found)


def collect_invitation_cleanup(home: Path, request_id: str) -> tuple[WorkResult, ...]:
    """Retry exact invitation removal while the caller holds the receive lock."""
    area = WorkArea(home)
    path = _path(area, request_id)
    try:
        if area.retention(path) == 'ready':
            return (area.collect_released(path),)
        with area.open(path, timeout=0) as group:
            value = _read(group, request_id)
            if value is None:
                result = WorkResult(path, 'changed', 'another Daecore version recorded this invitation '
                                    'cleanup; its receive file was left in place')
                group.release(reason='another Daecore version recorded this cleanup; it has no authority here')
            else:
                result = remove_receive_file_if_owned(Path(value['receive_file']), value['receive_file_sha256'])
                if result.status in {'removed', 'absent', 'changed'}:
                    group.release(reason='the original invitation is gone; a replacement file has no cleanup '
                                  'authority')
        return (result, *((group.cleanup,) if group.cleanup is not None else ()))
    except LockHeldError:
        return (WorkResult(path, 'deferred', 'an invitation cleanup owner or reader is active'),)
    except FileNotFoundError as exc:
        if not file_probe.path_exists(path, follow_symlinks=False):
            return (WorkResult(path, 'absent', 'invitation cleanup was already finished'),)
        return (WorkResult(path, 'retained', f'invitation cleanup ownership is incomplete: {exc}'),)
    except (OSError, WorkError) as exc:
        return (WorkResult(path, 'retained', f'invitation cleanup: {exc}'),)


__all__ = ['SCHEMA', 'collect_invitation_cleanup', 'invitation_cleanup_ids', 'retain_invitation_cleanup']
