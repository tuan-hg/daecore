"""Durable cleanup receipts and bounded, resumable audit delivery."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import time
import uuid
from collections.abc import Sequence
from pathlib import Path

from daecore import file_probe
from daecore.operation_files.results import WorkError, WorkResult

_AUDIT_SCHEMA_VERSION = 2
_MAX_AUDIT_BYTES = 1024 * 1024
_CENSUS_SECONDS = 2.0


def _summarize(results: Sequence[WorkResult]) -> dict:
    counts = {name: 0 for name in ('absent', 'retained', 'deferred', 'changed', 'removed', 'failed')}
    errors = []
    removed_bytes = 0
    cache_entries_removed = 0
    files_removed = 0
    for result in results:
        counts[result.status] += 1
        removed_bytes += result.bytes_removed
        if result.kind == 'cache_entries':
            cache_entries_removed += result.entries_removed
        files_removed += result.status == 'removed' and result.kind != 'cache_entries'
        if result.status == 'failed':
            errors.append(f'{result.path}: {result.reason}')
    return {
        **counts, 'deleted': files_removed, 'cache_entries_removed': cache_entries_removed,
        'skipped': sum(counts[name] for name in ('absent', 'retained', 'deferred', 'changed')),
        'bytes_removed': removed_bytes, 'errors': tuple(errors),
        'outcomes': tuple(results),
    }


def _audit_event(receipt_id, path, kind, reason, size):
    return {'receipt_id': receipt_id, 'ts': time.time(), 'path': str(path),
            'kind': kind, 'reason': reason, 'bytes': size}


def _pending_audit_path(audit_path):
    root = audit_path.parent / 'work'
    try:
        info = root.lstat()
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise WorkError('cleanup audit work root was replaced or linked')
    name = hashlib.sha256(os.path.normcase(audit_path.name).encode('utf-8')).hexdigest()[:16]
    return root / f'.prune-audit-{name}.json'


def _save_audit_job(path, audit_path, phase, run_id, events):
    info = audit_path.stat()
    _persist_audit_job(path, {
        'schema': _AUDIT_SCHEMA_VERSION, 'audit_file': audit_path.name,
        'phase': phase, 'run_id': run_id, 'events': events,
        'delivery': {'file': [info.st_dev, info.st_ino], 'offset': info.st_size, 'seen': []},
    })


def _persist_audit_job(path, job):
    from daecore._atomic_file import publish_bytes

    job = _validate_audit_job(job)
    payload = json.dumps(job, sort_keys=True).encode('utf-8')
    if len(payload) > _MAX_AUDIT_BYTES or not publish_bytes(path, payload, owner_home=path.parent.parent):
        raise WorkError('cleanup audit work could not be persisted')


def _read_audit_job(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > _MAX_AUDIT_BYTES:
        raise WorkError('cleanup audit work was replaced or is oversized')
    try:
        job = json.loads(path.read_bytes())
    except (ValueError, UnicodeError) as exc:
        raise WorkError('cleanup audit work is unreadable') from exc
    return _validate_audit_job(job)


def _validate_audit_job(job):
    """One format for persisted results and their bounded replay."""
    _validate_header(job)
    for index, event in enumerate(job['events']):
        _validate_event(event, f'{job["run_id"]}:{index}')
    if job['phase'] == 'prepared' and (len(job['events']) != 1
            or job['events'][0]['kind'] != 'cleanup_interrupted' or job['events'][0]['bytes'] != 0):
        raise WorkError('unfinished cleanup cannot claim a completed removal')
    _validate_delivery(job['delivery'], len(job['events']))
    return job


class _OtherVersionAuditJob(WorkError):
    """A pending receipt another Daecore version wrote; its audit lines are given up."""


def _require_fields(value, fields, error):
    if not isinstance(value, dict) or set(value) != fields:
        raise WorkError(error)


def _validate_header(job):
    error = 'cleanup audit work has an invalid format'
    if isinstance(job, dict) and type(job.get('schema')) is int and job['schema'] != _AUDIT_SCHEMA_VERSION:
        raise _OtherVersionAuditJob('cleanup audit work was written by another Daecore version')
    _require_fields(job, {'schema', 'audit_file', 'phase', 'run_id', 'events', 'delivery'}, error)
    if type(job['schema']) is not int:
        raise WorkError(error)
    if not isinstance(job['phase'], str) or job['phase'] not in {'prepared', 'completed'}:
        raise WorkError(error)
    filename = job['audit_file']
    if not isinstance(filename, str) or not filename or Path(filename).name != filename:
        raise WorkError(error)
    if not isinstance(job['run_id'], str) or re.fullmatch(r'[0-9a-f]{32}', job['run_id']) is None:
        raise WorkError(error)
    if not isinstance(job['events'], list):
        raise WorkError(error)


def _nonnegative_integer(value):
    return type(value) is int and value >= 0


def _validate_event(event, receipt_id):
    error = 'cleanup audit work contains an invalid event'
    _require_fields(event, {'receipt_id', 'ts', 'path', 'kind', 'reason', 'bytes'}, error)
    if event['receipt_id'] != receipt_id:
        raise WorkError(error)
    if type(event['ts']) not in (int, float) or not math.isfinite(event['ts']):
        raise WorkError(error)
    if any(not isinstance(event[name], str) for name in ('path', 'kind', 'reason')):
        raise WorkError(error)
    if not _nonnegative_integer(event['bytes']):
        raise WorkError(error)


def _validate_delivery(delivery, event_count):
    error = 'cleanup audit delivery position is invalid'
    _require_fields(delivery, {'file', 'offset', 'seen'}, error)
    if not _nonnegative_integer(delivery['offset']):
        raise WorkError(error)
    identity = delivery['file']
    if not isinstance(identity, list) or len(identity) != 2 or not all(map(_nonnegative_integer, identity)):
        raise WorkError(error)
    seen = delivery['seen']
    if not isinstance(seen, list) or any(type(value) is not int or not 0 <= value < event_count for value in seen):
        raise WorkError(error)
    if len(set(seen)) != len(seen):
        raise WorkError(error)


class _ReceiptDelivery:
    """One durable scan position and the exact receipts it has already seen."""

    def __init__(self, job, pending):
        self.job, self.pending = job, pending
        self.encoded = {
            event['receipt_id']: (index, (json.dumps(event, sort_keys=True) + '\n').encode('utf-8'))
            for index, event in enumerate(job['events'])
        }
        self.deadline = time.monotonic() + _CENSUS_SECONDS

    def _open_stream(self, handle):
        self.handle = handle
        delivery = self.job['delivery']
        info = os.fstat(handle.fileno())
        self.identity = [info.st_dev, info.st_ino]
        if (delivery['file'] is not None and delivery['file'] != self.identity
                or delivery['offset'] > info.st_size):
            # A home copy or log replacement invalidates only the saved
            # position. Re-find this run's exact receipts in the new stream;
            # progress is persisted in bounded pages.
            delivery = {'file': None, 'offset': 0, 'seen': []}
        self.start = delivery['offset']
        self.seen = set(delivery['seen'])
        handle.seek(self.start)

    def _sync(self):
        self.handle.flush()
        os.fsync(self.handle.fileno())

    def _save_position(self):
        self.job['delivery'] = {
            'file': self.identity, 'offset': self.handle.tell(), 'seen': sorted(self.seen),
        }
        _persist_audit_job(self.pending, self.job)

    def _unfinished(self):
        return (body for index, body in self.encoded.values() if index not in self.seen)

    def _observe_receipt(self, line):
        try:
            event = json.loads(line)
        except (ValueError, UnicodeError):
            return  # Never rewrite unrelated historical records.
        receipt_id = event.get('receipt_id') if isinstance(event, dict) else None
        if not isinstance(receipt_id, str) or receipt_id not in self.encoded:
            return
        index, expected = self.encoded[receipt_id]
        if line != expected:
            raise WorkError('a delivered cleanup receipt changed')
        self.seen.add(index)

    def _read_record(self):
        offset = self.handle.tell()
        line = self.handle.readline(_MAX_AUDIT_BYTES + 1)
        if not line:
            return False
        if len(line) > _MAX_AUDIT_BYTES:
            raise WorkError('prune audit contains an oversized record')
        if not line.endswith(b'\n'):
            if not any(body.startswith(line) for body in self._unfinished()):
                raise WorkError('prune audit has an unrelated incomplete final record')
            self.handle.seek(offset)
            self.handle.truncate()  # Only this receipt's exact incomplete prefix.
            return False
        self._observe_receipt(line)
        return True

    def _deliver(self):
        while len(self.seen) < len(self.encoded):
            if self.handle.tell() > self.start and time.monotonic() >= self.deadline:
                self._sync()
                self._save_position()
                raise TimeoutError('cleanup audit inspection is incomplete; retry resumes at its saved position')
            if not self._read_record():
                break
        # Cursor evidence is durable only after the rows it certifies are.
        self._sync()

        if len(self.seen) == len(self.encoded):
            return
        self.handle.seek(0, os.SEEK_END)
        self._save_position()
        payload = b''.join(self._unfinished())
        if self.handle.write(payload) != len(payload):
            raise OSError('cleanup audit append was incomplete')
        self._sync()

    def append(self, audit_path):
        with audit_path.open('a+b') as handle:
            self._open_stream(handle)
            self._deliver()


def _append_audit_events(audit_path, job, pending):
    """Resume at a durable position even after another owner appended to the log."""
    if not job['events']:
        return
    _ReceiptDelivery(job, pending).append(audit_path)


class _AuditLog:
    """Prepare before mutation, then finish or retain the exact pending receipt."""

    def __init__(self, path):
        self.path = path

    def _ensure_sink(self):
        from daecore.file_replace import sync_parent

        if file_probe.path_exists(self.path, follow_symlinks=False):
            info = self.path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise WorkError('prune audit was replaced or linked')
        with self.path.open('ab') as handle:
            handle.flush()
            os.fsync(handle.fileno())
        sync_parent(self.path)

    def _recover(self):
        try:
            job = _read_audit_job(self.pending)
        except FileNotFoundError:
            return
        except _OtherVersionAuditJob:
            self.pending.unlink()
            return
        except (OSError, WorkError) as exc:
            raise WorkError(f'preserved cleanup receipt requires review at {self.pending}: {exc}') from exc
        if Path(job['audit_file']) != Path(self.path.name):
            raise WorkError('pending cleanup receipt belongs to another audit file')
        _append_audit_events(self.path, job, self.pending)
        self.pending.unlink()

    def prepare(self):
        self._ensure_sink()
        # One serialized sink has at most one pending receipt. Its fixed
        # record is outside the operation quota, so a full work area can
        # still record and perform the cleanup that frees its capacity.
        self.pending = _pending_audit_path(self.path)
        self.pending.parent.mkdir(mode=0o700, exist_ok=True)
        self._recover()
        self.run_id = uuid.uuid4().hex
        interrupted = _audit_event(
            f'{self.run_id}:0', self.path.parent, 'cleanup_interrupted',
            'cleanup was interrupted before its results were recorded; removal totals are unknown', 0,
        )
        _save_audit_job(self.pending, self.path, 'prepared', self.run_id, [interrupted])

    def finish(self, results, actions):
        events = []
        for result in results:
            if result.status == 'removed' or result.bytes_removed or result.entries_removed:
                action = actions.get(result.path)
                events.append(_audit_event(
                    f'{self.run_id}:{len(events)}', result.path,
                    action.kind if action else result.kind,
                    action.reason if action else result.reason, result.bytes_removed,
                ))
        _save_audit_job(self.pending, self.path, 'completed', self.run_id, events)
        _append_audit_events(self.path, _read_audit_job(self.pending), self.pending)
        self.pending.unlink()


def run(audit_path, collect):
    from daecore._exclusive_lock import LockHeldError
    from daecore.path_lock import serialized_path

    audit_path = Path(audit_path).absolute()
    results = []
    try:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with serialized_path(audit_path, timeout_seconds=2.0):
            log = _AuditLog(audit_path)
            log.prepare()
            outcomes, actions = collect()
            results = list(outcomes)
            log.finish(results, actions)
    except (TimeoutError, LockHeldError) as exc:
        results.append(WorkResult(audit_path, 'deferred', str(exc) or 'another cleanup owns the audit delivery'))
    except Exception as exc:  # noqa: BLE001 - audit delivery stays pending and is reported
        results.append(WorkResult(audit_path, 'failed', f'cleanup audit remains pending: {exc}'))
    return _summarize(results)
