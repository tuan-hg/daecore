"""Content-free, user-wide native execution tickets and held OS leases.

The two lock files are permanent: replacing either would split ownership.
Queue metadata lives in two checksummed slots in one fixed-size mapping. A
crashed publisher leaves its previous complete slot, and exactly three files.
The executor's file handle, never the metadata, proves native exclusion.
"""
from __future__ import annotations

import json
import mmap
import os
import struct
import threading
import time
import uuid
import weakref
import zlib
from contextlib import contextmanager
from pathlib import Path

import psutil

from daecore._exclusive_lock import ExecutionQueueLockError, lock_contended, lock_operations
from daecore.lifecycle_gate import process_start_mark

_SLOT_BYTES = 512 * 1024
_HEADER = struct.Struct('<QII')
_QUEUE_SCHEMA = 1


def _release(mappings, descriptors):
    # Ordinary collection releases handles once no dispatcher owns the state.
    for mapping in mappings:
        mapping.close()
    for descriptor in descriptors:
        os.close(descriptor)


class _NativeLease:
    def __init__(self, state):
        self.state = state
        self.closed = False

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.state._native_unlock(self.state._native_fd)
        finally:
            self.state._native_thread.release()


def _remaining_wait(deadline):
    # Admission supplies a lazy deadline: its allowance starts at the first
    # actual contention, while the request's outer deadline remains fixed.
    end = deadline() if callable(deadline) else deadline
    return None if end is None else max(0., end - time.perf_counter())


@contextmanager
def thread_lock(lock, *, deadline=None, on_wait=None):
    acquired = lock.acquire(blocking=False)
    if not acquired:
        if on_wait is not None:
            on_wait()
        remaining = _remaining_wait(deadline)
        acquired = lock.acquire() if remaining is None else lock.acquire(timeout=remaining)
        if acquired and _remaining_wait(deadline) == 0:
            lock.release()
            acquired = False
    if not acquired:
        raise TimeoutError('Native execution queue control is busy')
    try:
        yield
    finally:
        lock.release()


class ExecutionState:
    def __init__(self, directory: Path, *, deadline=None, on_wait=None):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / 'model-execution.state'
        self.control = directory / 'model-execution-state.lock'
        self.native = directory / 'model-execution.lock'
        self.identity = [os.getpid(), process_start_mark(psutil.Process())]
        self._threads = threading.Lock()
        self._native_thread = threading.Lock()
        self._descriptors = []
        self._mappings = []
        cleanup = weakref.finalize(self, _release, self._mappings, self._descriptors)
        # Exit finalizers can run before pending model-release threads finish
        # their tickets. Keep live queue handles until OS process teardown;
        # normal object collection still closes them through this finalizer.
        cleanup.atexit = False
        try:
            self._control_lock, self._control_unlock = lock_operations(exclusive=True)
            self._control_wait, _ = lock_operations(exclusive=True, blocking=True)
            self._native_lock, self._native_unlock = lock_operations(exclusive=True)
            self._control_fd = self._open(self.control)
            self._native_fd = self._open(self.native)
            with self._locked(deadline=deadline, on_wait=on_wait):
                descriptor = self._open(self.path)
                size = os.fstat(descriptor).st_size
                if size == 0:
                    os.ftruncate(descriptor, 2 * _SLOT_BYTES)
                elif size != 2 * _SLOT_BYTES:
                    raise RuntimeError('Invalid native execution state size')
                self._mapping = mmap.mmap(descriptor, 2 * _SLOT_BYTES)
                self._mappings.append(self._mapping)
        except BaseException:
            cleanup()
            raise

    def _open(self, path):
        try:
            descriptor = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0), 0o600)
        except OSError as exc:
            if path in (self.control, self.native):
                raise ExecutionQueueLockError.from_fault('control' if path == self.control else 'native', exc) from exc
            raise
        self._descriptors.append(descriptor)
        return descriptor

    def _alive(self, identity):
        if identity == self.identity:
            return True
        try:
            process = psutil.Process(identity[0])
            return process_start_mark(process) == identity[1] and process.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False
        except psutil.AccessDenied:
            return True  # Unobservable is not permission to discard an owner.

    @contextmanager
    def _locked(self, *, deadline=None, on_wait=None):
        with thread_lock(self._threads, deadline=deadline, on_wait=on_wait):
            waited = False
            while True:
                try:
                    self._control_lock(self._control_fd)
                except OSError as exc:
                    if not lock_contended(exc):
                        raise ExecutionQueueLockError.from_fault('control', exc) from exc
                    if not waited and on_wait is not None:
                        on_wait()
                    waited = True
                    remaining = _remaining_wait(deadline)
                    if remaining is None:
                        # Deferred completion waits in the OS, with no polling
                        # or model work while another process owns control.
                        try:
                            self._control_wait(self._control_fd)
                        except OSError as fault:
                            raise ExecutionQueueLockError.from_fault('control', fault) from fault
                        break
                    if remaining <= 0:
                        raise TimeoutError('Native execution queue control is busy') from exc
                    time.sleep(min(.001, remaining))
                else:
                    if waited and _remaining_wait(deadline) == 0:
                        self._control_unlock(self._control_fd)
                        raise TimeoutError('Native execution queue control is busy')
                    break
            try:
                yield
            finally:
                self._control_unlock(self._control_fd)

    def _read(self):
        slots = []
        for slot in range(2):
            offset = slot * _SLOT_BYTES
            sequence, length, checksum = _HEADER.unpack_from(self._mapping, offset)
            if sequence and 0 < length <= _SLOT_BYTES - _HEADER.size:
                body = self._mapping[offset + _HEADER.size:offset + _HEADER.size + length]
                if zlib.crc32(body) == checksum:
                    slots.append((sequence, slot, body))
        if not slots:
            # An untouched slot is the initial empty record. The very first
            # publisher can die before committing any header; its other slot
            # must still recover. After both slots have been used, corruption
            # cannot discard a potentially live queue this way.
            for slot in (1, 0):
                if not any(self._mapping[slot * _SLOT_BYTES:(slot + 1) * _SLOT_BYTES]):
                    self._sequence, self._slot = 0, slot
                    return {'schema': _QUEUE_SCHEMA, 'burst': 0, 'active': None, 'waiting': []}
            raise RuntimeError('Native execution queue has no complete record')
        self._sequence, self._slot, body = max(slots)
        state = json.loads(body)
        if (not isinstance(state, dict) or set(state) != {'schema', 'burst', 'active', 'waiting'}
                or state['schema'] != _QUEUE_SCHEMA or not isinstance(state['waiting'], list)
                or type(state['burst']) is not int or not 0 <= state['burst'] <= 4):
            raise RuntimeError('Invalid native execution queue')
        return state

    def _write(self, state):
        body = json.dumps(state, separators=(',', ':')).encode('utf-8')
        if len(body) > _SLOT_BYTES - _HEADER.size:
            raise RuntimeError('Native execution queue is full')
        offset = (1 - self._slot) * _SLOT_BYTES
        self._mapping[offset + _HEADER.size:offset + _HEADER.size + len(body)] = body
        # Commit last. A killed writer cannot invalidate the untouched slot.
        self._mapping[offset:offset + _HEADER.size] = _HEADER.pack(self._sequence + 1, len(body), zlib.crc32(body))

    def _prune(self, state):
        alive = {}

        def present(row):
            identity = row['executor'] if row['phase'] == 'running' else row['owner']
            key = tuple(identity)
            if key not in alive:
                alive[key] = self._alive(identity)
            return alive[key]

        state['waiting'] = [row for row in state['waiting'] if present(row)]
        if state['active'] is not None and not present(state['active']):
            state['active'] = None

    def register(self, *, interactive: bool, deadline: float | None, wait_deadline=None, on_wait=None):
        ticket = uuid.uuid4().hex
        with self._locked(deadline=wait_deadline, on_wait=on_wait):
            state = self._read()
            self._prune(state)
            state['waiting'].append({'id': ticket, 'owner': self.identity, 'executor': None,
                                     'interactive': interactive, 'deadline': deadline, 'phase': 'waiting'})
            self._write(state)
        return ticket

    def select(self, ticket, *, deadline=None, on_wait=None):
        with self._locked(deadline=deadline, on_wait=on_wait):
            state = self._read()
            before = (state['active'], len(state['waiting']))
            self._prune(state)
            if state['active'] is None and state['waiting']:
                waiting = state['waiting']
                foreground = next((row for row in waiting if row['interactive']), None)
                background = next((row for row in waiting if not row['interactive']), None)
                chosen = foreground or background
                state['active'] = chosen
                chosen['phase'] = 'selected'
                waiting.remove(chosen)
            if before != (state['active'], len(state['waiting'])):
                self._write(state)
            active = state['active']
            return active is not None and active['id'] == ticket

    def claim(self, ticket, *, cleanup=False, deadline=None, on_wait=None):
        """Transfer a selected ticket to the actual executor, then hold its OS lock."""
        native = None
        with self._locked(deadline=deadline, on_wait=on_wait):
            state = self._read()
            self._prune(state)
            row = state['active']
            if (row is None or row['id'] != ticket
                    or not (row['phase'] == 'selected' or cleanup and row['phase'] == 'finished')):
                raise RuntimeError('Native execution ticket is not available for dispatch')
            if (not (cleanup and row['phase'] == 'finished') and row['deadline'] is not None
                    and time.perf_counter() >= row['deadline']):
                raise TimeoutError('Native execution ticket expired before dispatch')
            if not self._native_thread.acquire(blocking=False):
                return None
            try:
                self._native_lock(self._native_fd)
            except OSError as exc:
                self._native_thread.release()
                if lock_contended(exc):
                    return None  # A dead executor's OS lease may not have cleared yet.
                raise ExecutionQueueLockError.from_fault('native', exc) from exc
            native = _NativeLease(self)
            try:
                if row['phase'] == 'selected':
                    # Installed predecessor processes still read schema 1's exact shape.
                    # Retire this field only when those shared-queue readers are gone.
                    state['burst'] = 0
                row['executor'] = self.identity
                row['phase'] = 'running'
                self._write(state)
            except BaseException:
                native.close()
                raise
        return native

    def complete(self, ticket, *, native=None, deadline=None):
        """A dispatcher cannot clear ownership adopted by a native executor."""
        acquired = False
        deferred = False
        settled = True
        try:
            with self._locked(deadline=deadline):
                acquired = True
                state = self._read()
                self._prune(state)
                state['waiting'] = [row for row in state['waiting'] if row['id'] != ticket]
                row = state['active']
                if row is not None and row['id'] == ticket:
                    if native is not None and row['executor'] == self.identity:
                        row['phase'] = 'finished'
                    elif row['phase'] != 'running' and row['owner'] == self.identity:
                        state['active'] = None
                    else:
                        settled = False
                self._write(state)
        except ExecutionQueueLockError:
            # A completion that never entered control still owns its native
            # lease. Its scheduler retains both until the finish can publish.
            deferred = not acquired
            raise
        except TimeoutError:
            if acquired:
                raise  # Release faults do not mean that acquisition was busy.
            deferred = True
            return False
        finally:
            if native is not None and not deferred:
                native.close()
        return settled

    def snapshot(self):
        with self._locked():
            state = self._read()
            self._prune(state)
            self._write(state)
            return state
