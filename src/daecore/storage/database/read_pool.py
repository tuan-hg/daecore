"""Bounded ownership of independent read handles across concurrent requests."""
from contextlib import contextmanager
from threading import Condition

from daecore import exception_text
from daecore.observability.timings import stage
from daecore.request_deadline import check_read_budget, current_deadline, wait_condition

READ_POOL_CAPACITY = 8
READ_PAGE_CACHE_KIB = 2 * 1024
PAYLOAD_PAGE_CACHE_KIB = 4 * 1024


class ReadPoolRetired(RuntimeError):
    """The requested generation no longer admits readers."""


class ReadPoolBusy(RuntimeError):
    """Every reader is lent out, and the caller asked not to wait for one."""


class ReadPool:
    """Reuse validated handles; never share an active transaction or close it early."""

    def __init__(self, factory, *, capacity=READ_POOL_CAPACITY):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('reader capacity must be a positive integer')
        self._factory = factory
        self._capacity = capacity
        self._lock = Condition()
        self._idle = []
        self._active = 0
        self._closed = False

    @contextmanager
    def acquire(self, *, wait: bool = True):
        """Lend one reader; with ``wait`` false, raise ReadPoolBusy instead of waiting for one to return."""
        with stage('reader_wait'), self._lock:
            while not self._closed and self._active >= self._capacity:
                if not wait:
                    raise ReadPoolBusy('every reader is in use')
                wait_condition(self._lock)
            if self._closed:
                raise ReadPoolRetired('the reader generation retired; retry the request')
            deadline = current_deadline()
            check_read_budget()
            if deadline is not None:
                deadline.check()
            self._active += 1
            reader = self._idle.pop() if self._idle else None
        healthy = False
        failure = None
        try:
            if reader is None:
                reader = self._factory()
            with self._lock:
                if self._closed:
                    raise ReadPoolRetired('the reader owner retired while opening the handle')
            if deadline is not None:
                deadline.check()
            check_read_budget()
            yield reader
            healthy = True
        except BaseException as exc:
            failure = exc
            raise
        finally:
            with self._lock:
                self._active -= 1
                retain = reader is not None and healthy and not self._closed
                if retain:
                    self._idle.append(reader)
                self._lock.notify_all()
            if reader is not None and not retain:
                try:
                    reader.close()
                except Exception as exc:
                    if failure is None:
                        raise
                    failure.add_note(f'Reader cleanup also failed: {exception_text.diagnostic_text(exc)}')

    def close(self):
        with self._lock:
            self._closed = True
            idle, self._idle = self._idle, []
            self._lock.notify_all()
        errors = []
        for reader in idle:
            try:
                reader.close()
            except Exception as exc:  # noqa: BLE001 - every reader gets its close; failures are raised below
                errors.append(exc)
        if errors:
            raise ExceptionGroup('failed to close idle read handles', errors)
