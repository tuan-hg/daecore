"""Bounded ownership of independent read handles across concurrent requests."""
from contextlib import contextmanager
from threading import Lock

from daecore import exception_text
from daecore.observability.timings import stage

READ_POOL_CAPACITY = 8
READ_PAGE_CACHE_KIB = 2 * 1024
PAYLOAD_PAGE_CACHE_KIB = 4 * 1024


class ReadPoolUnavailable(RuntimeError):
    """A retired or fully occupied reader pool cannot admit another request."""


class ReadPool:
    """Reuse validated handles; never share an active transaction or close it early."""

    def __init__(self, factory, *, capacity=READ_POOL_CAPACITY):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('reader capacity must be a positive integer')
        self._factory = factory
        self._capacity = capacity
        self._lock = Lock()
        self._idle = []
        self._active = 0
        self._closed = False

    @contextmanager
    def acquire(self):
        with stage('reader_wait'), self._lock:
            if self._closed or self._active >= self._capacity:
                raise ReadPoolUnavailable('read handles are retired or fully occupied; retry the request')
            self._active += 1
            reader = self._idle.pop() if self._idle else None
        healthy = False
        failure = None
        try:
            if reader is None:
                reader = self._factory()
            with self._lock:
                if self._closed:
                    raise ReadPoolUnavailable('the reader owner retired while opening the handle')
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
        errors = []
        for reader in idle:
            try:
                reader.close()
            except Exception as exc:  # noqa: BLE001 - every reader gets its close; failures are raised below
                errors.append(exc)
        if errors:
            raise ExceptionGroup('failed to close idle read handles', errors)
