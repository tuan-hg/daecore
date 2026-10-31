"""One request deadline carried through worker admission and dependent reads."""
from __future__ import annotations

import asyncio
import time
from concurrent.futures import wait
from contextlib import contextmanager
from contextvars import ContextVar


class RequestDeadlineExceeded(BaseException):
    """End the request without being converted into an ordinary fallback result.

    Like cancellation, expiry must escape broad dependency-error handlers.
    The tool boundary translates it; resource owners still run their cleanup.
    """

    def __init__(self, timeout_sec: float, elapsed_ms: float) -> None:
        self.timeout_sec = timeout_sec
        self.elapsed_ms = elapsed_ms
        super().__init__(f'Retrieval timed out after {timeout_sec:g} seconds. '
                         'Retry once; if it repeats, run `daecore doctor`.')


class RequestDeadline:
    def __init__(self, started: float, timeout_sec: float, *, check_wait=None) -> None:
        self.started = started
        self.timeout_sec = timeout_sec
        self.deadline = started + timeout_sec
        self.check_wait = check_wait

    def remaining(self) -> float:
        return max(0.0, self.deadline - time.perf_counter())

    def deadline_error(self) -> RequestDeadlineExceeded:
        return RequestDeadlineExceeded(self.timeout_sec, (time.perf_counter() - self.started) * 1000)

    def check(self) -> None:
        if self.remaining() <= 0:
            raise self.deadline_error()
        if self.check_wait is not None:
            self.check_wait()

    def wait_seconds(self, maximum: float = 0.1) -> float:
        self.check()
        return min(maximum, self.remaining())

    def wait_future(self, future):
        while True:
            self.check()
            if future in wait((future,), timeout=self.wait_seconds()).done:
                self.check()
                return future.result()

    async def wait_future_async(self, future):
        wrapped = asyncio.wrap_future(future)
        while True:
            self.check()
            done, _ = await asyncio.wait((wrapped,), timeout=self.wait_seconds())
            if done:
                self.check()
                return future.result()


_CURRENT: ContextVar[RequestDeadline | None] = ContextVar('request_deadline', default=None)


@contextmanager
def bind_deadline(deadline: RequestDeadline | None):
    token = _CURRENT.set(deadline)
    try:
        yield deadline
    finally:
        _CURRENT.reset(token)


def current_deadline() -> RequestDeadline | None:
    return _CURRENT.get()


def wait_condition(condition) -> None:
    """Wait under the caller's deadline, with shutdown observed between slices."""
    deadline = current_deadline()
    condition.wait(None if deadline is None else deadline.wait_seconds())


def wait_future(future):
    deadline = current_deadline()
    return future.result() if deadline is None else deadline.wait_future(future)
