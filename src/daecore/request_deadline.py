"""One request deadline carried through worker admission and dependent reads."""
from __future__ import annotations

import asyncio
import time
from concurrent.futures import wait
from contextlib import contextmanager
from contextvars import ContextVar

from daecore.relay_support.protocol import TOOL_TIMEOUT_SEC as DIRECT_REQUEST_SECONDS


class RequestDeadlineExceeded(BaseException):
    """End the request without being converted into an ordinary fallback result.

    Like cancellation, expiry must escape broad dependency-error handlers.
    The tool boundary translates it; resource owners still run their cleanup.
    """

    def __init__(self, timeout_sec: float, elapsed_ms: float) -> None:
        self.timeout_sec = timeout_sec
        self.elapsed_ms = elapsed_ms
        # For a search: the run of search timeouts as this one's record left it, so its reply describes that run.
        self.search_timeouts: dict | None = None
        super().__init__(f'Retrieval timed out after {timeout_sec:g} seconds. '
                         'Retry once; if it repeats, run `daecore doctor`.')


class RequestDeadline:
    def __init__(self, started: float, timeout_sec: float, *, check_wait=None) -> None:
        self.started = started
        self.timeout_sec = timeout_sec
        self.deadline = started + timeout_sec
        self.check_wait = check_wait
        # Set by a body that produced its reply (``note_answered``); the caller waiting on it decides whether in time.
        self.answered = False
        # Set when a change starts to be saved (``note_saving``): no later failure can say that nothing changed.
        self.saving = False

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

# Leave time to detach results, validate them and encode the reply before the
# tool's hard deadline: a read stops and a wait ends this long before it.
# Direct read callers receive the same total allowance.
REPLY_RESERVE = 3.0


def _less_reply_reserve(remaining: float) -> float:
    return max(0.0, remaining - REPLY_RESERVE)


class ReadBudgetExceeded(BaseException):
    """Stop optional read work without disguising it as an unavailable source."""


class ReadBudget:
    """One cooperative stop shared by SQL, Python and reader-pool admission."""

    def __init__(self, *, clock=time.monotonic, within: float | None = None):
        self.clock = clock
        self.request = current_deadline()
        remaining = self.request.remaining() if self.request is not None else DIRECT_REQUEST_SECONDS
        self.stop = clock() + _less_reply_reserve(remaining)
        if within is not None:
            self.stop = min(self.stop, clock() + within)

    def remaining(self) -> float:
        return max(0.0, self.stop - self.clock())

    def check(self) -> None:
        if self.remaining() <= 0:
            raise ReadBudgetExceeded('the read reached its deadline')
        if self.request is not None:
            self.request.check()


_READ_BUDGET: ContextVar[ReadBudget | None] = ContextVar('read_budget', default=None)


@contextmanager
def read_budget(*, clock=time.monotonic, within: float | None = None):
    """Reuse the enclosing read's stop, including across retries and sections.

    ``within`` starts a step whose reads stop that many seconds from now, or
    with the enclosing read if that stops first.
    """
    existing = _READ_BUDGET.get()
    if existing is not None and within is None:
        yield existing
        return
    if existing is not None:
        within = min(within, existing.remaining())
    budget = ReadBudget(clock=clock, within=within)
    token = _READ_BUDGET.set(budget)
    try:
        yield budget
    finally:
        _READ_BUDGET.reset(token)


def current_read_budget() -> ReadBudget | None:
    return _READ_BUDGET.get()


def check_read_budget() -> None:
    if (budget := current_read_budget()) is not None:
        budget.check()


@contextmanager
def bind_deadline(deadline: RequestDeadline | None):
    token = _CURRENT.set(deadline)
    try:
        yield deadline
    finally:
        _CURRENT.reset(token)


def current_deadline() -> RequestDeadline | None:
    return _CURRENT.get()


def note_answered() -> None:
    """Tell the bound request that its body produced a reply, such as a search that found its results."""
    deadline = _CURRENT.get()
    if deadline is not None:
        deadline.answered = True


def note_saving() -> None:
    """Tell the bound request that its change starts to be saved, so a failure from here on leaves it unconfirmed."""
    deadline = _CURRENT.get()
    if deadline is not None:
        deadline.saving = True


def wait_allowance() -> float | None:
    """How long a wait inside the current call may last, or None outside a call.

    A wait in a call ends with the call's deadline, less the reply reserve,
    so no step refuses on a shorter clock of its own.
    """
    deadline = current_deadline()
    return None if deadline is None else _less_reply_reserve(deadline.remaining())


def wait_condition(condition) -> None:
    """Wait under the caller's deadline, with shutdown observed between slices."""
    deadline = current_deadline()
    budget = current_read_budget()
    if budget is not None:
        budget.check()
    maximum = min(.1, budget.remaining()) if budget is not None else .1
    condition.wait(deadline.wait_seconds(maximum) if deadline is not None else
                   maximum if budget is not None else None)


def wait_future(future):
    deadline = current_deadline()
    return future.result() if deadline is None else deadline.wait_future(future)
