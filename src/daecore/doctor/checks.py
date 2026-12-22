"""Run Doctor's planned checks, on the caller's thread or beside it."""
from __future__ import annotations

import contextvars
import queue
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

from daecore._exclusive_lock import lock_fault
from daecore.assurance.providers import ObservationUnavailable, ProviderResult
from daecore.doctor.contracts import ProviderRecord, ScanTerminal
from daecore.doctor.records import observed_record, unobserved_record, with_plan

# How many checks run at the same time besides the caller's own.
CHECK_WORKERS = 4

Outcome = tuple[ProviderRecord, ProviderResult | None]


class _Work:
    """How much of its planned work one check has reported, in the check's own unit."""

    def __init__(self, planned: int, timer) -> None:
        self.done = 0
        self._planned = planned
        self._timer = timer

    def advance(self, done: int) -> None:
        if isinstance(done, bool) or not isinstance(done, int):
            raise ValueError("provider progress must use integer work units")
        if done < self.done or done > self._planned:
            raise ValueError("provider progress left its measured work bound")
        self.done = done
        if self._timer is not None:
            self._timer.update(done)

    def end(self) -> None:
        if self._timer is not None:
            self._timer.end()


@dataclass(frozen=True, slots=True)
class PlannedCheck:
    """One check with the provider that runs it and the work it planned."""

    health: Any
    provider: Any
    plan: Any

    @property
    def on_caller(self) -> bool:
        """Whether this check runs on the caller's thread: it asks to, or it needs scratch space."""
        return bool(getattr(self.provider, "on_caller", False) or self.plan.scratch_bytes)

    @property
    def planned_bytes(self) -> int:
        return self.plan.work_units if self.plan.work_unit == "bytes" else 0

    def moved(self) -> bool:
        """Whether what this check reads has changed since it was planned."""
        return self.provider.identity_digest(self.health) != self.plan.identity_digest

    def unobserved(self, terminal: ScanTerminal, reason_code: str) -> ProviderRecord:
        return with_plan(unobserved_record(self.health, terminal, reason_code), self.plan)

    def observe(self, progress) -> Outcome:
        """Run the full observation and record what it returned, or why it returned nothing."""
        timer = progress.begin(self.health, self.plan) if progress is not None else None
        work = _Work(self.plan.work_units, timer)

        def unfinished(terminal: ScanTerminal, reason_code: str, details=()) -> Outcome:
            record = self.unobserved(terminal, reason_code)
            return replace(record, completed_units=work.done, details=details), None

        try:
            result = self.provider.observe_campaign(self.health, self.plan, work.advance)
            if not isinstance(result, ProviderResult) or work.done != self.plan.work_units:
                raise ValueError("provider returned incomplete or invalid evidence")
        except ObservationUnavailable as exc:
            return unfinished(ScanTerminal.MISSING, exc.reason_code, exc.details)
        except TimeoutError:
            return unfinished(ScanTerminal.TIMED_OUT, "provider_timed_out")
        except Exception as exc:  # noqa: BLE001 - a crashing provider is recorded as failed
            fault = lock_fault(exc)
            # A failed lock is the operator's to repair, not a defect in the check.
            return unfinished(ScanTerminal.FAILED, fault.code if fault is not None else "provider_crashed")
        finally:
            work.end()
        return observed_record(self.health, self.plan, result), result


@dataclass(frozen=True, slots=True)
class _Raised:
    error: BaseException


class _Workers:
    """Daemon threads that take waiting checks until none is left or the run stops."""

    def __init__(self, checks: Sequence[PlannedCheck], progress) -> None:
        self._progress = progress
        self._waiting: queue.SimpleQueue = queue.SimpleQueue()
        self._done: queue.SimpleQueue = queue.SimpleQueue()
        self._stop = threading.Event()
        self._unfinished = len(checks)
        for check in checks:
            # A copy of the caller's context, so its operation scope follows the check.
            self._waiting.put((check, contextvars.copy_context()))

    def start(self, limit: int) -> None:
        for index in range(min(limit, self._unfinished)):
            threading.Thread(target=self._take, name=f"daecore-doctor-check-{index}", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _take(self) -> None:
        # Every check is queued before a worker starts, so an empty queue has no more coming.
        while True:
            try:
                check, context = self._waiting.get_nowait()
            except queue.Empty:
                return
            if self._stop.is_set():
                return
            try:
                outcome = context.run(check.observe, self._progress)
            except BaseException as exc:  # noqa: BLE001 - the caller's thread judges every failure
                outcome = _Raised(exc)
            self._done.put((check, outcome))

    def outcomes(self) -> Iterator[tuple[PlannedCheck, Outcome]]:
        while self._unfinished:
            try:
                # Short waits keep Ctrl-C prompt on Windows, where a blocking wait ignores it.
                check, outcome = self._done.get(timeout=0.2)
            except queue.Empty:
                continue
            self._unfinished -= 1
            if isinstance(outcome, _Raised):
                raise outcome.error
            yield check, outcome


def run_checks(
    checks: Iterable[PlannedCheck],
    progress,
    *,
    workers: int,
    finished: Callable[[PlannedCheck, Outcome], None],
) -> None:
    """Run every check and report ``finished(check, outcome)`` on this thread.

    An interrupt here never waits for a check on a worker thread, and none
    starts after it. With no workers, every check runs here in order.
    """
    # The largest planned reads start first, so the longest checks overlap the rest.
    ordered = sorted(checks, key=lambda check: check.planned_bytes, reverse=True)
    if workers <= 0:
        for check in ordered:
            finished(check, check.observe(progress))
        return
    beside = _Workers([check for check in ordered if not check.on_caller], progress)
    try:
        # An interrupt can land between two starts, when the first worker already takes checks.
        beside.start(workers)
        for check in ordered:
            if check.on_caller:
                finished(check, check.observe(progress))
        for check, outcome in beside.outcomes():
            finished(check, outcome)
    finally:
        beside.stop()


__all__ = ["CHECK_WORKERS", "Outcome", "PlannedCheck", "run_checks"]
