"""One call's worker under its deadline: the wait for a slot, its result or timeout, and the exit if its body never ends."""
from __future__ import annotations

import asyncio
import math
import os
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, ClassVar

from daecore import envconf, read_posture
from daecore.request_deadline import RequestDeadline, RequestDeadlineExceeded, bind_deadline
from daecore.server import tool_audit, tool_slots
from daecore.server.tool_codes import MCP_TOOL_TIMEOUT_HARD_EXIT_CODE
from daecore.server.tool_inventory import write_audit_tools
from daecore.stage_timings import bind_timings, current_timings

# How long a late worker may finish before the daemon exits. A late read changes nothing, and an exit drops every
# session and its warm models, so only a write gets the short time.
_WRITE_GRACE_SEC = 5.0
_READ_GRACE_SEC = 60.0
# The longest post-timeout grace: within the 1e6-second wait Daecore supports
# on every platform.
_LONGEST_GRACE_SEC = 999_985.0
# How long a due hard exit waits for its own diagnostic record.
_EXIT_RECORD_WAIT_SEC = 1.0
# How much of a stalled worker's stack its timeout record keeps.
_STUCK_FRAMES = 8


@dataclass(frozen=True)
class ToolCaller:
    """An agent's tool call. The MCP event log keeps its timeouts."""

    name: str
    client_id: str
    transport: ClassVar[str] = 'mcp'

    def timed_out(self, error: RequestDeadlineExceeded, **facts: Any) -> None:
        tool_audit.emit_timeout(self.name, self.client_id, error.timeout_sec, error.elapsed_ms, **facts)

    def late_finished(self, elapsed_ms: float) -> None:
        tool_audit.emit_late_finish(self.name, self.client_id, elapsed_ms)

    def hard_exit(self, after_sec: float) -> None:
        tool_audit.emit_timeout_hard_exit(self.name, self.client_id, after_sec)


@dataclass(frozen=True)
class RouteCaller:
    """An HTTP route's call. The daemon event log keeps its timeouts."""

    name: str
    transport: ClassVar[str] = 'http'

    def timed_out(self, error: RequestDeadlineExceeded, **facts: Any) -> None:
        self._append('error', 'timed_out', timeout_sec=error.timeout_sec, **facts, duration_ms=round(error.elapsed_ms, 1))

    def late_finished(self, elapsed_ms: float) -> None:
        self._append('warn', 'late_finished', duration_ms=round(elapsed_ms, 1))

    def hard_exit(self, after_sec: float) -> None:
        self._append('error', 'hard_exit', hard_exit_after_sec=after_sec, exit_code=MCP_TOOL_TIMEOUT_HARD_EXIT_CODE)

    def _append(self, level: str, outcome: str, **fields: Any) -> None:
        try:
            from daecore.observability.event_log import append_daemon_event

            append_daemon_event('retrieval.runtime', level, route=self.name, outcome=outcome,
                                **{key: value for key, value in fields.items() if value is not None})
        except Exception:  # noqa: BLE001 - observation must not change worker ownership or its result
            pass


class TimedExecution(RequestDeadline):
    """Own one actual worker future through completion or process containment."""

    def __init__(self, caller: ToolCaller | RouteCaller, started: float, timeout_sec: float, *, check_wait=None,
                 search: bool = False) -> None:
        super().__init__(started, timeout_sec, check_wait=check_wait)
        self.caller = caller
        # A search, by an agent's recall or the search command: its timeouts are counted together.
        self.search = search
        # Resolved before any worker runs: a timed-out body may hold the import lock.
        self.grace = _hard_exit_grace(caller.name)
        self.worker: int | None = None
        self.execution_started_at: list[float] = []
        self.execution_prevented = False
        self._execution_lock = threading.Lock()
        self.executor = None
        self.timings = self.waiting = None
        self.future: Future

    def start(self, fn: Callable[[], Any], *, frozen=None) -> None:
        with self._admission() as reservation:
            self.wait_future(reservation)
        self._launch(fn, frozen=frozen)

    async def start_async(self, fn: Callable[[], Any]) -> None:
        with self._admission() as reservation:
            await self.wait_future_async(reservation)
        self._launch(fn)

    @contextmanager
    def _admission(self):
        self.timings = current_timings()
        self.waiting = self.timings.begin('worker_wait') if self.timings is not None else None
        reservation = None
        try:
            self.check()
            reservation = tool_slots.reserve()
            yield reservation
            self.check()
        except BaseException as exc:
            self.execution_prevented = True
            if reservation is not None:
                tool_slots.abandon(reservation)
            self._end_worker_wait()
            if isinstance(exc, RequestDeadlineExceeded):
                self._observe_timeout(exc, None)
            raise

    def _end_worker_wait(self) -> None:
        if self.timings is not None:
            self.timings.end(self.waiting)

    def _launch(self, fn, *, frozen=None) -> None:
        try:
            self.future = self._submit(fn) if frozen is None else self._submit_frozen(fn, frozen)
        except BaseException:
            self._end_worker_wait()
            self._shutdown()
            tool_slots.release()
            raise

    def _submit(self, fn) -> Future:
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f'daecore-{self.caller.transport}-{_safe_thread_name(self.caller.name)}',
        )

        def execute():
            result = self._timed(fn)
            self.check_complete()
            return result

        return self.executor.submit(execute)

    def _submit_frozen(self, fn, frozen) -> Future:
        # Keep the snapshot's actual future: no second worker may hide queued cancellation.
        with bind_deadline(self):
            return frozen.submit(self.caller.name, lambda: self._timed(fn), deadline=self.deadline,
                                 check_complete=self.check_complete)

    def _timed(self, fn):
        """``fn`` on the worker's own thread, its steps timed and bound to this deadline."""
        self.worker = threading.get_ident()
        self._end_worker_wait()
        with bind_timings(self.timings), bind_deadline(self):
            return fn()

    def begin_execution(self) -> None:
        """Grant body execution or revoke it atomically with timeout settlement."""
        with self._execution_lock:
            if self.execution_prevented or self.remaining() <= 0:
                self.execution_prevented = True
                raise self.deadline_error()
            self.execution_started_at.append(time.perf_counter())

    def check_complete(self) -> None:
        # A late read is never serialized, and a completed write keeps its outcome. Only the worker calls this, so
        # a waiter that is late itself cannot fail work that was in time.
        if self.caller.name not in write_audit_tools() and self.remaining() <= 0:
            raise self.deadline_error()

    def check_admission_refusal(self, exc) -> None:
        busy = exc.refusal.code == 'operation.admission_busy' and not self.execution_started_at
        if busy and self.remaining() <= 0:
            raise self.deadline_error() from exc

    def result(self) -> Any:
        try:
            finished = self._ended()
            result = self.future.result() if finished else None
        except BaseException as exc:
            self._failed(exc)
            raise
        return self._settle(finished, result)

    async def async_result(self) -> Any:
        try:
            finished = await self._ended_async()
            result = self.future.result() if finished else None
        except BaseException as exc:
            self._failed(exc)
            raise
        return self._settle(finished, result)

    def _ended(self) -> bool:
        """Wait until the worker ends or the deadline passes. Only the future's own completion tells which:
        a worker can raise a TimeoutError of its own."""
        while self.future not in wait((self.future,), timeout=max(0.001, self.remaining())).done:
            if self.remaining() <= 0:
                return False
        return True

    async def _ended_async(self) -> bool:
        future = asyncio.wrap_future(self.future)
        # The HTTP caller may leave first. Consume a later exception without cancelling running work.
        future.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        while not (await asyncio.wait((future,), timeout=max(0.001, self.remaining())))[0]:
            if self.remaining() <= 0:
                return False
        return True

    def _settle(self, finished: bool, result: Any) -> Any:
        if not finished:
            raise self._expired()
        self._shutdown()
        tool_slots.release()
        if self.search and self.answered:
            # A search whose body replied, finished in time, ends a run of search timeouts; a refusal does not.
            from daecore.observability.rolling import record_search_answered

            record_search_answered()
        return result

    def _failed(self, exc: BaseException) -> None:
        """End a wait that raised: release or contain first, then record a worker's own deadline failure."""
        active = tool_slots.active()
        self._shutdown()
        if self.future.done() or self.future.cancel():
            tool_slots.release()
        else:
            # A body still running keeps its deadline, then its grace.
            _Containment(self, self.remaining() + self.grace).start()
        if isinstance(exc, RequestDeadlineExceeded):
            self._observe_timeout(exc, None, active=active)

    def _expired(self) -> RequestDeadlineExceeded:
        error = self.deadline_error()
        with self._execution_lock:
            if not self.execution_started_at:
                self.execution_prevented = True
        cancelled = self.future.cancel()
        active = tool_slots.active()
        self._shutdown()
        if cancelled:
            tool_slots.release()
            self._observe_timeout(error, None, active=active)
        else:
            # Contain before recording: a record that stalls must never leave a running body unbounded.
            _Containment(self, self.grace).start()
            self._observe_timeout(error, self.grace, active=active, stuck_at=self._stuck_at())
        return error

    def _shutdown(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)

    def _observe_timeout(self, error: RequestDeadlineExceeded, grace: float | None, *, active: int | None = None,
                         stuck_at: str | None = None) -> None:
        self.caller.timed_out(error, hard_exit_after_sec=grace,
                              active_timed_workers=tool_slots.active() if active is None else active,
                              stuck_at=stuck_at)
        if not self.search:
            return
        try:
            from daecore.observability.rolling import record_search_timeout

            timings = self.timings
            error.search_timeouts = record_search_timeout(
                timings.snapshot(min(time.perf_counter(), self.deadline)) if timings is not None else None)
        except Exception:  # noqa: BLE001 - a diagnostic must never replace the timeout it describes
            pass

    def _stuck_at(self) -> str | None:
        """The code a running worker has reached, innermost first; names and lines only, never values.

        Only a timeout record uses this, so a stack that cannot be read costs that detail and nothing else.
        """
        if self.future.done():
            return None
        try:
            frame = sys._current_frames().get(self.worker)  # noqa: SLF001 - the one view of another thread's stack
            steps = []
            while frame is not None and len(steps) < _STUCK_FRAMES:
                steps.append(f'{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno} {frame.f_code.co_qualname}')
                frame = frame.f_back
            return ' < '.join(steps) or None
        except Exception:  # noqa: BLE001 - a diagnostic must never replace the timeout it describes
            return None


def _hard_exit_grace(name: str) -> float:
    """How long the late body of tool or route ``name`` may still run before the daemon exits.

    Python cannot stop a thread safely, so only the exit frees a stuck worker. A configured grace covers reads too.
    """
    default = _WRITE_GRACE_SEC if name in write_audit_tools() else _READ_GRACE_SEC
    try:
        grace = envconf.get('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC')
        if grace is None:
            return default
        if math.isnan(grace):
            raise ValueError('the hard-exit grace is not a number')
        # Bounded by the longest deadline the server holds, so one platform wait covers it.
        return min(max(0.0, grace), _LONGEST_GRACE_SEC)
    except ValueError:
        return default


def _safe_thread_name(name: str) -> str:
    safe = ''.join(ch if ch.isalnum() or ch in {'-', '_'} else '-' for ch in name)
    return safe[:40] or 'tool'


_SETTLING = threading.Lock()


class _Containment:
    """Hold a running body's slot until it ends, and exit the daemon if it outlives the grace.

    Completion is connected before the watchdog starts, so a body that ends in between never causes an exit.
    """

    def __init__(self, call: TimedExecution, grace: float) -> None:
        self._call, self._grace = call, grace
        self._frozen = read_posture.active()
        self._ended = None
        self._settled = False

    def start(self) -> None:
        try:
            self._ended = threading.Event()
            # Future already owns completion; no second waiter thread is needed.
            self._call.future.add_done_callback(self._settle)
            watchdog = threading.Thread(
                target=self._watch,
                name=f'daecore-timeout-hard-exit-{_safe_thread_name(self._call.caller.name)}',
                daemon=True,
            )
            watchdog.start()
        except Exception:  # noqa: BLE001 - failed containment must not leave native work unbounded
            # Allocation, callback registration and thread startup are one setup
            # boundary. A body already ended can settle; a live body must exit.
            self._exit_if_running()

    def _settle(self, _future: Future) -> None:
        # The waiting caller owns the body's outcome; this observes only its end.
        if self._ended is not None:
            self._ended.set()
        # Failed callback registration can have registered or even run the
        # callback already. Completion and setup failure share one release.
        with _SETTLING:
            if self._settled:
                return
            self._settled = True
        tool_slots.release()
        # Read only after completion: the deadline can pass during admission, when the body has no start yet.
        started = self._call.execution_started_at
        elapsed_ms = (time.perf_counter() - started[0]) * 1000 if started else 0.0
        if not self._frozen:
            self._call.caller.late_finished(elapsed_ms)

    def _watch(self) -> None:
        try:
            if self._ended.wait(timeout=self._grace):
                return
        except Exception:  # noqa: BLE001 - a failed wait still owes containment
            pass
        self._exit_if_running()

    def _exit_if_running(self) -> None:
        future = self._call.future
        if future.done():
            self._settle(future)
            return
        try:
            if not self._frozen:
                self._record_exit()
        finally:
            if future.done():
                self._settle(future)
            else:
                os._exit(MCP_TOOL_TIMEOUT_HARD_EXIT_CODE)  # noqa: SLF001 - intentional process containment boundary

    def _record_exit(self) -> None:
        """Record the coming exit, waiting at most ``_EXIT_RECORD_WAIT_SEC``: a stalled write never postpones it."""
        recorder = threading.Thread(target=self._call.caller.hard_exit, args=(self._grace,),
                                    name='daecore-hard-exit-record', daemon=True)
        recorder.start()
        recorder.join(_EXIT_RECORD_WAIT_SEC)
