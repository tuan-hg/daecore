"""Owned requests, named workers and attachment executors for one serving lifetime."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager


class ServingClosed(RuntimeError):
    """The serving lifetime has stopped accepting work."""


class ServingWork:
    def __init__(self):
        self._workers_condition = threading.Condition(threading.RLock())
        self._workers = {}
        self._active_requests = 0
        self._stopping = threading.Event()
        self._attachment_executors = {}

    @property
    def stopping(self):
        return self._stopping

    @contextmanager
    def request(self):
        """Keep resources alive until actual execution, including late work, ends."""
        with self._workers_condition:
            self.check_wait()
            self._active_requests += 1
        try:
            yield self
        finally:
            with self._workers_condition:
                self._active_requests -= 1
                self._workers_condition.notify_all()

    def check_wait(self):
        """Interrupt a queued request without closing resources an active body owns."""
        if self._stopping.is_set():
            raise ServingClosed('the daemon is stopping; retry after it restarts')

    def run_background(self, name: str, operation: Callable[[], None], *, supervisor: bool = False) -> bool:
        """Start at most one worker per name and own it until it actually ends."""
        def run() -> None:
            try:
                operation()
            finally:
                with self._workers_condition:
                    self._workers.pop(name)
                    self._workers_condition.notify_all()

        worker = threading.Thread(target=run, name=name, daemon=True)
        with self._workers_condition:
            if self._stopping.is_set():
                raise ServingClosed('the daemon is stopping; background work cannot start')
            if name in self._workers:
                return False
            self._workers[name] = (worker, supervisor)
            try:
                worker.start()
            except Exception:
                if worker.ident is None:
                    self._workers.pop(name)
                raise
            return True

    def submit_attachment(self, action: str, operation: Callable) -> Future:
        """Own execution and isolate readiness waits from conversation control."""
        def run():
            with self.request():
                return operation()

        lane = 'ready' if action == 'ready' else 'control'
        with self._workers_condition:
            if self._stopping.is_set():
                raise ServingClosed('the daemon is stopping')
            executor = self._attachment_executors.get(lane)
            if executor is None:
                executor = ThreadPoolExecutor(
                    max_workers=16 if lane == 'ready' else 4,
                    thread_name_prefix=f'daecore-attach-{lane}',
                )
                self._attachment_executors[lane] = executor
            return executor.submit(run)

    def stop_admission(self):
        with self._workers_condition:
            self._stopping.set()
            self._workers_condition.notify_all()

    def cancel_attachments(self):
        for executor in tuple(self._attachment_executors.values()):
            executor.shutdown(wait=False, cancel_futures=True)

    def wait_idle(self, *, timeout, include_supervisors=True):
        """Drain actual work; only a quiesced snapshot capture may retain supervisors."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._workers_condition:
            def pending():
                return [name for name, (_worker, supervisor) in self._workers.items()
                        if include_supervisors or not supervisor]

            while pending() or self._active_requests:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    names = ', '.join(sorted(pending()))
                    raise TimeoutError(
                        f'serving shutdown still has {self._active_requests} request(s) and workers: {names or "none"}'
                    )
                self._workers_condition.wait(remaining)

    def join_attachments(self):
        for executor in self._attachment_executors.values():
            executor.shutdown(wait=True)
        self._attachment_executors.clear()

    def running(self, name):
        with self._workers_condition:
            return name in self._workers

    def wait_for(self, name):
        with self._workers_condition:
            while name in self._workers and not self._stopping.is_set():
                self._workers_condition.wait()
            return not self._stopping.is_set()
