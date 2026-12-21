"""Own file-observer startup, coverage, failure recovery and bounded retirement."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from daecore import exception_text, file_watch
from daecore.workspace.identity import root_key


@dataclass(frozen=True)
class ObserverPlan:
    config: object
    specs: list
    handler: Callable
    empty: Callable | None = None
    on_lost: Callable | None = None
    current: Callable[[], bool] | None = None


@dataclass(frozen=True)
class StartedObservation:
    observer: object
    plan: ObserverPlan
    specs: list
    watches: dict

    @property
    def config(self):
        return self.plan.config

    @property
    def requested(self):
        return len(self.plan.specs)

    @property
    def count(self):
        # A concurrent coverage pass can update the original map before publication.
        return len(self.watches)


@dataclass(frozen=True)
class ObserverStatus:
    running: bool
    count: int
    requested: int


@dataclass(frozen=True)
class CoverageChange:
    covered: bool
    roots: set
    config: object = None


class _WatchCoverage:
    """Keep one pass bound to its captured observer, handler and watch map."""

    def __init__(self, observer, handler, watches):
        self.observer, self.handler, self.watches = observer, handler, watches

    def _schedule(self, path, recursive, report):
        try:
            return True, self.observer.schedule(self.handler, str(path), recursive=recursive)
        except Exception as exc:  # noqa: BLE001 - one root cannot stop others
            report(path, exc)
            return False, None

    def schedule_start(self, specs, report):
        scheduled = []
        for path, recursive in specs:
            success, watch = self._schedule(path, recursive, report)
            if success:
                scheduled.append((path, recursive))
                self.watches[root_key(path)] = watch
        return scheduled

    def add_new(self, specs, report, *, current=None):
        started = set()
        for path, recursive in specs:
            key = root_key(path)
            if key in self.watches:
                continue
            if current is not None and not current():
                break
            success, watch = self._schedule(path, recursive, report)
            if success:
                self.watches[key] = watch
                started.add(key)
        return started

    def remove(self, keys, report):
        for key in keys:
            try:
                self.observer.unschedule(self.watches[key])
            except Exception as exc:  # noqa: BLE001 - failed retirement remains owned
                report(key, exc)
            else:
                del self.watches[key]


class ObserverLifetime:
    """Own one observer and retain its cleanup obligations until retirement succeeds."""

    def __init__(self, name, stopping, report):
        self._name, self._stopping, self._report = name, stopping, report
        self._lock = threading.RLock() if name == 'corpus' else threading.Lock()
        self._observer = self._handler = self._config = None
        self._watches = {} if name == 'corpus' else None
        self._running = False
        self._count = self._requested = 0
        self._retire_after = 0.0
        self._unswept = {}

    @property
    def running(self):
        return self._running

    def status(self):
        # Health observation must not wait behind observer startup or OS work.
        return ObserverStatus(self._running, self._count, self._requested)

    def watch_snapshot(self):
        return dict(self._watches or {})

    def start(self, prepare, published):
        if self._stopping.is_set():
            return None
        with self._lock:
            if self._stopping.is_set() or self._observer is not None:
                return None
            plan = prepare()
            if plan is None or not self._current(plan):
                return None
            self._requested = len(plan.specs)
            if not plan.specs:
                if plan.empty is not None:
                    plan.empty()
                return None
            return self._start_plan(plan, published)

    def _current(self, plan):
        if plan.current is None:
            return True
        try:
            return plan.current()
        except Exception as exc:  # noqa: BLE001 - never publish an unverified consent change
            self._report('resolve', exc)
            return False

    def _start_plan(self, plan, published):
        try:
            observer = file_watch.create_observer(plan.on_lost) if plan.on_lost else file_watch.create_observer()
            coverage = _WatchCoverage(observer, plan.handler(), {})
        except Exception as exc:  # noqa: BLE001 - a later reconciliation retries
            self._report('construct', exc)
            return None
        scheduled = coverage.schedule_start(
            plan.specs, lambda path, exc: self._report('schedule_start', exc, path),
        )
        if not scheduled:
            self._report('empty')
            return None
        if not self._current(plan):
            return None
        # Adoption precedes start: even a partially started observer remains
        # owned when cleanup fails, preventing a competing start from replacing it.
        self._observer = coverage.observer
        try:
            coverage.observer.start()
        except Exception as exc:  # noqa: BLE001 - preserve partially started workers
            self._report('start', exc)
            self._cleanup(coverage.observer)
            return None
        if self._stopping.is_set() or not self._current(plan):
            self._cleanup(coverage.observer)
            return None
        self._publish(coverage, plan.config, scheduled)
        started = StartedObservation(coverage.observer, plan, scheduled, coverage.watches)
        published(started)
        return started

    def _publish(self, coverage, config, scheduled):
        self._observer, self._handler, self._watches = coverage.observer, coverage.handler, coverage.watches
        self._config, self._running = config, True
        self._count = len(scheduled) if self._name == 'corpus' else len(coverage.watches)

    def _stop_reporting(self):
        self._running, self._count = False, 0
        if self._name == 'native':
            self._handler = self._watches = self._config = None
        return self._observer

    def _cleanup(self, observer):
        try:
            self._retire(observer, timeout=2.0)
        except Exception as exc:  # noqa: BLE001 - retain ownership for the next close
            self._report('cleanup', exception_text.reason(exc))

    @staticmethod
    def _signal_stop(observer):
        from queue import Full

        observer.stopped_event.set()
        try:
            observer.event_queue.put_nowait(observer.stop_event)
        except Full:
            pass  # Queued work already wakes the dispatcher to see stop.
        emitters = tuple(observer.emitters)
        for emitter in emitters:
            emitter.stop()
        return emitters

    @staticmethod
    def _join_emitters(emitters, deadline):
        for emitter in emitters:
            if emitter.ident is not None:
                emitter.join(timeout=max(0.0, deadline - time.monotonic()))

    def _retire(self, observer, *, timeout):
        deadline = time.monotonic() + max(0.0, timeout)
        emitters = self._signal_stop(observer)
        self._join_emitters(emitters, deadline)
        if observer.is_alive():
            observer.join(timeout=max(0.0, deadline - time.monotonic()))
        if observer.is_alive() or any(emitter.is_alive() for emitter in emitters):
            raise TimeoutError(f'{self._name} file observer is still running')
        # Final cleanup can fail after the threads exit; keep its obligation.
        observer.stop()
        if self._observer is observer:
            self._observer = None

    def close(self, deadline):
        if not self._lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            raise TimeoutError(f'{self._name} observer startup is still running')
        try:
            observer = self._stop_reporting()
        finally:
            self._lock.release()
        if observer is not None:
            self._retire(observer, timeout=max(0.0, deadline - time.monotonic()))

    def supervise(self, observer, after_exit=None):
        while observer.is_alive():
            if self._stopping.wait(5.0):
                return
        if self._stopping.is_set():
            return
        self._report('exit')
        with self._lock:
            self._running = False
            self._cleanup(observer)
            self._stop_reporting()
        if after_exit is not None:
            after_exit()

    def retire_stopped(self, retry_interval):
        with self._lock:
            stopped = self._observer
            if stopped is None or self._running:
                return stopped is None
            now = time.monotonic()
            if now < self._retire_after:
                return False
            self._retire_after = now + retry_interval
            self._cleanup(stopped)
            return self._observer is None

    def corpus_coverage(self, resolve, retained, restart):
        with self._lock:
            if self._stopping.is_set():
                return CoverageChange(False, set())
            if not self._running:
                if self._observer is not None:
                    self._cleanup(self._observer)
                restart()
                return CoverageChange(self._running, set())
            change = self._refresh_corpus(resolve, retained)
            if change is None:
                return CoverageChange(False, set())
            for key in set(self._unswept) - set(self._watches):
                del self._unswept[key]
            return CoverageChange(change.covered, change.roots | set(self._unswept), change.config)

    def _refresh_corpus(self, resolve, retained):
        observer, handler, config = self._observer, self._handler, self._config
        if observer is None:
            return None
        if handler is None:
            return None
        if config is None:
            return None
        try:
            specs = resolve(config)
        except Exception as exc:  # noqa: BLE001 - retain current coverage
            self._report('resolve', exc)
            return None
        watches = self._watches
        self._requested = len(specs)
        desired = {root_key(path) for path, _ in specs}
        keep = retained(config)
        coverage = _WatchCoverage(observer, handler, watches)
        coverage.remove((key for key in set(watches) - desired if key not in keep),
                        lambda key, exc: self._report('remove', exc, key))
        started = coverage.add_new(specs, lambda path, exc: self._report('schedule', exc, path))
        self._count = len(watches)
        return CoverageChange(set(watches) == desired, started, config)

    def native_coverage(self, prepare):
        observer, handler, config = self._observer, self._handler, self._config
        if observer is None or handler is None or config is None:
            return False
        try:
            plan = prepare(config)
        except Exception as exc:  # noqa: BLE001 - retain the last confirmed coverage
            self._report('resolve', exc)
            return False
        watches = self._watches
        if watches is None or self._observer is not observer or not self._current(plan):
            return False
        coverage = _WatchCoverage(observer, handler, watches)
        desired = {root_key(path) for path, _ in plan.specs}
        previous = self._requested
        self._requested = len(desired)

        def failed(key, exc):
            self._report('remove', exc, key)

        coverage.remove((key for key in tuple(watches) if key not in desired), failed)
        added = coverage.add_new(
            plan.specs, lambda path, exc: self._report('schedule', exc, path),
            current=lambda: self._observer is observer and self._current(plan),
        )
        if self._observer is not observer or self._stopping.is_set():
            return False
        if added and not self._current(plan):
            coverage.remove(added, failed)
            self._requested = previous
            self._count = len(watches)
            return False
        self._count = len(desired & set(watches))
        return set(watches) == desired

    def finish_sweep(self, roots, swept, retries):
        with self._lock:
            for key in roots:
                failures = 0 if swept else self._unswept.get(key, 0) + 1
                if 0 < failures <= retries:
                    self._unswept[key] = failures
                else:
                    self._unswept.pop(key, None)
            return bool(self._unswept)


class WatcherAutomation:
    """Apply the shared automation policy with each lane's status precedence."""

    def __init__(self, enabled, error, stopping):
        self.enabled, self.error, self.stopping = enabled, error, stopping

    def _disabled(self):
        if self.error is not None:
            return 'policy_error'
        if self.enabled is False:
            return 'disabled'
        return None

    def corpus(self, status, pause):
        disabled = self._disabled()
        if disabled is not None:
            return disabled
        if pause is not None:
            return 'paused'
        if self.stopping:
            return 'stopping'
        return 'active' if status.running else 'not_running'

    def native(self, status):
        disabled = self._disabled()
        if disabled is not None:
            return disabled
        if self.stopping:
            return 'stopping'
        if status.running and status.count < status.requested:
            return 'partial'
        return 'active' if status.running else 'not_running'
