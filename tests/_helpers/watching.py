"""Drive the real watchdog dispatcher and queue through their OS boundary."""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from watchdog.events import FileSystemEvent
from watchdog.observers.polling import PollingObserver

from daecore.observability import query_log

# A quiet window for tests whose events must overflow a one-slot queue: every
# event arrives before the first is due, even on a loaded machine.
OVERFLOW_QUIET_MS = 1000


def wait_for(predicate, *, timeout: float = 20.0):
    # Watcher workers are threads a loaded machine can take seconds to schedule;
    # waiting longer costs nothing once the expected state arrives.
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        threading.Event().wait(0.01)
    raise AssertionError('watcher did not reach the expected state')


def record_native_closes(monkeypatch):
    """Observe actual Windows handle closes across supported watchdog backends."""
    from watchdog.observers import winapi

    closed, lock = [], threading.Lock()
    close = winapi.CloseHandle

    def recorded(handle):
        with lock:
            closed.append(handle)
            # A duplicate must fail the oracle without closing a reused handle.
            return close(handle) if closed.count(handle) == 1 else True

    monkeypatch.setattr(winapi, 'CloseHandle', recorded)
    return closed


@dataclass
class CorpusHarness:
    serving: object
    root: Path
    observers: list[PollingObserver]

    def emit(self, *events: FileSystemEvent, observer=None) -> None:
        if observer is None:
            observer = next(item for item in self.observers
                            if item.is_alive() and any(Path(emitter.watch.path) == self.root for emitter in item.emitters))
        for event in events:
            matches = [emitter.watch for emitter in observer.emitters
                       if Path(event.src_path).is_relative_to(emitter.watch.path)]
            assert matches
            observer.event_queue.put((event, max(matches, key=lambda watch: len(Path(watch.path).parts))))
        # Watchdog accounts for a queued event after its actual handler returns.
        wait_for(lambda: observer.event_queue.unfinished_tasks == 0)

    def restart(self) -> None:
        from daecore.server.lifecycle import close_serving, get_context

        close_serving()
        self.serving = get_context()
        self.serving.watchers.start_corpus()
        assert self.observers[-1].is_alive()

    def receipts(self, kind: str | None = None) -> list[dict]:
        path = query_log.reindex_log_path()
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        from daecore.observability.semconv import validate_event_record

        for row in rows:
            assert not validate_event_record('reindex_events', row, file=path.name), row
        return rows if kind is None else [row for row in rows if row['kind'] == kind]
