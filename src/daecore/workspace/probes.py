"""Bounded, killable filesystem probes shared by monitoring and refresh.

A Future timeout cannot interrupt a blocked network filesystem call. Small
spawned helpers own that I/O instead; a timed-out helper is terminated before
its slot is reused. Healthy roots continue through the other slot. No models,
index handles or key material are passed to a child.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from daecore import exception_text
from daecore.relay_support.processes import FILE_CHECK
from daecore.subprocesses import windowless_spawn_context
from daecore.workspace.filesystem import RootObservation, inspect_root

_STARTUP_TIMEOUT = 10.0


def _probe_worker(pipe, probe) -> None:
    try:
        pipe.send(None)  # Bootstrap is complete; no filesystem I/O has started.
        while True:
            root, identity = pipe.recv()
            try:
                pipe.send((probe(root, identity), None))
            except Exception as exc:  # noqa: BLE001 - relay a failed probe, never absence
                pipe.send((None, exception_text.reason(exc)))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        pipe.close()


@dataclass
class _Slot:
    process: object
    pipe: object
    entry: object | None = None
    deadline: float = 0.0
    stopping: bool = False
    ready: bool = False


class RootProbePool:
    """One in-flight sample per root, with a fixed child and response bound."""

    def __init__(self, *, timeout: float = 2.0, workers: int = 2, probe=inspect_root):
        if timeout <= 0 or not 1 <= workers <= 4:
            raise ValueError('invalid workspace probe limits')
        self._timeout = timeout
        self._workers = workers
        self._probe = probe
        self._context = windowless_spawn_context()
        self._slots: list[_Slot] = []
        self._sampled: dict[str, tuple[float, object]] = {}
        self._closed = False
        self._lock = threading.Lock()

    def _start(self) -> _Slot:
        parent, child = self._context.Pipe()
        process = self._context.Process(target=_probe_worker, args=(child, self._probe), name=FILE_CHECK, daemon=True)
        try:
            process.start()
        except BaseException:
            parent.close()
            child.close()
            process.close()
            raise
        child.close()
        slot = _Slot(process, parent)
        self._slots.append(slot)
        return slot

    def poll(self, entries, *, interval: float = 1.0) -> tuple:
        """Return finished samples and admit due roots without waiting for I/O."""
        with self._lock:
            return self._poll(entries, interval=interval)

    def batch_timeout(self, count: int) -> float:
        """Worst-case scheduling bound, including a new helper for each batch."""
        return ((count + self._workers - 1) // self._workers) * (_STARTUP_TIMEOUT + self._timeout) + 1.0

    def _poll(self, entries, *, interval: float) -> tuple:
        if self._closed:
            return ()
        now = time.monotonic()
        completed = []
        for slot in tuple(self._slots):
            if slot.stopping:
                if not slot.process.is_alive():
                    slot.process.join(timeout=0)
                    slot.process.close()
                    self._slots.remove(slot)
                continue
            if slot.entry is None:
                if not slot.process.is_alive():
                    slot.pipe.close()
                    slot.process.join(timeout=0)
                    slot.process.close()
                    self._slots.remove(slot)
                continue
            result = None
            if slot.pipe.poll():
                try:
                    message = slot.pipe.recv()
                    if not slot.ready:
                        if message is not None:
                            raise OSError('invalid filesystem helper readiness response')
                        slot.ready = True
                        slot.pipe.send((slot.entry.root_path, slot.entry.root_identity))
                        slot.deadline = time.monotonic() + self._timeout
                    else:
                        result, error = message
                        if error:
                            result = RootObservation('inaccessible', slot.entry.root_path, detail=error)
                except (EOFError, OSError) as exc:
                    result = RootObservation('inaccessible', slot.entry.root_path, detail=str(exc))
                    self._stop(slot)
            elif now >= slot.deadline or not slot.process.is_alive():
                detail = 'filesystem probe timed out' if slot.ready else 'filesystem helper startup timed out'
                result = RootObservation('inaccessible', slot.entry.root_path, detail=detail)
                self._stop(slot)
            if result is not None:
                sampled = slot.entry
                completed.append((sampled, result))
                self._sampled[sampled.workspace_id] = (now, sampled)
                slot.entry = None
        live_entries = {entry.workspace_id: entry for entry in entries}
        self._sampled = {key: value for key, value in self._sampled.items() if key in live_entries}
        pending = {slot.entry.workspace_id for slot in self._slots if slot.entry is not None}
        due = []
        for entry in live_entries.values():
            if entry.workspace_id in pending:
                continue
            stamp, old = self._sampled.get(entry.workspace_id, (0.0, None))
            if old != entry or now - stamp >= interval:
                due.append((stamp, entry.workspace_id, entry))
        for _stamp, _key, entry in sorted(due):
            slot = next((item for item in self._slots if item.entry is None and not item.stopping), None)
            if slot is None:
                if len(self._slots) >= self._workers:
                    break
                slot = self._start()
            try:
                if slot.ready:
                    slot.pipe.send((entry.root_path, entry.root_identity))
            except (BrokenPipeError, OSError) as exc:
                self._stop(slot)
                completed.append((entry, RootObservation('inaccessible', entry.root_path, detail=str(exc))))
                self._sampled[entry.workspace_id] = (now, entry)
                continue
            slot.entry = entry
            slot.deadline = time.monotonic() + (self._timeout if slot.ready else _STARTUP_TIMEOUT)
        return tuple(completed)

    @staticmethod
    def _stop(slot: _Slot) -> None:
        if slot.process.is_alive():
            slot.process.terminate()
        slot.pipe.close()
        slot.stopping = True

    def close(self, *, timeout: float = 2.0) -> None:
        deadline = time.monotonic() + max(0.0, timeout)
        if not self._lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            raise TimeoutError('filesystem probe scheduling has not stopped')
        try:
            self._close(deadline)
        finally:
            self._lock.release()

    def _close(self, deadline: float) -> None:
        self._closed = True
        soft_deadline = (time.monotonic() + deadline) / 2
        for slot in self._slots:
            slot.pipe.close()
            if slot.process.is_alive():
                slot.process.terminate()
        failures = []
        remaining = []
        for slot in self._slots:
            slot.process.join(timeout=max(0.0, soft_deadline - time.monotonic()))
            if slot.process.is_alive():
                slot.process.kill()
                slot.process.join(timeout=max(0.0, deadline - time.monotonic()))
            if slot.process.is_alive():
                failures.append(slot.process.pid)
                remaining.append(slot)
            else:
                slot.process.close()
        self._slots = remaining
        if failures:
            raise TimeoutError(f'filesystem probe workers did not stop: {failures}')


def probe_workspaces(entries, *, timeout: float = 2.0, probe=inspect_root) -> dict:
    """Bound each root independently during an explicit refresh preflight."""
    remaining = {entry.workspace_id: entry for entry in entries}
    observations = {}
    pool = RootProbePool(timeout=timeout, probe=probe)
    deadline = time.monotonic() + pool.batch_timeout(len(remaining))
    cleanup_deadline = deadline + 2.0
    try:
        while remaining:
            for entry, result in pool.poll(tuple(remaining.values())):
                observations[entry.workspace_id] = result
                remaining.pop(entry.workspace_id, None)
            if remaining:
                if time.monotonic() >= deadline:
                    observations.update({key: RootObservation(
                        'inaccessible', entry.root_path, detail='filesystem probe deadline exceeded',
                    ) for key, entry in remaining.items()})
                    break
                time.sleep(0.01)
    finally:
        # Retain the existing two-second cleanup reserve even after scan expiry,
        # and make unused scan time available to reaping instead of discarding it.
        pool.close(timeout=max(0.0, cleanup_deadline - time.monotonic()))
    return observations
