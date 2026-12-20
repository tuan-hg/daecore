"""Schedule bounded filesystem checks for monitoring and refresh."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from daecore.workspace import _checker
from daecore.workspace.filesystem import RootObservation

_STARTUP_TIMEOUT = 10.0


@dataclass
class _Slot:
    process: _checker.Native
    pipe: _checker.Mailbox
    entry: object | None = None
    deadline: float = 0.0
    stopping: bool = False
    ready: bool = False


class RootProbePool:
    """One in-flight sample per root, with a fixed child and response bound."""

    def __init__(self, *, timeout: float = 2.0, workers: int = 2, folder: bool = False):
        if timeout <= 0 or not 1 <= workers <= 4:
            raise ValueError('invalid workspace probe limits')
        self._timeout = timeout
        self._workers = workers
        self._folder = folder
        self._argv = _checker.command()
        self._slots: list[_Slot] = []
        self._sampled: dict[str, tuple[float, object]] = {}
        self._closed = False
        self._lock = threading.Lock()

    def _start(self) -> _Slot:
        process = _checker.Native(self._argv, folder=self._folder)
        try:
            slot = _Slot(process, _checker.Mailbox(process))
        except BaseException:
            process.terminate()
            process.disconnect()
            process.join(timeout=1)
            raise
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
        live = {entry.workspace_id: entry for entry in entries}
        for slot in tuple(self._slots):
            if slot.entry is not None and live.get(slot.entry.workspace_id) != slot.entry:
                self._stop(slot)
                slot.entry = None
            result = self._receive(slot, now)
            if result is not None:
                completed.append((slot.entry, result))
                self._sampled[slot.entry.workspace_id] = (now, slot.entry)
                slot.entry = None
        for _, _, entry in self._due(live, now, interval):
            slot = self._available(len(live))
            if slot is None:
                break
            try:
                self._assign(slot, entry)
            except OSError as exc:
                self._stop(slot)
                completed.append((entry, RootObservation('inaccessible', entry.root_path, detail=str(exc))))
                self._sampled[entry.workspace_id] = (now, entry)
        return tuple(completed)

    def _receive(self, slot, now):
        if slot.stopping or slot.entry is None:
            self._retire(slot)
            return None
        try:
            if not slot.process.is_alive():
                raise OSError('filesystem helper exited')
            if slot.pipe.poll():
                return self._message(slot)
            if now < slot.deadline:
                return None
            raise TimeoutError('filesystem probe timed out' if slot.ready else 'filesystem helper startup timed out')
        except (EOFError, OSError) as exc:
            self._stop(slot)
            return RootObservation('inaccessible', slot.entry.root_path, detail=str(exc))

    def _retire(self, slot):
        if slot.process.is_alive():
            return
        if not slot.stopping:
            slot.pipe.close()
            slot.stopping = True
        if slot.pipe.stopped(0):
            slot.process.join(timeout=0)
            slot.process.close()
            self._slots.remove(slot)

    def _message(self, slot):
        message = slot.pipe.recv(slot.deadline)
        if not slot.ready:
            slot.ready = True
            self._assign(slot, slot.entry)
            return None
        return message

    def _assign(self, slot, entry):
        if slot.ready:
            slot.pipe.send((entry.root_path, entry.root_identity))
        slot.entry = entry
        slot.deadline = time.monotonic() + (self._timeout if slot.ready else _STARTUP_TIMEOUT)

    def _available(self, count):
        # Staggered due times can otherwise leave the survivor alone after a stall.
        if len(self._slots) < min(count, self._workers):
            return self._start()
        return next((slot for slot in self._slots if slot.entry is None and not slot.stopping), None)

    def _due(self, live, now, interval):
        self._sampled = {key: value for key, value in self._sampled.items() if key in live}
        pending = {slot.entry.workspace_id for slot in self._slots if slot.entry is not None}
        due = []
        for key, entry in live.items():
            if key in pending:
                continue
            stamp, old = self._sampled.get(key, (0.0, None))
            if old != entry or now - stamp >= interval:
                due.append((stamp, key, entry))
        return sorted(due)

    @staticmethod
    def _stop(slot: _Slot) -> None:
        if slot.process.is_alive():
            # A suspended process cannot handle a pending termination signal.
            slot.process.kill()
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
        self._slots = [slot for slot in self._slots if not self._reap(slot, soft_deadline, deadline)]
        if self._slots:
            raise TimeoutError(f'filesystem probe workers did not stop: {[slot.process.pid for slot in self._slots]}')

    @staticmethod
    def _reap(slot, soft_deadline, deadline):
        process = slot.process
        process.join(timeout=max(0.0, soft_deadline - time.monotonic()))
        if process.is_alive():
            process.kill()
            process.join(timeout=max(0.0, deadline - time.monotonic()))
        if process.is_alive() or not slot.pipe.stopped(deadline):
            return False
        process.close()
        return True


def probe_workspaces(entries, *, timeout: float = 2.0, folder: bool = False) -> dict:
    """Bound each root independently during an explicit refresh preflight."""
    remaining = {entry.workspace_id: entry for entry in entries}
    if not remaining:
        return {}
    observations = {}
    pool = RootProbePool(timeout=timeout, folder=folder)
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
        # Reaping can also use the unspent scan budget.
        pool.close(timeout=max(0.0, cleanup_deadline - time.monotonic()))
    return observations
