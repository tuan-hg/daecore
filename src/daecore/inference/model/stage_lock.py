"""One stage of a managed bundle at a time, across threads and processes."""
from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import IO

from daecore._exclusive_lock import LockHeldError, acquire_exclusive, exclusive_lock_held
from daecore.inference.model.assets import read_only_model_opens


class ModelStageBusy(RuntimeError):
    """Another process or thread is already staging the same bundle."""


def bundle_staging_dir(dest: Path) -> Path:
    """Stable sibling download directory retained after failure for resume.

    Stable — never pid-scoped — so a retry can reuse completed downloads.
    The hub owns whether unfinished transfers can resume. The cross-process
    stage lock keeps two stagers out of this directory simultaneously.
    """

    path = Path(dest)
    return path.with_name(path.name + ".staging")


_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _thread_lock(dest: Path) -> threading.Lock:
    key = str(Path(dest).resolve())
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.Lock())


def _stage_lock_path(dest: Path) -> Path:
    path = Path(dest)
    return path.with_name(path.name + ".stage.lock")


# A waiter parks behind a running stage, but never forever: on Windows a
# filesystem that refuses byte-range locks surfaces as permanent contention,
# and an unbounded 10 Hz spin would hang model preparation silently. The bound
# is generous because the legitimate wait is another process's full download.
_STAGE_WAIT_TIMEOUT = 4 * 3600.0
# `model_stage_in_progress` briefly holds the REAL lock (there is no test-only
# probe on either platform), so a non-waiting acquisition can lose to a probe
# that will release within microseconds. A few short retries separate that
# blip from a genuine stager, which holds the lock for a download's length.
_NOWAIT_ATTEMPTS = 3
_NOWAIT_RETRY_DELAY = 0.05


def _try_lock(dest: Path, busy: str) -> tuple[IO, contextlib.ExitStack] | None:
    """The lock file's handle with what releases it, or None while another thread or process holds this bundle."""
    from daecore.inference.model.blob_store import pool_guard

    local = _thread_lock(dest)
    if not local.acquire(blocking=False):
        return None
    with contextlib.ExitStack() as held:
        # A fault that is not contention, such as an unwritable lock file, releases the thread lock on its way out
        # too. Left held, it would make every later probe read "staging" and every waiter spin the full timeout.
        held.callback(local.release)
        try:
            held.enter_context(pool_guard(exclusive=False))
            handle = held.enter_context(acquire_exclusive(_stage_lock_path(dest), contention_message=busy))
        except LockHeldError:
            return None
        return handle, held.pop_all()


@contextlib.contextmanager
def model_stage_lock(dest: Path, *, wait: bool = True) -> Iterator[IO]:
    """Serialize one bundle stage across both threads and processes.

    ``wait=True`` queues behind a running stage up to ``_STAGE_WAIT_TIMEOUT``
    and then raises :class:`ModelStageBusy` naming the lock file, so a lock
    that can never be acquired (a stalled holder, a filesystem without
    byte-range locking) diagnoses itself instead of hanging. ``wait=False``
    refuses to queue: it retries only long enough to ride out a status
    probe's momentary hold, then raises :class:`ModelStageBusy`."""

    busy = f"model bundle is already being staged or its cache is being collected: {dest}"
    deadline = time.monotonic() + _STAGE_WAIT_TIMEOUT
    attempts = 0
    while (locked := _try_lock(dest, busy)) is None:
        attempts += 1
        if not wait and attempts >= _NOWAIT_ATTEMPTS:
            raise ModelStageBusy(busy)
        if wait and time.monotonic() >= deadline:
            raise ModelStageBusy(
                f"{busy} — the stage lock was not released within "
                f"{int(_STAGE_WAIT_TIMEOUT)}s (lock file: "
                f"{_stage_lock_path(dest)}); another stager may be stalled, "
                "or this filesystem may not support byte-range locks"
            )
        time.sleep(0.1 if wait else _NOWAIT_RETRY_DELAY)
    handle, held = locked
    with held:
        yield handle


def model_stage_in_progress(dest: Path) -> bool:
    """Return whether a thread or process holds this bundle's stage lock.

    A probe for read-only status surfaces: it creates nothing and writes
    nothing — a missing lock file simply means no stage is running. Without
    the staging sibling on disk there is nothing to be staging, so the probe
    answers from that alone; this matters because testing the OS lock means
    briefly HOLDING it, and a polled probe (the MCP staging report) would
    otherwise plant a blip per poll that a non-waiting stager must retry
    past (see ``model_stage_lock``). A stager creates the sibling only after
    taking the lock and re-proving what to fetch, so a probe can read "not
    staging" for the length of that under-lock re-verification — a snapshot
    miss on a state in motion, never a false positive. A configured read-only
    home also answers false: this runtime cannot own a stage, and an unwritable
    lock file must not read as a stage that runs forever."""

    if read_only_model_opens() or not bundle_staging_dir(dest).exists():
        return False
    local = _thread_lock(dest)
    if not local.acquire(blocking=False):
        return True
    try:
        return exclusive_lock_held(_stage_lock_path(dest))
    finally:
        local.release()


__all__ = ["ModelStageBusy", "bundle_staging_dir", "model_stage_in_progress", "model_stage_lock"]
