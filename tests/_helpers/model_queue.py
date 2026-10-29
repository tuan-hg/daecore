"""Hold the shared model queue the way another process's batch would."""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager


@contextmanager
def busy_model_queue(scheduler, *, release_after_queued=None):
    """Hold ``scheduler`` from another thread, yielding the event that releases it.

    With ``release_after_queued`` seconds, release it once every waiting request has
    waited in the queue that long, however slowly each one reached the queue.
    """
    entered, release = threading.Event(), threading.Event()

    def hold():
        with scheduler.hold(provider='CPUExecutionProvider'):
            entered.set()
            release.wait(30)

    def release_once_queued():
        first_seen, until = {}, time.monotonic() + 30
        while not release.is_set() and time.monotonic() < until:
            now = time.monotonic()
            # Time each ticket from when it was first seen waiting, so a late arrival
            # waits the full period too.
            first_seen = {row['id']: first_seen.get(row['id'], now) for row in scheduler.snapshot()['waiting']}
            if first_seen and now - max(first_seen.values()) >= release_after_queued:
                release.set()
                return
            time.sleep(.005)

    holder = threading.Thread(target=hold)
    releaser = threading.Thread(target=release_once_queued)
    holder.start()
    try:
        assert entered.wait(5), 'the other model never took the queue'
        if release_after_queued is not None:
            releaser.start()
        yield release
    finally:
        release.set()
        holder.join(10)
        if releaser.ident is not None:
            releaser.join(10)
